"""
Federated Learning Simulation + RAG Chatbot
============================================
Simulates Federated Learning on ONE machine by:
  1. Splitting the Soliga-English corpus into N client shards
  2. Each client fine-tunes the sentence-transformer embedding model
     on their LOCAL shard using bilingual alignment loss
  3. FedAvg aggregates the weight deltas (not the raw data)
  4. Global delta is applied back to the shared embedding model
  5. ChromaDB is re-indexed with the improved embeddings
  6. The chatbot launches with a Soliga-aware embedding model

Run:  python federated_chatbot.py
      python federated_chatbot.py --rounds 5 --clients 3 --epochs 3
"""

import os
import sys
import copy
import argparse
import time
from pathlib import Path

os.environ.setdefault("PYTHONUTF8", "1")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

# ── Dependency check ─────────────────────────────────────────────────────────
for pkg, mod in [("chromadb","chromadb"),
                  ("sentence-transformers","sentence_transformers"),
                  ("ollama","ollama")]:
    try:
        __import__(mod)
    except ImportError:
        print(f"[ERROR] Missing: {pkg}   ->  pip install {pkg}")
        sys.exit(1)

import random
import numpy as np
import torch
import torch.nn.functional as F
import chromadb
from chromadb.config import Settings as ChromaSettings
from sentence_transformers import SentenceTransformer
import ollama as ollama_client

# ── Reuse chatbot helpers (load without running main) ────────────────────────
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location("chatbot", Path(__file__).parent / "chatbot.py")
_cb   = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_cb)

# pull what we need from chatbot.py
OLLAMA_MODEL    = _cb.OLLAMA_MODEL
EMBED_MODEL     = _cb.EMBED_MODEL
CHROMA_DIR      = _cb.CHROMA_DIR
COLLECTION_NAME = _cb.COLLECTION_NAME
DATA_DIR        = _cb.DATA_DIR
TOP_K           = _cb.TOP_K
SYSTEM_PROMPT   = _cb.SYSTEM_PROMPT
create_sample_data  = _cb.create_sample_data
load_parallel_data  = _cb.load_parallel_data
detect_language     = _cb.detect_language
check_ollama        = _cb.check_ollama
chat                = _cb.chat

# ── FL hyper-parameters (overridden by CLI args) ──────────────────────────────
FL_ROUNDS       = 3     # how many federated rounds
FL_CLIENTS      = 2     # how many simulated clients
FL_LOCAL_EPOCHS = 2     # local training epochs per client per round
FL_BATCH_SIZE   = 4     # batch size for local training
LORA_RANK       = 8     # rank for low-rank delta approximation
LEARNING_RATE   = 2e-5  # local optimizer LR

BANNER = """
===========================================================
  Federated RAG Chatbot  |  Soliga-English
===========================================================
  LLM      : {llm}
  Embedder : {emb}  (CPU)
  VectorDB : ChromaDB  ->  {chroma}
  FL Rounds: {rounds}  |  Clients: {clients}
===========================================================
"""

# ═══════════════════════════════════════════════════════════
#  SECTION 1 — DATA UTILITIES
# ═══════════════════════════════════════════════════════════

def prepare_data() -> list[dict]:
    """Ensure data exists and return all parallel pairs."""
    data_path = Path(DATA_DIR)
    if not data_path.exists() or not list(data_path.glob("*.soliga")):
        print("[*] No data found. Creating sample Soliga-English corpus ...")
        create_sample_data()
    pairs = load_parallel_data(DATA_DIR)
    if not pairs:
        create_sample_data()
        pairs = load_parallel_data(DATA_DIR)
    return pairs


def split_into_clients(pairs: list[dict], n_clients: int) -> list[list[dict]]:
    """Partition corpus into n non-overlapping client shards."""
    size   = len(pairs)
    chunk  = size // n_clients
    shards = []
    for i in range(n_clients):
        start = i * chunk
        end   = start + chunk if i < n_clients - 1 else size
        shards.append(pairs[start:end])
    return shards


# ═══════════════════════════════════════════════════════════
#  SECTION 2 — LoRA-STYLE LOW-RANK APPROXIMATION
# ═══════════════════════════════════════════════════════════

def lora_compress(delta: np.ndarray, rank: int) -> np.ndarray:
    """
    Approximate a weight delta with a rank-r matrix.

        delta  ≈  A x B      (A: m×r,  B: r×n)

    This mirrors LoRA: instead of storing the full delta,
    we keep only the top-r singular components.
    """
    if delta.ndim < 2 or min(delta.shape) <= rank:
        return delta, 1.0                    # too small: no compression needed
    try:
        U, S, Vt = np.linalg.svd(delta, full_matrices=False)
        # keep only top-rank components
        A = U[:, :rank] * S[:rank]           # shape (m, rank)
        B = Vt[:rank, :]                     # shape (rank, n)
        compressed = A @ B                   # shape (m, n)  -- low-rank approx
        compression_ratio = (A.size + B.size) / delta.size
        return compressed, compression_ratio
    except np.linalg.LinAlgError:
        return delta, 1.0


# ═══════════════════════════════════════════════════════════
#  SECTION 3 — MODEL WEIGHT HELPERS
# ═══════════════════════════════════════════════════════════

def get_weights(model: SentenceTransformer) -> list[np.ndarray]:
    """Extract all trainable parameters as numpy arrays."""
    return [p.detach().cpu().numpy().copy()
            for p in model.parameters() if p.requires_grad]


def set_weights(model: SentenceTransformer, weights: list[np.ndarray]):
    """Overwrite trainable parameters from numpy arrays."""
    idx = 0
    for p in model.parameters():
        if p.requires_grad:
            p.data = torch.tensor(
                weights[idx], dtype=p.dtype, device=p.device)
            idx += 1


def compute_delta(original: list[np.ndarray],
                  trained:  list[np.ndarray]) -> list[np.ndarray]:
    """delta = trained_weights - original_weights"""
    return [t - o for o, t in zip(original, trained)]


def apply_delta(model: SentenceTransformer,
                delta: list[np.ndarray],
                scale: float = 1.0):
    """Apply a weight delta (in-place) to the model."""
    params = get_weights(model)
    new_params = [p + scale * d for p, d in zip(params, delta)]
    set_weights(model, new_params)


# ═══════════════════════════════════════════════════════════
#  SECTION 4 — FEDAVG AGGREGATION
# ═══════════════════════════════════════════════════════════

def fedavg(client_deltas: list[list[np.ndarray]],
           client_sizes:  list[int]) -> list[np.ndarray]:
    """
    Weighted average of weight deltas.

        Global_dW = sum_k (n_k / n) * dW_k
    """
    total  = sum(client_sizes)
    n_layers = len(client_deltas[0])
    global_delta = []
    for layer_idx in range(n_layers):
        avg_layer = sum(
            (client_sizes[k] / total) * client_deltas[k][layer_idx]
            for k in range(len(client_deltas))
        )
        global_delta.append(avg_layer)
    return global_delta


# ═══════════════════════════════════════════════════════════
#  SECTION 5 — LOCAL CLIENT TRAINING
# ═══════════════════════════════════════════════════════════

def compute_alignment_loss(model: SentenceTransformer,
                           pairs: list[dict]) -> float:
    """
    Bilingual alignment loss: average cosine distance between
    Soliga embedding and English embedding of the same sentence pair.

        loss = 1 - cosine_similarity(embed(soliga), embed(english))
    """
    soliga_texts  = [p["soliga"]  for p in pairs]
    english_texts = [p["english"] for p in pairs]

    with torch.no_grad():
        emb_s = torch.tensor(
            model.encode(soliga_texts,  show_progress_bar=False))
        emb_e = torch.tensor(
            model.encode(english_texts, show_progress_bar=False))

    cos_sim = torch.nn.functional.cosine_similarity(emb_s, emb_e, dim=1)
    return float((1 - cos_sim).mean().item())


# ── manual tokenise + mean-pool helpers (no accelerate/datasets needed) ─────

def _mean_pool(token_embeddings: torch.Tensor,
               attention_mask:   torch.Tensor) -> torch.Tensor:
    """Attention-mask-weighted mean of token embeddings."""
    mask = attention_mask.unsqueeze(-1).float()
    return (token_embeddings * mask).sum(1) / mask.sum(1).clamp(min=1e-9)


def _info_nce(emb_a: torch.Tensor,
              emb_b: torch.Tensor,
              temperature: float = 0.07) -> torch.Tensor:
    """
    Symmetric InfoNCE / NT-Xent loss.

        L = 0.5 * (CE(sim, diag) + CE(sim.T, diag))

    emb_a[i] and emb_b[i] are a positive pair;
    all other (i,j) with i!=j are in-batch negatives.
    """
    emb_a = F.normalize(emb_a, dim=1)
    emb_b = F.normalize(emb_b, dim=1)
    sim    = torch.matmul(emb_a, emb_b.T) / temperature   # (B, B)
    labels = torch.arange(len(emb_a), device=emb_a.device)
    return (F.cross_entropy(sim, labels) + F.cross_entropy(sim.T, labels)) / 2


def local_train(client_id:    int,
                client_pairs: list[dict],
                base_weights: list[np.ndarray],
                epochs:       int,
                batch_size:   int,
                lr:           float) -> tuple[list[np.ndarray], float, float, list, dict]:
    """
    Train a LOCAL copy of the embedding model on one client's data.

    Uses a manual PyTorch InfoNCE loop (no accelerate / datasets needed):
      - positive pair  = (soliga_sentence, english_translation)
      - in-batch negatives = all other pairs in the same batch
      - symmetric loss: both directions are optimised simultaneously

    Returns:
        compressed_delta : LoRA-compressed weight delta
        before_loss      : alignment loss before training
        after_loss       : alignment loss after training
        epoch_losses     : InfoNCE loss per epoch
        meta             : dict with grad_norm, delta stats, lora_ratio
    """
    W = 62
    print(f"    +{'-'*(W-2)}+")
    print(f"    | CLIENT {client_id:<{W-11}}|")
    print(f"    | Pairs: {len(client_pairs):<4}  Epochs: {epochs:<3}  Batch: {batch_size:<3}  LR: {lr:<{W-39}}|")
    print(f"    | Data sample: {client_pairs[0]['english'][:40]:<{W-17}}|")
    print(f"    +{'-'*(W-2)}+")

    # ── fresh model copy with base weights ───────────────────────────────
    local_model = SentenceTransformer(EMBED_MODEL, device="cpu")
    set_weights(local_model, base_weights)
    local_model.train()

    before_loss = compute_alignment_loss(local_model, client_pairs)
    print(f"    Alignment loss BEFORE : {before_loss:.6f}")
    print(f"    Training  (InfoNCE, symmetric, temp=0.07):")

    # ── get underlying transformer + tokenizer ────────────────────────────
    transformer = local_model[0].auto_model
    tokenizer   = local_model[0].tokenizer

    optimizer = torch.optim.AdamW(transformer.parameters(), lr=lr,
                                  weight_decay=0.01)

    # ── manual training loop ──────────────────────────────────────────────
    epoch_losses = []
    for epoch in range(epochs):
        pairs_shuffled = client_pairs.copy()
        random.shuffle(pairs_shuffled)
        batch_losses  = []
        grad_norms    = []

        for i in range(0, len(pairs_shuffled), batch_size):
            batch = pairs_shuffled[i : i + batch_size]
            if len(batch) < 2:
                continue

            sol_texts = [p["soliga"]  for p in batch]
            eng_texts = [p["english"] for p in batch]

            tok_s = tokenizer(sol_texts, padding=True, truncation=True,
                              max_length=128, return_tensors="pt")
            tok_e = tokenizer(eng_texts, padding=True, truncation=True,
                              max_length=128, return_tensors="pt")

            out_s = transformer(**tok_s)
            out_e = transformer(**tok_e)

            emb_s = _mean_pool(out_s.last_hidden_state, tok_s["attention_mask"])
            emb_e = _mean_pool(out_e.last_hidden_state, tok_e["attention_mask"])

            loss = _info_nce(emb_s, emb_e)
            optimizer.zero_grad()
            loss.backward()

            # gradient norm (L2 over all params)
            total_norm = 0.0
            for p in transformer.parameters():
                if p.grad is not None:
                    total_norm += p.grad.detach().norm(2).item() ** 2
            grad_norms.append(total_norm ** 0.5)

            optimizer.step()
            batch_losses.append(loss.item())

        avg_loss = sum(batch_losses) / len(batch_losses) if batch_losses else 0.0
        avg_gnorm = sum(grad_norms)  / len(grad_norms)   if grad_norms   else 0.0
        epoch_losses.append(avg_loss)
        bar = '#' * int((1 - min(avg_loss / 5.0, 1.0)) * 20)
        print(f"      Epoch {epoch+1}/{epochs}  InfoNCE={avg_loss:.4f}  "
              f"grad_norm={avg_gnorm:.4f}  [{bar:<20}]")

    local_model.eval()
    after_loss  = compute_alignment_loss(local_model, client_pairs)
    trained_w   = get_weights(local_model)
    delta       = compute_delta(base_weights, trained_w)

    # ── LoRA-style compression ────────────────────────────────────────────
    total_orig = total_comm = 0
    compressed_delta = []
    layer_delta_norms = []
    for d in delta:
        dnorm = float(np.linalg.norm(d))
        layer_delta_norms.append(dnorm)
        if d.ndim >= 2 and min(d.shape) > LORA_RANK:
            cd, _ = lora_compress(d, LORA_RANK)
            compressed_delta.append(cd)
            m, n = d.shape[0], d.shape[1]
            total_orig += m * n
            total_comm += m * LORA_RANK + LORA_RANK * n
        else:
            compressed_delta.append(d)

    ratio = total_comm / total_orig if total_orig > 0 else 1.0
    total_delta_norm = float(np.sqrt(sum(x**2 for x in layer_delta_norms)))

    print(f"    Alignment loss AFTER  : {after_loss:.6f}  "
          f"(change: {after_loss - before_loss:+.6f})")
    print(f"    Delta L2 norm         : {total_delta_norm:.6f}")
    print(f"    LoRA comm. ratio      : {ratio:.4f}  "
          f"({total_comm:,} params vs {total_orig:,} original)")
    print(f"    Bandwidth saved       : {(1-ratio)*100:.1f}%")

    meta = {
        "grad_norm":        sum(grad_norms)/len(grad_norms) if grad_norms else 0.0,
        "delta_norm":       total_delta_norm,
        "lora_ratio":       ratio,
        "bandwidth_saved":  (1 - ratio) * 100,
        "epoch_losses":     epoch_losses,
    }
    return compressed_delta, before_loss, after_loss, epoch_losses, meta


# ═══════════════════════════════════════════════════════════
#  SECTION 6 — CHROMADB RE-INDEXING
# ═══════════════════════════════════════════════════════════

def reindex_chromadb(embedder: SentenceTransformer,
                     pairs:    list[dict]):
    """Delete old ChromaDB collection and re-embed with improved model."""
    print("[*] Re-indexing ChromaDB with fine-tuned embeddings ...")
    client = chromadb.PersistentClient(
        path=CHROMA_DIR,
        settings=ChromaSettings(anonymized_telemetry=False))

    # drop old collection
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"})

    # re-embed with the updated model
    texts      = [p["text"]    for p in pairs]
    ids        = [p["id"]      for p in pairs]
    metadatas  = [{"soliga": p["soliga"], "english": p["english"]}
                  for p in pairs]
    embeddings = embedder.encode(
        texts, batch_size=16, show_progress_bar=False).tolist()

    collection.add(
        ids=ids, embeddings=embeddings,
        documents=texts, metadatas=metadatas)
    print(f"[+] ChromaDB re-indexed: {len(pairs)} documents")
    return collection


# ═══════════════════════════════════════════════════════════
#  SECTION 7 — RETRIEVAL (using updated embedder)
# ═══════════════════════════════════════════════════════════

def retrieve_fl(query: str,
                embedder:   SentenceTransformer,
                collection, top_k: int = TOP_K) -> list[dict]:
    """Retrieve using the FL-updated embedding model."""
    if collection.count() == 0:
        return []
    q_emb   = embedder.encode([query], show_progress_bar=False).tolist()
    results = collection.query(
        query_embeddings=q_emb,
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"])
    hits = []
    for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0]):
        hits.append({
            "text":    doc,
            "soliga":  meta.get("soliga", ""),
            "english": meta.get("english", ""),
            "score":   round(1 - dist, 3)})
    return hits


# ═══════════════════════════════════════════════════════════
#  SECTION 8 — FL TRAINING LOOP
# ═══════════════════════════════════════════════════════════

def run_federated_training(n_rounds:  int,
                           n_clients: int,
                           epochs:    int,
                           pairs:     list[dict]
                           ) -> tuple[SentenceTransformer, list[dict]]:
    """
    Main FL loop:

    for round in 1..R:
        for client in 1..K:
            local_copy  = copy global model
            delta_k     = local_train(local_copy, client_data)
        global_delta = FedAvg(delta_1, ..., delta_K)
        global_model += global_delta
    """
    print(f"\n{'='*58}")
    print(f"  Federated Learning Training")
    print(f"{'='*58}")
    print(f"  Clients      : {n_clients} (simulated, data split evenly)")
    print(f"  Rounds       : {n_rounds}")
    print(f"  Local epochs : {epochs}")
    print(f"  Batch size   : {FL_BATCH_SIZE}")
    print(f"  LoRA rank    : {LORA_RANK}")
    print(f"  Data         : {len(pairs)} parallel pairs")
    print(f"{'='*58}\n")

    # ── load global embedding model ───────────────────────────────────────
    print("[*] Loading global embedding model ...")
    global_model = SentenceTransformer(EMBED_MODEL, device="cpu")
    global_weights = get_weights(global_model)

    # ── split data into client shards ─────────────────────────────────────
    shards = split_into_clients(pairs, n_clients)
    for i, shard in enumerate(shards):
        print(f"  Client {i+1}: {len(shard)} pairs  "
              f"({shard[0]['english'][:30]}...)")
    print()

    # ── measure initial global loss ───────────────────────────────────────
    global_losses  = []
    initial_loss   = compute_alignment_loss(global_model, pairs)
    global_losses.append(initial_loss)
    print(f"  Initial alignment loss (before FL): {initial_loss:.4f}\n")

    round_stats = []

    for round_num in range(1, n_rounds + 1):
        t_start = time.time()
        print(f"  {'='*58}")
        print(f"  ROUND {round_num} / {n_rounds}")
        print(f"  {'='*58}")

        client_deltas = []
        client_sizes  = []
        round_before  = []
        round_after   = []
        round_metas   = []

        # ── each client trains locally ────────────────────────────────────
        print(f"\n  --- Local Training Phase ---\n")
        for cid, shard in enumerate(shards, start=1):
            delta, b_loss, a_loss, ep_losses, meta = local_train(
                client_id    = cid,
                client_pairs = shard,
                base_weights = global_weights,
                epochs       = epochs,
                batch_size   = FL_BATCH_SIZE,
                lr           = LEARNING_RATE)
            client_deltas.append(delta)
            client_sizes.append(len(shard))
            round_before.append(b_loss)
            round_after.append(a_loss)
            round_metas.append(meta)
            print()

        # ── FedAvg ────────────────────────────────────────────────────────
        total_pairs = sum(client_sizes)
        print(f"  --- FedAvg Aggregation ---")
        print(f"  Clients : {n_clients}")
        for cid, (sz, meta) in enumerate(zip(client_sizes, round_metas), 1):
            weight_pct = 100.0 * sz / total_pairs
            print(f"    Client {cid}: n={sz:<4} weight={weight_pct:.1f}%  "
                  f"delta_norm={meta['delta_norm']:.6f}  "
                  f"lora_ratio={meta['lora_ratio']:.4f}  "
                  f"bw_saved={meta['bandwidth_saved']:.1f}%")
        global_delta   = fedavg(client_deltas, client_sizes)
        global_delta_norm = float(np.sqrt(
            sum(np.linalg.norm(d)**2 for d in global_delta)))
        print(f"  Global delta norm after FedAvg: {global_delta_norm:.6f}")

        # ── apply global delta ────────────────────────────────────────────
        apply_delta(global_model, global_delta)
        global_weights = get_weights(global_model)

        # ── measure new global loss ───────────────────────────────────────
        g_loss = compute_alignment_loss(global_model, pairs)
        global_losses.append(g_loss)
        elapsed = time.time() - t_start

        improvement = ((global_losses[0] - g_loss) / global_losses[0]) * 100
        prev_improvement = ((global_losses[0] - global_losses[-2]) / global_losses[0]) * 100 \
                           if len(global_losses) >= 2 else 0.0
        round_change = g_loss - global_losses[-2] if len(global_losses) >= 2 else 0.0

        print(f"\n  --- Round {round_num} Result ---")
        print(f"  Global alignment loss : {g_loss:.6f}")
        print(f"  Change from prev round: {round_change:+.6f}")
        print(f"  Improvement vs init   : {improvement:.2f}%")
        print(f"  Time this round       : {elapsed:.1f}s")

        round_stats.append({
            "round":        round_num,
            "global_loss":  g_loss,
            "client_before":round_before,
            "client_after": round_after,
            "improvement":  improvement,
            "round_change": round_change,
            "metas":        round_metas,
            "elapsed":      elapsed,
        })

    # ── full results report ───────────────────────────────────────────────
    total_improvement = ((global_losses[0] - global_losses[-1])
                          / global_losses[0]) * 100

    print(f"\n{'#'*62}")
    print(f"#  FEDERATED LEARNING -- FULL RESULTS REPORT")
    print(f"#  Model  : {EMBED_MODEL}")
    print(f"#  Rounds : {n_rounds}   Clients : {n_clients}   Epochs/round : {epochs}")
    print(f"#  Data   : {len(pairs)} pairs  Batch : {FL_BATCH_SIZE}  LR : {LEARNING_RATE}")
    print(f"{'#'*62}\n")

    # --- Global loss table ---
    print(f"  {'='*60}")
    print(f"  GLOBAL ALIGNMENT LOSS  (lower = better cross-lingual alignment)")
    print(f"  loss = 1 - cosine_similarity(embed(Soliga), embed(English))")
    print(f"  {'='*60}")
    print(f"  {'Step':<10} {'Loss':>12}  {'Change':>12}  {'Impr%':>8}  Visual (30 chars)")
    print(f"  {'-'*60}")
    for i, loss in enumerate(global_losses):
        label  = "(init)"   if i == 0 else f"Round {i}"
        change = "       --" if i == 0 else f"{loss - global_losses[i-1]:+.6f}"
        impr   = "      --"  if i == 0 else \
                 f"{((global_losses[0]-loss)/global_losses[0])*100:+.2f}%"
        filled = max(0, int((global_losses[0] - loss) / max(global_losses[0], 1e-9) * 30))
        bar    = '[' + '#' * filled + '.' * (30 - filled) + ']'
        print(f"  {label:<10} {loss:>12.6f}  {change:>12}  {impr:>8}  {bar}")
    print(f"  {'-'*60}")
    print(f"  Total improvement : {total_improvement:+.2f}%\n")

    # --- Per-round client detail table ---
    for s in round_stats:
        rn = s['round']
        print(f"  {'='*60}")
        print(f"  ROUND {rn} DETAILS")
        print(f"  {'='*60}")
        print(f"  Global loss   : {s['global_loss']:.6f}")
        print(f"  Round change  : {s['round_change']:+.6f}")
        print(f"  Improvement   : {s['improvement']:+.2f}% vs initial")
        print(f"  Wall time     : {s['elapsed']:.1f}s")
        print(f"  {'-'*60}")
        print(f"  {'Client':<9} {'Before':>10} {'After':>10} {'Delta':>10}"
              f" {'GradNorm':>10} {'|dW| L2':>10} {'BWSaved':>9}")
        print(f"  {'-'*60}")
        for ci, (b, a, m) in enumerate(
                zip(s['client_before'], s['client_after'], s['metas']), 1):
            diff = a - b
            print(f"  Client {ci:<4}  {b:>10.6f} {a:>10.6f} {diff:>+10.6f}"
                  f" {m['grad_norm']:>10.4f} {m['delta_norm']:>10.6f}"
                  f" {m['bandwidth_saved']:>8.1f}%")
        print(f"  {'-'*60}")
        for ci, m in enumerate(s['metas'], 1):
            ep_str = '  '.join(f"E{j+1}={v:.4f}"
                               for j, v in enumerate(m['epoch_losses']))
            print(f"  Client {ci} InfoNCE epochs : {ep_str}")
        print()

    print(f"{'#'*62}")
    print(f"#  TRAINING COMPLETE")
    print(f"#  Initial  alignment loss : {global_losses[0]:.6f}")
    print(f"#  Final    alignment loss : {global_losses[-1]:.6f}")
    print(f"#  Total improvement       : {total_improvement:+.2f}%")
    print(f"{'#'*62}\n")

    return global_model, round_stats


# ═══════════════════════════════════════════════════════════
#  SECTION 9 — CHATBOT LOOP (FL-enhanced)
# ═══════════════════════════════════════════════════════════

def run_chatbot(embedder: SentenceTransformer, collection):
    """Interactive chat loop using the FL-tuned embedder."""
    print("\n[+] Launching chatbot with FL-fine-tuned embeddings ...")
    print("    (type 'quit' to exit, 'docs' to toggle context view)\n")

    show_docs = False

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            print("Bye!")
            break
        if user_input.lower() == "docs":
            show_docs = not show_docs
            print(f"[*] Context display: {'ON' if show_docs else 'OFF'}\n")
            continue
        if user_input.lower() == "clear":
            os.system("cls" if os.name == "nt" else "clear")
            continue

        lang  = detect_language(user_input)
        lang_label = "Soliga/Kannada" if lang == "soliga" else "English"

        hits = retrieve_fl(user_input, embedder, collection, TOP_K)

        if show_docs and hits:
            print(f"\n--- Retrieved context  "
                  f"({len(hits)} docs, lang={lang_label}) ---")
            for i, h in enumerate(hits, 1):
                print(f"  [{i}] score={h['score']}  "
                      f"{h['text'][:75]}...")
            print()

        print("Bot: ", end="", flush=True)
        answer = chat(user_input, hits)
        print(answer)
        print()


# ═══════════════════════════════════════════════════════════
#  SECTION 10 — MAIN
# ═══════════════════════════════════════════════════════════

def parse_args():
    ap = argparse.ArgumentParser(
        description="Federated Learning simulation + RAG Chatbot")
    ap.add_argument("--rounds",  type=int, default=FL_ROUNDS,
                    help=f"FL rounds (default: {FL_ROUNDS})")
    ap.add_argument("--clients", type=int, default=FL_CLIENTS,
                    help=f"Simulated clients (default: {FL_CLIENTS})")
    ap.add_argument("--epochs",  type=int, default=FL_LOCAL_EPOCHS,
                    help=f"Local epochs per client (default: {FL_LOCAL_EPOCHS})")
    ap.add_argument("--no-chat", action="store_true",
                    help="Train only; skip interactive chatbot")
    ap.add_argument("--skip-train", action="store_true",
                    help="Skip FL training and launch chatbot with base model")
    return ap.parse_args()


def main():
    args = parse_args()

    print(BANNER.format(
        llm    = OLLAMA_MODEL,
        emb    = EMBED_MODEL,
        chroma = CHROMA_DIR,
        rounds = args.rounds,
        clients= args.clients,
    ))

    # ── prepare data ─────────────────────────────────────────────────────
    pairs = prepare_data()
    print(f"[+] Corpus loaded: {len(pairs)} Soliga-English pairs\n")

    if len(pairs) < args.clients:
        print(f"[ERROR] Need at least {args.clients} pairs for "
              f"{args.clients} clients.  Current: {len(pairs)}")
        sys.exit(1)

    # ── federated training ────────────────────────────────────────────────
    if args.skip_train:
        print("[*] Skipping FL training (--skip-train).  Loading base model.")
        fl_embedder = SentenceTransformer(EMBED_MODEL, device="cpu")
        round_stats = []
    else:
        fl_embedder, round_stats = run_federated_training(
            n_rounds  = args.rounds,
            n_clients = args.clients,
            epochs    = args.epochs,
            pairs     = pairs,
        )

    # ── re-index ChromaDB with improved embeddings ────────────────────────
    collection = reindex_chromadb(fl_embedder, pairs)

    # ── verify improvement with a quick retrieval test ───────────────────
    print("\n[*] Quick retrieval sanity check (post-FL) ...")
    test_queries = [
        ("honey collection tradition",  "honey"),
        ("forest food Soliga people",   "forest"),
        ("medicinal herbs plants cure", "medicine"),
    ]
    ok = 0
    for query, keyword in test_queries:
        hits = retrieve_fl(query, fl_embedder, collection, top_k=1)
        top  = (hits[0]["english"] + " " + hits[0]["soliga"]).lower() \
               if hits else ""
        found = keyword in top
        ok   += int(found)
        mark  = "OK" if found else "MISS"
        score = hits[0]["score"] if hits else 0.0
        print(f"  [{mark}] '{query}'  ->  score={score:.3f}")
    print(f"  Retrieval sanity: {ok}/{len(test_queries)} passed\n")

    # ── round stats summary is already printed inside run_federated_training ─
    # just show the post-FL retrieval performance here

    # ── launch chatbot ────────────────────────────────────────────────────
    if args.no_chat:
        print("[*] --no-chat set. Exiting after training.")
        return

    # check Ollama
    ollama_ok = check_ollama()
    if not ollama_ok:
        print("\n[!] Ollama not ready. "
              "Chatbot will still run but LLM calls will fail.\n")

    run_chatbot(fl_embedder, collection)


if __name__ == "__main__":
    main()
