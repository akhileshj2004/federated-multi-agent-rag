"""
Federated Learning Evaluation Script
=====================================
Measures the full impact of FL training on the Soliga-English embedding
model by running a BEFORE vs AFTER comparison across five evaluation axes:

  1. Alignment Loss        — cosine distance between Soliga/English pairs
  2. Per-Pair Cosine Sim   — per-sentence-pair similarity table
  3. RAG Retrieval         — Hit@1, Hit@K, MRR on fixed test queries
  4. BLEU                  — top-retrieved English vs reference English
  5. Communication Budget  — LoRA compression savings

Usage:
    python evaluate_fl.py                    # default: 3 rounds, 2 clients, 2 epochs
    python evaluate_fl.py --rounds 5 --clients 3 --epochs 3
    python evaluate_fl.py --skip-train       # evaluate post-FL only (re-uses last run)
"""

import sys, os, math, time, copy, argparse
from pathlib import Path
from collections import Counter

os.environ.setdefault("PYTHONUTF8", "1")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

# ── imports ────────────────────────────────────────────────────────────────
import numpy as np
import torch
import torch.nn.functional as TF
import chromadb
from chromadb.config import Settings as ChromaSettings
from sentence_transformers import SentenceTransformer

# ── load federated_chatbot as a module (avoids running main()) ─────────────
import importlib.util as _ilu

_spec_fl = _ilu.spec_from_file_location(
    "federated_chatbot", Path(__file__).parent / "federated_chatbot.py")
_fl = _ilu.module_from_spec(_spec_fl)
_spec_fl.loader.exec_module(_fl)

# pull what we need
EMBED_MODEL         = _fl.EMBED_MODEL
CHROMA_DIR          = _fl.CHROMA_DIR
COLLECTION_NAME     = _fl.COLLECTION_NAME
OLLAMA_MODEL        = _fl.OLLAMA_MODEL
DATA_DIR            = _fl.DATA_DIR
TOP_K               = _fl.TOP_K
FL_BATCH_SIZE       = _fl.FL_BATCH_SIZE
LORA_RANK           = _fl.LORA_RANK
LEARNING_RATE       = _fl.LEARNING_RATE

prepare_data            = _fl.prepare_data
split_into_clients      = _fl.split_into_clients
run_federated_training  = _fl.run_federated_training
reindex_chromadb        = _fl.reindex_chromadb
retrieve_fl             = _fl.retrieve_fl
compute_alignment_loss  = _fl.compute_alignment_loss
get_weights             = _fl.get_weights
set_weights             = _fl.set_weights
chat                    = _fl.chat

# ══════════════════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════════════════

def cosine_sim_pairs(model: SentenceTransformer,
                     pairs: list[dict]) -> list[float]:
    """Return per-pair cosine similarity between Soliga and English embeddings."""
    sol = model.encode([p["soliga"]  for p in pairs], show_progress_bar=False)
    eng = model.encode([p["english"] for p in pairs], show_progress_bar=False)
    s   = torch.tensor(sol)
    e   = torch.tensor(eng)
    return TF.cosine_similarity(s, e, dim=1).tolist()


def ngrams(tokens, n):
    return [tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1)]


def bleu(reference: str, hypothesis: str) -> float:
    ref = reference.lower().split()
    hyp = hypothesis.lower().split()
    if not hyp:
        return 0.0
    score = 0.0
    for n in (1, 2):
        ref_ng  = Counter(ngrams(ref, n))
        hyp_ng  = Counter(ngrams(hyp, n))
        clipped = sum(min(c, ref_ng[g]) for g, c in hyp_ng.items())
        total   = max(len(hyp) - n + 1, 0)
        if total == 0:
            continue
        score += math.log(clipped / total + 1e-9)
    score = math.exp(score / 2)
    bp    = 1.0 if len(hyp) >= len(ref) else math.exp(1 - len(ref) / len(hyp))
    return round(bp * score, 4)


# ══════════════════════════════════════════════════════════════════════════
#  METRIC FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════

RETRIEVAL_QUERIES = [
    ("honey collection tradition",      "honey"),
    ("forest food Soliga people",       "forest"),
    ("medicinal herbs plants cure",     "medicine"),
    ("elephants animals wildlife",      "elephant"),
    ("celebrate festival together",     "festival"),
    ("Biligiri Hills God temple",       "biligiri"),
    ("river water cool stream",         "river"),
    ("morning birds singing",           "bird"),
]

LLM_TESTS = [
    ("What do Soliga people collect from the forest?", ["honey","food","herbs"]),
    ("Where do Soliga people live?",                   ["forest","biligiri","hills","karnataka"]),
    ("What is used for medicine by Soliga people?",    ["herb","plant","medicine"]),
]


def eval_alignment(model: SentenceTransformer, pairs: list[dict]) -> dict:
    """Compute mean + std of cosine similarity and alignment loss."""
    sims = cosine_sim_pairs(model, pairs)
    loss = compute_alignment_loss(model, pairs)
    return {
        "loss":    loss,
        "cos_mean": float(np.mean(sims)),
        "cos_std":  float(np.std(sims)),
        "cos_min":  float(np.min(sims)),
        "cos_max":  float(np.max(sims)),
        "per_pair": sims,
    }


def eval_retrieval(model: SentenceTransformer,
                   collection, top_k: int = TOP_K) -> dict:
    """Compute Hit@1, Hit@K, MRR over fixed test queries."""
    h1 = hk = 0
    mrr = 0.0
    scores = []
    for query, keyword in RETRIEVAL_QUERIES:
        hits = retrieve_fl(query, model, collection, top_k)
        if not hits:
            scores.append(0.0)
            continue
        scores.append(hits[0]["score"])
        top1 = (hits[0]["english"] + " " + hits[0]["soliga"]).lower()
        h1  += int(keyword in top1)
        hk  += int(any(keyword in (r["english"]+" "+r["soliga"]).lower()
                       for r in hits))
        for rank, r in enumerate(hits, 1):
            if keyword in (r["english"]+" "+r["soliga"]).lower():
                mrr += 1 / rank
                break
    n = len(RETRIEVAL_QUERIES)
    return {
        "hit@1":     h1 / n,
        "hit@k":     hk / n,
        "mrr":       mrr / n,
        "avg_score": float(np.mean(scores)),
    }


def eval_bleu(model: SentenceTransformer,
              pairs: list[dict],
              collection) -> dict:
    """BLEU between retrieved English and reference English for each pair."""
    scores = []
    for p in pairs:
        hits = retrieve_fl(p["english"], model, collection, top_k=1)
        if not hits:
            scores.append(0.0)
            continue
        scores.append(bleu(p["english"], hits[0]["english"]))
    return {
        "avg":    float(np.mean(scores)),
        "scores": scores,
    }


def eval_llm(model: SentenceTransformer, collection) -> dict:
    """Keyword-match LLM answers to factual questions."""
    passed   = 0
    latencies = []
    details  = []
    for question, keywords in LLM_TESTS:
        context = retrieve_fl(question, model, collection, TOP_K)
        t0      = time.time()
        answer  = chat(question, context)
        lat     = time.time() - t0
        latencies.append(lat)
        found   = [kw for kw in keywords if kw in answer.lower()]
        ok      = len(found) > 0
        passed += int(ok)
        details.append({
            "q":       question,
            "a":       answer[:120],
            "found":   found,
            "ok":      ok,
            "latency": lat,
        })
    avg_lat = float(np.mean(latencies)) if latencies else 0.0
    return {"passed": passed, "total": len(LLM_TESTS),
            "avg_latency": avg_lat, "details": details}


# ══════════════════════════════════════════════════════════════════════════
#  PRINT HELPERS
# ══════════════════════════════════════════════════════════════════════════

SEP = "=" * 64

def section(title: str):
    print(f"\n{SEP}")
    print(f"  {title}")
    print(SEP)


def print_alignment(label: str, stats: dict, pairs: list[dict]):
    print(f"\n  [{label}]")
    print(f"  Alignment loss (1-cosine) : {stats['loss']:.6f}")
    print(f"  Cosine similarity  mean   : {stats['cos_mean']:.6f}")
    print(f"  Cosine similarity  std    : {stats['cos_std']:.6f}")
    print(f"  Cosine similarity  range  : [{stats['cos_min']:.4f}, {stats['cos_max']:.4f}]")
    print()
    print(f"  {'#':<4} {'Pair (English abbrev.)':<35} {'Cosine':>8}  Bar")
    print(f"  {'-'*60}")
    for i, (p, sim) in enumerate(zip(pairs, stats["per_pair"]), 1):
        eng   = p["english"][:33]
        bar   = "#" * int(sim * 20)
        print(f"  {i:<4} {eng:<35} {sim:>8.4f}  |{bar}")


def print_retrieval(label: str, stats: dict):
    print(f"\n  [{label}]")
    print(f"  Hit@1       : {stats['hit@1']*100:.1f}%")
    print(f"  Hit@{TOP_K}       : {stats['hit@k']*100:.1f}%")
    print(f"  MRR         : {stats['mrr']:.4f}")
    print(f"  Avg score   : {stats['avg_score']:.4f}")


def print_bleu(label: str, stats: dict):
    print(f"\n  [{label}]")
    print(f"  Average BLEU : {stats['avg']:.4f}")


def delta_str(before, after, pct=False, higher_is_better=True):
    diff = after - before
    sign = "+" if diff >= 0 else ""
    arrow = ("^^" if diff > 0 else ("vv" if diff < 0 else "--")) \
            if not higher_is_better else \
            ("^^" if diff > 0 else ("vv" if diff < 0 else "--"))
    if pct:
        return f"{sign}{diff*100:.2f}pp  {arrow}"
    return f"{sign}{diff:.6f}  {arrow}"


def print_comparison(before: dict, after: dict,
                     pairs: list[dict], round_stats: list[dict],
                     n_rounds: int, n_clients: int, epochs: int):
    """Full side-by-side comparison table."""

    print(f"\n{'#'*66}")
    print(f"#  FL EVALUATION REPORT  --  Before  vs  After  FL Training")
    print(f"#  Rounds: {n_rounds}   Clients: {n_clients}   Epochs/client: {epochs}")
    print(f"#  Model : {EMBED_MODEL}")
    print(f"{'#'*66}\n")

    # ── 1. Alignment Loss ──────────────────────────────────────────────────
    section("1. ALIGNMENT LOSS  (lower = better cross-lingual embedding)")
    print(f"\n  Metric                  Before          After          Delta")
    print(f"  {'-'*60}")
    al_b = before["alignment"]
    al_a = after["alignment"]
    rows_al = [
        ("Alignment loss",  al_b["loss"],     al_a["loss"],      False),
        ("Cosine mean",     al_b["cos_mean"], al_a["cos_mean"],  True),
        ("Cosine std",      al_b["cos_std"],  al_a["cos_std"],   None),
        ("Cosine min",      al_b["cos_min"],  al_a["cos_min"],   True),
        ("Cosine max",      al_b["cos_max"],  al_a["cos_max"],   True),
    ]
    for name, bv, av, hib in rows_al:
        diff   = av - bv
        sign   = "+" if diff >= 0 else ""
        # arrow: for higher-is-better metrics, up = good; for lower-is-better (loss), down = good
        if hib is None:
            arrow = ""
        elif hib:
            arrow = " [improved]" if diff > 0 else (" [worse]" if diff < 0 else " [same]")
        else:
            arrow = " [improved]" if diff < 0 else (" [worse]" if diff > 0 else " [same]")
        print(f"  {name:<22}  {bv:>10.6f}      {av:>10.6f}      "
              f"{sign}{diff:>+.6f}{arrow}")

    # ── 2. Per-Pair cosine similarity ──────────────────────────────────────
    section("2. PER-PAIR COSINE SIMILARITY  (Soliga <-> English)")
    print(f"\n  {'#':<4} {'English sentence':<35} {'Before':>8} {'After':>8} {'Delta':>9}  Change")
    print(f"  {'-'*72}")
    for i, (p, sb, sa) in enumerate(
            zip(pairs, al_b["per_pair"], al_a["per_pair"]), 1):
        diff  = sa - sb
        sign  = "+" if diff >= 0 else ""
        arrow = "^" if diff > 1e-4 else ("v" if diff < -1e-4 else "=")
        print(f"  {i:<4} {p['english'][:33]:<35} {sb:>8.4f} {sa:>8.4f} "
              f"{sign}{diff:>+8.4f}  {arrow}")
    improved = sum(1 for s, a in zip(al_b["per_pair"], al_a["per_pair"]) if a > s)
    print(f"\n  Pairs improved: {improved}/{len(pairs)}")

    # ── 3. Retrieval ──────────────────────────────────────────────────────
    section("3. RAG RETRIEVAL QUALITY  (Hit@1, Hit@K, MRR)")
    rb = before["retrieval"]
    ra = after["retrieval"]
    print(f"\n  {'Metric':<22} {'Before':>10} {'After':>10} {'Delta':>12}  Change")
    print(f"  {'-'*62}")
    for name, bv, av in [
        ("Hit@1",      rb["hit@1"],     ra["hit@1"]),
        ("Hit@K",      rb["hit@k"],     ra["hit@k"]),
        ("MRR",        rb["mrr"],       ra["mrr"]),
        ("Avg score",  rb["avg_score"], ra["avg_score"]),
    ]:
        diff  = av - bv
        sign  = "+" if diff >= 0 else ""
        arrow = "[improved]" if diff > 1e-4 else ("[worse]" if diff < -1e-4 else "[same]")
        print(f"  {name:<22} {bv:>10.4f} {av:>10.4f} {sign}{diff:>+10.4f}  {arrow}")

    print(f"\n  Per-query detail:")
    print(f"  {'Query':<35} {'Keyword':<12} {'Before':>8} {'After':>8}  Change")
    print(f"  {'-'*70}")
    for (query, keyword), bs, as_ in zip(
            RETRIEVAL_QUERIES,
            before["retrieval_detail"],
            after["retrieval_detail"]):
        diff  = as_["score"] - bs["score"]
        arrow = "^" if diff > 0.001 else ("v" if diff < -0.001 else "=")
        hit_b = "OK" if bs["hit"] else "NO"
        hit_a = "OK" if as_["hit"] else "NO"
        change = f"{hit_b}->{hit_a}"
        print(f"  {query[:33]:<35} {keyword:<12} {bs['score']:>8.3f} "
              f"{as_['score']:>8.3f}  {arrow} {change}")

    # ── 4. BLEU ───────────────────────────────────────────────────────────
    section("4. BLEU SCORE  (retrieved English vs reference English)")
    bb = before["bleu"]
    ba = after["bleu"]
    diff_bleu = ba["avg"] - bb["avg"]
    sign = "+" if diff_bleu >= 0 else ""
    print(f"\n  Average BLEU  Before : {bb['avg']:.4f}")
    print(f"  Average BLEU  After  : {ba['avg']:.4f}")
    print(f"  Delta                : {sign}{diff_bleu:+.4f}")
    print(f"\n  {'#':<4} {'Reference (English)':<35} {'Before':>8} {'After':>8}  Delta")
    print(f"  {'-'*64}")
    for i, (p, sbv, sav) in enumerate(
            zip(pairs[:len(bb["scores"])], bb["scores"], ba["scores"]), 1):
        d = sav - sbv
        sign = "+" if d >= 0 else ""
        print(f"  {i:<4} {p['english'][:33]:<35} {sbv:>8.4f} {sav:>8.4f}  {sign}{d:>+.4f}")

    # ── 5. Convergence ────────────────────────────────────────────────────
    if round_stats:
        section("5. FL CONVERGENCE CURVE  (global alignment loss per round)")
        init_loss = before["alignment"]["loss"]
        print(f"\n  {'Step':<10} {'Loss':>12} {'Change':>12} {'Impr%':>9}  Visual")
        print(f"  {'-'*60}")
        # print init
        print(f"  {'(init)':<10} {init_loss:>12.6f} {'--':>12} {'--':>9}  "
              + "[" + "." * 30 + "]")
        prev = init_loss
        for s in round_stats:
            loss  = s["global_loss"]
            chng  = loss - prev
            impr  = (init_loss - loss) / init_loss * 100
            sign  = "+" if chng >= 0 else ""
            # bar: positive = loss reduced from init
            filled = max(0, int((init_loss - loss) / init_loss * 300))
            bar    = "[" + "#" * min(filled, 30) + "." * max(0, 30 - filled) + "]"
            t      = s.get("elapsed", 0)
            print(f"  {'Round '+str(s['round']):<10} {loss:>12.6f} "
                  f"{sign}{chng:>+10.6f} {impr:>+8.2f}%  {bar}  ({t:.1f}s)")
            prev = loss
        final_loss = round_stats[-1]["global_loss"]
        total_impr = (init_loss - final_loss) / init_loss * 100
        print(f"\n  Total improvement : {total_impr:+.2f}%")
        print(f"  Total wall time   : {sum(s['elapsed'] for s in round_stats):.1f}s")

        # per-round client table
        print(f"\n  Per-client loss summary:")
        print(f"  {'Rnd':<5} {'Client':<9} {'Before':>10} {'After':>10} "
              f"{'Delta':>10} {'GradNorm':>10} {'dW|L2':>10} {'BWSaved':>9}")
        print(f"  {'-'*70}")
        for s in round_stats:
            for ci, (b, a, m) in enumerate(
                    zip(s["client_before"], s["client_after"], s["metas"]), 1):
                d = a - b
                sign = "+" if d >= 0 else ""
                print(f"  {s['round']:<5} Client {ci:<3} {b:>10.6f} {a:>10.6f} "
                      f"{sign}{d:>+10.6f} {m['grad_norm']:>10.4f} "
                      f"{m['delta_norm']:>10.6f} {m['bandwidth_saved']:>8.1f}%")

    # ── 6. Communication efficiency ───────────────────────────────────────
    section("6. COMMUNICATION EFFICIENCY  (LoRA compression per round)")
    if round_stats and round_stats[0].get("metas"):
        m0 = round_stats[0]["metas"][0]
        orig   = 22_681_344   # known from BERT-base-uncased param count
        comm   = int(orig * m0["lora_ratio"])
        saved  = orig - comm
        print(f"\n  Original parameter count    : {orig:>15,}")
        print(f"  Transmitted (LoRA A+B)      : {comm:>15,}")
        print(f"  Saved                       : {saved:>15,}  ({m0['bandwidth_saved']:.1f}%)")
        print(f"  LoRA rank used              : {LORA_RANK}")
        print(f"  Compression ratio           : {m0['lora_ratio']:.4f}  "
              f"(1.0 = no compression)")
        total_rounds    = len(round_stats)
        total_clients   = len(round_stats[0]["metas"])
        transmissions   = total_rounds * total_clients * comm
        full_transmit   = total_rounds * total_clients * orig
        print(f"\n  Total rounds x clients      : {total_rounds} x {total_clients} = "
              f"{total_rounds * total_clients} transmissions")
        print(f"  Full-model total params     : {full_transmit:>15,}")
        print(f"  LoRA-compressed total params: {transmissions:>15,}")
        print(f"  Total bandwidth saved       : "
              f"{(full_transmit - transmissions)/full_transmit*100:.1f}%")

    # ── 7. Final scorecard ────────────────────────────────────────────────
    section("7. FINAL SCORECARD")
    al_imp   = (al_b["loss"] - al_a["loss"]) / al_b["loss"] * 100
    ret_imp  = (ra["hit@1"] - rb["hit@1"]) * 100
    mrr_imp  = ra["mrr"] - rb["mrr"]
    bleu_imp = ba["avg"] - bb["avg"]

    print(f"\n  {'Metric':<35} {'Before':>10} {'After':>10} {'Change':>12}  Grade")
    print(f"  {'-'*72}")

    def grade_change(imp, t_good=0.0, t_ok=-0.5):
        if   imp >= t_good: return "A"
        elif imp >= t_ok:   return "B"
        else:               return "C"

    rows_sc = [
        ("Alignment loss (lower=better)",    al_b["loss"],     al_a["loss"],
         f"{-al_imp:+.2f}%", grade_change(-al_imp, 1.0, 0.0)),
        ("Cosine similarity (higher=better)",al_b["cos_mean"], al_a["cos_mean"],
         f"{(al_a['cos_mean']-al_b['cos_mean'])*100:+.2f}pp", ""),
        ("Hit@1 retrieval",                  rb["hit@1"],      ra["hit@1"],
         f"{ret_imp:+.1f}pp", grade_change(ret_imp, 0.0, -5.0)),
        ("MRR",                              rb["mrr"],        ra["mrr"],
         f"{mrr_imp:+.4f}", ""),
        ("BLEU",                             bb["avg"],        ba["avg"],
         f"{bleu_imp:+.4f}", ""),
    ]
    for name, bv, av, chg, grd in rows_sc:
        gstr = f"  [{grd}]" if grd else ""
        print(f"  {name:<35} {bv:>10.4f} {av:>10.4f} {chg:>12}{gstr}")

    print(f"\n  {'#'*66}")
    print(f"  # VERDICT")
    print(f"  #   Alignment loss improved by {al_imp:+.2f}%")
    print(f"  #   Retrieval Hit@1: {rb['hit@1']*100:.0f}% -> {ra['hit@1']*100:.0f}%")
    print(f"  #   LoRA bandwidth saving: {round_stats[0]['metas'][0]['bandwidth_saved']:.1f}% per transmission" if round_stats else "")
    print(f"  {'#'*66}\n")


# ══════════════════════════════════════════════════════════════════════════
#  PER-QUERY RETRIEVAL DETAIL  (needed for comparison table)
# ══════════════════════════════════════════════════════════════════════════

def eval_retrieval_detail(model, collection) -> list[dict]:
    detail = []
    for query, keyword in RETRIEVAL_QUERIES:
        hits  = retrieve_fl(query, model, collection, TOP_K)
        score = hits[0]["score"] if hits else 0.0
        top1  = (hits[0]["english"]+" "+hits[0]["soliga"]).lower() if hits else ""
        detail.append({"score": score, "hit": keyword in top1})
    return detail


# ══════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════

def parse_args():
    ap = argparse.ArgumentParser(description="FL Evaluation: Before vs After")
    ap.add_argument("--rounds",      type=int, default=3)
    ap.add_argument("--clients",     type=int, default=2)
    ap.add_argument("--epochs",      type=int, default=2)
    ap.add_argument("--skip-train",  action="store_true",
                    help="Skip FL training; load base model, compare against itself")
    ap.add_argument("--no-llm",      action="store_true",
                    help="Skip LLM evaluation (faster)")
    return ap.parse_args()


def main():
    args = parse_args()

    print(f"\n{'#'*66}")
    print(f"#  Federated Learning Evaluation")
    print(f"#  Model   : {EMBED_MODEL}")
    print(f"#  Rounds  : {args.rounds}   Clients : {args.clients}   Epochs : {args.epochs}")
    print(f"{'#'*66}\n")

    # ── prepare data ──────────────────────────────────────────────────────
    pairs = prepare_data()
    print(f"[+] Corpus: {len(pairs)} Soliga-English pairs\n")

    # ── BEFORE: load base model + build base ChromaDB index ───────────────
    print("="*64)
    print("  PHASE 1 — BASELINE  (before FL training)")
    print("="*64)
    print("[*] Loading base embedding model ...")
    base_model = SentenceTransformer(EMBED_MODEL, device="cpu")

    print("[*] Building base ChromaDB index ...")
    base_collection = reindex_chromadb(base_model, pairs)

    print("[*] Computing BASELINE metrics ...")
    t0 = time.time()
    base_align    = eval_alignment(base_model, pairs)
    base_retrieval= eval_retrieval(base_model, base_collection)
    base_ret_det  = eval_retrieval_detail(base_model, base_collection)
    base_bleu     = eval_bleu(base_model, pairs[:10], base_collection)
    print(f"    Alignment loss : {base_align['loss']:.6f}")
    print(f"    Cosine mean    : {base_align['cos_mean']:.6f}")
    print(f"    Hit@1          : {base_retrieval['hit@1']*100:.1f}%")
    print(f"    BLEU           : {base_bleu['avg']:.4f}")
    print(f"    (baseline eval took {time.time()-t0:.1f}s)\n")

    before = {
        "alignment":        base_align,
        "retrieval":        base_retrieval,
        "retrieval_detail": base_ret_det,
        "bleu":             base_bleu,
    }

    # ── LLM baseline (optional) ───────────────────────────────────────────
    if not args.no_llm:
        print("[*] LLM baseline evaluation ...")
        before["llm"] = eval_llm(base_model, base_collection)
        llm_b = before["llm"]
        print(f"    LLM passed : {llm_b['passed']}/{llm_b['total']}\n")
    else:
        before["llm"] = {"passed": 0, "total": 0, "avg_latency": 0, "details": []}

    # ── TRAINING ──────────────────────────────────────────────────────────
    if args.skip_train:
        print("[*] --skip-train: skipping FL, using base model as 'after' too.")
        fl_model    = base_model
        fl_collect  = base_collection
        round_stats = []
    else:
        print("="*64)
        print("  PHASE 2 — FEDERATED LEARNING TRAINING")
        print("="*64)
        fl_model, round_stats = run_federated_training(
            n_rounds  = args.rounds,
            n_clients = args.clients,
            epochs    = args.epochs,
            pairs     = pairs,
        )
        fl_collect = reindex_chromadb(fl_model, pairs)

    # ── AFTER: evaluate FL model ───────────────────────────────────────────
    print("\n" + "="*64)
    print("  PHASE 3 — POST-FL EVALUATION")
    print("="*64)
    print("[*] Computing POST-FL metrics ...")
    t0 = time.time()
    fl_align    = eval_alignment(fl_model, pairs)
    fl_retrieval= eval_retrieval(fl_model, fl_collect)
    fl_ret_det  = eval_retrieval_detail(fl_model, fl_collect)
    fl_bleu     = eval_bleu(fl_model, pairs[:10], fl_collect)
    print(f"    Alignment loss : {fl_align['loss']:.6f}  "
          f"(delta: {fl_align['loss']-base_align['loss']:+.6f})")
    print(f"    Cosine mean    : {fl_align['cos_mean']:.6f}  "
          f"(delta: {fl_align['cos_mean']-base_align['cos_mean']:+.6f})")
    print(f"    Hit@1          : {fl_retrieval['hit@1']*100:.1f}%")
    print(f"    BLEU           : {fl_bleu['avg']:.4f}")
    print(f"    (post-FL eval took {time.time()-t0:.1f}s)\n")

    after = {
        "alignment":        fl_align,
        "retrieval":        fl_retrieval,
        "retrieval_detail": fl_ret_det,
        "bleu":             fl_bleu,
    }

    if not args.no_llm:
        print("[*] LLM post-FL evaluation ...")
        after["llm"] = eval_llm(fl_model, fl_collect)
        llm_a = after["llm"]
        print(f"    LLM passed : {llm_a['passed']}/{llm_a['total']}\n")
    else:
        after["llm"] = {"passed": 0, "total": 0, "avg_latency": 0, "details": []}

    # ── COMPARISON REPORT ─────────────────────────────────────────────────
    print_comparison(
        before      = before,
        after       = after,
        pairs       = pairs,
        round_stats = round_stats,
        n_rounds    = args.rounds,
        n_clients   = args.clients,
        epochs      = args.epochs,
    )

    # LLM comparison (if run)
    if not args.no_llm and before["llm"]["total"] > 0:
        section("8. LLM RESPONSE QUALITY")
        lb = before["llm"]
        la = after["llm"]
        print(f"\n  {'Metric':<30} {'Before':>10} {'After':>10}")
        print(f"  {'-'*52}")
        print(f"  {'Correct answers':<30} {lb['passed']:>10}/{lb['total']} "
              f"{la['passed']:>9}/{la['total']}")
        print(f"  {'Avg latency (s)':<30} {lb['avg_latency']:>10.1f} "
              f"{la['avg_latency']:>10.1f}")
        if la["details"]:
            print(f"\n  Post-FL answers:")
            for d in la["details"]:
                status = "PASS" if d["ok"] else "FAIL"
                print(f"\n  Q: {d['q']}")
                print(f"  A: {d['a']}")
                print(f"  [{status}]  found: {d['found']}")


if __name__ == "__main__":
    main()
