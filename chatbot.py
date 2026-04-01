"""
Soliga-English Local Chatbot
============================
A simple RAG chatbot using:
  - Ollama (local LLM - Sarvam 2B)
  - ChromaDB (local vector store)
  - sentence-transformers (local embeddings)

Run: python chatbot.py
"""

import os
import sys
import re
from pathlib import Path

# ──────────────────────────────────────────────
# CONFIG  (change these if needed)
# ──────────────────────────────────────────────
OLLAMA_MODEL    = "mashriram/sarvam-1:latest"
OLLAMA_HOST     = "http://localhost:11434"
EMBED_MODEL     = "sentence-transformers/all-MiniLM-L6-v2"
CHROMA_DIR      = "./chroma_db"
COLLECTION_NAME = "soliga_english"
DATA_DIR        = "./data/raw"
TOP_K           = 4          # how many context chunks to retrieve

SYSTEM_PROMPT = """You are a helpful bilingual assistant for the Soliga indigenous community.
You help with Soliga (written in Kannada script) and English language queries.
When given context from the knowledge base, use it to give accurate, culturally respectful answers.
If you don't know something, say so honestly. Keep answers concise and clear."""

# ──────────────────────────────────────────────
# DEPENDENCY CHECK
# ──────────────────────────────────────────────
def check_deps():
    missing = []
    for pkg, import_name in [
        ("chromadb",            "chromadb"),
        ("sentence-transformers","sentence_transformers"),
        ("ollama",              "ollama"),
    ]:
        try:
            __import__(import_name)
        except ImportError:
            missing.append(pkg)
    if missing:
        print(f"[ERROR] Missing packages: {', '.join(missing)}")
        print(f"  Run:  pip install {' '.join(missing)}")
        sys.exit(1)

check_deps()

# ──────────────────────────────────────────────
# IMPORTS (after dep check)
# ──────────────────────────────────────────────
import chromadb
from chromadb.config import Settings as ChromaSettings
from sentence_transformers import SentenceTransformer
import ollama as ollama_client

# ──────────────────────────────────────────────
# EMBEDDING MODEL
# ──────────────────────────────────────────────
print("[*] Loading embedding model (CPU)...")
embedder = SentenceTransformer(EMBED_MODEL, device="cpu")
print(f"[+] Embedding model ready: {EMBED_MODEL}")

# ──────────────────────────────────────────────
# CHROMADB
# ──────────────────────────────────────────────
chroma_client = chromadb.PersistentClient(
    path=CHROMA_DIR,
    settings=ChromaSettings(anonymized_telemetry=False)
)

collection = chroma_client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"}
)

# ──────────────────────────────────────────────
# DATA INGESTION
# ──────────────────────────────────────────────
def load_parallel_data(data_dir: str):
    """Load Soliga (.soliga) and English (.eng) parallel text files."""
    data_path = Path(data_dir)
    pairs = []

    soliga_files = sorted(data_path.glob("*.soliga"))
    eng_files    = sorted(data_path.glob("*.eng"))

    for sol_file in soliga_files:
        # Match corresponding English file
        stem     = sol_file.stem
        eng_file = data_path / f"{stem}.eng"
        if not eng_file.exists():
            # Try any .eng file with same base name
            matches = list(data_path.glob(f"*{stem}*.eng"))
            if matches:
                eng_file = matches[0]
            else:
                # Fallback: pair positionally with first eng file
                if eng_files:
                    eng_file = eng_files[0]
                else:
                    continue

        sol_lines = sol_file.read_text(encoding="utf-8").strip().splitlines()
        eng_lines = eng_file.read_text(encoding="utf-8").strip().splitlines()

        for i, (s, e) in enumerate(zip(sol_lines, eng_lines)):
            s, e = s.strip(), e.strip()
            if s and e:
                pairs.append({
                    "id":      f"{stem}_{i:04d}",
                    "soliga":  s,
                    "english": e,
                    "text":    f"Soliga: {s}\nEnglish: {e}"
                })

    return pairs


def ingest_data():
    """Ingest parallel text data into ChromaDB if not already done."""
    existing = collection.count()
    if existing > 0:
        print(f"[+] ChromaDB already has {existing} documents. Skipping ingestion.")
        return existing

    data_path = Path(DATA_DIR)
    if not data_path.exists():
        print(f"[!] No data directory found at {DATA_DIR}. Creating sample data...")
        create_sample_data()

    pairs = load_parallel_data(DATA_DIR)
    if not pairs:
        print("[!] No parallel data found. Creating sample data...")
        create_sample_data()
        pairs = load_parallel_data(DATA_DIR)

    if not pairs:
        print("[!] Still no data. Continuing without RAG context.")
        return 0

    print(f"[*] Ingesting {len(pairs)} parallel text pairs...")
    batch_size = 32
    for i in range(0, len(pairs), batch_size):
        batch = pairs[i:i + batch_size]
        texts      = [p["text"]    for p in batch]
        ids        = [p["id"]      for p in batch]
        metadatas  = [{"soliga": p["soliga"], "english": p["english"]} for p in batch]
        embeddings = embedder.encode(texts, show_progress_bar=False).tolist()

        collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas
        )
        print(f"  Ingested {min(i+batch_size, len(pairs))}/{len(pairs)}", end="\r")

    print(f"\n[+] Ingestion complete: {len(pairs)} pairs stored in ChromaDB.")
    return len(pairs)


def create_sample_data():
    """Write built-in sample data to data/raw."""
    Path(DATA_DIR).mkdir(parents=True, exist_ok=True)

    soliga_lines = [
        "ನಾನು ಕಾಡಿನಲ್ಲಿ ವಾಸಿಸುತ್ತೇನೆ",
        "ಜೇನು ಸಂಗ್ರಹಣೆ ನಮ್ಮ ಸಂಪ್ರದಾಯ",
        "ಬಿಳಿಗಿರಿ ರಂಗನಾಥ ನಮ್ಮ ದೇವರು",
        "ಕಾಡು ನಮಗೆ ಆಹಾರ ನೀಡುತ್ತದೆ",
        "ನಾವು ಪ್ರಕೃತಿಯನ್ನು ಪ್ರೀತಿಸುತ್ತೇವೆ",
        "ಮಳೆಗಾಲದಲ್ಲಿ ಕಾಡು ಹಸಿರಾಗಿರುತ್ತದೆ",
        "ನಮ್ಮ ಹಿರಿಯರು ಬುದ್ಧಿವಂತರು",
        "ಗಿಡಮೂಲಿಕೆಗಳು ಔಷಧಿಗಾಗಿ ಬಳಸಲಾಗುತ್ತದೆ",
        "ಆನೆಗಳು ಕಾಡಿನಲ್ಲಿ ಓಡಾಡುತ್ತವೆ",
        "ನಾವು ಒಟ್ಟಿಗೆ ಹಬ್ಬಗಳನ್ನು ಆಚರಿಸುತ್ತೇವೆ",
        "ಸೋಲಿಗರು ಬಿಳಿಗಿರಿ ಬೆಟ್ಟಗಳಲ್ಲಿ ವಾಸಿಸುತ್ತಾರೆ",
        "ನಾವು ಮರಗಳನ್ನು ಕಡಿಯುವುದಿಲ್ಲ",
        "ನದಿ ನೀರು ತಂಪಾಗಿದೆ",
        "ಹಕ್ಕಿಗಳು ಬೆಳಿಗ್ಗೆ ಹಾಡುತ್ತವೆ",
        "ಕಾಡಿನ ಆಹಾರ ಆರೋಗ್ಯಕರ",
    ]
    english_lines = [
        "I live in the forest",
        "Honey collection is our tradition",
        "Biligiri Ranganatha is our God",
        "The forest provides us food",
        "We love nature",
        "The forest is green during monsoon",
        "Our elders are wise",
        "Herbs are used for medicine",
        "Elephants roam in the forest",
        "We celebrate festivals together",
        "Soligas live in the Biligiri Hills",
        "We do not cut trees",
        "The river water is cool",
        "Birds sing in the morning",
        "Forest food is healthy",
    ]

    (Path(DATA_DIR) / "text_train.soliga").write_text(
        "\n".join(soliga_lines), encoding="utf-8"
    )
    (Path(DATA_DIR) / "text_train.eng").write_text(
        "\n".join(english_lines), encoding="utf-8"
    )
    print(f"[+] Sample data written to {DATA_DIR}/")


# ──────────────────────────────────────────────
# RAG RETRIEVAL
# ──────────────────────────────────────────────
def retrieve(query: str, top_k: int = TOP_K) -> list[dict]:
    """Embed the query and retrieve top-k similar documents."""
    if collection.count() == 0:
        return []
    query_emb = embedder.encode([query], show_progress_bar=False).tolist()
    results   = collection.query(
        query_embeddings=query_emb,
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"]
    )
    hits = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):
        hits.append({
            "text":    doc,
            "soliga":  meta.get("soliga", ""),
            "english": meta.get("english", ""),
            "score":   round(1 - dist, 3)   # cosine similarity
        })
    return hits


# ──────────────────────────────────────────────
# LANGUAGE DETECTION
# ──────────────────────────────────────────────
def detect_language(text: str) -> str:
    """Detect if text is Soliga/Kannada or English."""
    kannada_chars = sum(1 for c in text if "\u0C80" <= c <= "\u0CFF")
    alpha         = sum(1 for c in text if c.isalpha())
    if alpha > 0 and (kannada_chars / alpha) > 0.25:
        return "soliga"
    return "english"


# ──────────────────────────────────────────────
# OLLAMA CHAT
# ──────────────────────────────────────────────
def chat(query: str, context_hits: list[dict]) -> str:
    """Build prompt with context and call local Ollama model."""
    context_text = ""
    if context_hits:
        context_text = "\n\n--- Relevant Knowledge Base Entries ---\n"
        for i, hit in enumerate(context_hits, 1):
            context_text += f"{i}. [score={hit['score']}]\n   {hit['text']}\n"
        context_text += "--- End of Context ---\n"

    user_message = f"{context_text}\nUser query: {query}"

    try:
        response = ollama_client.chat(
            model=OLLAMA_MODEL,
            messages=[
                {"role": "system",  "content": SYSTEM_PROMPT},
                {"role": "user",    "content": user_message},
            ],
            options={
                "temperature": 0.7,
                "num_predict": 512,
            }
        )
        return response["message"]["content"].strip()
    except Exception as e:
        return f"[LLM Error] {e}\n\nHint: Check available models with: ollama list"


# ──────────────────────────────────────────────
# OLLAMA HEALTH CHECK
# ──────────────────────────────────────────────
def check_ollama() -> bool:
    try:
        models = ollama_client.list()
        names  = [m.get("name", m.get("model", "")) for m in models.get("models", [])]
        if any(OLLAMA_MODEL in n for n in names):
            print(f"[+] Ollama ready  |  model: {OLLAMA_MODEL}")
            return True
        else:
            avail = ", ".join(names) if names else "none"
            print(f"[!] Model '{OLLAMA_MODEL}' not found.")
            print(f"    Available: {avail}")
            print(f"    Run: ollama pull {OLLAMA_MODEL}")
            return False
    except Exception as e:
        print(f"[!] Ollama not reachable: {e}")
        print( "    Start Ollama first:  ollama serve")
        return False


# ──────────────────────────────────────────────
# MAIN CHAT LOOP
# ──────────────────────────────────────────────
def main():
    print("\n" + "=" * 58)
    print("  🌿  Soliga-English Local Chatbot  🌿")
    print("=" * 58)
    print(f"  LLM      : {OLLAMA_MODEL}")
    print(f"  Embedder : {EMBED_MODEL}  (CPU)")
    print(f"  VectorDB : ChromaDB  ->  {CHROMA_DIR}")
    print("=" * 58)
    print("  Commands:  'quit' | 'exit'  to stop")
    print("             'clear'          to clear screen")
    print("             'docs'           to show retrieved context")
    print("=" * 58)
    print()

    # Ingest data
    ingest_data()
    print(f"[+] Knowledge base: {collection.count()} entries")

    # Check Ollama
    ollama_ok = check_ollama()
    if not ollama_ok:
        print("\n[!] Chatbot will run but LLM responses will fail until Ollama is started.\n")

    show_docs = False   # toggle with 'docs' command

    print("\nReady. Start chatting!\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not user_input:
            continue

        # Commands
        if user_input.lower() in ("quit", "exit", "q"):
            print("Bye!")
            break
        if user_input.lower() == "clear":
            os.system("cls" if os.name == "nt" else "clear")
            continue
        if user_input.lower() == "docs":
            show_docs = not show_docs
            print(f"[*] Show retrieved context: {'ON' if show_docs else 'OFF'}\n")
            continue

        # Detect language
        lang = detect_language(user_input)
        lang_label = "Soliga/Kannada" if lang == "soliga" else "English"

        # Retrieve context
        hits = retrieve(user_input, top_k=TOP_K)

        if show_docs and hits:
            print(f"\n--- Retrieved context ({len(hits)} entries, lang={lang_label}) ---")
            for i, h in enumerate(hits, 1):
                print(f"  [{i}] score={h['score']}  {h['text'][:80]}...")
            print()

        # Generate response
        print(f"Bot: ", end="", flush=True)
        answer = chat(user_input, hits)
        print(answer)
        print()


if __name__ == "__main__":
    main()
