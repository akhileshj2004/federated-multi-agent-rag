"""
Chatbot Evaluation Script
=========================
Evaluates 3 things:
  1. RAG Retrieval Quality  - are the right docs being fetched?
  2. Translation BLEU Score - how good are Soliga<->English translations?
  3. LLM Response Quality   - does the model answer correctly?

Run: python evaluate.py
No extra installs needed beyond requirements_simple.txt
"""

import sys
import os

# Force UTF-8 output on Windows so Unicode chars print correctly
os.environ.setdefault("PYTHONUTF8", "1")
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

import math
import time
import re
from collections import Counter
from pathlib import Path

# ── reuse chatbot internals ────────────────────────────────────────────────
# Import chatbot as a proper module so __name__ != "__main__" -> main() is skipped
import importlib.util
spec = importlib.util.spec_from_file_location("chatbot", "chatbot.py")
_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(_mod)

# Pull everything we need into local scope
embedder         = _mod.embedder
collection       = _mod.collection
retrieve         = _mod.retrieve
detect_language  = _mod.detect_language
chat             = _mod.chat
ingest_data      = _mod.ingest_data
TOP_K            = _mod.TOP_K
OLLAMA_MODEL     = _mod.OLLAMA_MODEL

# ──────────────────────────────────────────────────────────────────────────
# BLEU (unigram + bigram, no external libs)
# ──────────────────────────────────────────────────────────────────────────
def ngrams(tokens, n):
    return [tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1)]

def bleu(reference: str, hypothesis: str) -> float:
    """Compute BLEU-1+2 with brevity penalty."""
    ref  = reference.lower().split()
    hyp  = hypothesis.lower().split()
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
        precision = clipped / total
        score += math.log(precision + 1e-9)

    score = math.exp(score / 2)

    # Brevity penalty
    bp = 1.0 if len(hyp) >= len(ref) else math.exp(1 - len(ref)/len(hyp))
    return round(bp * score, 4)

# ──────────────────────────────────────────────────────────────────────────
# TEST DATA
# ──────────────────────────────────────────────────────────────────────────

# Translation pairs: query English text, expect the matching English back
# (all-MiniLM-L6-v2 embeds English well; Kannada script is out of its vocab)
TRANSLATION_PAIRS = [
    ("I live in the forest",              "I live in the forest"),
    ("Honey collection is our tradition", "Honey collection is our tradition"),
    ("The forest provides us food",       "The forest provides us food"),
    ("We love nature",                    "We love nature"),
    ("Herbs are used for medicine",       "Herbs are used for medicine"),
]

# Retrieval test: query → expected keyword in top result
RETRIEVAL_TESTS = [
    ("honey collection tradition",      "honey"),
    ("forest food Soliga",              "forest"),
    ("medicine herbs plants",           "medicine"),
    ("elephants animals wildlife",      "elephant"),
    ("celebrate festival together",     "festival"),
    ("Biligiri Hills God temple",       "biligiri"),
    ("river water cool stream",         "river"),
    ("morning birds singing",           "bird"),
]

# LLM factual questions: question → keyword that MUST appear in answer
LLM_TESTS = [
    ("What do Soliga people collect from the forest?",  ["honey", "food", "herbs"]),
    ("Where do Soliga people live?",                    ["forest", "biligiri", "hills", "karnataka"]),
    ("What is used for medicine by Soliga people?",     ["herb", "plant", "medicine"]),
]

# ──────────────────────────────────────────────────────────────────────────
# SECTION 1 — RETRIEVAL EVALUATION
# ──────────────────────────────────────────────────────────────────────────
def eval_retrieval():
    print("\n" + "="*58)
    print("  SECTION 1 -- RAG Retrieval Quality")
    print("="*58)
    print(f"  {'Query':<35} {'Expected':<12} {'Hit@1':>6} {'Score':>7}")
    print("  " + "-"*56)

    hits_at_1 = 0
    hits_at_k = 0
    mrr_total = 0.0

    for query, keyword in RETRIEVAL_TESTS:
        results = retrieve(query, top_k=TOP_K)
        combined = " ".join(
            (r["english"] + " " + r["soliga"]).lower() for r in results
        )

        # Hit@1
        top1_text = (results[0]["english"] + " " + results[0]["soliga"]).lower() if results else ""
        h1 = keyword.lower() in top1_text

        # Hit@K
        hk = keyword.lower() in combined

        # MRR
        rank = 0
        for i, r in enumerate(results, 1):
            if keyword.lower() in (r["english"] + " " + r["soliga"]).lower():
                rank = i
                break
        mrr = 1 / rank if rank else 0.0

        hits_at_1 += int(h1)
        hits_at_k += int(hk)
        mrr_total += mrr

        status = "OK" if h1 else ("~k" if hk else "NO")
        short_q = query[:33] + ".." if len(query) > 35 else query
        print(f"  {short_q:<35} {keyword:<12} {status:>6}  {results[0]['score'] if results else 0:>6.3f}")

    n = len(RETRIEVAL_TESTS)
    print("  " + "-"*56)
    print(f"  Hit@1  : {hits_at_1}/{n}  ({100*hits_at_1/n:.0f}%)")
    print(f"  Hit@{TOP_K}  : {hits_at_k}/{n}  ({100*hits_at_k/n:.0f}%)")
    print(f"  MRR    : {mrr_total/n:.3f}")
    return {"hit@1": hits_at_1/n, "hit@k": hits_at_k/n, "mrr": mrr_total/n}

# ──────────────────────────────────────────────────────────────────────────
# SECTION 2 — TRANSLATION BLEU SCORE
# ──────────────────────────────────────────────────────────────────────────
def eval_translation():
    print("\n" + "="*58)
    print("  SECTION 2 -- Translation BLEU Score")
    print(f"  (query English text, compare top-retrieved English)")
    print("="*58)
    print(f"  {'Soliga (short)':<30} {'BLEU':>6}  Best match")
    print("  " + "-"*56)

    scores = []
    for soliga, reference in TRANSLATION_PAIRS:
        results   = retrieve(soliga, top_k=1)
        if not results:
            scores.append(0.0)
            print(f"  {soliga[:28]:<30}  {'N/A':>6}  (no results)")
            continue

        hypothesis = results[0]["english"]
        b = bleu(reference, hypothesis)
        scores.append(b)
        match_short = hypothesis[:28] + ".." if len(hypothesis) > 30 else hypothesis
        print(f"  {soliga[:28]:<30}  {b:>6.3f}  {match_short}")

    avg = sum(scores) / len(scores)
    print("  " + "-"*56)
    print(f"  Average BLEU : {avg:.3f}  (1.0 = perfect, >0.3 = good)")
    return {"avg_bleu": avg, "scores": scores}

# ──────────────────────────────────────────────────────────────────────────
# SECTION 3 — LLM RESPONSE QUALITY
# ──────────────────────────────────────────────────────────────────────────
def eval_llm():
    print("\n" + "="*58)
    print("  SECTION 3 -- LLM Response Quality")
    print("  (checks if answer contains expected keywords)")
    print("="*58)

    passed = 0
    latencies = []

    for question, required_keywords in LLM_TESTS:
        context = retrieve(question, top_k=TOP_K)
        t0      = time.time()
        answer  = chat(question, context)
        latency = time.time() - t0
        latencies.append(latency)

        answer_lower = answer.lower()
        found = [kw for kw in required_keywords if kw in answer_lower]
        ok    = len(found) > 0

        passed += int(ok)
        status = "PASS" if ok else "FAIL"

        print(f"\n  Q: {question}")
        print(f"  A: {answer[:120].strip()}{'...' if len(answer) > 120 else ''}")
        print(f"  Keywords expected (any): {required_keywords}")
        print(f"  Found: {found}  →  {status}  ({latency:.1f}s)")

    print("\n  " + "-"*56)
    print(f"  Passed    : {passed}/{len(LLM_TESTS)}")
    avg_lat = sum(latencies) / len(latencies) if latencies else 0
    print(f"  Avg latency : {avg_lat:.1f}s per response")
    return {"passed": passed, "total": len(LLM_TESTS), "avg_latency": avg_lat}

# ──────────────────────────────────────────────────────────────────────────
# SUMMARY
# ──────────────────────────────────────────────────────────────────────────
def grade(score, thresholds):
    """Return letter grade given thresholds (value, label) sorted desc."""
    for threshold, label in sorted(thresholds, reverse=True):
        if score >= threshold:
            return label
    return "F"

def print_summary(r1, r2, r3):
    print("\n" + "="*58)
    print("  OVERALL EVALUATION SUMMARY")
    print("="*58)

    retrieval_grade = grade(r1["hit@1"], [(0.9,"A"),(0.7,"B"),(0.5,"C"),(0.3,"D")])
    bleu_grade      = grade(r2["avg_bleu"], [(0.7,"A"),(0.4,"B"),(0.2,"C"),(0.1,"D")])
    llm_pct         = r3["passed"] / r3["total"] if r3["total"] else 0
    llm_grade       = grade(llm_pct, [(0.9,"A"),(0.7,"B"),(0.5,"C"),(0.3,"D")])

    rows = [
        ("RAG Retrieval Hit@1",  f"{r1['hit@1']*100:.0f}%",  retrieval_grade),
        ("RAG Retrieval MRR",    f"{r1['mrr']:.3f}",         ""),
        ("Translation BLEU",     f"{r2['avg_bleu']:.3f}",    bleu_grade),
        ("LLM Correct Answers",  f"{r3['passed']}/{r3['total']}", llm_grade),
        ("LLM Avg Latency",      f"{r3['avg_latency']:.1f}s",""),
    ]

    for label, value, g in rows:
        grade_str = f"  [{g}]" if g else ""
        print(f"  {label:<28} {value:>8}{grade_str}")

    print("="*58)
    print("  Grade scale: A>=90%  B>=70%  C>=50%  D>=30%")
    print("  BLEU scale:  A>=0.7  B>=0.4  C>=0.2  D>=0.1")
    print("="*58 + "\n")


# ──────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print()
    print("=" * 58)
    print("  Chatbot Evaluation  |  Soliga-English RAG")
    print("=" * 58)
    print(f"  Model    : {OLLAMA_MODEL}")
    print(f"  KB size  : {collection.count()} documents")
    print("=" * 58)

    skip_llm = "--no-llm" in sys.argv

    r1 = eval_retrieval()
    r2 = eval_translation()

    if skip_llm:
        print("\n  [Skipping LLM section  (--no-llm flag set)]")
        r3 = {"passed": 0, "total": 0, "avg_latency": 0}
    else:
        print("\n  [LLM evaluation — this may take ~30s]")
        r3 = eval_llm()

    print_summary(r1, r2, r3)
