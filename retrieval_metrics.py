#!/usr/bin/env python3
"""
Retrieval-specific metrics: Recall@k, MRR, nDCG@k for the 4 retrievers
(Random, BM25, Semantic, Hybrid).

Relevance signal: ROUGE-L between candidate train answer and test ground-truth answer.
  - Graded relevance = ROUGE-L score (for nDCG)
  - Binary relevance = ROUGE-L >= REL_THRESHOLD (for Recall@k, MRR)

To avoid scoring all 16k train answers per query, we build a candidate pool
from the union of top-POOL_SIZE items across all 4 retrievers, then score only
that pool. Items outside the pool are treated as irrelevant (standard TREC-style
pooling approximation).
"""
import json, os, random, hashlib
from datetime import datetime
import numpy as np
from rank_bm25 import BM25Okapi
from rouge_score import rouge_scorer
from tqdm import tqdm

DATA = os.environ.get("WIKI_DATA", "data/conversations_cleaned_deduped.jsonl")
CACHE_DIR = "cache"
SEED = 42
random.seed(SEED); np.random.seed(SEED)

POOL_SIZE = 50            # top-K per retriever that enter the relevance pool
K_VALUES = [1, 3, 5, 10]  # report Recall@k, nDCG@k for these
REL_THRESHOLD = 0.3       # ROUGE-L threshold for binary relevance
HYBRID_ALPHA = 0.5
N_TEST_EVAL = 500         # subsample test set to keep runtime reasonable


def fingerprint():
    if os.path.exists(DATA):
        h = hashlib.md5()
        h.update(str(os.path.getmtime(DATA)).encode())
        h.update(str(os.path.getsize(DATA)).encode())
        return h.hexdigest()[:12]
    # fallback: infer from existing cache files
    for f in os.listdir(CACHE_DIR):
        if f.endswith("_qa_pairs.json"):
            return f.split("_qa_pairs")[0]
    raise RuntimeError("No data file and no cache found")

FP = fingerprint()
print(f"Fingerprint: {FP}")
def cp(name): return os.path.join(CACHE_DIR, f"{FP}_{name}")

# Load QA pairs
with open(cp("qa_pairs") + ".json") as f:
    qa_pairs = json.load(f)
for p in qa_pairs:
    p["dt"] = datetime.fromisoformat(p["dt"])

n = len(qa_pairs)
train = qa_pairs[: int(n * 0.8)]
test = qa_pairs[int(n * 0.9):]

train_questions = [p["q"] for p in train]
train_answers = [p["a"] for p in train]
test_questions = [p["q"] for p in test]
test_gt = [p["a"] for p in test]

# Subsample test for tractability
if N_TEST_EVAL < len(test):
    idx_sample = sorted(random.sample(range(len(test)), N_TEST_EVAL))
else:
    idx_sample = list(range(len(test)))
print(f"Evaluating on {len(idx_sample)} / {len(test)} test questions "
      f"(train pool: {len(train)})")

# Load question embeddings
qemb = np.load(cp("question_embs") + ".npz")
train_q_embs = qemb["train"]
test_q_embs = qemb["test"]

def cosine_matrix(q, c):
    qn = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-9)
    cn = c / (np.linalg.norm(c, axis=1, keepdims=True) + 1e-9)
    return qn @ cn.T

sim_matrix = cosine_matrix(test_q_embs, train_q_embs)  # [n_test, n_train]

# BM25 (load cache or compute)
bm25_cache = cp("bm25_scores") + ".npz"
if os.path.exists(bm25_cache):
    print("[CACHE HIT] BM25 scores")
    bm25_all = np.load(bm25_cache)["scores"]
else:
    print("Computing BM25 scores for all test questions (will cache)...")
    bm25 = BM25Okapi([q.lower().split() for q in train_questions])
    bm25_all = np.zeros((len(test_questions), len(train_questions)), dtype=np.float32)
    for i, q in enumerate(tqdm(test_questions, desc="BM25")):
        bm25_all[i] = bm25.get_scores(q.lower().split())
    np.savez_compressed(bm25_cache, scores=bm25_all)

# Build rankings per retriever
def topk_argsort(scores, k):
    return np.argsort(-scores)[:k]

rankings = {name: [] for name in ["Random", "BM25", "Semantic", "Hybrid"]}

for ti in tqdm(idx_sample, desc="Ranking"):
    bm25_s = bm25_all[ti]
    sem_s = sim_matrix[ti]

    rankings["BM25"].append(topk_argsort(bm25_s, POOL_SIZE))
    rankings["Semantic"].append(topk_argsort(sem_s, POOL_SIZE))

    bm25_n = bm25_s / (bm25_s.max() + 1e-9)
    sem_n = (sem_s - sem_s.min()) / (sem_s.max() - sem_s.min() + 1e-9)
    rankings["Hybrid"].append(topk_argsort(
        (1 - HYBRID_ALPHA) * bm25_n + HYBRID_ALPHA * sem_n, POOL_SIZE))

    rng = np.random.RandomState(SEED + ti)
    rankings["Random"].append(rng.choice(len(train_answers), size=POOL_SIZE, replace=False))

# Build relevance labels via ROUGE-L over the pooled candidates
scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

# For each test query, pool = union of top-POOL_SIZE from all retrievers.
# Score only items in the pool against GT answer; items outside pool => relevance 0.
relevance = []  # list of dicts: {train_idx: rouge_L}
for qi, ti in enumerate(tqdm(idx_sample, desc="Scoring relevance")):
    pool = set()
    for name in rankings:
        pool.update(rankings[name][qi].tolist())
    gt = test_gt[ti]
    rel = {}
    for trn_idx in pool:
        r = scorer.score(gt, train_answers[trn_idx])["rougeL"].fmeasure
        rel[trn_idx] = r
    relevance.append(rel)

# Compute metrics
def recall_at_k(ranked_ids, rel_set, k):
    if not rel_set:
        return None  # undefined
    hits = sum(1 for x in ranked_ids[:k] if x in rel_set)
    return hits / len(rel_set)

def reciprocal_rank(ranked_ids, rel_set, cap=None):
    for r, x in enumerate(ranked_ids, 1):
        if cap is not None and r > cap:
            break
        if x in rel_set:
            return 1.0 / r
    return 0.0

def dcg(gains):
    return sum(g / np.log2(i + 2) for i, g in enumerate(gains))

def ndcg_at_k(ranked_ids, rel_map, k):
    gains = [rel_map.get(x, 0.0) for x in ranked_ids[:k]]
    ideal_gains = sorted(rel_map.values(), reverse=True)[:k]
    idcg = dcg(ideal_gains)
    if idcg <= 0:
        return None
    return dcg(gains) / idcg

metrics = {name: {f"Recall@{k}": [] for k in K_VALUES} for name in rankings}
for name in rankings:
    metrics[name].update({f"nDCG@{k}": [] for k in K_VALUES})
    metrics[name]["MRR@10"] = []

for qi in range(len(idx_sample)):
    rel_map = relevance[qi]
    rel_set = {tid for tid, s in rel_map.items() if s >= REL_THRESHOLD}
    for name in rankings:
        ranked = list(rankings[name][qi])
        for k in K_VALUES:
            r = recall_at_k(ranked, rel_set, k)
            if r is not None:
                metrics[name][f"Recall@{k}"].append(r)
            nd = ndcg_at_k(ranked, rel_map, k)
            if nd is not None:
                metrics[name][f"nDCG@{k}"].append(nd)
        metrics[name]["MRR@10"].append(reciprocal_rank(ranked, rel_set, cap=10))

# Summary
print("\n" + "=" * 90)
print(f"Retrieval metrics  (n_queries={len(idx_sample)}, "
      f"pool_size={POOL_SIZE}, rel_threshold ROUGE-L>={REL_THRESHOLD})")
print("=" * 90)
cols = [f"Recall@{k}" for k in K_VALUES] + ["MRR@10"] + [f"nDCG@{k}" for k in K_VALUES]
header = f"{'Method':<12}" + "".join(f"{c:>11}" for c in cols)
print(header)
print("-" * len(header))
out = {"config": {"n_queries": len(idx_sample), "pool_size": POOL_SIZE,
                   "rel_threshold": REL_THRESHOLD, "hybrid_alpha": HYBRID_ALPHA}}
for name in ["Random", "BM25", "Semantic", "Hybrid"]:
    row = f"{name:<12}"
    out[name] = {}
    for c in cols:
        vals = metrics[name][c]
        m = float(np.mean(vals)) if vals else 0.0
        row += f"{m:>11.4f}"
        out[name][c] = round(m, 4)
    print(row)
print("=" * 90)

frac_with_rel = np.mean([
    any(s >= REL_THRESHOLD for s in r.values()) for r in relevance
])
print(f"\nFraction of queries with at least one relevant item in pool: {frac_with_rel:.2%}")
out["config"]["frac_queries_with_relevant"] = round(float(frac_with_rel), 4)

with open("retrieval_metrics_results.json", "w") as f:
    json.dump(out, f, indent=2)
print("Saved to retrieval_metrics_results.json")
