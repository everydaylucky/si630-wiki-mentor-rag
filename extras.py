#!/usr/bin/env python3
"""
Additional quick experiments (no new API calls) for the 'Other Things We
Tried' section:

  1. Hybrid weight sweep: alpha in {0, 0.25, 0.5, 0.75, 1}  (ROUGE-L on all 2053 test)
  2. Oracle top-k: best-of-top-k ROUGE-L per retriever (ceiling analysis)
  3. Length vs G-Eval Overall correlation (does length drive judge scores?)
"""
import json, os, random, hashlib
from datetime import datetime
import numpy as np
from rouge_score import rouge_scorer
from tqdm import tqdm
from scipy.stats import spearmanr, pearsonr

CACHE_DIR = "cache"
SEED = 42
random.seed(SEED); np.random.seed(SEED)

def fingerprint():
    for f in os.listdir(CACHE_DIR):
        if f.endswith("_qa_pairs.json"):
            return f.split("_qa_pairs")[0]
    raise RuntimeError("no cache")
FP = fingerprint()
def cp(n): return os.path.join(CACHE_DIR, f"{FP}_{n}")

# Load
with open(cp("qa_pairs") + ".json") as f:
    qa = json.load(f)
n = len(qa)
train = qa[:int(n*0.8)]; test = qa[int(n*0.9):]
train_ans = [p["a"] for p in train]
test_gt = [p["a"] for p in test]
train_q = [p["q"] for p in train]; test_q = [p["q"] for p in test]

qemb = np.load(cp("question_embs") + ".npz")
teq, trq = qemb["test"], qemb["train"]
teqn = teq / (np.linalg.norm(teq, axis=1, keepdims=True) + 1e-9)
trqn = trq / (np.linalg.norm(trq, axis=1, keepdims=True) + 1e-9)
sim = teqn @ trqn.T
bm25 = np.load(cp("bm25_scores") + ".npz")["scores"]

scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

# 1. Hybrid alpha sweep
print("\n[1] Hybrid alpha sweep (ROUGE-L on 2053 test)")
alphas = [0.0, 0.25, 0.5, 0.75, 1.0]
sweep = {}
for a in alphas:
    preds = []
    for i in range(len(test_q)):
        b = bm25[i]; s = sim[i]
        bn = b / (b.max() + 1e-9)
        sn = (s - s.min()) / (s.max() - s.min() + 1e-9)
        best = int(np.argmax((1-a)*bn + a*sn))
        preds.append(train_ans[best])
    scores = [scorer.score(gt, p)["rougeL"].fmeasure
              for gt, p in zip(test_gt, preds)]
    sweep[a] = float(np.mean(scores))
    print(f"  alpha={a:.2f}  ROUGE-L={sweep[a]:.4f}")

# 2. Oracle top-k: best ROUGE-L among top-k retrieved answers
print("\n[2] Oracle top-k ROUGE-L ceiling (semantic retriever)")
oracle = {}
top_k = 20
# Take top-20 once per test query then compute best-of-top-k for k<=20
top_indices = np.argsort(-sim, axis=1)[:, :top_k]
for k in [1, 3, 5, 10, 20]:
    best_scores = []
    for i in tqdm(range(len(test_q)), desc=f"oracle top-{k}", leave=False):
        candidates = [train_ans[j] for j in top_indices[i, :k]]
        s = [scorer.score(test_gt[i], c)["rougeL"].fmeasure for c in candidates]
        best_scores.append(max(s))
    oracle[k] = float(np.mean(best_scores))
    print(f"  top-{k:<2}  best-ROUGE-L={oracle[k]:.4f}")

# 3. Length vs G-Eval Overall correlation
print("\n[3] Length vs G-Eval Overall (per method, across 200 samples)")
judge_methods = ["random", "bm25", "semantic", "hybrid",
                 "zero-shot", "rag", "rerank", "finetuned"]
# predictions per method
pred_files = {
    "zero-shot": cp("gpt_zeroshot") + ".json",
    "rag":       cp("gpt_rag") + ".json",
    "rerank":    cp("gpt_rerank") + ".json",
    "finetuned": cp("gpt_finetuned") + ".json",
}
# Reconstruct retrieval preds using same sample indices as llm_judge.py
idxs = sorted(random.sample(range(len(test)), 200))
sample_gt = [test_gt[i] for i in idxs]
rand_preds = [random.choice(train_ans) for _ in idxs]
def retr(score_fn):
    return [train_ans[int(np.argmax(score_fn(i)))] for i in idxs]
bm25_preds = retr(lambda i: bm25[i])
sem_preds  = retr(lambda i: sim[i])
def hyb(i):
    b=bm25[i]; s=sim[i]
    bn=b/(b.max()+1e-9); sn=(s-s.min())/(s.max()-s.min()+1e-9)
    return 0.5*bn+0.5*sn
hyb_preds = retr(hyb)

method_preds = {
    "random":     rand_preds,
    "bm25":       bm25_preds,
    "semantic":   sem_preds,
    "hybrid":     hyb_preds,
}
for k, path in pred_files.items():
    with open(path) as f:
        method_preds[k] = json.load(f)

# load judge overall scores
length_corr = {}
for m in judge_methods:
    jp = cp(f"judge_{m.replace('-', '_')}") + ".json"
    if not os.path.exists(jp):
        continue
    with open(jp) as f:
        rows = json.load(f)
    overalls = [r["overall"] for r in rows]
    lengths = [len(p.split()) for p in method_preds[m]]
    valid = [(l, o) for l, o in zip(lengths, overalls)
             if o is not None]
    if len(valid) < 5: continue
    L, O = zip(*valid)
    rho, _ = spearmanr(L, O)
    r, _ = pearsonr(L, O)
    length_corr[m] = {"mean_len": round(float(np.mean(L)), 1),
                      "spearman": round(rho, 3),
                      "pearson": round(r, 3)}
    print(f"  {m:<10}  mean_len={np.mean(L):5.1f}  "
          f"Spearman(len, Overall)={rho:+.3f}  Pearson={r:+.3f}")

# Save
out = {"hybrid_alpha_sweep": sweep, "oracle_topk": oracle,
       "length_correlation": length_corr}
with open("extras_results.json", "w") as f:
    json.dump(out, f, indent=2)
print("\nSaved to extras_results.json")
