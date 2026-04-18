#!/usr/bin/env python3
"""
Enhanced baseline evaluation with 4 retrieval methods + caching.
Caches: QA pairs, question embeddings, BM25 scores, answer embeddings.
Re-run is near-instant if data hasn't changed.
"""
import json, random, sys, time, asyncio, os, hashlib
from collections import defaultdict
from datetime import datetime
from rank_bm25 import BM25Okapi
from rouge_score import rouge_scorer
import numpy as np
import httpx
from tqdm import tqdm

DATA = os.environ.get("WIKI_DATA", "data/conversations_cleaned_deduped.jsonl")
CACHE_DIR = "cache"
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

API_KEY_Q = os.environ.get("DASHSCOPE_API_KEY", "")
MODEL = "text-embedding-v4"
DIM = 1024
EMB_BATCH_SIZE = 10
CONCURRENCY = 20
URL = "https://dashscope.aliyuncs.com/compatible-mode/v1/embeddings"
HEADERS = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}

HYBRID_ALPHA = 0.5

os.makedirs(CACHE_DIR, exist_ok=True)

def data_fingerprint():
    h = hashlib.md5()
    h.update(str(os.path.getmtime(DATA)).encode())
    h.update(str(os.path.getsize(DATA)).encode())
    return h.hexdigest()[:12]

FP = data_fingerprint()

def cache_path(name):
    return os.path.join(CACHE_DIR, f"{FP}_{name}")

def save_cache(name, obj):
    np.savez_compressed(cache_path(name) + ".npz", **obj)

def load_cache(name):
    p = cache_path(name) + ".npz"
    if os.path.exists(p):
        return dict(np.load(p, allow_pickle=True))
    return None

def save_json_cache(name, obj):
    with open(cache_path(name) + ".json", "w") as f:
        json.dump(obj, f)

def load_json_cache(name):
    p = cache_path(name) + ".json"
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)
    return None

# Embedding helper (only embeds texts not already cached)
async def embed_texts(texts, desc="Embedding"):
    n_batches = (len(texts) + EMB_BATCH_SIZE - 1) // EMB_BATCH_SIZE
    embeddings = np.zeros((len(texts), DIM), dtype=np.float32)
    sem = asyncio.Semaphore(CONCURRENCY)
    pbar = tqdm(total=n_batches, desc=desc)
    async def do_batch(aclient, batch_idx):
        s = batch_idx * EMB_BATCH_SIZE
        e = min(s + EMB_BATCH_SIZE, len(texts))
        batch = [t[:8000] for t in texts[s:e]]
        payload = {"model": MODEL, "input": batch, "dimensions": DIM, "encoding_format": "float"}
        async with sem:
            for attempt in range(5):
                try:
                    resp = await aclient.post(URL, json=payload, headers=HEADERS, timeout=20.0)
                    if resp.status_code == 429:
                        await asyncio.sleep(min(2 ** attempt, 10))
                        continue
                    resp.raise_for_status()
                    data = resp.json()
                    for item in data["data"]:
                        embeddings[s + item["index"]] = item["embedding"]
                    pbar.update(1)
                    return
                except Exception:
                    await asyncio.sleep(min(2 ** attempt, 10))
            pbar.update(1)
    async with httpx.AsyncClient() as aclient:
        tasks = []
        for i in range(n_batches):
            tasks.append(asyncio.create_task(do_batch(aclient, i)))
            await asyncio.sleep(1.0 / 25)
        await asyncio.gather(*tasks)
    pbar.close()
    return embeddings

def cosine_sim_batch(a, b):
    a_norm = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9)
    b_norm = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-9)
    return np.sum(a_norm * b_norm, axis=1)

def cosine_sim_matrix(queries, corpus):
    q_norm = queries / (np.linalg.norm(queries, axis=1, keepdims=True) + 1e-9)
    c_norm = corpus / (np.linalg.norm(corpus, axis=1, keepdims=True) + 1e-9)
    return q_norm @ c_norm.T


# 1. Load data & build QA pairs (cached)

qa_cache = load_json_cache("qa_pairs")
if qa_cache:
    print(f"[CACHE HIT] Loading QA pairs from cache...")
    qa_pairs = qa_cache
    for p in qa_pairs:
        p["dt"] = datetime.fromisoformat(p["dt"])
else:
    print("Loading data...")
    convs = defaultdict(list)
    with open(DATA) as f:
        for line in tqdm(f, desc="Reading turns"):
            r = json.loads(line)
            convs[r["conversation_id"]].append(r)

    print("Building Q-A pairs...")
    qa_pairs = []
    for cid in tqdm(sorted(convs.keys()), desc="Processing conversations"):
        turns = convs[cid]
        turns_sorted = sorted(turns, key=lambda x: x["turn_index"])
        mentee_turns = [t for t in turns_sorted if t["speaker_role"] == "mentee"]
        mentor_turns = [t for t in turns_sorted if t["speaker_role"] == "assigned_mentor"]
        if not mentee_turns or not mentor_turns:
            continue
        q = mentee_turns[0]["clean_text"].strip()
        a = mentor_turns[0]["clean_text"].strip()
        ts = turns_sorted[0].get("timestamp", "")
        a_lower = a.lower()
        is_redirect = any(p in a_lower for p in [
            "replied on your talk page", "responded on your talk page",
            "i replied on your", "i responded on your"
        ])
        if len(a) < 50 or is_redirect or len(q) < 10:
            continue
        try:
            dt = datetime.strptime(ts, "%H:%M, %d %B %Y")
        except:
            continue
        qa_pairs.append({"cid": cid, "q": q, "a": a, "dt": dt})

    qa_pairs.sort(key=lambda x: x["dt"])
    save_json_cache("qa_pairs", [
        {**p, "dt": p["dt"].isoformat()} for p in qa_pairs
    ])
    print(f"  Cached {len(qa_pairs)} QA pairs.")

print(f"Total usable Q-A pairs: {len(qa_pairs)}")

# Temporal split
n = len(qa_pairs)
train_end = int(n * 0.8)
val_end = int(n * 0.9)
train = qa_pairs[:train_end]
val = qa_pairs[train_end:val_end]
test = qa_pairs[val_end:]
print(f"Train: {len(train)}, Val: {len(val)}, Test: {len(test)}")
print(f"Train period: {train[0]['dt'].date()} ~ {train[-1]['dt'].date()}")
print(f"Test period:  {test[0]['dt'].date()} ~ {test[-1]['dt'].date()}")

train_questions = [p["q"] for p in train]
train_answers = [p["a"] for p in train]
test_questions = [p["q"] for p in test]
test_ground_truth = [p["a"] for p in test]


# 2. BM25 scores (cached)

bm25_cache = load_cache("bm25_scores")
if bm25_cache is not None:
    print("[CACHE HIT] Loading BM25 scores from cache...")
    bm25_scores_all = list(bm25_cache["scores"])
else:
    print("[2/4] BM25 retrieval...")
    tokenized_train = [q.lower().split() for q in train_questions]
    bm25 = BM25Okapi(tokenized_train)
    bm25_scores_all = []
    for q in tqdm(test_questions, desc="BM25 Search"):
        scores = bm25.get_scores(q.lower().split())
        bm25_scores_all.append(scores)
    save_cache("bm25_scores", {"scores": np.array(bm25_scores_all)})
    print("  BM25 scores cached.")

bm25_preds = []
for scores in bm25_scores_all:
    best_idx = int(np.argmax(scores))
    bm25_preds.append(train_answers[best_idx])


# 3. Question embeddings (cached)

q_emb_cache = load_cache("question_embs")
if q_emb_cache is not None:
    print("[CACHE HIT] Loading question embeddings from cache...")
    train_q_embs = q_emb_cache["train"]
    test_q_embs = q_emb_cache["test"]
else:
    print("[3/4] Embedding questions (Qwen API)...")
    all_questions = train_questions + test_questions
    print(f"  Embedding {len(all_questions)} questions...")
    all_q_embs = asyncio.run(embed_texts(all_questions, desc="Embed Questions"))
    train_q_embs = all_q_embs[:len(train_questions)]
    test_q_embs = all_q_embs[len(train_questions):]
    save_cache("question_embs", {"train": train_q_embs, "test": test_q_embs})
    print("  Question embeddings cached.")

print("Computing cosine similarity matrix (test × train)...")
sim_matrix = cosine_sim_matrix(test_q_embs, train_q_embs)

# Semantic predictions
semantic_preds = []
for i in range(len(test_questions)):
    best_idx = int(np.argmax(sim_matrix[i]))
    semantic_preds.append(train_answers[best_idx])

# Hybrid predictions
print("[4/4] Hybrid retrieval...")
hybrid_preds = []
for i in range(len(test_questions)):
    bm25_s = bm25_scores_all[i]
    bm25_norm = bm25_s / (bm25_s.max() + 1e-9)
    sem_s = sim_matrix[i]
    sem_norm = (sem_s - sem_s.min()) / (sem_s.max() - sem_s.min() + 1e-9)
    combined = (1 - HYBRID_ALPHA) * bm25_norm + HYBRID_ALPHA * sem_norm
    best_idx = int(np.argmax(combined))
    hybrid_preds.append(train_answers[best_idx])

# Random
random_preds = [random.choice(train_answers) for _ in test_questions]


# EVALUATION

all_methods = {
    "Random": random_preds,
    "BM25": bm25_preds,
    "Semantic": semantic_preds,
    "Hybrid": hybrid_preds,
}

# ROUGE-L (cached)
rouge_cache = load_json_cache("rouge_scores")
if rouge_cache is not None:
    print("[CACHE HIT] Loading ROUGE-L scores from cache...")
    rouge_results = {k: tuple(v) for k, v in rouge_cache.items()}
else:
    print("\nComputing ROUGE-L for all methods...")
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    rouge_results = {}
    for name, preds in all_methods.items():
        scores = [scorer.score(ref, pred)["rougeL"].fmeasure
                  for pred, ref in tqdm(zip(preds, test_ground_truth), total=len(preds), desc=f"ROUGE {name}")]
        rouge_results[name] = (float(np.mean(scores)), float(np.std(scores)))
    save_json_cache("rouge_scores", rouge_results)
    print("  ROUGE scores cached.")

# Semantic Similarity (cached)
eval_emb_cache = load_cache("eval_embs")
if eval_emb_cache is not None:
    print("[CACHE HIT] Loading eval embeddings from cache...")
    gt_embs = eval_emb_cache["gt"]
    all_pred_embs = {name: eval_emb_cache[name] for name in all_methods}
else:
    print("\nEmbedding predictions + ground truth for semantic similarity...")
    all_eval_texts = list(test_ground_truth)
    method_ranges = {}
    offset = len(test_ground_truth)
    for name, preds in all_methods.items():
        method_ranges[name] = (offset, offset + len(preds))
        all_eval_texts.extend(preds)
        offset += len(preds)

    print(f"  Embedding {len(all_eval_texts)} texts...")
    all_eval_embs = asyncio.run(embed_texts(all_eval_texts, desc="Embed Eval"))

    gt_embs = all_eval_embs[:len(test_ground_truth)]
    all_pred_embs = {}
    save_dict = {"gt": gt_embs}
    for name, (s, e) in method_ranges.items():
        all_pred_embs[name] = all_eval_embs[s:e]
        save_dict[name] = all_eval_embs[s:e]
    save_cache("eval_embs", save_dict)
    print("  Eval embeddings cached.")

sim_results = {}
for name in all_methods:
    sims = cosine_sim_batch(gt_embs, all_pred_embs[name])
    sim_results[name] = (float(sims.mean()), float(sims.std()))


# SUMMARY

print("\n" + "=" * 70)
print(f"{'Method':<20} {'ROUGE-L':>20} {'Semantic Sim':>20}")
print("-" * 70)
for name in ["Random", "BM25", "Semantic", "Hybrid"]:
    rm, rs = rouge_results[name]
    sm, ss = sim_results[name]
    print(f"{name:<20} {rm:.4f} ± {rs:.4f}       {sm:.4f} ± {ss:.4f}")
print("=" * 70)

results = {
    "n_train": len(train), "n_val": len(val), "n_test": len(test),
    "train_period": f"{train[0]['dt'].date()} ~ {train[-1]['dt'].date()}",
    "test_period": f"{test[0]['dt'].date()} ~ {test[-1]['dt'].date()}",
    "hybrid_alpha": HYBRID_ALPHA,
}
for name in ["Random", "BM25", "Semantic", "Hybrid"]:
    rm, rs = rouge_results[name]
    sm, ss = sim_results[name]
    results[name.lower()] = {
        "rouge_l": round(rm, 4), "rouge_l_std": round(rs, 4),
        "semantic_sim": round(sm, 4), "semantic_sim_std": round(ss, 4),
    }
with open("baseline_results.json", "w") as f:
    json.dump(results, f, indent=2)
print("\nResults saved to baseline_results.json")
