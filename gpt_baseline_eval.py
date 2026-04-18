#!/usr/bin/env python3
"""
GPT-4o-mini baselines:
  1. Zero-shot: GPT directly answers the question
  2. RAG: retrieve top-3 similar QA pairs, feed as context to GPT
  3. LLM-rerank: retrieve top-10 candidates, GPT picks the best answer

Reuses cached QA pairs, BM25 scores, and question embeddings from baseline_eval.py.
"""
import json, os, asyncio, time, random
import numpy as np
from datetime import datetime
from dotenv import load_dotenv
from openai import AsyncOpenAI
from tqdm import tqdm

load_dotenv()

CACHE_DIR = "cache"
DATA = os.environ.get("WIKI_DATA", "data/conversations_cleaned_deduped.jsonl")
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

GPT_MODEL = "gpt-4o-mini"
RPM_LIMIT = 8000
CONCURRENCY = 100

client = AsyncOpenAI()

# Rate limiter (token bucket for RPM)
class RateLimiter:
    def __init__(self, rpm):
        self.interval = 60.0 / rpm
        self._lock = asyncio.Lock()
        self._last = 0.0

    async def acquire(self):
        async with self._lock:
            now = asyncio.get_event_loop().time()
            wait = self._last + self.interval - now
            if wait > 0:
                await asyncio.sleep(wait)
            self._last = asyncio.get_event_loop().time()

rate_limiter = None  # initialized inside async context

import hashlib

def data_fingerprint():
    if os.path.exists(DATA):
        h = hashlib.md5()
        h.update(str(os.path.getmtime(DATA)).encode())
        h.update(str(os.path.getsize(DATA)).encode())
        return h.hexdigest()[:12]
    os.makedirs(CACHE_DIR, exist_ok=True)
    for f in os.listdir(CACHE_DIR):
        if f.endswith("_qa_pairs.json"):
            return f.split("_qa_pairs")[0]
    raise RuntimeError("No data file and no cache found")

FP = data_fingerprint()

def cache_path(name):
    return os.path.join(CACHE_DIR, f"{FP}_{name}")

os.makedirs(CACHE_DIR, exist_ok=True)

qa_path = cache_path("qa_pairs") + ".json"
bm25_path = cache_path("bm25_scores") + ".npz"
qemb_path = cache_path("question_embs") + ".npz"

# Build QA pairs (or load from cache)
if os.path.exists(qa_path):
    print("[CACHE HIT] Loading QA pairs...")
    with open(qa_path) as f:
        qa_pairs = json.load(f)
    for p in qa_pairs:
        p["dt"] = datetime.fromisoformat(p["dt"])
else:
    from collections import defaultdict
    print("Building QA pairs from raw data...")
    convs = defaultdict(list)
    with open(DATA) as f:
        for line in tqdm(f, desc="Reading turns"):
            r = json.loads(line)
            convs[r["conversation_id"]].append(r)
    qa_pairs = []
    for cid in tqdm(sorted(convs.keys()), desc="Processing"):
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
        is_redirect = any(x in a_lower for x in [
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
    with open(qa_path, "w") as f:
        json.dump([{**p, "dt": p["dt"].isoformat()} for p in qa_pairs], f)
    print(f"  Cached {len(qa_pairs)} QA pairs.")

n = len(qa_pairs)
train_end = int(n * 0.8)
val_end = int(n * 0.9)
train = qa_pairs[:train_end]
test = qa_pairs[val_end:]

train_questions = [p["q"] for p in train]
train_answers = [p["a"] for p in train]
test_questions = [p["q"] for p in test]
test_ground_truth = [p["a"] for p in test]
print(f"Train: {len(train)}, Test: {len(test)}")

if os.path.exists(qemb_path):
    print("[CACHE HIT] Loading question embeddings...")
    qemb = np.load(qemb_path)
    train_q_embs = qemb["train"]
    test_q_embs = qemb["test"]
else:
    print("Embedding questions via Qwen API (will be cached)...")
    import httpx as _httpx
    API_KEY_Q = os.environ.get("DASHSCOPE_API_KEY", "")
    _URL = "https://dashscope.aliyuncs.com/compatible-mode/v1/embeddings"
    _HEADERS = {"Authorization": f"Bearer {API_KEY_Q}", "Content-Type": "application/json"}
    _DIM, _BS, _CONC = 1024, 10, 20

    async def _embed_q(texts, desc="Embed"):
        nb = (len(texts) + _BS - 1) // _BS
        embs = np.zeros((len(texts), _DIM), dtype=np.float32)
        _sem = asyncio.Semaphore(_CONC)
        pbar = tqdm(total=nb, desc=desc)
        async def _do(ac, bi):
            s, e = bi * _BS, min((bi + 1) * _BS, len(texts))
            payload = {"model": "text-embedding-v4", "input": [t[:8000] for t in texts[s:e]], "dimensions": _DIM, "encoding_format": "float"}
            async with _sem:
                for att in range(5):
                    try:
                        r = await ac.post(_URL, json=payload, headers=_HEADERS, timeout=20.0)
                        if r.status_code == 429:
                            await asyncio.sleep(min(2**att, 10)); continue
                        r.raise_for_status()
                        for item in r.json()["data"]:
                            embs[s + item["index"]] = item["embedding"]
                        pbar.update(1); return
                    except: await asyncio.sleep(min(2**att, 10))
                pbar.update(1)
        async with _httpx.AsyncClient() as ac:
            tasks = [asyncio.create_task(_do(ac, i)) for i in range(nb)]
            for t in tasks: await asyncio.sleep(1.0/25)
            await asyncio.gather(*tasks)
        pbar.close()
        return embs

    all_q = train_questions + test_questions
    all_q_embs = asyncio.run(_embed_q(all_q, desc="Embed Questions"))
    train_q_embs = all_q_embs[:len(train_questions)]
    test_q_embs = all_q_embs[len(train_questions):]
    np.savez_compressed(qemb_path, train=train_q_embs, test=test_q_embs)
    print("  Question embeddings cached.")

def cosine_sim_matrix(queries, corpus):
    q_norm = queries / (np.linalg.norm(queries, axis=1, keepdims=True) + 1e-9)
    c_norm = corpus / (np.linalg.norm(corpus, axis=1, keepdims=True) + 1e-9)
    return q_norm @ c_norm.T

print("Computing similarity matrix...")
sim_matrix = cosine_sim_matrix(test_q_embs, train_q_embs)

# System prompt
SYSTEM_PROMPT = (
    "You are a helpful Wikipedia mentor assistant. You help newcomer editors "
    "with questions about Wikipedia editing procedures, policies, and tools. "
    "Be specific, reference relevant Wikipedia policies (e.g., WP:NOTABILITY, WP:RS) "
    "when appropriate, and use a supportive tone."
)

# GPT call helper with rate limiting + concurrency
_sem = asyncio.Semaphore(CONCURRENCY)

async def gpt_call(messages, max_tokens=500):
    global rate_limiter
    if rate_limiter is None:
        rate_limiter = RateLimiter(RPM_LIMIT)
    await rate_limiter.acquire()
    async with _sem:
        for attempt in range(6):
            try:
                resp = await client.chat.completions.create(
                    model=GPT_MODEL, messages=messages,
                    max_tokens=max_tokens, temperature=0.3
                )
                return resp.choices[0].message.content.strip()
            except Exception as e:
                err = str(e).lower()
                if "rate_limit" in err or "429" in err:
                    wait = min(2 ** attempt, 30)
                    await asyncio.sleep(wait)
                else:
                    await asyncio.sleep(min(2 ** attempt, 10))
        return "[ERROR]"


# Sample test set (use subset to control cost)

SAMPLE_SIZE = min(200, len(test))
sample_indices = sorted(random.sample(range(len(test)), SAMPLE_SIZE))
sample_questions = [test_questions[i] for i in sample_indices]
sample_gt = [test_ground_truth[i] for i in sample_indices]
print(f"\nUsing {SAMPLE_SIZE} sampled test questions (to control API cost)")


# METHOD 1: Zero-shot

ZEROSHOT_CACHE = cache_path("gpt_zeroshot") + ".json"

async def run_zeroshot():
    if os.path.exists(ZEROSHOT_CACHE):
        print("[CACHE HIT] Loading zero-shot results...")
        with open(ZEROSHOT_CACHE) as f:
            return json.load(f)

    print("\n[1/3] Zero-shot GPT-4o-mini...")
    pbar = tqdm(total=SAMPLE_SIZE, desc="Zero-shot")
    results = [None] * SAMPLE_SIZE

    async def do_one(idx, q):
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": q}
        ]
        results[idx] = await gpt_call(msgs)
        pbar.update(1)

    tasks = [do_one(i, q) for i, q in enumerate(sample_questions)]
    await asyncio.gather(*tasks)
    pbar.close()

    with open(ZEROSHOT_CACHE, "w") as f:
        json.dump(results, f)
    return results


# METHOD 2: RAG (retrieve top-3, feed as context)

RAG_CACHE = cache_path("gpt_rag") + ".json"

async def run_rag():
    if os.path.exists(RAG_CACHE):
        print("[CACHE HIT] Loading RAG results...")
        with open(RAG_CACHE) as f:
            return json.load(f)

    print("\n[2/3] RAG: retrieve top-3 + GPT-4o-mini...")
    pbar = tqdm(total=SAMPLE_SIZE, desc="RAG")
    results = [None] * SAMPLE_SIZE

    async def do_one(idx, q, test_idx):
        top3 = np.argsort(sim_matrix[test_idx])[-3:][::-1]
        context = ""
        for rank, ti in enumerate(top3, 1):
            context += f"\n--- Example {rank} ---\n"
            context += f"Question: {train_questions[ti][:500]}\n"
            context += f"Mentor Answer: {train_answers[ti][:500]}\n"

        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": (
                f"Here are some similar past mentor-newcomer conversations for reference:\n"
                f"{context}\n\n"
                f"Now, please answer this newcomer's question:\n{q}"
            )}
        ]
        results[idx] = await gpt_call(msgs, max_tokens=500)
        pbar.update(1)

    tasks = [do_one(i, q, sample_indices[i]) for i, q in enumerate(sample_questions)]
    await asyncio.gather(*tasks)
    pbar.close()

    with open(RAG_CACHE, "w") as f:
        json.dump(results, f)
    return results


# METHOD 3: LLM-rerank (retrieve top-10, GPT picks best)

RERANK_CACHE = cache_path("gpt_rerank") + ".json"

async def run_rerank():
    if os.path.exists(RERANK_CACHE):
        print("[CACHE HIT] Loading rerank results...")
        with open(RERANK_CACHE) as f:
            return json.load(f)

    print("\n[3/3] LLM-rerank: top-10 candidates, GPT picks best...")
    pbar = tqdm(total=SAMPLE_SIZE, desc="Rerank")
    results = [None] * SAMPLE_SIZE

    async def do_one(idx, q, test_idx):
        top10 = np.argsort(sim_matrix[test_idx])[-10:][::-1]
        candidates = ""
        for rank, ti in enumerate(top10):
            candidates += f"\n[{rank}] {train_answers[ti][:400]}\n"

        msgs = [
            {"role": "system", "content": "You are a judge selecting the most relevant mentor response for a Wikipedia newcomer's question."},
            {"role": "user", "content": (
                f"Newcomer question: {q[:500]}\n\n"
                f"Candidate mentor responses:\n{candidates}\n\n"
                f"Which candidate (0-9) best answers the question? "
                f"Reply with ONLY the number, then on a new line, "
                f"provide an improved version of that answer."
            )}
        ]
        resp = await gpt_call(msgs, max_tokens=500)
        try:
            first_line = resp.strip().split("\n")[0].strip()
            pick = int("".join(c for c in first_line if c.isdigit())[:1])
            if pick < 0 or pick > 9:
                pick = 0
            improved = "\n".join(resp.strip().split("\n")[1:]).strip()
            results[idx] = improved if improved else train_answers[top10[pick]]
        except:
            results[idx] = resp
        pbar.update(1)

    tasks = [do_one(i, q, sample_indices[i]) for i, q in enumerate(sample_questions)]
    await asyncio.gather(*tasks)
    pbar.close()

    with open(RERANK_CACHE, "w") as f:
        json.dump(results, f)
    return results


# RUN ALL

async def main():
    zs, rag, rerank = await asyncio.gather(
        run_zeroshot(), run_rag(), run_rerank()
    )
    return zs, rag, rerank

zeroshot_preds, rag_preds, rerank_preds = asyncio.run(main())

# Also compute retrieval baselines on same sample for fair comparison
sample_random = [random.choice(train_answers) for _ in sample_questions]

if os.path.exists(bm25_path):
    print("[CACHE HIT] Loading BM25 scores...")
    bm25_scores_all = list(np.load(bm25_path)["scores"])
    bm25_scores_sample = [bm25_scores_all[i] for i in sample_indices]
else:
    print("Computing BM25 scores for sample (no cache found)...")
    from rank_bm25 import BM25Okapi
    tokenized_train = [q.lower().split() for q in train_questions]
    bm25 = BM25Okapi(tokenized_train)
    bm25_scores_sample = []
    for i in tqdm(sample_indices, desc="BM25"):
        bm25_scores_sample.append(bm25.get_scores(test_questions[i].lower().split()))

sample_bm25 = [train_answers[int(np.argmax(s))] for s in bm25_scores_sample]

sample_semantic = []
for i in sample_indices:
    best_idx = int(np.argmax(sim_matrix[i]))
    sample_semantic.append(train_answers[best_idx])

sample_hybrid = []
for rank_idx, i in enumerate(sample_indices):
    bm25_s = bm25_scores_sample[rank_idx]
    bm25_norm = bm25_s / (bm25_s.max() + 1e-9)
    sem_s = sim_matrix[i]
    sem_norm = (sem_s - sem_s.min()) / (sem_s.max() - sem_s.min() + 1e-9)
    combined = 0.5 * bm25_norm + 0.5 * sem_norm
    best_idx = int(np.argmax(combined))
    sample_hybrid.append(train_answers[best_idx])


# EVALUATION

from rouge_score import rouge_scorer

all_methods = {
    "Random": sample_random,
    "BM25": sample_bm25,
    "Semantic": sample_semantic,
    "Hybrid": sample_hybrid,
    "Zero-shot GPT": zeroshot_preds,
    "RAG GPT": rag_preds,
    "Rerank GPT": rerank_preds,
}

print("\nComputing ROUGE-L...")
scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
rouge_results = {}
for name, preds in all_methods.items():
    scores = [scorer.score(ref, pred)["rougeL"].fmeasure
              for pred, ref in zip(preds, sample_gt)]
    rouge_results[name] = (float(np.mean(scores)), float(np.std(scores)))

print("Computing Semantic Similarity (Qwen embedding)...")
import httpx

API_KEY_Q = os.environ.get("DASHSCOPE_API_KEY", "")
QWEN_MODEL = "text-embedding-v4"
DIM = 1024
EMB_BATCH_SIZE = 10
QWEN_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1/embeddings"
QWEN_HEADERS = {"Authorization": f"Bearer {API_KEY_QWEN}", "Content-Type": "application/json"}

async def embed_texts(texts, desc="Embedding"):
    n_batches = (len(texts) + EMB_BATCH_SIZE - 1) // EMB_BATCH_SIZE
    embeddings = np.zeros((len(texts), DIM), dtype=np.float32)
    qsem = asyncio.Semaphore(20)
    pbar = tqdm(total=n_batches, desc=desc)
    async def do_batch(aclient, batch_idx):
        s = batch_idx * EMB_BATCH_SIZE
        e = min(s + EMB_BATCH_SIZE, len(texts))
        batch = [t[:8000] for t in texts[s:e]]
        payload = {"model": QWEN_MODEL, "input": batch, "dimensions": DIM, "encoding_format": "float"}
        async with qsem:
            for attempt in range(5):
                try:
                    resp = await aclient.post(QWEN_URL, json=payload, headers=QWEN_HEADERS, timeout=20.0)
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

all_eval_texts = list(sample_gt)
method_ranges = {}
offset = len(sample_gt)
for name, preds in all_methods.items():
    method_ranges[name] = (offset, offset + len(preds))
    all_eval_texts.extend(preds)
    offset += len(preds)

print(f"Embedding {len(all_eval_texts)} texts...")
all_eval_embs = asyncio.run(embed_texts(all_eval_texts, desc="Embed Eval"))

gt_embs = all_eval_embs[:len(sample_gt)]
sim_results = {}
for name, (s, e) in method_ranges.items():
    pred_embs = all_eval_embs[s:e]
    sims = cosine_sim_batch(gt_embs, pred_embs)
    sim_results[name] = (float(sims.mean()), float(sims.std()))


# SUMMARY

print("\n" + "=" * 75)
print(f"  Results on {SAMPLE_SIZE} sampled test questions")
print("=" * 75)
print(f"{'Method':<20} {'ROUGE-L':>20} {'Semantic Sim':>20}")
print("-" * 75)
for name in ["Random", "BM25", "Semantic", "Hybrid", "Zero-shot GPT", "RAG GPT", "Rerank GPT"]:
    rm, rs = rouge_results[name]
    sm, ss = sim_results[name]
    print(f"{name:<20} {rm:.4f} ± {rs:.4f}       {sm:.4f} ± {ss:.4f}")
print("=" * 75)

results = {"sample_size": SAMPLE_SIZE}
for name in ["Random", "BM25", "Semantic", "Hybrid", "Zero-shot GPT", "RAG GPT", "Rerank GPT"]:
    rm, rs = rouge_results[name]
    sm, ss = sim_results[name]
    results[name] = {
        "rouge_l": round(rm, 4), "rouge_l_std": round(rs, 4),
        "semantic_sim": round(sm, 4), "semantic_sim_std": round(ss, 4),
    }
with open("gpt_baseline_results.json", "w") as f:
    json.dump(results, f, indent=2)
print("\nResults saved to gpt_baseline_results.json")
