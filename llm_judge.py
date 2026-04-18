#!/usr/bin/env python3
"""
GPT-4o-as-judge (G-Eval style) for all 7 baselines.

Rubrics are drawn from established NLG evaluation literature rather than
ad-hoc definitions:

  - Coherence     (G-Eval, Liu et al. 2023)     : logical structure / flow
  - Naturalness   (G-Eval dialogue, Liu 2023)   : reads like a human response
  - Groundedness  (G-Eval dialogue, Liu 2023;   : faithful to Wikipedia
                   cf. AIS, Rashkin et al.       facts/policies, no
                   2023)                          hallucinated WP:XXX
  - Relevance     (G-Eval summarization,        : addresses the question
                   Liu 2023)
  - Helpfulness   (HH-RLHF, Bai et al. 2022;    : provides actionable
                   InstructGPT, Ouyang 2022)      guidance to the user
  - Overall       (holistic)

Each rubric scored 1-5 by gpt-4o, with the ground-truth mentor response
given as a reference (reference-based G-Eval variant).

Outputs:
  cache/{FP}_judge_<method>.json  — raw per-sample scores (per method)
  llm_judge_results.json          — aggregate means per method / rubric
"""
import json, os, asyncio, random, hashlib, re
import numpy as np
from datetime import datetime
from dotenv import load_dotenv
from openai import AsyncOpenAI
from tqdm import tqdm

load_dotenv()

CACHE_DIR = "cache"
DATA = os.environ.get("WIKI_DATA", "data/conversations_cleaned_deduped.jsonl")
SEED = 42
random.seed(SEED); np.random.seed(SEED)

JUDGE_MODEL = "gpt-4o"          # stronger judge than 4o-mini
CONCURRENCY = 30
RPM_LIMIT = 4000
SAMPLE_SIZE = 200               # same 200 as gpt_baseline_eval.py (aligned)
RUBRICS = ["coherence", "naturalness", "groundedness",
           "relevance", "helpfulness", "overall"]

client = AsyncOpenAI()

def data_fingerprint():
    if os.path.exists(DATA):
        h = hashlib.md5()
        h.update(str(os.path.getmtime(DATA)).encode())
        h.update(str(os.path.getsize(DATA)).encode())
        return h.hexdigest()[:12]
    for f in os.listdir(CACHE_DIR):
        if f.endswith("_qa_pairs.json"):
            return f.split("_qa_pairs")[0]
    raise RuntimeError("No data & no cache")

FP = data_fingerprint()
def cp(name): return os.path.join(CACHE_DIR, f"{FP}_{name}")

# Rebuild sample the same way gpt_baseline_eval.py did
with open(cp("qa_pairs") + ".json") as f:
    qa_pairs = json.load(f)
for p in qa_pairs:
    p["dt"] = datetime.fromisoformat(p["dt"])

n = len(qa_pairs)
train = qa_pairs[: int(n * 0.8)]
test = qa_pairs[int(n * 0.9):]
train_answers = [p["a"] for p in train]
test_questions = [p["q"] for p in test]
test_gt = [p["a"] for p in test]

sample_indices = sorted(random.sample(range(len(test)), min(SAMPLE_SIZE, len(test))))
sample_questions = [test_questions[i] for i in sample_indices]
sample_gt = [test_gt[i] for i in sample_indices]
N = len(sample_indices)
print(f"Sample size: {N}")

# Load all method predictions
with open(cp("gpt_zeroshot") + ".json") as f:
    zeroshot = json.load(f)
with open(cp("gpt_rag") + ".json") as f:
    rag = json.load(f)
with open(cp("gpt_rerank") + ".json") as f:
    rerank = json.load(f)

# Re-derive retrieval baselines on the same sample (needs BM25 + question embs caches).
from rank_bm25 import BM25Okapi
train_questions = [p["q"] for p in train]

qemb = np.load(cp("question_embs") + ".npz")
train_q_embs = qemb["train"]; test_q_embs = qemb["test"]

def cos_mat(q, c):
    qn = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-9)
    cn = c / (np.linalg.norm(c, axis=1, keepdims=True) + 1e-9)
    return qn @ cn.T
sim_matrix = cos_mat(test_q_embs, train_q_embs)

bm25_path = cp("bm25_scores") + ".npz"
if not os.path.exists(bm25_path):
    raise RuntimeError("BM25 cache missing. Run retrieval_metrics.py or baseline_eval.py first.")
bm25_all = np.load(bm25_path)["scores"]

sample_random = [random.choice(train_answers) for _ in sample_questions]
sample_bm25, sample_semantic, sample_hybrid = [], [], []
for i in sample_indices:
    sample_bm25.append(train_answers[int(np.argmax(bm25_all[i]))])
    sample_semantic.append(train_answers[int(np.argmax(sim_matrix[i]))])
    b = bm25_all[i]; s = sim_matrix[i]
    bn = b / (b.max() + 1e-9)
    sn = (s - s.min()) / (s.max() - s.min() + 1e-9)
    sample_hybrid.append(train_answers[int(np.argmax(0.5 * bn + 0.5 * sn))])

METHODS = {
    "Random": sample_random,
    "BM25": sample_bm25,
    "Semantic": sample_semantic,
    "Hybrid": sample_hybrid,
    "Zero-shot": zeroshot,
    "RAG": rag,
    "Rerank": rerank,
}
_ft_path = cp("gpt_finetuned") + ".json"
if os.path.exists(_ft_path):
    with open(_ft_path) as _f:
        METHODS["Finetuned"] = json.load(_f)

# Rate limiter
class RateLimiter:
    def __init__(self, rpm):
        self.interval = 60.0 / rpm
        self._lock = asyncio.Lock(); self._last = 0.0
    async def acquire(self):
        async with self._lock:
            now = asyncio.get_event_loop().time()
            wait = self._last + self.interval - now
            if wait > 0: await asyncio.sleep(wait)
            self._last = asyncio.get_event_loop().time()

rate_limiter = None
_sem = asyncio.Semaphore(CONCURRENCY)

# Judge prompt
JUDGE_SYS = """You are an expert evaluator of AI assistants for Wikipedia newcomer mentorship. Rate the candidate response on 6 rubrics using an integer 1-5 scale. These rubrics follow established NLG evaluation standards (G-Eval, Liu et al. 2023; HH-RLHF, Bai et al. 2022).

Rubrics (1 = very poor, 5 = excellent):

  coherence     — Is the response logically structured and internally consistent? Does it flow well from one point to the next?
                  (G-Eval: "the collective quality of all sentences")

  naturalness   — Does the response read like a fluent, natural human utterance, free from awkward phrasing, repetition, or robotic wording?
                  (G-Eval dialogue)

  groundedness  — Is the response factually faithful to Wikipedia policies and procedures? Penalize hallucinated or misapplied policy citations (e.g. fabricated WP:XXX shortcuts, wrong guideline names). If no citation is needed and none is given, this does not hurt the score.
                  (G-Eval dialogue groundedness; cf. AIS, Rashkin et al. 2023)

  relevance     — Does the response directly address what the newcomer asked, without drifting to unrelated topics or padding?
                  (G-Eval summarization)

  helpfulness   — Would following this response actually help the newcomer solve their problem? Penalize vague, evasive, or non-actionable responses.
                  (HH-RLHF, Bai et al. 2022; InstructGPT, Ouyang et al. 2022)

  overall       — Your holistic judgment of the response's quality for this user.

You are given the newcomer's question, a reference mentor response (ground truth), and the candidate response. Use the reference only to calibrate what a good answer looks like; do not penalize the candidate merely for phrasing things differently than the reference.

Respond ONLY with a JSON object of the exact form:
{"coherence": <1-5>, "naturalness": <1-5>, "groundedness": <1-5>, "relevance": <1-5>, "helpfulness": <1-5>, "overall": <1-5>}
No extra text."""

def build_user_msg(q, gt, cand):
    return (f"Question:\n{q[:1500]}\n\n"
            f"Reference mentor response:\n{gt[:1500]}\n\n"
            f"Candidate response:\n{(cand or '')[:1500]}")

async def judge(q, gt, cand):
    global rate_limiter
    if rate_limiter is None:
        rate_limiter = RateLimiter(RPM_LIMIT)
    await rate_limiter.acquire()
    async with _sem:
        for attempt in range(5):
            try:
                resp = await client.chat.completions.create(
                    model=JUDGE_MODEL,
                    messages=[
                        {"role": "system", "content": JUDGE_SYS},
                        {"role": "user", "content": build_user_msg(q, gt, cand)},
                    ],
                    max_tokens=120, temperature=0.0,
                    response_format={"type": "json_object"},
                )
                txt = resp.choices[0].message.content.strip()
                obj = json.loads(txt)
                out = {}
                for r in RUBRICS:
                    v = obj.get(r)
                    if isinstance(v, (int, float)) and 1 <= v <= 5:
                        out[r] = float(v)
                    else:
                        out[r] = None
                return out
            except Exception as e:
                await asyncio.sleep(min(2 ** attempt, 20))
        return {r: None for r in RUBRICS}

# Run: cache per-method to allow incremental resume
async def run_method(name, preds):
    cache_file = cp(f"judge_{name.lower().replace('-', '_')}") + ".json"
    if os.path.exists(cache_file):
        with open(cache_file) as f:
            cached = json.load(f)
        if len(cached) == N and all(cached):
            print(f"[CACHE HIT] {name}")
            return cached
    print(f"\nJudging {name}...")
    pbar = tqdm(total=N, desc=name)
    results = [None] * N
    async def one(i):
        results[i] = await judge(sample_questions[i], sample_gt[i], preds[i])
        pbar.update(1)
    await asyncio.gather(*(one(i) for i in range(N)))
    pbar.close()
    with open(cache_file, "w") as f:
        json.dump(results, f)
    return results

async def main():
    all_scores = {}
    for name, preds in METHODS.items():
        all_scores[name] = await run_method(name, preds)
    return all_scores

all_scores = asyncio.run(main())

# Aggregate
print("\n" + "=" * 90)
print(f"G-Eval (gpt-4o judge)  n={N}  scale 1-5")
print("=" * 90)
header = f"{'Method':<12}" + "".join(f"{r[:8]:>10}" for r in RUBRICS)
print(header); print("-" * len(header))

summary = {}
for name, rows in all_scores.items():
    agg = {}
    for r in RUBRICS:
        vals = [row[r] for row in rows if row and row[r] is not None]
        agg[r] = float(np.mean(vals)) if vals else float("nan")
    summary[name] = {k: round(v, 3) for k, v in agg.items()}
    line = f"{name:<12}" + "".join(f"{agg[r]:>10.3f}" for r in RUBRICS)
    print(line)
print("=" * 90)

with open("llm_judge_results.json", "w") as f:
    json.dump({"n": N, "judge_model": JUDGE_MODEL, "scores": summary}, f, indent=2)
print("\nSaved to llm_judge_results.json")
