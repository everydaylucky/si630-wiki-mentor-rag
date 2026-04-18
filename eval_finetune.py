#!/usr/bin/env python3
"""
Evaluate the fine-tuned gpt-4o-mini on the same 200-sample test set used
by gpt_baseline_eval.py. Computes ROUGE-L + semantic similarity.

Reads fine_tuned_model id from finetune_job.json.
Saves predictions to cache/{FP}_gpt_finetuned.json so llm_judge.py can
pick them up as one more METHODS row.
"""
import json, os, asyncio, random, hashlib
import numpy as np
import httpx
from datetime import datetime
from dotenv import load_dotenv
from openai import AsyncOpenAI
from rouge_score import rouge_scorer
from tqdm import tqdm

load_dotenv()

CACHE_DIR = "cache"
DATA = os.environ.get("WIKI_DATA", "data/conversations_cleaned_deduped.jsonl")
SEED = 42
random.seed(SEED); np.random.seed(SEED)

SAMPLE_SIZE = 200
CONCURRENCY = 50
RPM_LIMIT = 8000

SYSTEM_PROMPT = (
    "You are a helpful Wikipedia mentor assistant. You help newcomer editors "
    "with questions about Wikipedia editing procedures, policies, and tools. "
    "Be specific, reference relevant Wikipedia policies (e.g., WP:NOTABILITY, WP:RS) "
    "when appropriate, and use a supportive tone."
)

with open("finetune_job.json") as f:
    job = json.load(f)
FT_MODEL = job.get("fine_tuned_model")
if not FT_MODEL:
    raise SystemExit("No fine_tuned_model in finetune_job.json — is the job done?")
print(f"Using fine-tuned model: {FT_MODEL}")

def fingerprint():
    if os.path.exists(DATA):
        h = hashlib.md5()
        h.update(str(os.path.getmtime(DATA)).encode())
        h.update(str(os.path.getsize(DATA)).encode())
        return h.hexdigest()[:12]
    for f in os.listdir(CACHE_DIR):
        if f.endswith("_qa_pairs.json"):
            return f.split("_qa_pairs")[0]
    raise RuntimeError("no data & no cache")

FP = fingerprint()
def cp(name): return os.path.join(CACHE_DIR, f"{FP}_{name}")

# Rebuild the same 200-sample test set gpt_baseline_eval.py used
with open(cp("qa_pairs") + ".json") as f:
    qa_pairs = json.load(f)
n = len(qa_pairs)
test = qa_pairs[int(n * 0.9):]
test_q = [p["q"] for p in test]
test_gt = [p["a"] for p in test]

idxs = sorted(random.sample(range(len(test)), min(SAMPLE_SIZE, len(test))))
sample_q = [test_q[i] for i in idxs]
sample_gt = [test_gt[i] for i in idxs]
N = len(idxs)
print(f"Sample size: {N}")

# Inference
client = AsyncOpenAI()
_sem = asyncio.Semaphore(CONCURRENCY)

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

rate_limiter = RateLimiter(RPM_LIMIT)

async def gen(q):
    await rate_limiter.acquire()
    async with _sem:
        for attempt in range(5):
            try:
                r = await client.chat.completions.create(
                    model=FT_MODEL,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": q},
                    ],
                    max_tokens=500, temperature=0.3,
                )
                return r.choices[0].message.content.strip()
            except Exception as e:
                await asyncio.sleep(min(2 ** attempt, 20))
        return "[ERROR]"

CACHE_FILE = cp("gpt_finetuned") + ".json"

async def run():
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE) as f:
            preds = json.load(f)
        if len(preds) == N:
            print("[CACHE HIT] loading fine-tuned predictions")
            return preds
    print("Generating with fine-tuned model...")
    preds = [None] * N
    pbar = tqdm(total=N, desc="FT")
    async def one(i):
        preds[i] = await gen(sample_q[i])
        pbar.update(1)
    await asyncio.gather(*(one(i) for i in range(N)))
    pbar.close()
    with open(CACHE_FILE, "w") as f:
        json.dump(preds, f)
    return preds

preds = asyncio.run(run())

# ROUGE-L
scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
rouge_scores = [scorer.score(gt, p)["rougeL"].fmeasure
                for p, gt in zip(preds, sample_gt)]
rouge_mean = float(np.mean(rouge_scores))

# Semantic similarity via Qwen
API_KEY_Q = os.environ.get("DASHSCOPE_API_KEY", "")
URL = "https://dashscope.aliyuncs.com/compatible-mode/v1/embeddings"
HDR = {"Authorization": f"Bearer {API_KEY_Q}", "Content-Type": "application/json"}

async def embed(texts):
    BS = 10; DIM = 1024
    nb = (len(texts) + BS - 1) // BS
    embs = np.zeros((len(texts), DIM), dtype=np.float32)
    sem = asyncio.Semaphore(20)
    pbar = tqdm(total=nb, desc="Embed")
    async def do(ac, bi):
        s = bi * BS; e = min(s + BS, len(texts))
        payload = {"model": "text-embedding-v4",
                   "input": [t[:8000] for t in texts[s:e]],
                   "dimensions": DIM, "encoding_format": "float"}
        async with sem:
            for att in range(5):
                try:
                    r = await ac.post(URL, json=payload, headers=HDR, timeout=20.0)
                    if r.status_code == 429:
                        await asyncio.sleep(min(2**att, 10)); continue
                    r.raise_for_status()
                    for item in r.json()["data"]:
                        embs[s + item["index"]] = item["embedding"]
                    pbar.update(1); return
                except: await asyncio.sleep(min(2**att, 10))
            pbar.update(1)
    async with httpx.AsyncClient() as ac:
        await asyncio.gather(*[asyncio.create_task(do(ac, i)) for i in range(nb)])
    pbar.close()
    return embs

all_text = sample_gt + preds
all_e = asyncio.run(embed(all_text))
gt_e = all_e[:N]; pr_e = all_e[N:]
gn = gt_e / (np.linalg.norm(gt_e, axis=1, keepdims=True) + 1e-9)
pn = pr_e / (np.linalg.norm(pr_e, axis=1, keepdims=True) + 1e-9)
sim_mean = float(np.mean(np.sum(gn * pn, axis=1)))

print("\n" + "=" * 60)
print(f"Fine-tuned GPT-4o-mini  (n={N})")
print("=" * 60)
print(f"  ROUGE-L:         {rouge_mean:.4f}")
print(f"  Semantic Sim:    {sim_mean:.4f}")
print("=" * 60)
print("\nTo add G-Eval scores for fine-tuned: edit llm_judge.py METHODS to")
print(f'  "Finetuned": json.load(open("{CACHE_FILE}")),')
print("then rerun `python llm_judge.py`.")

with open("ft_results.json", "w") as f:
    json.dump({"model": FT_MODEL, "n": N,
               "rouge_l": round(rouge_mean, 4),
               "semantic_sim": round(sim_mean, 4)}, f, indent=2)
print("Saved ft_results.json")
