#!/usr/bin/env python3
"""
Prepare OpenAI fine-tuning JSONL from cached QA pairs.
  - Train: random 1000 from the 16,418 temporal-train pairs
  - Val:   random 100 from the 2,052 temporal-val pairs (for OpenAI early stopping)
  - Test is untouched (same 200 sample as other baselines, evaluated in eval_finetune.py)

Output:
  ft_train.jsonl, ft_val.jsonl
"""
import json, os, random, hashlib, tiktoken
from datetime import datetime

CACHE_DIR = "cache"
DATA = os.environ.get("WIKI_DATA", "data/conversations_cleaned_deduped.jsonl")
SEED = 42
random.seed(SEED)

N_TRAIN = 1000
N_VAL = 100

SYSTEM_PROMPT = (
    "You are a helpful Wikipedia mentor assistant. You help newcomer editors "
    "with questions about Wikipedia editing procedures, policies, and tools. "
    "Be specific, reference relevant Wikipedia policies (e.g., WP:NOTABILITY, WP:RS) "
    "when appropriate, and use a supportive tone."
)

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

with open(os.path.join(CACHE_DIR, f"{FP}_qa_pairs.json")) as f:
    qa_pairs = json.load(f)

n = len(qa_pairs)
train = qa_pairs[: int(n * 0.8)]
val = qa_pairs[int(n * 0.8): int(n * 0.9)]
print(f"Available: {len(train)} train, {len(val)} val")

ft_train = random.sample(train, N_TRAIN)
ft_val = random.sample(val, N_VAL)

def to_example(p):
    return {"messages": [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": p["q"]},
        {"role": "assistant", "content": p["a"]},
    ]}

with open("ft_train.jsonl", "w") as f:
    for p in ft_train:
        f.write(json.dumps(to_example(p)) + "\n")
with open("ft_val.jsonl", "w") as f:
    for p in ft_val:
        f.write(json.dumps(to_example(p)) + "\n")

# Token estimate
enc = tiktoken.get_encoding("o200k_base")  # 4o-mini tokenizer
def count_tokens(ex):
    return sum(len(enc.encode(m["content"])) for m in ex["messages"])

train_tokens = sum(count_tokens(to_example(p)) for p in ft_train)
val_tokens = sum(count_tokens(to_example(p)) for p in ft_val)
print(f"\nft_train.jsonl: {N_TRAIN} examples, ~{train_tokens:,} tokens")
print(f"ft_val.jsonl:   {N_VAL} examples, ~{val_tokens:,} tokens")

# Cost estimate: gpt-4o-mini fine-tuning = $3/1M training tokens, default 3 epochs
epochs = 3
cost = train_tokens * epochs / 1_000_000 * 3.0
print(f"\nEstimated cost ({epochs} epochs × $3/M): ${cost:.2f}")
print("Ready. Next: python run_finetune.py")
