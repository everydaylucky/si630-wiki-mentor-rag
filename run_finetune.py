#!/usr/bin/env python3
"""
Upload ft_train.jsonl and ft_val.jsonl to OpenAI, start a fine-tuning job
on gpt-4o-mini, and poll status. Saves the job info to finetune_job.json.

Run prepare_finetune_data.py first.
"""
import os, time, json
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()

BASE_MODEL = "gpt-4o-mini-2024-07-18"
JOB_FILE = "finetune_job.json"

# Upload files
print("Uploading ft_train.jsonl ...")
with open("ft_train.jsonl", "rb") as f:
    train_file = client.files.create(file=f, purpose="fine-tune")
print(f"  train file id: {train_file.id}")

print("Uploading ft_val.jsonl ...")
with open("ft_val.jsonl", "rb") as f:
    val_file = client.files.create(file=f, purpose="fine-tune")
print(f"  val file id:   {val_file.id}")

# Create job
print(f"\nCreating fine-tuning job on {BASE_MODEL} (auto hyperparameters)...")
job = client.fine_tuning.jobs.create(
    training_file=train_file.id,
    validation_file=val_file.id,
    model=BASE_MODEL,
)
print(f"  job id: {job.id}")

with open(JOB_FILE, "w") as f:
    json.dump({
        "job_id": job.id,
        "train_file_id": train_file.id,
        "val_file_id": val_file.id,
        "base_model": BASE_MODEL,
    }, f, indent=2)
print(f"  saved to {JOB_FILE}")

# Poll status
print("\nPolling job status (Ctrl-C to stop; job keeps running on OpenAI)...")
last_status = None
while True:
    j = client.fine_tuning.jobs.retrieve(job.id)
    if j.status != last_status:
        print(f"[{time.strftime('%H:%M:%S')}] status: {j.status}")
        last_status = j.status
    if j.status in ("succeeded", "failed", "cancelled"):
        break
    time.sleep(30)

if j.status == "succeeded":
    print(f"\n✓ Fine-tuned model: {j.fine_tuned_model}")
    with open(JOB_FILE) as f:
        d = json.load(f)
    d["fine_tuned_model"] = j.fine_tuned_model
    with open(JOB_FILE, "w") as f:
        json.dump(d, f, indent=2)
    print(f"  saved to {JOB_FILE}")
    print("\nNext: python eval_finetune.py")
else:
    print(f"\n✗ Job ended with status: {j.status}")
    if getattr(j, "error", None):
        print(j.error)
