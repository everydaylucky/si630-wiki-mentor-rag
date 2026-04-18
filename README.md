# Wikipedia Mentor LLM — SI 630 Final Project

Code for the final project of SI 630 (Winter 2026): constructing an
instruction-tuning dataset from Wikipedia mentor–newcomer Talk-Page
conversations, evaluating a set of retrieval and generation baselines,
and fine-tuning GPT-4o-mini on the resulting dataset.

## Setup

```bash
conda create -n wiki_env python=3.11
conda activate wiki_env
pip install -r requirements.txt
```

Create a `.env` with:

```
OPENAI_API_KEY=sk-...
DASHSCOPE_API_KEY=sk-...      # Qwen embedding API (Alibaba DashScope)
WIKI_DATA=/path/to/conversations_cleaned_deduped.jsonl
```

## Data

The raw dataset (`conversations_cleaned_deduped.jsonl`) is not included
in this repo. Each line is a single conversation turn with the fields
`conversation_id`, `turn_index`, `speaker_role`
(`mentee` / `assigned_mentor` / other), `clean_text`, and `timestamp`.
See the accompanying report for collection and preprocessing details.

## Pipeline

Scripts are designed to be run in this order. Each script caches
intermediate artifacts under `cache/` so re-running is cheap.

| # | Script                     | Purpose                                                                                         |
|---|----------------------------|-------------------------------------------------------------------------------------------------|
| 1 | `baseline_eval.py`         | Build Q–A pairs, temporal split, run Random / BM25 / Semantic / Hybrid baselines, compute ROUGE-L and semantic similarity on the full test set. |
| 2 | `gpt_baseline_eval.py`     | Zero-shot / RAG / LLM-rerank with GPT-4o-mini on a 200-question sample.                         |
| 3 | `retrieval_metrics.py`     | Recall@k, MRR, nDCG@k for the four retrievers (pooled-candidate evaluation).                    |
| 4 | `llm_judge.py`             | G-Eval scoring with GPT-4o across 6 rubrics (Coherence, Naturalness, Groundedness, Relevance, Helpfulness, Overall). |
| 5 | `prepare_finetune_data.py` | Build `ft_train.jsonl` / `ft_val.jsonl` for OpenAI fine-tuning (default 1000 / 100 samples).    |
| 6 | `run_finetune.py`          | Upload files, start a GPT-4o-mini fine-tuning job, poll status, save the resulting model id.    |
| 7 | `eval_finetune.py`         | Score the fine-tuned model on the same 200-question sample used by `gpt_baseline_eval.py`.      |
| 8 | `extras.py`                | Hybrid α sweep, oracle top-k ROUGE-L ceiling, length-vs-G-Eval correlation.                     |

## Results

All aggregate numbers used in the paper are in the `*_results.json`
files at the repo root. See the report (PDF) for tables and
discussion.

## Citation / Acknowledgements

See the report for a full list of works we build on and the Wikipedia
editors we interviewed.
