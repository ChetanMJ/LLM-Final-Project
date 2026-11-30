# LLM-Final-Project

This project investigates whether parameter-efficient fine-tuning and retrieval augmentation provide complementary benefits for financial LLMs by fine-tuning Llama 3 on FinQA and ConvFinQA, augmenting it with retrieval over SEC filings, and evaluating performance on TAT-QA and FinanceBench using exact match, F1 score, numerical reasoning accuracy, and hallucination rate.

A secondary research question: **can a small model with fine-tuning + RAG close the gap to a larger model's baseline performance?** Two framings, in order of priority:
1. **In-family, no extra cost** — fine-tune + RAG a smaller sibling (e.g. Llama 3.2 1B/3B Instruct) and compare against zero-shot Llama 3.1 8B Instruct (no fine-tuning, no RAG). Runs entirely on the existing AWS instance with the same pipeline.
2. **True large-model comparison (stretch goal)** — compare against a much larger model (e.g. Llama 3.1 70B, GPT-4) via a hosted API, since it won't fit on a single A10G. Requires a new API-based `ModelClient` implementation (same interface, no changes elsewhere) and incurs API costs.

- **Base model:** Llama 3.1 8B Instruct (`meta-llama/Llama-3.1-8B-Instruct`)
- **Small model (secondary question):** Llama 3.2 1B/3B Instruct
- **Fine-tuning data:** FinQA, ConvFinQA
- **Retrieval corpus:** SEC filings
- **Evaluation benchmarks:** TAT-QA, FinanceBench
- **Metrics:** Exact Match (EM), F1, numerical reasoning accuracy, hallucination rate

## Compute

AWS `g5.2xlarge` (1x A10G, 24GB VRAM) — fine-tuning uses 4-bit QLoRA to fit an 8B model comfortably.

## Project structure

```
configs/        # training / eval / retrieval config files (yaml)
data/
  raw/          # untouched downloaded datasets (gitignored)
  processed/    # tokenized / cleaned datasets (gitignored)
  sec_filings/  # raw + chunked SEC filing corpus for RAG (gitignored)
notebooks/      # exploration, error analysis
scripts/        # CLI entry points (download, train, eval, build_index)
src/            # importable project code
  data/         # dataset loaders & preprocessing
  finetune/     # PEFT/QLoRA fine-tuning code
  rag/          # retrieval index + retrieval-augmented inference
  eval/         # metrics: EM, F1, numerical accuracy, hallucination rate
reports/        # write-ups, result tables, plots
```

## Roadmap

1. **Environment setup** — provision the AWS instance, install CUDA-enabled PyTorch + dependencies, request Llama 3 access on Hugging Face. ✅ Access granted to [Meta's Llama 3.1 Models & Evals collection](https://huggingface.co/collections/meta-llama/metas-llama-31-models-and-evals) on Hugging Face.
2. **Data acquisition** — download FinQA, ConvFinQA, TAT-QA, FinanceBench, and a sample of SEC filings (EDGAR).
3. **Baseline** — run zero-shot/few-shot Llama 3 on TAT-QA and FinanceBench to get baseline EM/F1/numerical-accuracy/hallucination numbers. Also run zero-shot/few-shot Llama 3 on the FinQA/ConvFinQA *held-out test splits* (`scripts/run_finetune_eval.py`) as a "before fine-tuning" near-distribution baseline, complementing the TAT-QA/FinanceBench transfer baseline above. Since FinQA is a well-known public benchmark, also run a closed-book contamination probe (`--no_context`, FinQA only — its `text` field is the bare question with context withheld) to check whether the base model already memorized FinQA from pretraining, which would inflate the "before" baseline.
4. **PEFT fine-tuning** — QLoRA fine-tune Llama 3 on FinQA + ConvFinQA (train splits only). After fine-tuning, re-run `scripts/run_finetune_eval.py` on the same FinQA/ConvFinQA test splits to measure "after fine-tuning" near-distribution improvement, in addition to the TAT-QA/FinanceBench transfer evaluation in step 6.
5. **Retrieval augmentation** — build a SEC-filing retrieval index (chunk + embed + vector store) and add retrieval-augmented inference on top of (a) the base model and (b) the fine-tuned model.
6. **Evaluation matrix** — evaluate all 4 combinations (base vs fine-tuned) x (no-RAG vs RAG) on TAT-QA and FinanceBench.
7. **Small-vs-large comparison** — repeat fine-tuning + RAG on a smaller model (Llama 3.2 1B/3B) and compare its best configuration against zero-shot Llama 3.1 8B. Stretch goal: add a true large-model reference (e.g. Llama 3.1 70B / GPT-4) via a hosted API.
8. **Analysis & write-up** — compare results to answer the complementarity question and the small-vs-large question; write final report.

## Setup

### AWS `g5.2xlarge` (training)

```bash
bash scripts/setup_env.sh
```

Runs GPU check, creates a venv, installs `requirements.txt`, logs in to Hugging Face, and verifies access to `meta-llama/Llama-3.1-8B-Instruct`.

### Local (Windows, dev only)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
huggingface-cli login
```

## Known metric limitations

- **Hallucination rate** (`hallucination_flag` in `src/eval/metrics.py`) compares the *magnitude* of numbers cited in a prediction against numbers present in the source context, ignoring sign. This avoids false positives from accounting notation (e.g. a cash outflow shown as `(1,577)` in a table vs. a natural-language answer describing it as `"$1,577 million"`), but as a trade-off it will not catch a model that reports the correct magnitude with the wrong direction (e.g. calling a `+500` gain a `-500` loss).
- **Hallucination rate is scoped to lookup-style answers only.** It is NOT computed over TAT-QA `arithmetic` answers or FinanceBench `question_reasoning == "Information extraction"`-excluded (reasoning-based) answers, since a correctly *computed/derived* value (a sum, average, % change) is expected to never appear verbatim in the source context -- only its inputs do. Applying the check there would misleadingly flag correct answers as hallucinated. `scripts/run_baseline_eval.py` reports hallucination rate only over the subset of questions where a grounded answer should be directly quotable from source.
- Multi-value text answers (e.g. a reference answer containing two numbers like `"$14,740 $1,910"`) are not reliably scored by either the numeric or text-based metrics currently.
