# Baseline Results Summary

Results from `scripts/run_baseline_eval.py`. Raw per-question data for each run is in the corresponding `results_*.csv` file in this folder.

## TAT-QA — Llama 3.1 8B Instruct — Zero-shot — Open-book

- **Config:** `--dataset tatqa --n 274 --model_id meta-llama/Llama-3.1-8B-Instruct` (validation split, full 274 contexts, k_shot=0)
- **Run date:** 2026-11-29
- **Runtime:** ~4h 1m (274 contexts / 1644 questions on AWS g5.2xlarge, 1x A10G)
- **CSV:** `results_tatqa_Llama-3.1-8B-Instruct_k0_openbook.csv`

| Metric | Score |
|---|---|
| Numerical accuracy | 70.79% (635/897) |
| Exact match | 38.55% (288/747) |
| Average F1 | 0.562 |
| Hallucination rate (non-arithmetic only, n=938) | 18.87% (177/938) |

## TAT-QA — Llama 3.1 8B Instruct — Zero-shot — Closed-book (contamination probe)

- **Config:** `--dataset tatqa --n 274 --model_id meta-llama/Llama-3.1-8B-Instruct --no_context`
- **Run date:** 2026-11-29
- **CSV:** `results_tatqa_Llama-3.1-8B-Instruct_k0_closedbook.csv`

| Metric | Score |
|---|---|
| Numerical accuracy | 0.22% (2/898) |
| Exact match | 1.34% (10/746) |
| Average F1 | 0.052 |
| Hallucination rate (non-arithmetic only, n=938) | 73.67% (691/938) |

**Interpretation:** With the table removed, every metric collapses (numerical accuracy 70.79% → 0.22%, hallucination rate 18.87% → 73.67%). The model cannot answer correctly without the source context, which indicates it has **not** memorized TAT-QA's answers — it genuinely depends on the provided table, supporting the validity of the open-book results above as a measure of real reading-comprehension/reasoning rather than memorization.

## Still to run

- TAT-QA few-shot (open-book and closed-book)
- FinanceBench zero-shot and few-shot (open-book and closed-book)
