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

## Metric fix: percentage-as-decimal scoring bug (2026-11-29)

While reviewing the FinQA baseline below, found that `numerical_accuracy` (in `src/eval/metrics.py`) was scoring many correct answers as wrong. FinQA stores percentage answers as a decimal fraction (e.g. `0.07667` meaning 7.667%), but the model naturally answers with a `"%"` string (e.g. `"7.66%"`). `extract_number` stripped the `%` sign but never divided by 100, so `"7.66%"` was compared directly against `0.07667` and failed, even though they represent the same value.

**Fix:** `numerical_accuracy` now additionally accepts a match after dividing the extracted number by 100 whenever the prediction string contains `%`. This is purely additive (can only convert a previously-missed match into a correct one), so it cannot change any already-correct scoring on TAT-QA/FinanceBench. Rescoring the FinQA baseline below with the fix raised numerical accuracy from 13.47% to **61.14%** — the bug was responsible for most of the apparent "failures."

## FinQA — Llama 3.1 8B Instruct — Zero-shot — Open-book (before fine-tuning)

- **Config:** `--dataset finqa --n 200 --model_id meta-llama/Llama-3.1-8B-Instruct` (test split, k_shot=0)
- **Run date:** 2026-11-29
- **CSV:** `results_finqa_Llama-3.1-8B-Instruct_k0.csv`

| Metric | Score |
|---|---|
| Numerical accuracy (rescored w/ % fix) | 61.14% (118/193) |
| Exact match (text-type answers) | 28.57% (2/7) |
| Average F1 (text-type answers) | 0.286 |

This is the "before fine-tuning" near-distribution baseline — FinQA's `train` split will be used for QLoRA fine-tuning, and this held-out `test` split result will be compared against the same eval run on the fine-tuned model.

## FinQA — Llama 3.1 8B Instruct — Zero-shot — Closed-book (contamination probe)

- **Config:** `--dataset finqa --n 200 --model_id meta-llama/Llama-3.1-8B-Instruct --no_context` (test split, k_shot=0)
- **Run date:** 2026-11-29
- **CSV:** `results_finqa_Llama-3.1-8B-Instruct_k0_closedbook.csv`

| Metric | Score |
|---|---|
| Numerical accuracy | 0.00% (0/193) |
| Exact match | 0.00% (0/7) |
| Average F1 | 0.000 |

**Interpretation:** Same collapse pattern as TAT-QA (61.14% → 0.00% with context removed). Despite FinQA being a well-known public benchmark that could plausibly have appeared in pretraining data, the model shows no sign of having memorized its answers — it needs the actual context to answer at all. This validates the FinQA open-book baseline above as a genuine measure of reasoning ability, not recall.

## Still to run

- FinQA few-shot
- ConvFinQA zero-shot and few-shot (open-book only — no closed-book variant possible, context+question are baked together in `input`)
- TAT-QA few-shot (open-book and closed-book)
- FinanceBench zero-shot and few-shot (open-book and closed-book)
- QLoRA fine-tuning run, then re-run all of the above against the fine-tuned model for before/after comparison
