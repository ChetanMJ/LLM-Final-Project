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

While reviewing an early FinQA baseline run, found that `numerical_accuracy` (in `src/eval/metrics.py`) was scoring many correct answers as wrong. FinQA stores percentage answers as a decimal fraction (e.g. `0.07667` meaning 7.667%), but the model naturally answers with a `"%"` string (e.g. `"7.66%"`). `extract_number` stripped the `%` sign but never divided by 100, so `"7.66%"` was compared directly against `0.07667` and failed, even though they represent the same value.

**Fix:** `numerical_accuracy` now additionally accepts a match after dividing the extracted number by 100 whenever the prediction string contains `%`. This is purely additive (can only convert a previously-missed match into a correct one), so it cannot change any already-correct scoring. Confirmed this bug does NOT affect TAT-QA (stores percentages as percentage-scale numbers, e.g. `87.04` meaning 87.04%) or FinanceBench (embeds `%` directly in the answer text, e.g. `"65.4%"`) — only FinQA/ConvFinQA use the decimal-fraction convention that triggers this bug.

## Metric fix #2: sign-mismatch caveat (not fixed, documented)

Also spotted cases like `pred='-124.0' ref='124.0'` scored as wrong — the model and reference disagree only on sign, not magnitude (an accounting positive/negative convention ambiguity, similar to the trade-off already documented for `hallucination_flag`). Unlike the percentage bug, this is **not** purely a formatting equivalence — a sign flip can be a genuinely different (wrong) answer in finance (e.g. "increased by 124" vs "decreased by 124"). We deliberately did **not** patch `numerical_accuracy` to ignore sign, to avoid masking real sign-direction errors. This is a known scoring caveat, not a bug.

## FinQA / ConvFinQA baselines (before fine-tuning)

Previous runs here were discarded and are being rerun cleanly with the fixed metrics code and with full raw model output now also logged per-row (not just the parsed final answer), to support debugging without needing to rerun. Results will be added here once the clean batch completes:

- FinQA zero-shot (open-book)
- FinQA zero-shot (closed-book, contamination probe)
- FinQA few-shot (k=2)
- ConvFinQA zero-shot
- ConvFinQA few-shot (k=2)

## Still to run

- TAT-QA few-shot (open-book and closed-book)
- FinanceBench zero-shot and few-shot (open-book and closed-book)
- QLoRA fine-tuning run, then re-run all of the above against the fine-tuned model for before/after comparison
