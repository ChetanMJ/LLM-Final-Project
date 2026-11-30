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

## FinQA — Llama 3.1 8B Instruct — Zero-shot — Open-book (before fine-tuning)

- **Config:** `--dataset finqa --n 200 --model_id meta-llama/Llama-3.1-8B-Instruct` (test split, k_shot=0)
- **Run date:** 2026-11-29 (clean rerun with fixed metrics + `raw_output` logging)
- **CSV:** `results_finqa_Llama-3.1-8B-Instruct_k0_openbook.csv`

| Metric | Score |
|---|---|
| Numerical accuracy | 61.14% (118/193) |
| Exact match (text-type answers) | 28.57% (2/7) |
| Average F1 (text-type answers) | 0.286 |

This is the "before fine-tuning" near-distribution baseline — FinQA's `train` split will be used for QLoRA fine-tuning, and this held-out `test` split result will be compared against the same eval run on the fine-tuned model.

## FinQA — Llama 3.1 8B Instruct — Zero-shot — Closed-book (contamination probe)

- **Config:** `--dataset finqa --n 200 --model_id meta-llama/Llama-3.1-8B-Instruct --no_context` (test split, k_shot=0)
- **Run date:** 2026-11-29 (clean rerun)
- **CSV:** `results_finqa_Llama-3.1-8B-Instruct_k0_closedbook.csv`

| Metric | Score |
|---|---|
| Numerical accuracy | 1.55% (3/193) |
| Exact match | 0.00% (0/7) |
| Average F1 | 0.000 |

**Interpretation:** Same collapse pattern as TAT-QA (61.14% → 1.55% with context removed). Despite FinQA being a well-known public benchmark that could plausibly have appeared in pretraining data, the model shows no sign of having memorized its answers — it needs the actual context to answer at all. This validates the FinQA open-book baseline above as a genuine measure of reasoning ability, not recall.

## FinQA — Llama 3.1 8B Instruct — Few-shot (k=2) — Open-book (before fine-tuning)

- **Config:** `--dataset finqa --n 200 --k_shot 2 --model_id meta-llama/Llama-3.1-8B-Instruct` (test split)
- **Run date:** 2026-11-29 (clean rerun)
- **CSV:** `results_finqa_Llama-3.1-8B-Instruct_k2_openbook.csv`

| Metric | Score |
|---|---|
| Numerical accuracy | 39.90% (77/193) |
| Exact match | 85.71% (6/7) |
| Average F1 | 0.857 |

**Root cause of the numerical-accuracy regression (confirmed via `raw_output` comparison, not speculation):** Inspected the full raw generations (not just the parsed final answer) for questions that were correct zero-shot but wrong few-shot. In every case inspected, the model computed the **correct** value early in its reasoning, then kept going and talked itself out of it — e.g. computing `-$35 million` correctly, then reasoning *"however, the question asks for the change... we typically express changes as positive values... the change is $35"* (dropped the correct sign); or computing `11.66%` correctly then writing `"Final Answer: 11.66"` (dropped the `%`); or spiraling into repeated self-contradiction ("however the question asks for the portion... but the question asks for the amount...") until truncating before finishing. A plausible trigger, also confirmed from the actual prompt: the few-shot exemplars show **zero reasoning** (just `"Answer:\nFinal Answer: 3.8"`, no explanation), while the model's natural style is to reason step-by-step — this mismatch may be what prompts the model to second-guess its own already-correct reasoning mid-response. This is a real behavioral effect of few-shot prompting interacting with this model's response style, not a scoring artifact — the earlier metrics bugs are unrelated to this regression.

## ConvFinQA — Llama 3.1 8B Instruct — Zero-shot — Open-book (before fine-tuning)

- **Config:** `--dataset convfinqa --n 200 --model_id meta-llama/Llama-3.1-8B-Instruct` (test split, k_shot=0)
- **Run date:** 2026-11-30 (clean rerun, `raw_output` logging confirmed working)
- **CSV:** `results_convfinqa_Llama-3.1-8B-Instruct_k0_openbook.csv`

| Metric | Score |
|---|---|
| Numerical accuracy | 56.00% (112/200) |

No closed-book contamination probe for ConvFinQA — its `input` field bakes context + conversation history + question together with no clean way to withhold just the context (unlike FinQA's separate `text`/`query` fields). A crude approximation (stripping everything but the final question) was considered and rejected: it would conflate "model fails from lacking memorized data" with "model fails from lacking required context", making it methodologically invalid.

## ConvFinQA — Llama 3.1 8B Instruct — Few-shot (k=2) — Open-book (before fine-tuning)

- **Config:** `--dataset convfinqa --n 200 --k_shot 2 --model_id meta-llama/Llama-3.1-8B-Instruct` (test split)
- **Run date:** 2026-11-30 (clean rerun)
- **CSV:** `results_convfinqa_Llama-3.1-8B-Instruct_k2_openbook.csv`

| Metric | Score |
|---|---|
| Numerical accuracy | 44.00% (88/200) |

**Same regression pattern as FinQA, confirmed via `raw_output` comparison on actual flipped questions.** The model correctly computes the right value early in its reasoning, then one of three things corrupts it before the final answer:
1. **Talks itself out of the correct sign** — e.g. computed `-$4 million` correctly, then: *"However, since the question asks for the change, which is a decrease, the negative sign is not necessary"* → flipped to `$4,000,000`.
2. **Drops required formatting** — e.g. computed `-21.05%` correctly both times, but few-shot's final line was `"Final Answer: -21.05"` (no `%`) vs zero-shot's `"Final Answer: -21.05%"`.
3. **Omits the `Final Answer:` line entirely** — one few-shot response correctly stated *"the equipment rents payable as \$93 million for December 31, 2008"* in prose, but never produced the required `Final Answer: <answer>` closing line at all, so the parser's last-line fallback picked up unparseable text.

This reinforces the FinQA finding: the regression is a real behavioral effect of few-shot prompting on this model (the terse, no-reasoning exemplars appear to destabilize the model's own natural step-by-step answering/formatting habits), not a scoring bug.

## Still to run

- TAT-QA few-shot (open-book and closed-book)
- FinanceBench zero-shot and few-shot (open-book and closed-book)
- QLoRA fine-tuning run, then re-run all of the above against the fine-tuned model for before/after comparison
