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

## QLoRA Fine-tuning Run

- **Config:** Full combined train split (FinQA 6251 + ConvFinQA 11104 = 17,355 rows), 2 epochs, `per_device_train_batch_size=8`, `gradient_accumulation_steps=2` (effective batch size 16), `learning_rate=2e-4`, 4-bit NF4 quantization (`build_quantization_config()`), LoRA `r=16, alpha=32` on `q/k/v/o_proj` (`build_lora_config()`)
- **Run date:** 2026-11-30
- **Runtime:** 45,030s (~12.5h) on AWS g5.2xlarge, 1x A10G — 2170 total optimizer steps
- **Final train_loss:** 0.6311 (average over the run); loss trended from ~1.9 early on down to ~0.3-0.4 by the end — smooth, healthy monotonic decline, no divergence (see `reports/qlora_training_loss.png`)
- **Adapter saved to:** `outputs/qlora-llama3.1-8b-finqa/` (only ~27MB — just the LoRA `lora_A`/`lora_B` matrices, not a full model copy)

## FinQA — Llama 3.1 8B Instruct + QLoRA adapter — Zero-shot — Open-book (before vs. after fine-tuning)

- **Config:** `--dataset finqa --n 200 --model_id meta-llama/Llama-3.1-8B-Instruct --adapter_path outputs/qlora-llama3.1-8b-finqa`
- **Run date:** 2026-11-30
- **CSV:** `results_finqa_Llama-3.1-8B-Instruct_k0_openbook_finetuned.csv`

| Metric | Before (base) | After (fine-tuned) |
|---|---|---|
| Numerical accuracy | 61.14% (118/193) | 42.49% (82/193) |
| Exact match (text-type) | 28.57% (2/7) | 71.43% (5/7) |
| Average F1 (text-type) | 0.286 | 0.714 |

## FinQA — Llama 3.1 8B Instruct + QLoRA adapter — Few-shot (k=2) — Open-book (before vs. after fine-tuning)

- **Config:** `--dataset finqa --n 200 --k_shot 2 --model_id meta-llama/Llama-3.1-8B-Instruct --adapter_path outputs/qlora-llama3.1-8b-finqa`
- **Run date:** 2026-11-30
- **CSV:** `results_finqa_Llama-3.1-8B-Instruct_k2_openbook_finetuned.csv`

| Metric | Before (base) | After (fine-tuned) |
|---|---|---|
| Numerical accuracy | 39.90% (77/193) | 35.23% (68/193) |
| Exact match (text-type) | 85.71% (6/7) | 57.14% (4/7) |
| Average F1 (text-type) | 0.857 | 0.571 |

### Key findings from fine-tuning (confirmed via `raw_output` inspection, not speculation)

1. **Fine-tuning taught the model to stop reasoning — a real, double-edged behavioral change.** Average raw generation length dropped from **509 characters (before) to just 10 characters (after)**, a 98.1% reduction. Before fine-tuning, every response showed step-by-step arithmetic (e.g. `"($301 million / $2,575 million) * 100 = 11.68%"`) before a final answer. After fine-tuning, the model outputs **only a bare number**, directly mimicking FinQA's training format (`format_finqa_example` maps `query → raw answer`, with zero intermediate reasoning shown — that's literally how the dataset itself is structured).

2. **This hurt numerical/arithmetic accuracy** (61.14%→42.49% zero-shot, 39.90%→35.23% few-shot). This matches a well-documented effect in LLM research: chain-of-thought reasoning improves arithmetic accuracy, and training the model to skip straight to an answer removes that benefit, even on data from the same distribution it was fine-tuned on. Near-miss errors are common post-fine-tuning (e.g. `0.09573` vs ref `0.09864`) — the model is still "in the right neighborhood" but lacks the self-correction that showing work provides. Sign-flip errors (e.g. `-94.0` vs ref `94.0`) also persist.

3. **This substantially helped text/categorical answers in the zero-shot case** (exact match 28.57%→71.43%, F1 0.286→0.714) — likely because yes/no and short categorical answers don't benefit from reasoning the same way, and the model's new terse, direct-answer style maps cleanly onto exact-match scoring. Note this reversed in the few-shot case (85.71%→57.14%) — the regression mechanism documented above interacts with this too, and isn't yet disentangled from the fine-tuning effect for few-shot specifically.

4. **Inference efficiency improved dramatically as a side effect.** Generating ~10 characters instead of ~509 means far fewer tokens per response, directly reducing inference latency/cost — a practical deployment benefit, even though it's the same root cause (loss of CoT) that hurt numerical accuracy. This is a real trade-off worth highlighting in the final report: QLoRA fine-tuning (with this training data format) buys speed and improves non-arithmetic answer accuracy, at the cost of arithmetic reasoning accuracy — **on FinQA specifically**. See the ConvFinQA results below, where this same behavioral shift has the *opposite* effect on numerical accuracy.

## ConvFinQA — Llama 3.1 8B Instruct + QLoRA adapter — Zero-shot — Open-book (before vs. after fine-tuning)

- **Config:** `--dataset convfinqa --n 200 --model_id meta-llama/Llama-3.1-8B-Instruct --adapter_path outputs/qlora-llama3.1-8b-finqa`
- **Run date:** 2026-11-30
- **CSV:** `results_convfinqa_Llama-3.1-8B-Instruct_k0_openbook_finetuned.csv`

| Metric | Before (base) | After (fine-tuned) |
|---|---|---|
| Numerical accuracy | 56.00% (112/200) | **73.50% (147/200)** |

## ConvFinQA — Llama 3.1 8B Instruct + QLoRA adapter — Few-shot (k=2) — Open-book (before vs. after fine-tuning)

- **Config:** `--dataset convfinqa --n 200 --k_shot 2 --model_id meta-llama/Llama-3.1-8B-Instruct --adapter_path outputs/qlora-llama3.1-8b-finqa`
- **Run date:** 2026-11-30
- **CSV:** `results_convfinqa_Llama-3.1-8B-Instruct_k2_openbook_finetuned.csv`

| Metric | Before (base) | After (fine-tuned) |
|---|---|---|
| Numerical accuracy | 44.00% (88/200) | **72.00% (144/200)** |

### Key finding: fine-tuning's effect on numerical accuracy is task-dependent (confirmed via `raw_output` inspection)

Unlike FinQA, **ConvFinQA's numerical accuracy substantially *improved* after fine-tuning** (56.00%→73.50% zero-shot, 44.00%→72.00% few-shot) — the opposite direction from FinQA, despite the exact same behavioral shift (average raw output length dropped from 437→6 characters, same loss of visible reasoning). Inspecting the bare post-fine-tuning outputs shows they are now **mostly exactly correct** (e.g. `60.94` vs ref `60.94`, `25.14` vs ref `25.14`, `-4.0` vs ref `-4.0`), not just "close."

**Plausible explanation**: ConvFinQA's conversational format means many of its questions are simple follow-ups referencing values already computed or stated earlier in the same conversation (visible in the `input` field's baked-in history) — closer to **retrieval/extraction** than the from-scratch multi-step arithmetic FinQA's single-shot questions often require. Direct, terse answering may suit that retrieval-style task well, while it removes a genuine reasoning aid FinQA's harder computations benefit from. This suggests QLoRA fine-tuning's net effect on numerical reasoning **depends on the underlying task structure**, not just the training data format — a nuanced, genuine finding for the project's "complementarity" research question, not a single uniform "fine-tuning helps/hurts" story.

## TAT-QA — Llama 3.1 8B Instruct — Few-shot (k=2) — Open-book (before fine-tuning)

- **Config:** `--dataset tatqa --n 274 --k_shot 2 --model_id meta-llama/Llama-3.1-8B-Instruct` (validation split)
- **Run date:** 2026-12-01
- **CSV:** `results_tatqa_Llama-3.1-8B-Instruct_k2_openbook.csv`

| Metric | Zero-shot | Few-shot (k=2) |
|---|---|---|
| Numerical accuracy | 70.79% (635/897) | 69.27% (629/908) |
| Exact match | 38.55% (288/747) | 53.40% (393/736) |
| Average F1 | 0.562 | 0.710 |
| Hallucination rate (non-arithmetic only) | 18.87% (177/938) | 14.29% (134/938) |

**Notably, TAT-QA few-shot does NOT show the catastrophic self-correction regression seen in FinQA/ConvFinQA.** Numerical accuracy is roughly flat (70.79%→69.27%), while exact match and hallucination rate both *improved* with few-shot exemplars. This suggests the FinQA/ConvFinQA few-shot regression is not a universal property of this model's few-shot behavior, but specific to how those particular terse, no-reasoning exemplars interacted with FinQA/ConvFinQA's prompt style — worth noting as a boundary condition on that earlier finding.

## FinanceBench — Llama 3.1 8B Instruct — Zero-shot (before fine-tuning)

- **Config:** `--dataset financebench --n 150 --model_id meta-llama/Llama-3.1-8B-Instruct` (train split, only split available)
- **Run date:** 2026-12-01
- **CSVs:** `results_financebench_Llama-3.1-8B-Instruct_k0_openbook.csv`, `results_financebench_Llama-3.1-8B-Instruct_k0_closedbook.csv`

| Metric | Open-book | Closed-book (contamination probe) |
|---|---|---|
| Numerical accuracy | 9.33% (14/150) | 0.67% (1/150) |
| Hallucination rate (extraction-only, n=31) | 32.26% (10/31) | 64.52% (20/31) |

**Interpretation:** FinanceBench is substantially harder than TAT-QA/FinQA/ConvFinQA for this model even open-book (9.33% vs. 56-71% elsewhere) — consistent with FinanceBench's harder multi-step SEC-filing calculations requiring precise line-item extraction across full filing excerpts. The closed-book collapse (9.33%→0.67%, hallucination rate roughly doubling) confirms no memorization, same pattern as TAT-QA/FinQA.

## FinanceBench — Llama 3.1 8B Instruct — Few-shot (k=2) (before fine-tuning)

- **Config:** `--dataset financebench --n 148 --k_shot 2 --model_id meta-llama/Llama-3.1-8B-Instruct` (n=148, not 150, to avoid exemplar/eval-row overlap — see `build_financebench_exemplars` docstring)
- **Run date:** 2026-12-01
- **CSVs:** `results_financebench_Llama-3.1-8B-Instruct_k2_openbook.csv`, `results_financebench_Llama-3.1-8B-Instruct_k2_closedbook.csv`

| Metric | Open-book | Closed-book |
|---|---|---|
| Numerical accuracy | 7.43% (11/148) | 0.00% (0/148) |
| Hallucination rate (extraction-only, n=31) | 38.71% (12/31) | 29.03% (9/31) |

Numerical accuracy is slightly lower with few-shot (9.33%→7.43%), a small-scale echo of the FinQA/ConvFinQA few-shot pattern, though FinanceBench's overall low scores and small sample (150 rows) make this less conclusive than the FinQA finding.

## Note on scope: TAT-QA few-shot closed-book was NOT run

Originally included in the batch plan, then deliberately cancelled partway through (~3h elapsed, ~150/1644 questions done, closed-book running ~10x slower per-question than open-book since the model doesn't converge on a confident answer without context). On reflection this run was unnecessary to begin with: contamination is a fixed property of pretraining exposure, not prompting style — the zero-shot closed-book result already definitively establishes TAT-QA was not memorized, so a few-shot closed-book re-check would not have revealed anything new.

## MAJOR FINDING: QLoRA fine-tuning catastrophically fails to transfer to out-of-distribution datasets (TAT-QA, FinanceBench)

- **Configs:** Same as the base-model TAT-QA/FinanceBench runs above, but with `--adapter_path outputs/qlora-llama3.1-8b-finqa` (fine-tuned model)
- **Run date:** 2026-12-01
- **CSVs:** `results_tatqa_Llama-3.1-8B-Instruct_k0_openbook_finetuned.csv`, `results_tatqa_Llama-3.1-8B-Instruct_k2_openbook_finetuned.csv`, `results_financebench_Llama-3.1-8B-Instruct_k0_openbook_finetuned.csv`, `results_financebench_Llama-3.1-8B-Instruct_k2_openbook_finetuned.csv`

| Dataset | Metric | Before (base) | After (fine-tuned) |
|---|---|---|---|
| TAT-QA zero-shot | Numerical accuracy | 70.79% (635/897) | **21.89% (155/708)** |
| TAT-QA zero-shot | Exact match | 38.55% (288/747) | **21.05% (197/936)** |
| TAT-QA few-shot | Numerical accuracy | 69.27% (629/908) | **19.86% (141/710)** |
| TAT-QA few-shot | Exact match | 53.40% (393/736) | **24.95% (233/934)** |
| FinanceBench zero-shot | Numerical accuracy | 9.33% (14/150) | **0.00% (0/150)** |
| FinanceBench few-shot | Numerical accuracy | 7.43% (11/148) | **0.00% (0/148)** |

**Root cause (confirmed via `raw_output` inspection — not speculation): the fine-tuned model's response is overwhelmingly a completely empty string on both TAT-QA and FinanceBench.** This is a more severe failure mode than the FinQA/ConvFinQA "bare terse number" behavior documented earlier — on out-of-distribution prompts, the model often generates nothing at all, rather than a short-but-wrong answer.

**Interpretation:** This is unlike the FinQA/ConvFinQA results, which showed a nuanced *content-level* trade-off (losing chain-of-thought reasoning, helping or hurting depending on task structure). Here, the failure looks structural: `format_finqa_example`/`format_convfinqa_example` (the training data formatters) build training examples directly from FinQA/ConvFinQA's own pre-built instruction phrasing and context formatting, with zero reasoning shown. Fine-tuning on ~17,355 examples that are *uniformly* structured this way appears to have overfit the model not just to a terse *answer style*, but to the FinQA/ConvFinQA *prompt structure/phrasing* itself. When given a different prompt template (`format_tatqa_prompt`/`format_financebench_prompt` — different instruction wording, table/evidence formatting, "You are a financial analyst assistant..." framing never seen during training), the model frequently fails to produce any output at all, rather than falling back to its original (pre-fine-tuning) reasoning behavior.

**Why this matters for the project's core research question:** this is strong evidence that **narrow, single-format QLoRA fine-tuning can severely damage general-purpose capability on tasks/prompt-formats outside the fine-tuning distribution**, even when the underlying domain (financial QA) is the same. This is a meaningful argument in favor of RAG as a complementary (or alternative) approach: RAG augments the *input* without altering the model's weights/behavior at all, so it carries no risk of this kind of generalization collapse. It also suggests that a more robust fine-tuning recipe (e.g., training on a greater diversity of prompt formats/instruction styles, or preserving some reasoning-style examples) would likely be necessary before QLoRA fine-tuning could be deployed without this kind of regression on other real-world query formats.

## Still to run

- RAG retrieval pipeline (SEC filing index + retrieval-augmented inference)
- Full evaluation matrix: base vs. fine-tuned × no-RAG vs. RAG

## Experiment: can the fine-tuned model still be prompted into chain-of-thought?

- **Script:** `scripts/test_cot_forcing.py` — tested 5 real FinQA test questions against the fine-tuned model with two prompts: (1) the normal eval prompt, and (2) a forceful prompt explicitly requiring visible step-by-step reasoning ("You MUST show your complete step-by-step calculation... Do NOT respond with just a bare number -- that is not acceptable").
- **Result: No.** Both prompts produced nearly identical bare-number outputs (e.g. `'0.09573'` vs `'0.09568'` for the same question — a tiny difference attributable to normal decoding variance from different prompt tokens, not genuine reasoning). The model completely ignored the explicit instruction to show its work.
- **Interpretation:** The QLoRA adapter's learned bias toward terse, bare-answer responses is strong enough to override an explicit, directly-contradicting prompt instruction. This is plausible given the training data: every one of the ~17,355 training examples uniformly demonstrated a bare-answer response with zero counter-examples showing reasoning — creating a very entrenched behavioral pattern that isn't just a stylistic preference, but appears to dominate instruction-following for this specific response-format decision. This suggests recovering chain-of-thought behavior after this kind of fine-tuning would likely require retraining with a mixed dataset (some examples showing reasoning, some bare answers) rather than prompting alone.
