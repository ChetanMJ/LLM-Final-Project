"""Evaluation metrics: Exact Match, F1, numerical accuracy, hallucination rate.

These operate on model output strings (after extracting the "Final Answer:
..." line from your prompt template's output) vs. the dataset's ground truth.

IMPORTANT split in how to score, based on what we saw exploring TAT-QA:
  - `span` / `multi-span` answers (text excerpts) -> use exact_match / f1_score
  - `arithmetic` answers, and most FinanceBench answers (numbers, possibly
    with $ / commas / scale) -> use numerical_accuracy instead, since text EM
    is too strict for numbers (e.g. "$1,577.00" vs "1577" vs "1577.0" are all
    the same value but very different strings).
"""
import re
import string
from collections import Counter


def normalize_text(text: str) -> str:
    """Lowercase, strip punctuation/articles/extra whitespace (SQuAD-style).

    NOTE: this strips ALL punctuation, including '.' and ',' -- fine for
    text-span answers, but it means "1,577.00" becomes "157700" (not a valid
    number anymore). That's why numeric answers must NOT be scored with this;
    use numerical_accuracy() for those instead.
    """
    text = text.lower()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = "".join(ch for ch in text if ch not in string.punctuation)
    return " ".join(text.split())


def exact_match(prediction: str, reference: str) -> bool:
    """TODO: return True if normalize_text(prediction) == normalize_text(reference)."""
    return normalize_text(prediction) == normalize_text(reference)


def f1_score(prediction: str, reference: str) -> float:
    """Token-level F1 between prediction and reference (SQuAD-style).

    TODO, in order:
      1. normalize_text() both strings, then .split() into token lists.
      2. Count overlapping tokens: Counter(pred_tokens) & Counter(ref_tokens)
         (the `&` operator on Counters gives per-element min counts, i.e. a
         multiset intersection) -- sum the resulting counts to get total overlap.
      3. Handle the edge case: if either token list is empty, return 1.0 if
         they're BOTH empty, else 0.0.
      4. precision = overlap / len(pred_tokens); recall = overlap / len(ref_tokens)
      5. if precision + recall == 0: return 0.0
         else: return 2 * precision * recall / (precision + recall)
    """
    pred_tokens = normalize_text(prediction).split()
    ref_tokens = normalize_text(reference).split()

    if not pred_tokens or not ref_tokens:
        return 1.0 if pred_tokens == ref_tokens else 0.0

    overlap = sum((Counter(pred_tokens) & Counter(ref_tokens)).values())
    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)

    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def extract_number(text: str) -> float | None:
    """TODO: find the first number in `text` using a regex, and return it as
    a float, handling:
      - commas as thousands separators, e.g. "1,577" -> 1577
      - a leading '$' or trailing '%'
      - parentheses meaning negative in accounting notation, e.g. "(1,577)" -> -1577
    Return None if no number is found.
    Hint regex: r"\\(?-?\\$?[\\d,]+\\.?\\d*\\)?"
    """
    match = re.search(r"\(?-?\$?[\d,]+\.?\d*\)?%?", text)
    if not match:
        return None

    token = match.group()
    is_negative = token.startswith("(") and ")" in token

    cleaned = token.replace("(", "").replace(")", "").replace("$", "").replace(",", "").replace("%", "")
    if not cleaned or cleaned == "-":
        return None

    value = float(cleaned)
    return -abs(value) if is_negative else value


def numerical_accuracy(prediction: str, reference: float, tolerance: float = 0.01) -> bool:
    """Compare prediction to reference within a RELATIVE tolerance, with one
    extra wrinkle: some datasets (e.g. FinQA) store percentage answers as a
    decimal fraction (0.07667 meaning 7.667%), while models naturally answer
    with a "%" string (e.g. "7.66%"). extract_number() strips the "%" but
    does NOT divide by 100, so "7.66%" extracts as 7.66, not 0.0766 -- a
    direct comparison against a decimal-fraction reference would wrongly
    fail. To handle both conventions safely (without knowing which one a
    given dataset uses), if the prediction contains "%", we additionally
    accept a match after dividing by 100 -- this is purely additive (it can
    only convert a previously-missed match into a correct one, never the
    reverse), so it cannot break datasets/answers using the other convention.
    """
    number = extract_number(prediction)
    if number is None:
        return False

    def _within_tolerance(value: float) -> bool:
        if reference == 0:
            return abs(value) <= tolerance
        return abs(value - reference) <= tolerance * abs(reference)

    if _within_tolerance(number):
        return True

    if "%" in prediction:
        return _within_tolerance(number / 100)

    return False


def hallucination_flag(prediction: str, context: str) -> bool:
    """Rough proxy for hallucination: True if `prediction` cites a number that
    never appears anywhere in `context`. A grounded answer should only use
    numbers that were actually present in the source table/evidence.

    TODO:
      1. Use re.findall with a number-matching regex (similar to extract_number
         but findall, not just the first match) to pull ALL numbers out of
         both `prediction` and `context`.
      2. Normalize each extracted number the same way (strip $, commas, parens)
         so formatting differences don't cause false positives.
      3. Return True if any number in prediction's numbers is NOT present in
         context's numbers (within a small tolerance), else False.

    NOTE: this only catches "invented numbers not grounded in context" -- it
    is an approximation, not true hallucination detection (it won't catch
    wrong reasoning that reuses real numbers, or purely textual claims).
    """
    pattern = r"\(?-?\$?[\d,]+\.?\d*\)?%?"

    def extract_all(text: str) -> set[float]:
        numbers = set()
        for token in re.findall(pattern, text):
            is_negative = token.startswith("(") and ")" in token
            cleaned = token.replace("(", "").replace(")", "").replace("$", "").replace(",", "").replace("%", "")
            if not cleaned or cleaned == "-":
                continue
            value = float(cleaned)
            numbers.add(-abs(value) if is_negative else value)
        return numbers

    pred_numbers = extract_all(prediction)
    context_numbers = extract_all(context)

    # Compare magnitudes, not signed values: accounting notation shows cash
    # outflows as negative/parenthesized e.g. "(1,577)", but a natural-language
    # answer describing that same fact ("capital expenditure of $1,577
    # million") states it as a positive magnitude. See README known-limitations
    # note for the trade-off this introduces (misses sign-flip errors).
    context_magnitudes = {abs(ctx_num) for ctx_num in context_numbers}

    for num in pred_numbers:
        if not any(abs(abs(num) - ctx_mag) <= 1e-6 for ctx_mag in context_magnitudes):
            return True
    return False


def aggregate_scores(rows: list[dict]) -> dict:
    """THE canonical way to turn a batch of per-question results into summary
    metrics. Used both live (immediately after an eval run finishes) and
    later (recomputed from a saved results CSV, e.g. after a metrics bug fix)
    -- there is intentionally only one implementation of this logic, so the
    numbers can never drift between "live" and "recomputed later".

    Each row is a dict with at least: "prediction", "reference", "answer_type"
    ("arithmetic" -> scored with numerical_accuracy; anything else non-empty
    -> scored with exact_match/f1_score). Rows with a missing/unparseable
    reference number for "arithmetic" are skipped (not counted either way).

    Returns a dict: {"numeric_total", "numeric_correct", "numeric_accuracy",
    "text_total", "em_correct", "exact_match", "avg_f1"}. A key's "*_total"
    is 0 if no rows of that type were present (its average keys are omitted).
    """
    numeric_total = numeric_correct = 0
    text_total = em_correct = 0
    f1_sum = 0.0

    for row in rows:
        reference = row.get("reference", "")
        prediction = row.get("prediction", "")
        answer_type = row.get("answer_type", "")

        if answer_type == "arithmetic":
            reference_number = extract_number(reference)
            if reference_number is None:
                continue
            numeric_total += 1
            numeric_correct += int(numerical_accuracy(prediction, reference_number))
        elif answer_type:
            text_total += 1
            em_correct += int(exact_match(prediction, reference))
            f1_sum += f1_score(prediction, reference)

    result = {
        "numeric_total": numeric_total,
        "numeric_correct": numeric_correct,
        "text_total": text_total,
        "em_correct": em_correct,
    }
    if numeric_total:
        result["numeric_accuracy"] = numeric_correct / numeric_total
    if text_total:
        result["exact_match"] = em_correct / text_total
        result["avg_f1"] = f1_sum / text_total
    return result


if __name__ == "__main__":
    # Try these and reason about WHY each metric gives the result it does --
    # that's more valuable here than memorizing expected outputs.
    print("exact_match:", exact_match("In 2019, 2018", "2019, 2018"))
    print("f1_score:", f1_score("the net income was 703 million", "net income 703 million"))
    print("numerical_accuracy:", numerical_accuracy("The answer is $1,577.00 million", 1577.0))
    print("hallucination_flag:", hallucination_flag("The capex was 9999 million", "capex was 1577 million in 2018"))
