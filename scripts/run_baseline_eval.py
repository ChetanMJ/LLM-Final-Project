"""Baseline eval runner: ties together prompting + model client + metrics.

This is the final piece of our curriculum -- loops over real TAT-QA /
FinanceBench examples, builds a prompt, calls the model, parses its answer,
and scores it.

Run:
    python scripts/run_baseline_eval.py --dataset tatqa --n 5
    python scripts/run_baseline_eval.py --dataset financebench --n 5
    python scripts/run_baseline_eval.py --dataset tatqa --n 5 --no_context   # contamination probe
"""
import argparse
import re

from datasets import load_dataset

from src.eval.metrics import exact_match, f1_score, numerical_accuracy
from src.models.hf_chat_client import HFChatModelClient
from src.prompting.templates import format_financebench_prompt, format_tatqa_prompt

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"  # swap to meta-llama/Llama-3.1-8B-Instruct on AWS
_SCALE_MULTIPLIERS = {
    "thousand": 1_000,
    "million": 1_000_000,
    "billion": 1_000_000_000,
}


def parse_scaled_number(text: str) -> float | None:
    """Extract a number from `text` AND apply a thousand/million/billion
    multiplier if one appears -- but ONLY consider numbers attached to a
    '$' or a scale word, so bare numbers like a year (e.g. "2019") aren't
    mistaken for the actual answer."""
    pattern = (
        r"\$\s?-?\(?[\d,]+\.?\d*\)?(?:\s*(thousand|million|billion))?"
        r"|-?\(?[\d,]+\.?\d*\)?\s*(thousand|million|billion)\b"
    )
    match = re.search(pattern, text, re.IGNORECASE)
    if not match:
        return None

    from src.eval.metrics import extract_number
    number = extract_number(match.group())
    if number is None:
        return None

    lowered = match.group().lower()
    for word, multiplier in _SCALE_MULTIPLIERS.items():
        if word in lowered:
            return number * multiplier
    return number

def parse_final_answer(model_output: str) -> str:
    """Extract the 'Final Answer: ...' line from the model's output, with a
    last-line fallback if the model doesn't follow that exact phrasing."""
    match = re.search(r"final answer[^:\n]*:\s*(.+)", model_output, re.IGNORECASE)
    if match:
        return match.group(1).strip()

    lines = [line.strip() for line in model_output.strip().splitlines() if line.strip()]
    return lines[-1] if lines else model_output.strip()



def run_tatqa_eval(client: HFChatModelClient, n: int, include_context: bool, split: str = "validation") -> None:
    """TODO: loop over the first `n` TAT-QA contexts (reuse the loading    pattern from scripts/explore_datasets.py), and for EACH question in each
    context:
      1. Build the prompt with format_tatqa_prompt(table, paragraphs, question, include_context).
      2. prediction = parse_final_answer(client.generate(prompt))
      3. Score it:
         - if answer_type is "arithmetic": use numerical_accuracy(prediction, float(answer))
         - else (span/multi-span): answer is a list of strings -- join them
           (" ".join(answer)) and use exact_match + f1_score against that.
      4. Print the question, prediction, reference answer, and score(s).
    Keep a running count so you can print an aggregate accuracy/F1 at the end.
    """
    dataset = load_dataset("next-tat/TAT-QA", split=split)

    total = 0
    em_correct = 0
    f1_total = 0.0
    numeric_total = 0
    numeric_correct = 0

    for i in range(n):
        row = dataset[i]
        table = row["table"]["table"]
        paragraphs = row["paragraphs"]

        for q in row["questions"]:
            question = q["question"]
            answer = q["answer"]
            answer_type = q["answer_type"]

            prompt = format_tatqa_prompt(table, paragraphs, question, include_context)
            prediction = parse_final_answer(client.generate(prompt))

            total += 1
            if answer_type == "arithmetic":
                numeric_total += 1
                correct = numerical_accuracy(prediction, float(answer))
                numeric_correct += int(correct)
                print(f"Q: {question}\n  pred={prediction!r} ref={answer!r} numeric_correct={correct}\n")
            else:
                reference_text = " ".join(answer) if isinstance(answer, list) else str(answer)
                pred_scaled = parse_scaled_number(prediction)
                ref_scaled = parse_scaled_number(reference_text)

                if pred_scaled is not None and ref_scaled is not None:
                    numeric_total += 1
                    correct = numerical_accuracy(str(pred_scaled), ref_scaled, tolerance=0.02)
                    numeric_correct += int(correct)
                    print(f"Q: {question}\n  pred={prediction!r} ref={reference_text!r} "
                          f"numeric_correct={correct} (scale-normalized: {pred_scaled} vs {ref_scaled})\n")
                else:
                    em = exact_match(prediction, reference_text)
                    f1 = f1_score(prediction, reference_text)
                    em_correct += int(em)
                    f1_total += f1
                    print(f"Q: {question}\n  pred={prediction!r} ref={reference_text!r} em={em} f1={f1:.2f}\n")

    print(f"=== TAT-QA results over {total} questions ({n} contexts) ===")
    if numeric_total:
        print(f"Numerical accuracy: {numeric_correct}/{numeric_total} = {numeric_correct/numeric_total:.2%}")
    text_total = total - numeric_total
    if text_total:
        print(f"Exact match: {em_correct}/{text_total} = {em_correct/text_total:.2%}")
        print(f"Average F1: {f1_total/text_total:.3f}")

def run_financebench_eval(client: HFChatModelClient, n: int, include_context: bool) -> None:
    """TODO: loop over the first `n` FinanceBench rows (reuse the loading
    pattern from scripts/explore_datasets.py), and for each row:
      1. evidence_text = row["evidence"][0]["evidence_text"] (just use the
         first evidence chunk for simplicity).
      2. Build the prompt with format_financebench_prompt(evidence_text, row["question"], include_context).
      3. prediction = parse_final_answer(client.generate(prompt))
      4. Score with numerical_accuracy(prediction, extract_number(row["answer"]))
         -- NOTE: row["answer"] is itself a string like '$1577.00', so you'll
         need to run it through extract_number too (import it from src.eval.metrics)
         to get the reference as a float.
      5. Print the question, prediction, reference answer, and score.
    Keep a running count so you can print an aggregate accuracy at the end.
    """
    from src.eval.metrics import extract_number

    dataset = load_dataset("PatronusAI/financebench", split="train")

    total = 0
    correct = 0

    for i in range(n):
        row = dataset[i]
        evidence_text = row["evidence"][0]["evidence_text"]
        question = row["question"]
        reference = extract_number(row["answer"])

        prompt = format_financebench_prompt(evidence_text, question, include_context)
        prediction = parse_final_answer(client.generate(prompt))

        total += 1
        if reference is None:
            print(f"Q: {question}\n  pred={prediction!r} ref={row['answer']!r} (no number in reference, skipping score)\n")
            continue

        is_correct = numerical_accuracy(prediction, reference)
        correct += int(is_correct)
        print(f"Q: {question}\n  pred={prediction!r} ref={row['answer']!r} correct={is_correct}\n")

    print(f"=== FinanceBench results over {total} questions ===")
    print(f"Numerical accuracy: {correct}/{total} = {correct/total:.2%}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["tatqa", "financebench"], required=True)
    parser.add_argument("--n", type=int, default=5)
    parser.add_argument("--model_id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--no_context", action="store_true", help="Closed-book contamination probe")
    parser.add_argument("--split", default="validation", help="TAT-QA split (train/validation/test). Ignored for financebench.")
    args = parser.parse_args()

    client = HFChatModelClient(model_id=args.model_id)
    include_context = not args.no_context

    if args.dataset == "tatqa":
        run_tatqa_eval(client, args.n, include_context, split=args.split)
    else:
        run_financebench_eval(client, args.n, include_context)


if __name__ == "__main__":
    main()
