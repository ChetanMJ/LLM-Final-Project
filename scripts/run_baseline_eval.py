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


def parse_final_answer(model_output: str) -> str:
    """TODO: our prompt templates instruct the model to end with a line like
    "Final Answer: <answer>". Extract just the <answer> part.

    Hints:
      - Use re.search(r"Final Answer:\\s*(.+)", model_output) to find it.
      - If found, return group(1).strip().
      - If NOT found (model didn't follow instructions -- this WILL happen
        sometimes with the small dev model), fall back to returning the
        whole model_output.strip() so scoring can still attempt something.
    """
    raise NotImplementedError("Fill in: extract the 'Final Answer: ...' line, with fallback")


def run_tatqa_eval(client: HFChatModelClient, n: int, include_context: bool) -> None:
    """TODO: loop over the first `n` TAT-QA contexts (reuse the loading
    pattern from scripts/explore_datasets.py), and for EACH question in each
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
    raise NotImplementedError("Fill in: loop over TAT-QA questions, generate, parse, score, aggregate")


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
    raise NotImplementedError("Fill in: loop over FinanceBench rows, generate, parse, score, aggregate")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["tatqa", "financebench"], required=True)
    parser.add_argument("--n", type=int, default=5)
    parser.add_argument("--model_id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--no_context", action="store_true", help="Closed-book contamination probe")
    args = parser.parse_args()

    client = HFChatModelClient(model_id=args.model_id)
    include_context = not args.no_context

    if args.dataset == "tatqa":
        run_tatqa_eval(client, args.n, include_context)
    else:
        run_financebench_eval(client, args.n, include_context)


if __name__ == "__main__":
    main()
