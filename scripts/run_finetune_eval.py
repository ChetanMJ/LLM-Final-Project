"""Eval runner for FinQA/ConvFinQA held-out test splits -- used to measure
"near-distribution" improvement from QLoRA fine-tuning (complements the
TAT-QA/FinanceBench transfer-eval in run_baseline_eval.py).

Run:
    python scripts/run_finetune_eval.py --dataset finqa --n 50
    python scripts/run_finetune_eval.py --dataset convfinqa --n 50 --k_shot 2
"""
import argparse
import os

import torch
from datasets import load_dataset

from src.eval.metrics import aggregate_scores, exact_match, extract_number, f1_score, numerical_accuracy
from src.models.hf_chat_client import HFChatModelClient
from src.prompting.templates import (
    format_convfinqa_fewshot_prompt,
    format_convfinqa_prompt,
    format_finqa_fewshot_prompt,
    format_finqa_prompt,
)
from scripts.run_baseline_eval import ResultLogger, parse_final_answer, parse_scaled_number

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"  # swap to meta-llama/Llama-3.1-8B-Instruct on AWS
FINQA_ID = "ChanceFocus/flare-finqa"
CONVFINQA_ID = "FinGPT/fingpt-convfinqa"


def default_csv_path(dataset: str, model_id: str, k_shot: int, include_context: bool = True, adapter_path: str | None = None) -> str:
    model_slug = model_id.split("/")[-1]
    context_tag = "openbook" if include_context else "closedbook"
    suffix = f"_finetuned_{os.path.basename(adapter_path.rstrip('/'))}" if adapter_path else ""
    return f"results_{dataset}_{model_slug}_k{k_shot}_{context_tag}{suffix}.csv"


def build_finqa_exemplars(k: int, split: str = "train") -> list[dict]:
    """Pick k worked examples from FinQA's `split` (train, so it never
    overlaps with the test split being evaluated)."""
    if k == 0:
        return []
    dataset = load_dataset(FINQA_ID, split=split)
    return [{"query": dataset[i]["query"], "answer": dataset[i]["answer"]} for i in range(k)]


def build_convfinqa_exemplars(k: int, split: str = "train") -> list[dict]:
    if k == 0:
        return []
    dataset = load_dataset(CONVFINQA_ID, split=split)
    return [{"input": dataset[i]["input"], "output": dataset[i]["output"]} for i in range(k)]


def run_finqa_eval(client: HFChatModelClient, n: int, include_context: bool = True, k_shot: int = 0, logger: ResultLogger | None = None) -> None:
    dataset = load_dataset(FINQA_ID, split="test")
    exemplars = build_finqa_exemplars(k_shot)
    scored_rows = []

    for i in range(n):
        row = dataset[i]
        prompt_input = row["query"] if include_context else row["text"]
        if k_shot > 0:
            prompt = format_finqa_fewshot_prompt(exemplars, prompt_input)
        else:
            prompt = format_finqa_prompt(prompt_input)
        raw_output = client.generate(prompt)
        prediction = parse_final_answer(raw_output)

        reference_number = extract_number(row["answer"])
        logger_kwargs = dict(dataset="finqa", split="test", k_shot=k_shot, include_context=include_context,
                              model_id=client.model_id, question=row["text"], raw_output=raw_output, prediction=prediction)
        if reference_number is not None:
            pred_scaled = parse_scaled_number(prediction)
            correct = pred_scaled is not None and numerical_accuracy(str(pred_scaled), reference_number)
            scored_rows.append({"prediction": prediction, "reference": row["answer"], "answer_type": "arithmetic"})
            if logger:
                logger.log(**logger_kwargs, reference=row["answer"], answer_type="arithmetic", numeric_correct=correct)
            print(f"Q: {row['text']}\n  pred={prediction!r} ref={row['answer']!r} numeric_correct={correct}\n")
        else:
            em = exact_match(prediction, row["answer"])
            f1 = f1_score(prediction, row["answer"])
            scored_rows.append({"prediction": prediction, "reference": row["answer"], "answer_type": "text"})
            if logger:
                logger.log(**logger_kwargs, reference=row["answer"], answer_type="text", exact_match=em, f1=f1)
            print(f"Q: {row['text']}\n  pred={prediction!r} ref={row['answer']!r} em={em} f1={f1:.2f}\n")

    scores = aggregate_scores(scored_rows)
    print(f"=== FinQA results over {n} questions (k_shot={k_shot}, include_context={include_context}) ===")
    if scores["numeric_total"]:
        print(f"Numerical accuracy: {scores['numeric_correct']}/{scores['numeric_total']} = {scores['numeric_accuracy']:.2%}")
    if scores["text_total"]:
        print(f"Exact match: {scores['em_correct']}/{scores['text_total']} = {scores['exact_match']:.2%}")
        print(f"Average F1: {scores['avg_f1']:.3f}")


def run_convfinqa_eval(client: HFChatModelClient, n: int, k_shot: int = 0, logger: ResultLogger | None = None) -> None:
    dataset = load_dataset(CONVFINQA_ID, split="test")
    exemplars = build_convfinqa_exemplars(k_shot)
    scored_rows = []

    for i in range(n):
        row = dataset[i]
        if k_shot > 0:
            prompt = format_convfinqa_fewshot_prompt(exemplars, row["instruction"], row["input"])
        else:
            prompt = format_convfinqa_prompt(row["instruction"], row["input"])
        raw_output = client.generate(prompt)
        prediction = parse_final_answer(raw_output)

        reference_number = extract_number(row["output"])
        logger_kwargs = dict(dataset="convfinqa", split="test", k_shot=k_shot, include_context=True,
                              model_id=client.model_id, question=row["input"][-200:], raw_output=raw_output, prediction=prediction)
        if reference_number is not None:
            pred_scaled = parse_scaled_number(prediction)
            correct = pred_scaled is not None and numerical_accuracy(str(pred_scaled), reference_number)
            scored_rows.append({"prediction": prediction, "reference": row["output"], "answer_type": "arithmetic"})
            if logger:
                logger.log(**logger_kwargs, reference=row["output"], answer_type="arithmetic", numeric_correct=correct)
            print(f"pred={prediction!r} ref={row['output']!r} numeric_correct={correct}\n")
        else:
            em = exact_match(prediction, row["output"])
            f1 = f1_score(prediction, row["output"])
            scored_rows.append({"prediction": prediction, "reference": row["output"], "answer_type": "text"})
            if logger:
                logger.log(**logger_kwargs, reference=row["output"], answer_type="text", exact_match=em, f1=f1)
            print(f"pred={prediction!r} ref={row['output']!r} em={em} f1={f1:.2f}\n")

    scores = aggregate_scores(scored_rows)
    print(f"=== ConvFinQA results over {n} questions (k_shot={k_shot}) ===")
    if scores["numeric_total"]:
        print(f"Numerical accuracy: {scores['numeric_correct']}/{scores['numeric_total']} = {scores['numeric_accuracy']:.2%}")
    if scores["text_total"]:
        print(f"Exact match: {scores['em_correct']}/{scores['text_total']} = {scores['exact_match']:.2%}")
        print(f"Average F1: {scores['avg_f1']:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["finqa", "convfinqa"], required=True)
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--model_id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--adapter_path", default=None, help="Path to a trained LoRA adapter, to evaluate the fine-tuned model instead of the base model")
    parser.add_argument("--k_shot", type=int, default=0)
    parser.add_argument("--no_context", action="store_true", help="Closed-book contamination probe (FinQA only)")
    parser.add_argument("--output_csv", default=None)
    args = parser.parse_args()

    if torch.cuda.is_available():
        device, dtype = "cuda", torch.bfloat16
    else:
        device, dtype = "cpu", torch.float32
    print(f"Using device={device}, dtype={dtype}")

    client = HFChatModelClient(model_id=args.model_id, device=device, torch_dtype=dtype, adapter_path=args.adapter_path)
    include_context = not args.no_context
    csv_path = args.output_csv or default_csv_path(args.dataset, args.model_id, args.k_shot, include_context, adapter_path=args.adapter_path)
    print(f"Writing structured results to: {csv_path}")
    logger = ResultLogger(csv_path)

    try:
        if args.dataset == "finqa":
            run_finqa_eval(client, args.n, include_context=include_context, k_shot=args.k_shot, logger=logger)
        else:
            run_convfinqa_eval(client, args.n, k_shot=args.k_shot, logger=logger)  # no closed-book variant (ConvFinQA bakes context+question together)
    finally:
        logger.close()


if __name__ == "__main__":
    main()
