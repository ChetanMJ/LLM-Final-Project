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
import csv
import os
import re

import torch
from datasets import load_dataset

from src.eval.metrics import exact_match, f1_score, hallucination_flag, numerical_accuracy
from src.models.hf_chat_client import HFChatModelClient
from src.prompting.templates import (
    format_financebench_fewshot_prompt,
    format_financebench_prompt,
    format_tatqa_fewshot_prompt,
    format_tatqa_prompt,
)
from src.rag.retriever import EMBEDDING_MODEL_ID, load_index, retrieve

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"  # swap to meta-llama/Llama-3.1-8B-Instruct on AWS
RAG_INDEX_DIR = "data/processed/rag_index"
RAG_K = 3  # chosen via scripts/eval_rag_retrieval.py's dev split, see README
_SCALE_MULTIPLIERS = {
    "thousand": 1_000,
    "million": 1_000_000,
    "billion": 1_000_000_000,
}


class ResultLogger:
    """Writes one row per question to a CSV file, flushing after every row
    so partial progress survives if the job is interrupted."""

    FIELDS = [
        "dataset", "split", "k_shot", "include_context", "model_id",
        "question", "raw_output", "prediction", "reference", "answer_type",
        "numeric_correct", "exact_match", "f1", "hallucinated",
    ]

    def __init__(self, path: str):
        if os.path.exists(path):
            print(f"WARNING: {path} already exists and will be overwritten.")
        self.file = open(path, "w", newline="")
        self.writer = csv.DictWriter(self.file, fieldnames=self.FIELDS)
        self.writer.writeheader()

    def log(self, **kwargs) -> None:
        self.writer.writerow({field: kwargs.get(field, "") for field in self.FIELDS})
        self.file.flush()

    def close(self) -> None:
        self.file.close()


def default_csv_path(dataset: str, model_id: str, k_shot: int, include_context: bool) -> str:
    """Auto-generate a unique filename per run config, so zero-shot/few-shot/
    different-model runs don't silently overwrite each other's results."""
    model_slug = model_id.split("/")[-1]
    context_tag = "openbook" if include_context else "closedbook"
    return f"results_{dataset}_{model_slug}_k{k_shot}_{context_tag}.csv"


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


def build_tatqa_exemplars(k: int, split: str = "train") -> list[dict]:
    """Pick k worked examples from TAT-QA's `split` (default train, so it
    never overlaps with the validation/test split being evaluated)."""
    if k == 0:
        return []
    exemplar_dataset = load_dataset("next-tat/TAT-QA", split=split)
    exemplars = []
    for row in exemplar_dataset:
        if not row["questions"]:
            continue
        q = row["questions"][0]
        answer_text = ", ".join(q["answer"]) if isinstance(q["answer"], list) else str(q["answer"])
        exemplars.append({
            "table": row["table"]["table"],
            "paragraphs": row["paragraphs"],
            "question": q["question"],
            "answer_text": answer_text,
        })
        if len(exemplars) == k:
            break
    return exemplars


def build_financebench_exemplars(k: int, n: int) -> list[dict]:
    """FinanceBench has only one split, so exemplars are taken from the END
    of the dataset while evaluation uses the first `n` rows -- avoids
    showing the model the answer to a question it's about to be tested on."""
    if k == 0:
        return []
    dataset = load_dataset("PatronusAI/financebench", split="train")
    exemplar_rows = dataset.select(range(len(dataset) - k, len(dataset)))
    return [
        {
            "evidence_text": row["evidence"][0]["evidence_text"],
            "question": row["question"],
            "answer_text": row["answer"],
        }
        for row in exemplar_rows
    ]


def _tatqa_context_text(table: list[list[str]], paragraphs: list[dict]) -> str:
    """Flatten a TAT-QA table + paragraphs into plain text, for checking
    whether a prediction's numbers are actually grounded in the source."""
    table_text = " ".join(str(cell) for row in table for cell in row)
    paragraph_text = " ".join(p["text"] for p in paragraphs)
    return f"{table_text} {paragraph_text}"

def run_tatqa_eval(client: HFChatModelClient, n: int, include_context: bool, split: str = "validation", k_shot: int = 0, logger: ResultLogger | None = None) -> None:
    dataset = load_dataset("next-tat/TAT-QA", split=split)
    exemplars = build_tatqa_exemplars(k_shot)

    total = 0
    em_correct = 0
    f1_total = 0.0
    numeric_total = 0
    numeric_correct = 0
    hallucinated_count = 0
    hallucination_eligible_total = 0

    for i in range(n):
        row = dataset[i]
        table = row["table"]["table"]
        paragraphs = row["paragraphs"]
        context_text = _tatqa_context_text(table, paragraphs)

        for q in row["questions"]:
            question = q["question"]
            answer = q["answer"]
            answer_type = q["answer_type"]

            if k_shot > 0:
                prompt = format_tatqa_fewshot_prompt(exemplars, table, paragraphs, question, include_context)
            else:
                prompt = format_tatqa_prompt(table, paragraphs, question, include_context)
            prediction = parse_final_answer(client.generate(prompt))

            total += 1
            is_hallucinated = hallucination_flag(prediction, context_text)
            hallucination_eligible = answer_type != "arithmetic"
            if hallucination_eligible:
                hallucination_eligible_total += 1
                hallucinated_count += int(is_hallucinated)
            hallucination_display = is_hallucinated if hallucination_eligible else "N/A (arithmetic)"

            if answer_type == "arithmetic":
                numeric_total += 1
                correct = numerical_accuracy(prediction, float(answer))
                numeric_correct += int(correct)
                print(f"Q: {question}\n  pred={prediction!r} ref={answer!r} numeric_correct={correct} hallucinated={hallucination_display}\n")
                if logger:
                    logger.log(dataset="tatqa", split=split, k_shot=k_shot, include_context=include_context,
                                model_id=client.model_id,
                                question=question, prediction=prediction, reference=answer, answer_type=answer_type,
                                numeric_correct=correct, hallucinated=hallucination_display)
            else:
                reference_text = " ".join(answer) if isinstance(answer, list) else str(answer)
                pred_scaled = parse_scaled_number(prediction)
                ref_scaled = parse_scaled_number(reference_text)

                if pred_scaled is not None and ref_scaled is not None:
                    numeric_total += 1
                    correct = numerical_accuracy(str(pred_scaled), ref_scaled, tolerance=0.02)
                    numeric_correct += int(correct)
                    print(f"Q: {question}\n  pred={prediction!r} ref={reference_text!r} "
                          f"numeric_correct={correct} (scale-normalized: {pred_scaled} vs {ref_scaled}) hallucinated={hallucination_display}\n")
                    if logger:
                        logger.log(dataset="tatqa", split=split, k_shot=k_shot, include_context=include_context,
                                    model_id=client.model_id,
                                    question=question, prediction=prediction, reference=reference_text, answer_type=answer_type,
                                    numeric_correct=correct, hallucinated=hallucination_display)
                else:
                    em = exact_match(prediction, reference_text)
                    f1 = f1_score(prediction, reference_text)
                    em_correct += int(em)
                    f1_total += f1
                    print(f"Q: {question}\n  pred={prediction!r} ref={reference_text!r} em={em} f1={f1:.2f} hallucinated={hallucination_display}\n")
                    if logger:
                        logger.log(dataset="tatqa", split=split, k_shot=k_shot, include_context=include_context,
                                    model_id=client.model_id,
                                    question=question, prediction=prediction, reference=reference_text, answer_type=answer_type,
                                    exact_match=em, f1=f1, hallucinated=hallucination_display)

    print(f"=== TAT-QA results over {total} questions ({n} contexts, k_shot={k_shot}) ===")
    if numeric_total:
        print(f"Numerical accuracy: {numeric_correct}/{numeric_total} = {numeric_correct/numeric_total:.2%}")
    text_total = total - numeric_total
    if text_total:
        print(f"Exact match: {em_correct}/{text_total} = {em_correct/text_total:.2%}")
        print(f"Average F1: {f1_total/text_total:.3f}")
    if hallucination_eligible_total:
        print(f"Hallucination rate (non-arithmetic only, n={hallucination_eligible_total}): "
              f"{hallucinated_count}/{hallucination_eligible_total} = {hallucinated_count/hallucination_eligible_total:.2%}")
            

def run_financebench_eval(client: HFChatModelClient, n: int, include_context: bool, k_shot: int = 0, logger: ResultLogger | None = None, use_rag: bool = False) -> None:
    from src.eval.metrics import extract_number

    dataset = load_dataset("PatronusAI/financebench", split="train")
    exemplars = build_financebench_exemplars(k_shot, n)

    if use_rag:
        from sentence_transformers import SentenceTransformer
        rag_index, rag_metadata = load_index(RAG_INDEX_DIR)
        rag_indexed_doc_names = {m["doc_name"] for m in rag_metadata}
        rag_model = SentenceTransformer(EMBEDDING_MODEL_ID)

    total = 0
    correct = 0
    hallucinated_count = 0
    hallucination_eligible_total = 0

    for i in range(n):
        row = dataset[i]
        question = row["question"]
        reference = extract_number(row["answer"])

        if use_rag:
            if row["doc_name"] not in rag_indexed_doc_names:
                print(f"Q: {question}\n  skipped (filing {row['doc_name']!r} not in RAG index)\n")
                continue
            retrieved = retrieve(question, rag_index, rag_metadata, rag_model, k=RAG_K, doc_name=row["doc_name"])
            evidence_text = "\n\n".join(chunk["text"] for chunk in retrieved)
        else:
            evidence_text = row["evidence"][0]["evidence_text"]

        if k_shot > 0:
            prompt = format_financebench_fewshot_prompt(exemplars, evidence_text, question, include_context)
        else:
            prompt = format_financebench_prompt(evidence_text, question, include_context)
        prediction = parse_final_answer(client.generate(prompt))

        total += 1
        is_hallucinated = hallucination_flag(prediction, evidence_text)
        hallucination_eligible = row.get("question_reasoning") == "Information extraction"
        if hallucination_eligible:
            hallucination_eligible_total += 1
            hallucinated_count += int(is_hallucinated)
        hallucination_display = is_hallucinated if hallucination_eligible else "N/A (reasoning-based)"

        if reference is None:
            print(f"Q: {question}\n  pred={prediction!r} ref={row['answer']!r} (no number in reference, skipping score) hallucinated={hallucination_display}\n")
            if logger:
                logger.log(dataset="financebench", k_shot=k_shot, include_context=include_context,
                            model_id=client.model_id,
                            question=question, prediction=prediction, reference=row["answer"], hallucinated=hallucination_display)
            continue

        pred_scaled = parse_scaled_number(prediction)
        is_correct = pred_scaled is not None and numerical_accuracy(str(pred_scaled), reference)
        correct += int(is_correct)
        print(f"Q: {question}\n  pred={prediction!r} ref={row['answer']!r} correct={is_correct} hallucinated={hallucination_display}\n")
        if logger:
            logger.log(dataset="financebench", k_shot=k_shot, include_context=include_context,
                        model_id=client.model_id,
                        question=question, prediction=prediction, reference=row["answer"],
                        numeric_correct=is_correct, hallucinated=hallucination_display)

    print(f"=== FinanceBench results over {total} questions (k_shot={k_shot}) ===")
    print(f"Numerical accuracy: {correct}/{total} = {correct/total:.2%}")
    if hallucination_eligible_total:
        print(f"Hallucination rate (extraction-only, n={hallucination_eligible_total}): "
              f"{hallucinated_count}/{hallucination_eligible_total} = {hallucinated_count/hallucination_eligible_total:.2%}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["tatqa", "financebench"], required=True)
    parser.add_argument("--n", type=int, default=5)
    parser.add_argument("--model_id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--adapter_path", default=None, help="Path to a trained LoRA adapter, to evaluate the fine-tuned model instead of the base model")
    parser.add_argument("--no_context", action="store_true", help="Closed-book contamination probe")
    parser.add_argument("--split", default="validation", help="TAT-QA split (train/validation/test). Ignored for financebench.")
    parser.add_argument("--k_shot", type=int, default=0, help="Number of few-shot exemplars (0 = zero-shot)")
    parser.add_argument("--rag", action="store_true", help="FinanceBench only: use retrieved SEC filing chunks instead of oracle evidence_text")
    parser.add_argument("--output_csv", default=None, help="Override the auto-generated CSV output filename")
    args = parser.parse_args()

    if torch.cuda.is_available():
        device, dtype = "cuda", torch.bfloat16
    else:
        device, dtype = "cpu", torch.float32
    print(f"Using device={device}, dtype={dtype}")

    client = HFChatModelClient(model_id=args.model_id, device=device, torch_dtype=dtype, adapter_path=args.adapter_path)
    include_context = not args.no_context

    csv_path = args.output_csv or default_csv_path(args.dataset, args.model_id, args.k_shot, include_context)
    if args.adapter_path:
        adapter_slug = os.path.basename(args.adapter_path.rstrip("/"))
        csv_path = csv_path.replace(".csv", f"_finetuned_{adapter_slug}.csv")
    if args.rag:
        csv_path = csv_path.replace(".csv", "_rag.csv")
    print(f"Writing structured results to: {csv_path}")
    logger = ResultLogger(csv_path)

    try:
        if args.dataset == "tatqa":
            run_tatqa_eval(client, args.n, include_context, split=args.split, k_shot=args.k_shot, logger=logger)
        else:
            run_financebench_eval(client, args.n, include_context, k_shot=args.k_shot, logger=logger, use_rag=args.rag)
    finally:
        logger.close()


if __name__ == "__main__":
    main()
