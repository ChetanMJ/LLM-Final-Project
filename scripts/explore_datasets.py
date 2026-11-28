"""Explore the TAT-QA and FinanceBench datasets: print their schema and a few samples.

Run:
    python scripts/explore_datasets.py --dataset tatqa --n 3
    python scripts/explore_datasets.py --dataset financebench --n 3
"""
import argparse

from datasets import load_dataset

TATQA_ID = "next-tat/TAT-QA"
FINANCEBENCH_ID = "PatronusAI/financebench"


def explore_tatqa(n: int) -> None:
    """Load TAT-QA and print the structure of `n` contexts.

    IMPORTANT: each row here is a *context* (one table + its paragraphs) that
    has a LIST of questions attached to it -- NOT one row per question. A
    single row looks roughly like:
        {
          "table": {"uid": ..., "table": [[...], [...], ...]},
          "paragraphs": [{"uid": ..., "order": 1, "text": "..."}, ...],
          "questions": [{"uid": ..., "question": "...", "answer": ..., "answer_type": ..., "scale": ...}, ...],
        }

    TODO: load the dataset, then for the first `n` rows print:
      - the table's shape (rows/cols) and a couple of its cells
      - the paragraph text(s)
      - each question + its ground-truth answer + answer_type + scale
    """
    dataset = load_dataset(TATQA_ID, split="train")
    print(f"TAT-QA train split: {len(dataset)} contexts")
    print(f"Columns: {dataset.column_names}\n")

    for i in range(n):
        row = dataset[i]
        table = row["table"]["table"]
        print(f"=== Context {i} (table uid={row['table']['uid']}) ===")
        print(f"Table shape: {len(table)} rows x {len(table[0])} cols")
        for r in table[:3]:
            print("  ", r)

        print("Paragraphs:")
        for p in row["paragraphs"]:
            print(f"  [{p['order']}] {p['text']}")

        print("Questions:")
        for q in row["questions"]:
            print(f"  Q: {q['question']}")
            print(f"     answer={q['answer']!r} type={q['answer_type']} scale={q['scale']!r}")
        print()


def explore_financebench(n: int) -> None:
    """Load FinanceBench and print `n` sample rows.

    IMPORTANT: unlike TAT-QA, FinanceBench is flat -- one row per question,
    with fields roughly like:
        {
          "question": "...",
          "answer": "...",
          "evidence": [...],      # text excerpt(s) from the filing used to answer
          "company": "...",
          "doc_name": "...",
          "question_type": "...",
        }

    TODO: load the dataset, then for the first `n` rows print all the keys
    and values so you can see exactly what's available.
    """
    dataset = load_dataset(FINANCEBENCH_ID, split="train")
    print(f"FinanceBench train split: {len(dataset)} rows")
    print(f"Columns: {dataset.column_names}\n")

    for i in range(n):
        row = dataset[i]
        print(f"=== Row {i} ===")
        for key, value in row.items():
            print(f"  {key}: {value!r}")
        print()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["tatqa", "financebench"], required=True)
    parser.add_argument("--n", type=int, default=3)
    args = parser.parse_args()

    if args.dataset == "tatqa":
        explore_tatqa(args.n)
    else:
        explore_financebench(args.n)


if __name__ == "__main__":
    main()
