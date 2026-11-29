"""Explore the FinQA and ConvFinQA fine-tuning datasets: print schema and samples.

Run:
    python scripts/explore_finetune_datasets.py --dataset finqa --n 3
    python scripts/explore_finetune_datasets.py --dataset convfinqa --n 3
"""
import argparse

from datasets import load_dataset

FINQA_ID = "ChanceFocus/flare-finqa"
CONVFINQA_ID = "FinGPT/fingpt-convfinqa"


def explore_finqa(n: int) -> None:
    """Load FinQA and print `n` sample rows.

    IMPORTANT: unlike TAT-QA, this version is flat -- one row per question,
    with fields:
        {
          "id": "finqa0",
          "query": "Please answer the given financial question based on the "
                    "context.\\nContext: ... Question: ...",   # context+question pre-combined
          "answer": "...",     # the target completion
          "text": "...",       # (check what this contains when you print it)
        }

    TODO: load the dataset, then for the first `n` rows print all the keys
    and values (truncate long strings if needed, e.g. value[:500]) so you can
    see exactly what "query", "answer", and "text" look like.
    """
    dataset = load_dataset(FINQA_ID, split="train")
    print(f"FinQA train split: {len(dataset)} rows")
    print(f"Columns: {dataset.column_names}\n")

    for i in range(n):
        row = dataset[i]
        print(f"=== Row {i} ===")
        for key, value in row.items():
            print(f"  {key}: {str(value)[:500]!r}")
        print()

    

def explore_convfinqa(n: int) -> None:
    """Load ConvFinQA and print `n` sample rows.

    IMPORTANT: this is in Alpaca-style instruction-tuning format:
        {
          "instruction": "...",   # task description
          "input": "...",         # context + conversational question
          "output": "...",        # target answer
        }
    Since ConvFinQA is CONVERSATIONAL (multiple questions building on each
    other about the same table), look closely at whether consecutive rows
    share the same underlying table/context, or whether each row already
    contains the full conversation history baked into "input".

    TODO: load the dataset, then for the first `n` rows print all the keys
    and values (truncate long strings if needed) so you can see exactly what
    a conversational turn looks like.
    """
    dataset = load_dataset(CONVFINQA_ID, split="train")
    print(f"ConvFinQA train split: {len(dataset)} rows")
    print(f"Columns: {dataset.column_names}\n")

    for i in range(n):
        row = dataset[i]
        print(f"=== Row {i} ===")
        for key, value in row.items():
            print(f"  {key}: {str(value)[:500]!r}")
        print()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["finqa", "convfinqa"], required=True)
    parser.add_argument("--n", type=int, default=3)
    args = parser.parse_args()

    if args.dataset == "finqa":
        explore_finqa(args.n)
    else:
        explore_convfinqa(args.n)


if __name__ == "__main__":
    main()
