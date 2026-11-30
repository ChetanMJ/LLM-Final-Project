"""Diagnostic: print the FULL raw model output (before Final-Answer parsing)
for specific FinQA test-split row indices, under few-shot (k=2) prompting.
Used to investigate why few-shot numerical accuracy regressed vs zero-shot --
the results CSV only stores the already-parsed answer, so this is the only
way to see what the model actually said.
"""
import argparse

import torch
from datasets import load_dataset

from scripts.run_baseline_eval import parse_final_answer
from scripts.run_finetune_eval import DEFAULT_MODEL_ID, build_finqa_exemplars
from src.models.hf_chat_client import HFChatModelClient
from src.prompting.templates import format_finqa_fewshot_prompt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--indices", type=int, nargs="+", required=True)
    parser.add_argument("--model_id", default=DEFAULT_MODEL_ID)
    args = parser.parse_args()

    if torch.cuda.is_available():
        device, dtype = "cuda", torch.bfloat16
    else:
        device, dtype = "cpu", torch.float32

    client = HFChatModelClient(model_id=args.model_id, device=device, torch_dtype=dtype)
    dataset = load_dataset("ChanceFocus/flare-finqa", split="test")
    exemplars = build_finqa_exemplars(2)

    for i in args.indices:
        row = dataset[i]
        prompt = format_finqa_fewshot_prompt(exemplars, row["query"])
        raw_output = client.generate(prompt)
        parsed = parse_final_answer(raw_output)
        print(f"=== Index {i} ===")
        print(f"Q: {row['text']}")
        print(f"Reference: {row['answer']}")
        print(f"--- FULL raw output ---\n{raw_output}")
        print(f"--- Parsed final answer: {parsed!r} ---\n")


if __name__ == "__main__":
    main()
