"""Generate chain-of-thought (CoT) training data via rejection sampling /
self-distillation (the "STaR" technique): use the BASE model (no adapter) to
generate a reasoning chain for each FinQA/ConvFinQA training example, check
if the final answer is correct, and keep ONLY the correct ones.

Why: our first QLoRA fine-tuning run trained on bare `query -> answer` pairs
with zero reasoning shown, which taught the model to stop reasoning
entirely (see reports/results_summary.md's "Key findings" section). Training
on the base model's OWN correct reasoning chains instead should let the
fine-tuned model learn FinQA/ConvFinQA content while PRESERVING chain-of-
thought behavior, since the training targets now actually contain reasoning.

Run:
    python -m scripts.generate_cot_training_data --dataset finqa --n 3000
    python -m scripts.generate_cot_training_data --dataset convfinqa --n 3000
"""
import argparse
import json
import os

from datasets import load_dataset

from src.eval.metrics import exact_match, extract_number, numerical_accuracy
from src.models.hf_chat_client import HFChatModelClient
from src.prompting.templates import format_convfinqa_prompt, format_finqa_prompt

MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"
FINQA_ID = "ChanceFocus/flare-finqa"
CONVFINQA_ID = "FinGPT/fingpt-convfinqa"


def generate_finqa_cot_data(client: HFChatModelClient, n: int, start: int = 0) -> list[dict]:
    """Generate CoT reasoning for `n` FinQA train rows starting at `start`,
    keeping only examples where the model's final answer is correct.

    TODO:
      1. Load FinQA's "train" split, select rows [start, start+n).
      2. For each row:
         a. Build the prompt with format_finqa_prompt(row["query"]) (same
            function used for eval -- it already asks for brief reasoning
            + a "Final Answer: <answer>" closing line).
         b. raw_output = client.generate(prompt) -- this IS the reasoning
            chain we want to keep (if correct), not just the parsed answer.
         c. Extract the final answer from raw_output the same way eval does
            (reuse the "final answer" regex pattern, or import
            parse_final_answer from scripts.run_baseline_eval).
         d. Check correctness: reference_number = extract_number(row["answer"]);
            if reference_number is not None, check numerical_accuracy(prediction,
            reference_number) (with the same %-handling as run_finetune_eval.py's
            parse_scaled_number, or just numerical_accuracy directly); else
            fall back to exact_match(prediction, row["answer"]).
         e. If correct, append {"query": row["query"], "cot_response": raw_output}
            to a results list.
      3. Print progress periodically (e.g. every 100 rows: how many kept so far).
      4. Return the list of kept (correct) examples.
    """
    from scripts.run_baseline_eval import parse_final_answer
    from scripts.run_finetune_eval import parse_scaled_number

    dataset = load_dataset(FINQA_ID, split="train")
    kept = []
    end = min(start + n, len(dataset))

    for i in range(start, end):
        row = dataset[i]
        prompt = format_finqa_prompt(row["query"])
        raw_output = client.generate(prompt)
        prediction = parse_final_answer(raw_output)

        reference_number = extract_number(row["answer"])
        if reference_number is not None:
            pred_scaled = parse_scaled_number(prediction)
            correct = pred_scaled is not None and numerical_accuracy(str(pred_scaled), reference_number)
        else:
            correct = exact_match(prediction, row["answer"])

        if correct:
            kept.append({"query": row["query"], "cot_response": raw_output})

        if (i - start + 1) % 100 == 0:
            print(f"{i - start + 1}/{end - start} processed, {len(kept)} kept so far")

    return kept


def generate_convfinqa_cot_data(client: HFChatModelClient, n: int, start: int = 0) -> list[dict]:
    """Generate CoT reasoning for `n` ConvFinQA train rows starting at `start`,
    keeping only examples where the model's final answer is correct.

    TODO: same idea as generate_finqa_cot_data, but:
      1. Load ConvFinQA's "train" split, select rows [start, start+n).
      2. Build the prompt with format_convfinqa_prompt(row["instruction"], row["input"]).
      3. Compare against row["output"] instead of row["answer"].
      4. Append {"instruction": row["instruction"], "input": row["input"],
         "cot_response": raw_output} for kept examples.
    """

    from scripts.run_baseline_eval import parse_final_answer
    from scripts.run_finetune_eval import parse_scaled_number

    dataset = load_dataset(CONVFINQA_ID, split="train")
    kept = []
    end = min(start + n, len(dataset))

    for i in range(start, end):
        row = dataset[i]
        prompt = format_convfinqa_prompt(row["instruction"], row["input"])
        raw_output = client.generate(prompt)
        prediction = parse_final_answer(raw_output)

        reference_number = extract_number(row["output"])
        if reference_number is not None:
            pred_scaled = parse_scaled_number(prediction)
            correct = pred_scaled is not None and numerical_accuracy(str(pred_scaled), reference_number)
        else:
            correct = exact_match(prediction, row["output"])

        if correct:
            kept.append({"instruction": row["instruction"], "input": row["input"], "cot_response": raw_output})

        if (i - start + 1) % 100 == 0:
            print(f"{i - start + 1}/{end - start} processed, {len(kept)} kept so far")

    return kept


def save_jsonl(examples: list[dict], path: str) -> None:
    """Write `examples` to `path`, one JSON object per line.

    TODO: open the file in write mode, and for each example dict, write
    json.dumps(example) followed by a newline.
    """

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for example in examples:
            f.write(json.dumps(example) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["finqa", "convfinqa"], required=True)
    parser.add_argument("--n", type=int, default=3000)
    parser.add_argument("--start", type=int, default=0, help="Row offset to start from, to extend a prior run over the remaining rows without redoing them")
    parser.add_argument("--model_id", default=MODEL_ID, help="Override for local CPU testing, e.g. Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--output", default=None, help="Override the output JSONL path")
    args = parser.parse_args()

    import torch
    if torch.cuda.is_available():
        device, dtype = "cuda", torch.bfloat16
    else:
        device, dtype = "cpu", torch.float32
    print(f"Using device={device}, dtype={dtype}")
    client = HFChatModelClient(model_id=args.model_id, device=device, torch_dtype=dtype)

    if args.dataset == "finqa":
        examples = generate_finqa_cot_data(client, args.n, start=args.start)
        default_path = "data/processed/finqa_cot_train.jsonl" if args.start == 0 else "data/processed/finqa_cot_train_part2.jsonl"
    else:
        examples = generate_convfinqa_cot_data(client, args.n, start=args.start)
        default_path = "data/processed/convfinqa_cot_train.jsonl" if args.start == 0 else "data/processed/convfinqa_cot_train_part2.jsonl"
    output_path = args.output or default_path

    save_jsonl(examples, output_path)
    print(f"Kept {len(examples)}/{args.n} examples (correct final answer). Saved to {output_path}")


if __name__ == "__main__":
    main()
