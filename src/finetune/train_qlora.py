"""QLoRA training script: fine-tunes Llama 3.1 8B on combined FinQA +
ConvFinQA using 4-bit quantization + LoRA adapters via trl's SFTTrainer.
"""
import argparse

from datasets import concatenate_datasets, load_dataset
from transformers import AutoTokenizer
from trl import SFTConfig, SFTTrainer

from src.finetune.data import format_convfinqa_example, format_finqa_example
from src.finetune.data import format_convfinqa_cot_example, format_finqa_cot_example
from src.finetune.qlora_setup import build_lora_config, build_quantization_config

MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"
DRY_RUN_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
FINQA_COT_PATH = "data/processed/finqa_cot_train.jsonl"
CONVFINQA_COT_PATH = "data/processed/convfinqa_cot_train.jsonl"


def build_training_dataset(tokenizer, n_rows: int | None = None):
    finqa = load_dataset("ChanceFocus/flare-finqa", split="train")
    convfinqa = load_dataset("FinGPT/fingpt-convfinqa", split="train")

    if n_rows is not None:
        finqa = finqa.select(range(min(n_rows, len(finqa))))
        convfinqa = convfinqa.select(range(min(n_rows, len(convfinqa))))

    finqa_text = finqa.map(
        lambda row: {"text": format_finqa_example(row, tokenizer)},
        remove_columns=finqa.column_names,
    )
    convfinqa_text = convfinqa.map(
        lambda row: {"text": format_convfinqa_example(row, tokenizer)},
        remove_columns=convfinqa.column_names,
    )

    return concatenate_datasets([finqa_text, convfinqa_text])


def build_cot_training_dataset(tokenizer, n_rows: int | None = None):
    """Load the self-distilled CoT JSONL files (produced by
    scripts/generate_cot_training_data.py) instead of the raw HF datasets.

    TODO:
      1. Load each JSONL file into a Dataset via
         load_dataset("json", data_files=FINQA_COT_PATH, split="train")
         (and the same for CONVFINQA_COT_PATH).
      2. If n_rows is not None, truncate each with .select(range(min(n_rows, len(ds))))
         same as build_training_dataset.
      3. Map each through its matching formatter
         (format_finqa_cot_example / format_convfinqa_cot_example),
         removing the original columns, producing a "text" column.
      4. Return concatenate_datasets([...]) of both.
    """
    finqa = load_dataset("json", data_files=FINQA_COT_PATH, split="train")
    convfinqa = load_dataset("json", data_files=CONVFINQA_COT_PATH, split="train")

    if n_rows is not None:
        finqa = finqa.select(range(min(n_rows, len(finqa))))
        convfinqa = convfinqa.select(range(min(n_rows, len(convfinqa))))

    finqa_text = finqa.map(
        lambda row: {"text": format_finqa_cot_example(row, tokenizer)},
        remove_columns=finqa.column_names,
    )
    convfinqa_text = convfinqa.map(
        lambda row: {"text": format_convfinqa_cot_example(row, tokenizer)},
        remove_columns=convfinqa.column_names,
    )

    return concatenate_datasets([finqa_text, convfinqa_text])


def build_sft_config(output_dir: str, dry_run: bool) -> SFTConfig:
    if dry_run:
        return SFTConfig(
            output_dir=output_dir,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=1,
            num_train_epochs=1,
            learning_rate=2e-4,
            bf16=False,
            optim="adamw_torch",
            logging_steps=1,
            save_strategy="no",
            report_to="none",
        )
    return SFTConfig(
        output_dir=output_dir,
        per_device_train_batch_size=8,
        gradient_accumulation_steps=2,
        num_train_epochs=2,
        learning_rate=2e-4,
        bf16=True,
        optim="paged_adamw_8bit",
        logging_steps=10,
        save_strategy="epoch",
        report_to="none",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true",
                         help="Use small local Qwen model + tiny data slice, no 4-bit quant (CPU-safe).")
    parser.add_argument("--cot", action="store_true",
                         help="Train on the self-distilled CoT-preserving dataset instead of the bare-answer one.")
    args = parser.parse_args()

    model_id = DRY_RUN_MODEL_ID if args.dry_run else MODEL_ID
    n_rows = 20 if args.dry_run else None
    if args.cot:
        output_dir = "outputs/dry-run-cot-test" if args.dry_run else "outputs/qlora-llama3.1-8b-finqa-cot"
    else:
        output_dir = "outputs/dry-run-test" if args.dry_run else "outputs/qlora-llama3.1-8b-finqa"

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if args.cot:
        train_dataset = build_cot_training_dataset(tokenizer, n_rows=n_rows)
    else:
        train_dataset = build_training_dataset(tokenizer, n_rows=n_rows)
    sft_config = build_sft_config(output_dir, dry_run=args.dry_run)

    trainer = SFTTrainer(
        model=model_id,
        args=sft_config,
        train_dataset=train_dataset,
        processing_class=tokenizer,
        quantization_config=None if args.dry_run else build_quantization_config(),
        peft_config=build_lora_config(),
    )

    trainer.train()
    trainer.save_model(sft_config.output_dir)


if __name__ == "__main__":
    main()