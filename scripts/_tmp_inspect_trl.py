import dataclasses
import inspect

from trl import SFTConfig, SFTTrainer

print("--- SFTConfig fields (relevant) ---")
relevant = (
    "dataset_text_field", "max_seq_length", "max_length", "packing",
    "output_dir", "per_device_train_batch_size", "gradient_accumulation_steps",
    "num_train_epochs", "learning_rate", "logging_steps", "save_strategy",
    "bf16", "optim", "gradient_checkpointing", "report_to",
)
for f in dataclasses.fields(SFTConfig):
    if f.name in relevant:
        print(f.name, "=", f.default)

print()
print("--- SFTTrainer.__init__ signature ---")
print(inspect.signature(SFTTrainer.__init__))
