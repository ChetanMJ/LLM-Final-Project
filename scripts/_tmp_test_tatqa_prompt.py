from datasets import load_dataset

from src.prompting.templates import format_tatqa_prompt

row = load_dataset("next-tat/TAT-QA", split="train")[0]
q = row["questions"][0]["question"]
print("=== with context ===")
print(format_tatqa_prompt(row["table"]["table"], row["paragraphs"], q))
print("=== closed-book ===")
print(format_tatqa_prompt(row["table"]["table"], row["paragraphs"], q, include_context=False))
