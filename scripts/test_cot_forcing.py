"""Quick experiment: can we still coax chain-of-thought reasoning out of the
fine-tuned model via a more forceful prompt instruction, even though it was
trained to answer with bare numbers?

Run on AWS (needs the real adapter + Llama 3.1 8B):
    python -m scripts.test_cot_forcing
"""
from datasets import load_dataset

from src.models.hf_chat_client import HFChatModelClient
from src.prompting.templates import format_finqa_prompt

MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"
ADAPTER_PATH = "outputs/qlora-llama3.1-8b-finqa"


def format_finqa_cot_forcing_prompt(query: str) -> str:
    """Much more forceful than the normal eval prompt -- explicitly forbids
    a bare-number answer and requires visible step-by-step work."""
    instructions = (
        "You are a financial analyst assistant. You MUST show your complete "
        "step-by-step calculation, with at least 2 full sentences of "
        "reasoning and the actual arithmetic written out, before giving your "
        "answer. Do NOT respond with just a bare number -- that is not "
        "acceptable. After your reasoning, end your response with a single "
        "line in the exact form:\nFinal Answer: <answer>\n"
    )
    return f"{instructions}\n{query}\n"


def main() -> None:
    import torch
    client = HFChatModelClient(model_id=MODEL_ID, device="cuda", torch_dtype=torch.bfloat16,
                                adapter_path=ADAPTER_PATH)

    dataset = load_dataset("ChanceFocus/flare-finqa", split="test")
    for i in range(5):
        row = dataset[i]
        print(f"=== Question {i}: {row['text']} ===")
        print(f"Reference: {row['answer']}")

        normal_output = client.generate(format_finqa_prompt(row["query"]))
        print(f"NORMAL prompt raw_output: {normal_output!r}")

        cot_output = client.generate(format_finqa_cot_forcing_prompt(row["query"]))
        print(f"CoT-FORCING prompt raw_output: {cot_output!r}")
        print()


if __name__ == "__main__":
    main()
