"""Format FinQA / ConvFinQA rows into chat-formatted training text for QLoRA
fine-tuning via trl's SFTTrainer.

Unlike src/prompting/templates.py (which builds prompts for INFERENCE --
question only, model generates the answer), these functions build the FULL
conversation INCLUDING the correct answer, since that's what the model needs
to see during training to learn to produce it.
"""
from transformers import PreTrainedTokenizerBase


def format_finqa_example(row: dict, tokenizer: PreTrainedTokenizerBase) -> str:
    """Convert one FinQA row ({"query": ..., "answer": ...}) into a single
    chat-formatted training string.

    TODO:
      1. Build a messages list with TWO turns:
         [{"role": "user", "content": row["query"]},
          {"role": "assistant", "content": row["answer"]}]
      2. Render it with tokenizer.apply_chat_template(messages, tokenize=False)
         -- do NOT pass add_generation_prompt=True this time (that's only for
         inference, when you want the model to generate next; here the
         assistant's response is already included).
      3. Return the resulting string.
    """
    messages = [
        {"role": "user", "content": row["query"]},
        {"role": "assistant", "content": row["answer"]},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False)

def format_convfinqa_example(row: dict, tokenizer: PreTrainedTokenizerBase) -> str:
    """Convert one ConvFinQA row ({"instruction": ..., "input": ..., "output": ...})
    into a single chat-formatted training string.

    TODO: same idea as format_finqa_example, but the user turn's content
    should be `row["instruction"] + "\\n" + row["input"]` (combining the task
    instruction with the document+conversation-history+question), and the
    assistant turn's content is row["output"].
    """
    messages = [
        {"role": "user", "content": row["instruction"] + "\n" + row["input"]},
        {"role": "assistant", "content": row["output"]},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False)


def format_finqa_cot_example(row: dict, tokenizer: PreTrainedTokenizerBase) -> str:
    """Convert one self-distilled FinQA CoT row ({"query": ..., "cot_response": ...})
    into a single chat-formatted training string.

    TODO: same idea as format_finqa_example, but the assistant turn's content
    is row["cot_response"] (the model's own kept reasoning + final answer)
    instead of row["answer"].
    """
    messages = [
        {"role": "user", "content": row["query"]},
        {"role": "assistant", "content": row["cot_response"]},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False)


def format_convfinqa_cot_example(row: dict, tokenizer: PreTrainedTokenizerBase) -> str:
    """Convert one self-distilled ConvFinQA CoT row
    ({"instruction": ..., "input": ..., "cot_response": ...}) into a single
    chat-formatted training string.

    TODO: same idea as format_convfinqa_example, but the assistant turn's
    content is row["cot_response"] instead of row["output"].
    """
    messages = [
        {"role": "user", "content": row["instruction"] + "\n" + row["input"]},
        {"role": "assistant", "content": row["cot_response"]},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False)

if __name__ == "__main__":
    # Quick sanity check using the small local Qwen model's tokenizer (we
    # only need its chat template here, not the model weights themselves).
    from datasets import load_dataset
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")

    finqa_row = load_dataset("ChanceFocus/flare-finqa", split="train")[0]
    print("=== FinQA formatted example ===")
    print(format_finqa_example(finqa_row, tokenizer))

    convfinqa_row = load_dataset("FinGPT/fingpt-convfinqa", split="train")[0]
    print("\n=== ConvFinQA formatted example ===")
    print(format_convfinqa_example(convfinqa_row, tokenizer))
