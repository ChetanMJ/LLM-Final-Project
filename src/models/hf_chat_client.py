"""HuggingFace `transformers`-based model client.

Works for any instruction-tuned causal LM on the Hub -- a tiny model for
local dev now, or meta-llama/Llama-3.1-8B-Instruct on AWS later. Only
MODEL_ID / constructor args change; the rest of the pipeline doesn't.
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .base import ModelClient


class HFChatModelClient(ModelClient):
    def __init__(self, model_id: str, device: str = "cpu", torch_dtype: torch.dtype = torch.float32,
                 adapter_path: str | None = None):
        self.model_id = model_id
        self.adapter_path = adapter_path
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch_dtype)
        if adapter_path is not None:
            # Apply a QLoRA adapter on top of the base model for evaluating
            # the fine-tuned model. The base model is loaded here in plain
            # torch_dtype (not 4-bit) -- standard practice for inference:
            # the adapter was TRAINED against a 4-bit quantized base, but is
            # applied here against the full-precision base, which is fine
            # since the LoRA math (W + scaling * B @ A) is additive and not
            # quantization-specific.
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter_path)
        self.model.to(device)
        self.device = device

    def generate(self, prompt: str, max_new_tokens: int = 256) -> str:
        """TODO, in order:
          1. Wrap `prompt` as a single user message and render it with the
             model's chat template:
                 self.tokenizer.apply_chat_template(
                     [{"role": "user", "content": prompt}],
                     add_generation_prompt=True, tokenize=False,
                 )
             (instruction-tuned models expect their special chat tokens --
             skipping this gives much worse completions).
          2. Tokenize the rendered text with self.tokenizer(..., return_tensors="pt")
             and move the tensors to self.device.
          3. Call self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
             -- greedy decoding keeps eval runs reproducible.
          4. Slice off the input token length from the output before decoding,
             so you return only the NEW tokens, not prompt+answer concatenated.
        """
        rendered = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            tokenize=False,
        )
        inputs = self.tokenizer(rendered, return_tensors="pt").to(self.device)
        output_ids = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
        new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True)


if __name__ == "__main__":
    # Quick sanity check with a tiny, CPU-friendly free model.
    client = HFChatModelClient(model_id="Qwen/Qwen2.5-0.5B-Instruct")
    print(client.generate("What is the capital of France? Answer in one word."))
