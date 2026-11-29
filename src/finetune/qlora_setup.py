"""QLoRA setup: 4-bit quantization config for loading the frozen base model,
and LoRA config defining the small trainable adapter layers.
"""
import torch
from peft import LoraConfig
from transformers import BitsAndBytesConfig


def build_quantization_config() -> BitsAndBytesConfig:
    """Build the 4-bit quantization config for loading the frozen base model.

    TODO: fill in BitsAndBytesConfig(...) with these arguments (library default
    shown for each -- we deliberately override all of them):
      - load_in_4bit=True (library default: False)
          Turns on 4-bit loading at all (vs. the default 16/32-bit).
      - bnb_4bit_quant_type="nf4" (library default: "fp4")
          "nf4" (NormalFloat4) is a quantization scheme designed specifically
          for neural network weights (which tend to follow a roughly normal
          distribution) -- it's the standard choice for QLoRA, generally
          giving better accuracy than the simpler "fp4" alternative.
      - bnb_4bit_compute_dtype=torch.bfloat16 (library default: torch.float32)
          Even though weights are STORED in 4-bit, actual matrix multiplication
          math is temporarily upcast to this dtype during the forward/backward
          pass (4-bit arithmetic directly isn't practical on GPUs). bfloat16
          matches what we're already using elsewhere in this project, and is
          faster than the float32 default on our A10G GPU.
      - bnb_4bit_use_double_quant=True (library default: False)
          "Double quantization" -- quantizes the quantization constants
          themselves for a small additional memory saving (~0.4 bits/param),
          basically free accuracy-wise, standard to leave on.

    Return the constructed BitsAndBytesConfig object.
    """
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

def build_lora_config() -> LoraConfig:
    """Build the LoRA config defining the small trainable adapter layers.

    TODO: fill in LoraConfig(...) with these arguments (peft library default
    shown for each) -- read the explanation for each, then pick a value:
      - r (the "rank", library default: 8): controls the SIZE of the small
          adapter matrices (A, B from our earlier discussion: W + A@B).
          Common choices: 8, 16, 32. Bigger r = more trainable capacity but
          more memory/compute; smaller r = lighter but may underfit. 16 is a
          reasonable default to start (slightly above the library's own default).
      - lora_alpha (library default: 8): a scaling factor applied to the
          adapter's output. Common convention is lora_alpha = 2 * r (so if
          r=16, try lora_alpha=32).
      - lora_dropout (library default: 0.0, i.e. no dropout): dropout
          probability applied inside the adapter layers, for regularization.
          0.05 is a common default.
      - target_modules (library default: None, i.e. must be specified): WHICH
          weight matrices inside each transformer layer get a LoRA adapter
          attached. For Llama-family models, the standard choice is:
          ["q_proj", "k_proj", "v_proj", "o_proj"] (the attention projection
          matrices) -- sometimes also "gate_proj", "up_proj", "down_proj"
          (the MLP layers) for more thorough adaptation.
      - task_type (library default: None, i.e. must be specified): set to
          "CAUSAL_LM". Tells peft this is a causal (autoregressive) language
          model.

    Return the constructed LoraConfig object.
    """
    return LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        task_type="CAUSAL_LM",
    )

if __name__ == "__main__":
    # Quick sanity check: just verify the configs construct without error
    # and print their key fields (no model loading needed for this check).
    bnb_config = build_quantization_config()
    print("Quantization config:", bnb_config)

    lora_config = build_lora_config()
    print("\nLoRA config:", lora_config)
