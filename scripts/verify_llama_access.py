"""Verify GPU availability and Hugging Face access to the Llama 3.1 model gate."""
import sys

import torch
from huggingface_hub import whoami
from transformers import AutoConfig, AutoTokenizer

MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"


def main() -> int:
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    try:
        user = whoami()
        print(f"Hugging Face user: {user.get('name', user)}")
    except Exception as e:
        print(f"Hugging Face login check failed: {e}")
        return 1

    try:
        AutoConfig.from_pretrained(MODEL_ID)
        AutoTokenizer.from_pretrained(MODEL_ID)
        print(f"Access confirmed for {MODEL_ID}")
    except Exception as e:
        print(f"Could not access {MODEL_ID}: {e}")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
