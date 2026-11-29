#!/usr/bin/env bash
# Environment bootstrap for the AWS g5.2xlarge (1x A10G) training instance.
set -euo pipefail

echo "== GPU check =="
nvidia-smi

echo "== Python venv =="
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

echo "== Project dependencies =="
pip install -r requirements.txt

echo "== Hugging Face login =="
hf auth whoami || hf auth login

echo "== Verifying Llama 3.1 access =="
python scripts/verify_llama_access.py

echo "Setup complete. Activate with: source .venv/bin/activate"
