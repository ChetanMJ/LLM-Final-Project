"""Plot the QLoRA training loss curve from a saved trainer_state.json.

Run:
    python scripts/plot_training_loss.py reports/trainer_state.json
"""
import argparse
import json

import matplotlib.pyplot as plt


def plot_loss(trainer_state_path: str, output_path: str) -> None:
    with open(trainer_state_path) as f:
        state = json.load(f)

    log_history = state["log_history"]
    # Only entries with a "loss" key are training-step logs (the final
    # summary entry has "train_loss" instead, and we skip that one).
    steps = [entry["step"] for entry in log_history if "loss" in entry]
    losses = [entry["loss"] for entry in log_history if "loss" in entry]

    plt.figure(figsize=(10, 5))
    plt.plot(steps, losses, linewidth=1)
    plt.xlabel("Training step")
    plt.ylabel("Loss")
    plt.title("QLoRA Fine-tuning Loss (Llama 3.1 8B on FinQA + ConvFinQA)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"Saved loss curve to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("trainer_state_path")
    parser.add_argument("--output", default="reports/qlora_training_loss.png")
    args = parser.parse_args()
    plot_loss(args.trainer_state_path, args.output)


if __name__ == "__main__":
    main()
