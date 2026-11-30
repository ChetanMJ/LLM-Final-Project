"""Compute summary metrics (numerical accuracy, EM, F1) from a results CSV.

This is THE standard way final numbers get derived from any eval run's saved
predictions -- it calls the exact same aggregate_scores() function that the
eval runners (run_baseline_eval.py / run_finetune_eval.py) use internally.
There's only one implementation of "how do we score a batch of predictions",
so results can be recomputed anytime (e.g. after a metrics.py bug fix) and
will always match what a live run would have reported with that same code.

Run:
    python -m scripts.compute_metrics reports/results_finqa_Llama-3.1-8B-Instruct_k0.csv
    python -m scripts.compute_metrics reports/results_*.csv   # multiple files
"""
import argparse
import csv
import glob

from src.eval.metrics import aggregate_scores


def print_metrics(path: str) -> None:
    rows = list(csv.DictReader(open(path)))
    scores = aggregate_scores(rows)

    print(f"=== {path} ===")
    print(f"Total rows: {len(rows)}")
    if scores["numeric_total"]:
        print(f"Numerical accuracy: {scores['numeric_correct']}/{scores['numeric_total']} = {scores['numeric_accuracy']:.2%}")
    if scores["text_total"]:
        print(f"Exact match: {scores['em_correct']}/{scores['text_total']} = {scores['exact_match']:.2%}")
        print(f"Average F1: {scores['avg_f1']:.3f}")
    print()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_paths", nargs="+", help="One or more CSV paths (glob patterns supported)")
    args = parser.parse_args()

    paths = []
    for pattern in args.csv_paths:
        matches = glob.glob(pattern)
        paths.extend(matches if matches else [pattern])

    for path in paths:
        print_metrics(path)


if __name__ == "__main__":
    main()
