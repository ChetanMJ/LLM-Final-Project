"""Break down baseline eval results by answer_type for reporting.

Usage:
    python scripts/analyze_results.py reports/results_tatqa_Llama-3.1-8B-Instruct_k0_openbook.csv
"""
import sys

import pandas as pd


def analyze(csv_path: str) -> None:
    df = pd.read_csv(csv_path, dtype=str)

    def is_correct(row: pd.Series) -> bool:
        if row.get("numeric_correct") in ("True", "False"):
            return row["numeric_correct"] == "True"
        if row.get("exact_match") in ("True", "False"):
            return row["exact_match"] == "True"
        return False

    df["correct"] = df.apply(is_correct, axis=1)
    df["f1"] = pd.to_numeric(df["f1"], errors="coerce")

    print(f"=== {csv_path} ===\n")

    print("Accuracy by answer_type (numeric_correct OR exact_match):")
    print(df.groupby("answer_type")["correct"].agg(["count", "mean"]).round(3))

    print("\nAverage F1 by answer_type (only rows scored via F1):")
    f1_rows = df[df["f1"].notna()]
    print(f1_rows.groupby("answer_type")["f1"].agg(["count", "mean"]).round(3))

    print("\nHallucination rate by answer_type (only eligible rows):")
    hall_rows = df[df["hallucinated"].isin(["True", "False"])]
    hall_rate = hall_rows.groupby("answer_type")["hallucinated"].apply(lambda s: (s == "True").mean())
    print(hall_rate.round(3))


if __name__ == "__main__":
    analyze(sys.argv[1])
