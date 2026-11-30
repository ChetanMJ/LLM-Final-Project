import csv
from src.eval.metrics import extract_number, numerical_accuracy

zero = list(csv.DictReader(open("reports/results_finqa_Llama-3.1-8B-Instruct_k0.csv")))
few = list(csv.DictReader(open("reports/results_finqa_Llama-3.1-8B-Instruct_k2_openbook.csv")))

flipped_indices = []
for i, (z, f) in enumerate(zip(zero, few)):
    if z["answer_type"] != "arithmetic":
        continue
    ref = extract_number(z["reference"])
    if ref is None:
        continue
    if numerical_accuracy(z["prediction"], ref) and not numerical_accuracy(f["prediction"], ref):
        flipped_indices.append(i)

print(f"Flipped indices (first 10 of {len(flipped_indices)}): {flipped_indices[:10]}")
