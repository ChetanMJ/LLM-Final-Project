"""Evaluate RAG retrieval quality (Recall@k) against FinanceBench's own gold
evidence_text, without calling any LLM -- pure embedding + search check.

For each question, retrieves the top-k chunks (scoped to the question's
filing via doc_name) and checks whether the gold evidence text substantially
overlaps with any retrieved chunk. This tells us whether chunking/embedding
is capable of surfacing the right information, before spending GPU time on
full RAG-augmented generation.

Run:
    python -m scripts.eval_rag_retrieval --split dev --k 5    # tuning only
    python -m scripts.eval_rag_retrieval --split eval --k 5   # final, honest report

The first DEV_SIZE questions (by dataset order) are reserved as a "dev" set
for tuning retrieval parameters like k -- NEVER look at --split eval results
until k is already fixed, to avoid tuning against the same data we report on.
This doesn't collide with run_baseline_eval.py's few-shot exemplars, which
are drawn from the END of this same dataset (build_financebench_exemplars).
"""
import argparse
import re

from datasets import load_dataset
from sentence_transformers import SentenceTransformer

from src.rag.retriever import EMBEDDING_MODEL_ID, load_index, retrieve

INDEX_DIR = "data/processed/rag_index"
NUMBER_RE = re.compile(r"\(?-?\$?[\d,]+\.?\d*\)?%?")
DEV_SIZE = 20
WORD_OVERLAP_FALLBACK_THRESHOLD = 0.6  # fixed a priori, not tuned against either split


def normalize_words(text: str) -> set[str]:
    return set(text.lower().split())


def extract_all_numbers(text: str) -> list[float]:
    """Find every number-looking token in `text`, same cleaning rules as
    src.eval.metrics.extract_number (commas, $, %, parens-as-negative), but
    returning ALL matches instead of just the first.
    """
    numbers = []
    for token in NUMBER_RE.findall(text):
        is_negative = token.startswith("(") and ")" in token
        cleaned = token.replace("(", "").replace(")", "").replace("$", "").replace(",", "").replace("%", "")
        if not cleaned or cleaned == "-":
            continue
        value = float(cleaned)
        numbers.append(-abs(value) if is_negative else value)
    return numbers


def is_recalled(evidence_text: str, retrieved_chunks: list[dict], threshold: float = 0.6) -> bool:
    """A chunk "recalls" the evidence if most of the evidence's words appear
    in it (word-overlap proxy, since chunk boundaries won't exactly match
    FinanceBench's own extracted evidence span).
    """
    evidence_words = normalize_words(evidence_text)
    if not evidence_words:
        return False

    for chunk in retrieved_chunks:
        chunk_words = normalize_words(chunk["text"])
        overlap = len(evidence_words & chunk_words) / len(evidence_words)
        if overlap >= threshold:
            return True

    return False


def is_recalled_numeric(evidence_text: str, retrieved_chunks: list[dict], tolerance: float = 0.01) -> bool:
    """A chunk "recalls" the evidence if it contains at least one of the
    specific numbers mentioned in the evidence text (within a relative
    tolerance) -- a much more targeted proxy than generic word overlap,
    since what actually matters is whether the LLM can find the figure it
    needs. Falls back to False (not counted) if evidence_text has no numbers.
    """
    evidence_numbers = extract_all_numbers(evidence_text)
    if not evidence_numbers:
        return False

    for chunk in retrieved_chunks:
        chunk_numbers = extract_all_numbers(chunk["text"])
        for ev_num in evidence_numbers:
            for chunk_num in chunk_numbers:
                if ev_num == 0:
                    if chunk_num == 0:
                        return True
                    continue
                if abs(ev_num - chunk_num) / abs(ev_num) <= tolerance:
                    return True

    return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--split", choices=["dev", "eval"], required=True,
                         help="dev = first %d questions, for tuning k only. eval = held-out remainder, for final reporting." % DEV_SIZE)
    args = parser.parse_args()

    index, metadata = load_index(INDEX_DIR)
    indexed_doc_names = {m["doc_name"] for m in metadata}
    model = SentenceTransformer(EMBEDDING_MODEL_ID)
    dataset = load_dataset("PatronusAI/financebench", split="train")
    rows = dataset.select(range(DEV_SIZE)) if args.split == "dev" else dataset.select(range(DEV_SIZE, len(dataset)))

    hits = 0
    total = 0
    skipped = 0

    for row in rows:
        doc_name = row["doc_name"]
        if doc_name not in indexed_doc_names:
            skipped += 1
            continue

        evidence_text = row["evidence"][0]["evidence_text"]
        retrieved = retrieve(row["question"], index, metadata, model, k=args.k, doc_name=doc_name)

        total += 1
        if is_recalled_numeric(evidence_text, retrieved):
            hits += 1
        else:
            no_number_fallback = not extract_all_numbers(evidence_text)
            if no_number_fallback and is_recalled(evidence_text, retrieved, threshold=WORD_OVERLAP_FALLBACK_THRESHOLD):
                hits += 1

    print(f"[{args.split}] Recall@{args.k}: {hits}/{total} = {hits / total:.2%} ({skipped} questions skipped, filing not in corpus)")


if __name__ == "__main__":
    main()
