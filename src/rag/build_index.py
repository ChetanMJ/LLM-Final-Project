"""Build a FAISS retrieval index over all SEC filing PDFs in
data/sec_filings/raw/, for RAG-augmented FinanceBench prompting.

Run:
    python -m src.rag.build_index
"""
import glob
import os

from sentence_transformers import SentenceTransformer

from src.rag.chunking import chunk_text, extract_text_from_pdf
from src.rag.retriever import EMBEDDING_MODEL_ID, build_faiss_index, embed_chunks, save_index

RAW_DIR = "data/sec_filings/raw"
INDEX_DIR = "data/processed/rag_index"


def main() -> None:
    pdf_paths = sorted(glob.glob(os.path.join(RAW_DIR, "*.pdf")))
    print(f"Found {len(pdf_paths)} filing PDFs in {RAW_DIR}")

    chunks: list[str] = []
    metadata: list[dict] = []

    for pdf_path in pdf_paths:
        doc_name = os.path.splitext(os.path.basename(pdf_path))[0]
        try:
            text = extract_text_from_pdf(pdf_path)
        except Exception as e:
            print(f"Warning: skipping {doc_name}, failed to extract text ({e})")
            continue
        doc_chunks = chunk_text(text)
        for doc_chunk in doc_chunks:
            chunks.append(doc_chunk)
            metadata.append({"doc_name": doc_name, "text": doc_chunk})
        print(f"{doc_name}: {len(doc_chunks)} chunks")

    print(f"Total chunks: {len(chunks)}. Embedding with {EMBEDDING_MODEL_ID}...")
    model = SentenceTransformer(EMBEDDING_MODEL_ID)
    embeddings = embed_chunks(chunks, model)

    print("Building FAISS index...")
    index = build_faiss_index(embeddings)

    save_index(index, metadata, INDEX_DIR)
    print(f"Saved index + metadata for {len(chunks)} chunks to {INDEX_DIR}")


if __name__ == "__main__":
    main()
