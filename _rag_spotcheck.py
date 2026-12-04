from sentence_transformers import SentenceTransformer
from src.rag.retriever import load_index, retrieve, EMBEDDING_MODEL_ID
from datasets import load_dataset

dataset = load_dataset('PatronusAI/financebench', split='train')
row = dataset[0]
print('doc_name:', row['doc_name'])
print('question:', row['question'])
print('gold evidence:', row['evidence'][0]['evidence_text'][:300])
print()

index, metadata = load_index('data/processed/rag_index')
model = SentenceTransformer(EMBEDDING_MODEL_ID)
results = retrieve(row['question'], index, metadata, model, k=5)
for i, r in enumerate(results):
    print(f"--- result {i} (doc={r['doc_name']}, dist={r['distance']:.3f}) ---")
    print(r['text'][:300])
    print()
