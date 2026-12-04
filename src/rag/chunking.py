"""Extract text from SEC filing PDFs and split it into overlapping chunks
suitable for embedding + retrieval.
"""
from pypdf import PdfReader


def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract and concatenate all page text from a PDF file.

    TODO:
      1. Create a PdfReader(pdf_path).
      2. For each page in reader.pages, call page.extract_text() (may return
         None for an unreadable page -- skip those, don't crash).
      3. Join all page texts with "\\n" and return the result.
    """
    reader = PdfReader(pdf_path)
    page_texts = [page.extract_text() for page in reader.pages]
    return "\n".join(text for text in page_texts if text)


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """Split `text` into overlapping word-based chunks.

    TODO:
      1. Split `text` into a list of words (text.split()).
      2. Slide a window of `chunk_size` words over the list, stepping by
         (chunk_size - overlap) words each time, joining each window back
         into a string with " ".join(...).
      3. Stop once the window would start past the end of the word list.
      4. Return the list of chunk strings. Skip/drop any empty chunks.
    """
    words = text.split()
    stride = chunk_size - overlap

    chunks = []
    for start in range(0, len(words), stride):
        window = words[start:start + chunk_size]
        if not window:
            break
        chunks.append(" ".join(window))

    return chunks
