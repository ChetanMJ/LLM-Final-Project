"""Download the SEC filing PDFs referenced by FinanceBench, to build a real
retrieval corpus for RAG (per the README's data/sec_filings/ plan).

Each FinanceBench row includes a "doc_link" pointing directly to the filing
PDF (e.g. hosted on the company's investor relations site) -- we don't need
to search SEC EDGAR ourselves, just download these directly.

Run:
    python -m scripts.download_sec_filings
"""
import os
import time

import requests
from datasets import load_dataset

OUTPUT_DIR = "data/sec_filings/raw"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Accept": "application/pdf,text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}


def get_unique_filings() -> list[dict]:
    """Load FinanceBench and return one entry per unique doc_name, each a dict
    with {"doc_name": ..., "doc_link": ...}.

    TODO:
      1. Load the FinanceBench dataset ("PatronusAI/financebench", split="train").
      2. Walk through all rows, collecting the FIRST (doc_name, doc_link) pair
         seen for each unique doc_name (duplicate rows reference the same
         filing, since multiple questions can come from one document -- we
         only need to download each filing once).
      3. Return a list of dicts: [{"doc_name": ..., "doc_link": ...}, ...]
    """
    dataset = load_dataset("PatronusAI/financebench", split="train")

    seen = {}
    for row in dataset:
        if row["doc_name"] not in seen:
            seen[row["doc_name"]] = row["doc_link"]

    return [{"doc_name": name, "doc_link": link} for name, link in seen.items()]

def download_filing(doc_name: str, doc_link: str, output_dir: str) -> bool:
    """Download a single filing PDF to `output_dir/{doc_name}.pdf`.

    TODO:
      1. Build the destination path: os.path.join(output_dir, f"{doc_name}.pdf")
      2. If the file already exists, skip (return True) -- don't re-download
         (makes this script safely re-runnable if it's interrupted partway).
      3. Otherwise, call requests.get(doc_link, headers={"User-Agent": USER_AGENT},
         timeout=30) -- a realistic User-Agent header is often required to
         avoid a 403 from the hosting site.
      4. If the response is ok (response.ok), write response.content to the
         destination file in binary mode ("wb") and return True.
      5. If it fails, print a warning including doc_name and the response
         status code, and return False -- don't raise, so one bad link
         doesn't stop the rest of the downloads.
    """
    dest_path = os.path.join(output_dir, f"{doc_name}.pdf")

    if os.path.exists(dest_path):
        return True

    try:
        response = requests.get(doc_link, headers=HEADERS, timeout=30)
    except requests.exceptions.RequestException as e:
        print(f"Warning: failed to download {doc_name} ({e})")
        return False

    if response.ok:
        with open(dest_path, "wb") as f:
            f.write(response.content)
        return True

    print(f"Warning: failed to download {doc_name} (status {response.status_code})")
    return False


def main() -> None:
    """Download all unique FinanceBench filing PDFs into data/sec_filings/raw/.

    TODO:
      1. os.makedirs(OUTPUT_DIR, exist_ok=True)
      2. filings = get_unique_filings()
      3. Print how many unique filings were found.
      4. Loop over filings, calling download_filing() for each, tracking how
         many succeeded vs. failed. Add a short time.sleep(...) (e.g. 0.5s)
         between requests to be polite to the hosting servers.
      5. Print a final summary: "X/Y filings downloaded successfully."
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    filings = get_unique_filings()
    print(f"Found {len(filings)} unique filings")

    succeeded = 0
    for filing in filings:
        if download_filing(filing["doc_name"], filing["doc_link"], OUTPUT_DIR):
            succeeded += 1
        time.sleep(0.5)

    print(f"{succeeded}/{len(filings)} filings downloaded successfully.")

if __name__ == "__main__":
    main()
