"""Generate the checkpoint presentation deck for the final project.

Run: python scripts/build_checkpoint_ppt.py
Output: reports/checkpoint_presentation.pptx
"""
from pathlib import Path

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

OUT_PATH = Path(__file__).resolve().parent.parent / "reports" / "checkpoint_presentation.pptx"

NAVY = RGBColor(0x0B, 0x25, 0x4E)
ACCENT = RGBColor(0x13, 0x6F, 0x63)
GRAY = RGBColor(0x4A, 0x4A, 0x4A)


def add_title_slide(prs, title, subtitle):
    slide = prs.slides.add_slide(prs.slide_layouts[0])
    slide.shapes.title.text = title
    slide.shapes.title.text_frame.paragraphs[0].font.size = Pt(38)
    slide.shapes.title.text_frame.paragraphs[0].font.color.rgb = NAVY
    slide.placeholders[1].text = subtitle
    return slide


def add_bullet_slide(prs, title, bullets, note=None):
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = title
    slide.shapes.title.text_frame.paragraphs[0].font.color.rgb = NAVY
    body = slide.placeholders[1].text_frame
    body.clear()
    for i, (text, level) in enumerate(bullets):
        p = body.paragraphs[0] if i == 0 else body.add_paragraph()
        p.text = text
        p.level = level
        p.font.size = Pt(20 if level == 0 else 17)
        p.font.color.rgb = GRAY if level else RGBColor(0x1A, 0x1A, 0x1A)
    if note:
        slide.notes_slide.notes_text_frame.text = note
    return slide


def add_code_slide(prs, title, intro, code_text, source_note):
    slide = prs.slides.add_slide(prs.slide_layouts[5])  # Title Only
    slide.shapes.title.text = title
    slide.shapes.title.text_frame.paragraphs[0].font.color.rgb = NAVY

    intro_box = slide.shapes.add_textbox(Inches(0.5), Inches(1.2), Inches(9), Inches(0.6))
    tf = intro_box.text_frame
    tf.word_wrap = True
    tf.text = intro
    tf.paragraphs[0].font.size = Pt(16)
    tf.paragraphs[0].font.color.rgb = GRAY

    code_box = slide.shapes.add_textbox(Inches(0.5), Inches(1.9), Inches(9), Inches(4.3))
    tf2 = code_box.text_frame
    tf2.word_wrap = True
    lines = code_text.strip("\n").split("\n")
    tf2.text = lines[0]
    tf2.paragraphs[0].font.name = "Consolas"
    tf2.paragraphs[0].font.size = Pt(13)
    for line in lines[1:]:
        p = tf2.add_paragraph()
        p.text = line
        p.font.name = "Consolas"
        p.font.size = Pt(13)
    code_box.fill.solid()
    code_box.fill.fore_color.rgb = RGBColor(0xF2, 0xF2, 0xF2)
    code_box.line.color.rgb = RGBColor(0xCC, 0xCC, 0xCC)

    note_box = slide.shapes.add_textbox(Inches(0.5), Inches(6.3), Inches(9), Inches(0.5))
    ntf = note_box.text_frame
    ntf.text = source_note
    ntf.paragraphs[0].font.size = Pt(12)
    ntf.paragraphs[0].font.italic = True
    ntf.paragraphs[0].font.color.rgb = GRAY
    return slide


def build():
    prs = Presentation()
    prs.slide_width = Inches(10)
    prs.slide_height = Inches(7.5)

    add_title_slide(
        prs,
        "PEFT + RAG for Financial LLMs",
        "Checkpoint Presentation — CMU GenAI with LLMs, Final Project\n"
        "Fine-tuning Llama 3 on FinQA/ConvFinQA + Retrieval over SEC Filings",
    )

    add_bullet_slide(
        prs,
        "Research Question",
        [
            ("Do parameter-efficient fine-tuning (PEFT) and retrieval-augmented "
             "generation (RAG) provide complementary benefits for financial LLMs?", 0),
            ("Fine-tune Llama 3 on financial QA tasks (FinQA, ConvFinQA)", 1),
            ("Augment with retrieval over SEC filings (10-K / 10-Q)", 1),
            ("Evaluate generalization on held-out benchmarks: TAT-QA, FinanceBench", 1),
            ("Compare 4 settings: base vs. fine-tuned × no-RAG vs. RAG", 1),
        ],
    )

    add_bullet_slide(
        prs,
        "Tasks & Pipeline",
        [
            ("1. Baseline — zero/few-shot Llama 3.1 8B Instruct on TAT-QA & FinanceBench", 0),
            ("2. PEFT fine-tuning — QLoRA (4-bit) on FinQA + ConvFinQA training splits", 0),
            ("3. Retrieval augmentation — chunk & embed SEC filings, build a vector index", 0),
            ("4. RAG inference — retrieve top-k filing chunks as context at eval time", 0),
            ("5. Evaluation matrix — base/fine-tuned × no-RAG/RAG on TAT-QA & FinanceBench", 0),
            ("6. Metrics — Exact Match, F1, numerical reasoning accuracy, hallucination rate", 0),
        ],
    )

    add_bullet_slide(
        prs,
        "Datasets at a Glance",
        [
            ("Fine-tuning (train the model to reason over financial reports)", 0),
            ("FinQA — single-turn numerical QA over one report (text + table)", 1),
            ("ConvFinQA — multi-turn conversational version of FinQA", 1),
            ("Retrieval corpus (not labeled QA — raw knowledge source for RAG)", 0),
            ("SEC EDGAR filings (10-K / 10-Q) — long unstructured text + tables", 1),
            ("Evaluation (held-out, used only to measure generalization)", 0),
            ("TAT-QA — hybrid tabular + textual QA, finance report excerpts", 1),
            ("FinanceBench — open-book QA over full real-world filings", 1),
        ],
    )

    add_code_slide(
        prs,
        "Fine-tuning Data: FinQA (real example)",
        "Verified record pulled live from the Hugging Face hub — report excerpt + embedded table + question + answer.",
        '''
Context (excerpt): "...net revenue utility following is an
  analysis of the change in net revenue comparing 2015 to
  2014. amount (in millions)."
|                                    | amount ($M) |
| 2014 net revenue                  | 5735        |
| retail electric price             | 187         |
| volume/weather                    | 95          |
| louisiana business combo credits  | -107        |
| other                             | -14 (+ -32, -35)|
| 2015 net revenue                  | 5829        |

Question: "what is the net change in net revenue during
           2015 for entergy corporation?"
Answer: 94.0   (5829 - 5735 = 94)
''',
        "Real record — ChanceFocus/flare-finqa, test split, id=finqa0. huggingface.co/datasets/ChanceFocus/flare-finqa",
    )

    add_code_slide(
        prs,
        "Fine-tuning Data: ConvFinQA (real example)",
        "Verified record pulled live from the Hugging Face hub — shared table, turn-level question, context carried from prior turns.",
        '''
Table (from the filing):
|                        | 2007   | 2006   | 2005   |
| weighted avg exercise  | $60.94 | $37.84 | $25.14 |
|  price per share       |        |        |        |
| expected volatility    | 27%    | 28%    | 28%    |
| risk-free interest rate| 4.1%   | 5.0%   | 3.8%   |

Dialogue 0, turn 0
Question: "what was the weighted average exercise price
           per share in 2007?"
Answer: 60.94
(later turns in the same dialogue re-use this table and
 carry answers forward, e.g. "...and in 2006?")
''',
        "Real record — ChanceFocus/flare-convfinqa, test split, id=convfinqa0. huggingface.co/datasets/ChanceFocus/flare-convfinqa",
    )

    add_code_slide(
        prs,
        "Retrieval Corpus: SEC Filings",
        "10-K / 10-Q filings pulled from EDGAR, chunked into ~200-400 token passages and embedded for retrieval.",
        '''
data/sec_filings/
  raw/AAPL_2023_10K.txt
  raw/MSFT_2023_10K.txt
  chunks/AAPL_2023_10K/chunk_0032.json

chunk_0032.json:
{
  "doc_id": "AAPL_2023_10K",
  "section": "Item 7 - MD&A",
  "text": "Products and Services Performance: iPhone net
           sales decreased 2% during 2023 compared to 2022...",
  "start_char": 48210,
  "end_char": 48610
}
''',
        "Chunking strategy (planned — not yet run): section-aware splitting, ~300 token windows, overlap 50 tokens, sentence-transformers embeddings.",
    )

    add_code_slide(
        prs,
        "Eval Data: TAT-QA (real example)",
        "Verified record pulled live from the Hugging Face hub — table + paragraph + arithmetic question with derivation.",
        '''
Table:
|                     | 2019   | 2018    | Change $  | Change % |
| Impairment of       | $1,910 | $14,740 | $(12,830) | (87%)    |
|   goodwill          |        |         |           |          |

Paragraph: "We recorded a goodwill impairment charge of
$1.9 million in the fourth quarter of 2019... We also
recorded a goodwill impairment charge of $14.7 million in
the third quarter of 2018."

Question: "What is the company's average goodwill
           impairment in 2018 and 2019?"
Derivation: (14,740 + 1,910) / 2   Answer: 8,325 (thousand)
''',
        "Real record — next-tat/TAT-QA (official), validation split, table uid=dc9d...e7f. huggingface.co/datasets/next-tat/TAT-QA",
    )

    add_code_slide(
        prs,
        "Eval Data: FinanceBench (real example)",
        "Verified record pulled live from the Hugging Face hub — open-book question over a full 10-K with cited evidence.",
        '''
Company: 3M   Doc: 3M_2018_10K
Question: "What is the FY2018 capital expenditure amount
           (in USD millions) for 3M? Give a response by
           relying on the details shown in the cash flow
           statement."
Answer: $1577.00

Evidence (from Consolidated Statement of Cash Flows):
"...Depreciation and amortization  1,488  1,544  1,474
   Company pension and postretirement contributions
   (370) (967) (383) ... Purchases of property, plant
   and equipment (PP&E): 2018 = 1,577 ..."
''',
        "Real record — PatronusAI/financebench (official), train split, id=financebench_id_03029. huggingface.co/datasets/PatronusAI/financebench",
    )

    add_bullet_slide(
        prs,
        "Evaluation Tasks (driven by the data)",
        [
            ("From FinQA / ConvFinQA (in-domain, matches fine-tuning distribution)", 0),
            ("Single-step & multi-step numerical reasoning over a table + report text", 1),
            ("Multi-turn conversational QA with context carry-over across turns", 1),
            ("From TAT-QA (out-of-domain table-text transfer)", 0),
            ("Span extraction from text or table cells", 1),
            ("Arithmetic computation (diff, sum, change %, average)", 1),
            ("Counting and comparison questions over tabular data", 1),
            ("From FinanceBench (out-of-domain, long real-world filings)", 0),
            ("Open-book fact lookup across a full 10-K / 10-Q", 1),
            ("Numeric extraction requiring correct section/page localization", 1),
            ("Evidence-grounded answering — enables hallucination-rate scoring", 1),
            ("With retrieval (RAG) enabled on top of any of the above", 0),
            ("Retrieval-grounded QA — answer using retrieved SEC filing chunks as context", 1),
        ],
    )

    add_bullet_slide(
        prs,
        "Evaluation Metrics",
        [
            ("Exact Match (EM) — normalized string match to gold answer", 0),
            ("F1 — token-level overlap between predicted and gold answer", 0),
            ("Numerical reasoning accuracy — correctness of the computed numeric value "
             "(tolerant of formatting / rounding)", 0),
            ("Hallucination rate — fraction of answers citing facts/numbers not "
             "supported by the provided context or retrieved evidence", 0),
        ],
    )

    add_bullet_slide(
        prs,
        "Model & Compute Setup",
        [
            ("Base model: Llama 3.1 8B Instruct (meta-llama/Llama-3.1-8B-Instruct)", 0),
            ("Access granted via Meta's Llama 3.1 Models & Evals collection on Hugging Face", 1),
            ("Fine-tuning: 4-bit QLoRA (PEFT) — fits comfortably on a single A10G", 0),
            ("Compute: AWS g5.2xlarge (1x A10G, 24GB VRAM)", 0),
            ("Retrieval: sentence-transformers embeddings + FAISS / Chroma vector store", 0),
        ],
    )

    add_bullet_slide(
        prs,
        "Status & Next Steps",
        [
            ("Done", 0),
            ("Repo scaffolding (configs/, data/, src/, scripts/, reports/)", 1),
            ("Hugging Face access granted for Llama 3.1 collection", 1),
            ("AWS environment bootstrap + access-verification scripts", 1),
            ("Explored & understood FinQA, ConvFinQA, TAT-QA, FinanceBench schemas with real samples", 1),
            ("Next", 0),
            ("Download FinQA, ConvFinQA, TAT-QA, FinanceBench, sample SEC filings", 1),
            ("Run zero/few-shot baseline on TAT-QA & FinanceBench", 1),
            ("QLoRA fine-tune on FinQA + ConvFinQA", 1),
            ("Build SEC filing retrieval index; wire up RAG inference", 1),
        ],
    )

    closing = prs.slides.add_slide(prs.slide_layouts[0])
    closing.shapes.title.text = "Questions?"
    closing.shapes.title.text_frame.paragraphs[0].font.color.rgb = NAVY
    closing.placeholders[1].text = "Thank you"

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUT_PATH)
    print(f"Saved: {OUT_PATH}")


if __name__ == "__main__":
    build()
