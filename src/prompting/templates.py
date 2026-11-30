"""Zero-shot prompt templates for TAT-QA and FinanceBench.

The same template serves two purposes:
  1. Normal zero-shot baseline: question + full context -> prompt
  2. Contamination closed-book probe: question only, context withheld
     (pass include_context=False) -- see README/project notes on why this
     matters before trusting baseline numbers.
"""


def _format_table(table: list[list[str]]) -> str:
    """Render a TAT-QA raw 2D table as a simple pipe-separated text table."""
    return "\n".join(" | ".join(str(cell) for cell in row) for row in table)


def format_tatqa_prompt(
    table: list[list[str]],
    paragraphs: list[dict],
    question: str,
    include_context: bool = True,
) -> str:
    """Build a zero-shot prompt for a single TAT-QA question.

    TODO: write the instruction text. Things to decide and include:
      - Tell the model it's a financial QA assistant.
      - If include_context: include the table (use _format_table) and the
        paragraph text. If not include_context: omit them entirely (this is
        the contamination probe -- the model must answer blind).
      - Tell the model HOW to format its answer (e.g. "respond with only the
        final number or words, no explanation") -- this matters a lot for
        how easy it is to score with exact-match later.
      - Insert `question` at the end.
    Return the full prompt string.
    """
    instructions = (
        "You are a financial analyst assistant. Answer the question using "
        "numerical reasoning where needed (e.g. addition, subtraction, "
        "percentage change). Keep your reasoning brief, then end your "
        "response with a single line in the exact form:\n"
        "Final Answer: <answer>\n"
    )

    if include_context:
        paragraph_text = "\n".join(p["text"] for p in paragraphs)
        context_block = (
            f"Table:\n{_format_table(table)}\n\n"
            f"Paragraphs:\n{paragraph_text}\n\n"
        )
    else:
        context_block = ""

    return f"{instructions}\n{context_block}Question: {question}\n"


def format_financebench_prompt(
    evidence_text: str,
    question: str,
    include_context: bool = True,
) -> str:
    """Build a zero-shot prompt for a single FinanceBench question.

    TODO: same considerations as above. Note: FinanceBench answers can be a
    short number OR a multi-step reasoning paragraph (see `question_type` in
    explore_datasets.py output), so you may want to instruct the model to
    show its work but put the FINAL answer on its own clearly-marked last
    line (e.g. "Final Answer: ...") so eval code can extract it reliably
    regardless of answer shape.
    """
    instructions = (
        "You are a financial analyst assistant. Answer the question about a "
        "company's public SEC filing. If the question requires a computed "
        "metric (e.g. a ratio or percentage), show the formula and numbers "
        "you used, then end your response with a single line in the exact "
        "form:\n"
        "Final Answer: <answer>\n"
    )

    if include_context:
        context_block = f"Filing excerpt:\n{evidence_text}\n\n"
    else:
        context_block = ""

    return f"{instructions}\n{context_block}Question: {question}\n"


if __name__ == "__main__":
    # Quick sanity check: load one real example from each dataset and print
    # the prompt your templates produce, with and without context.
    from datasets import load_dataset

    tatqa_row = load_dataset("next-tat/TAT-QA", split="train")[0]
    tatqa_question = tatqa_row["questions"][0]["question"]
    print("=== TAT-QA prompt (with context) ===")
    print(format_tatqa_prompt(tatqa_row["table"]["table"], tatqa_row["paragraphs"], tatqa_question))
    print("\n=== TAT-QA prompt (closed-book / contamination probe) ===")
    print(format_tatqa_prompt(tatqa_row["table"]["table"], tatqa_row["paragraphs"], tatqa_question, include_context=False))

    fb_row = load_dataset("PatronusAI/financebench", split="train")[0]
    fb_evidence = fb_row["evidence"][0]["evidence_text"]
    print("\n=== FinanceBench prompt (with context) ===")
    print(format_financebench_prompt(fb_evidence, fb_row["question"]))
    print("\n=== FinanceBench prompt (closed-book / contamination probe) ===")
    print(format_financebench_prompt(fb_evidence, fb_row["question"], include_context=False))


def _format_tatqa_example_block(table, paragraphs, question, answer_text) -> str:
    """Render one COMPLETE worked TAT-QA example (context+question+answer),
    used as a few-shot exemplar shown to the model before the real question."""
    paragraph_text = "\n".join(p["text"] for p in paragraphs)
    return (
        f"Table:\n{_format_table(table)}\n\n"
        f"Paragraphs:\n{paragraph_text}\n\n"
        f"Question: {question}\n"
        f"Final Answer: {answer_text}\n"
    )


def format_tatqa_fewshot_prompt(exemplars, table, paragraphs, question, include_context=True) -> str:
    """Few-shot version of format_tatqa_prompt: shows `exemplars` (already-solved
    examples) before the real question.

    `exemplars` is a list of dicts: {"table", "paragraphs", "question", "answer_text"}
    """
    instructions = (
        "You are a financial analyst assistant. Answer the question using "
        "numerical reasoning where needed (e.g. addition, subtraction, "
        "percentage change). Keep your reasoning brief, then end your "
        "response with a single line in the exact form:\n"
        "Final Answer: <answer>\n"
    )

    exemplar_blocks = "\n---\n".join(
        _format_tatqa_example_block(ex["table"], ex["paragraphs"], ex["question"], ex["answer_text"])
        for ex in exemplars
    )

    if include_context:
        paragraph_text = "\n".join(p["text"] for p in paragraphs)
        context_block = f"Table:\n{_format_table(table)}\n\nParagraphs:\n{paragraph_text}\n\n"
    else:
        context_block = ""

    return (
        f"{instructions}\n"
        f"Here are some example questions and answers:\n\n{exemplar_blocks}\n---\n\n"
        f"Now answer this question:\n\n{context_block}Question: {question}\n"
    )


def _format_financebench_example_block(evidence_text, question, answer_text) -> str:
    """Render one COMPLETE worked FinanceBench example, used as a few-shot exemplar."""
    return (
        f"Filing excerpt:\n{evidence_text}\n\n"
        f"Question: {question}\n"
        f"Final Answer: {answer_text}\n"
    )


def format_financebench_fewshot_prompt(exemplars, evidence_text, question, include_context=True) -> str:
    """Few-shot version of format_financebench_prompt.

    `exemplars` is a list of dicts: {"evidence_text", "question", "answer_text"}
    """
    instructions = (
        "You are a financial analyst assistant. Answer the question about a "
        "company's public SEC filing. If the question requires a computed "
        "metric (e.g. a ratio or percentage), show the formula and numbers "
        "you used, then end your response with a single line in the exact "
        "form:\n"
        "Final Answer: <answer>\n"
    )

    exemplar_blocks = "\n---\n".join(
        _format_financebench_example_block(ex["evidence_text"], ex["question"], ex["answer_text"])
        for ex in exemplars
    )

    context_block = f"Filing excerpt:\n{evidence_text}\n\n" if include_context else ""

    return (
        f"{instructions}\n"
        f"Here are some example questions and answers:\n\n{exemplar_blocks}\n---\n\n"
        f"Now answer this question:\n\n{context_block}Question: {question}\n"
    )


def format_finqa_prompt(query: str) -> str:
    """Build a zero-shot prompt for a single FinQA question. `query` already
    contains the context + question combined (that's how FinQA ships it),
    so we just add our own answer-formatting instruction on top."""
    instructions = (
        "You are a financial analyst assistant. Answer the question using "
        "numerical reasoning where needed. Keep your reasoning brief, then "
        "end your response with a single line in the exact form:\n"
        "Final Answer: <answer>\n"
    )
    return f"{instructions}\n{query}\n"


def _format_finqa_example_block(query: str, answer: str) -> str:
    return f"{query}\nFinal Answer: {answer}\n"


def format_finqa_fewshot_prompt(exemplars: list[dict], query: str) -> str:
    """`exemplars` is a list of dicts: {"query", "answer"}."""
    instructions = (
        "You are a financial analyst assistant. Answer the question using "
        "numerical reasoning where needed. Keep your reasoning brief, then "
        "end your response with a single line in the exact form:\n"
        "Final Answer: <answer>\n"
    )
    exemplar_blocks = "\n---\n".join(
        _format_finqa_example_block(ex["query"], ex["answer"]) for ex in exemplars
    )
    return (
        f"{instructions}\n"
        f"Here are some example questions and answers:\n\n{exemplar_blocks}\n---\n\n"
        f"Now answer this question:\n\n{query}\n"
    )


def format_convfinqa_prompt(instruction: str, input_text: str) -> str:
    """Build a zero-shot prompt for a single ConvFinQA question. `input_text`
    already contains the context + conversation history + final question."""
    formatting_instruction = (
        "Keep your reasoning brief, then end your response with a single "
        "line in the exact form:\nFinal Answer: <answer>\n"
    )
    return f"{instruction}\n{formatting_instruction}\n{input_text}\n"


def _format_convfinqa_example_block(input_text: str, output: str) -> str:
    return f"{input_text}\nFinal Answer: {output}\n"


def format_convfinqa_fewshot_prompt(exemplars: list[dict], instruction: str, input_text: str) -> str:
    """`exemplars` is a list of dicts: {"input", "output"}."""
    formatting_instruction = (
        "Keep your reasoning brief, then end your response with a single "
        "line in the exact form:\nFinal Answer: <answer>\n"
    )
    exemplar_blocks = "\n---\n".join(
        _format_convfinqa_example_block(ex["input"], ex["output"]) for ex in exemplars
    )
    return (
        f"{instruction}\n{formatting_instruction}\n"
        f"Here are some example questions and answers:\n\n{exemplar_blocks}\n---\n\n"
        f"Now answer this question:\n\n{input_text}\n"
    )

