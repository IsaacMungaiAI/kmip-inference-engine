from pathlib import Path

_SYSTEM_PROMPT = (Path(__file__).resolve().parent.parent / "prompts" / "assistant.txt").read_text()


def build_prompt(question: str, chunks: list[dict]) -> list[tuple[str, str]]:
    context_parts = []
    for i, chunk in enumerate(chunks, 1):
        context_parts.append(f"[Excerpt {i}]\n{chunk['chunk_text']}")

    context = "\n\n".join(context_parts)

    return [
        ("system", _SYSTEM_PROMPT),
        ("human", f"Context from annual report:\n{context}\n\nQuestion: {question}"),
    ]
