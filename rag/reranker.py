_TOP_K_FINAL = 5


async def rerank_chunks(question: str, chunks: list[dict]) -> list[dict]:
    if not chunks:
        return []

    scored = []
    for chunk in chunks:
        text = chunk["chunk_text"]
        overlap = len(set(question.lower().split()) & set(text.lower().split()))
        scored.append((chunk, overlap))

    scored.sort(key=lambda x: x[1], reverse=True)
    return [c for c, _ in scored[:_TOP_K_FINAL]]
