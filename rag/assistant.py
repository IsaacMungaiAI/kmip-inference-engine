from langchain_google_genai import ChatGoogleGenerativeAI

from config import settings
from database import get_pool
from rag.prompt_builder import build_prompt
from rag.reranker import rerank_chunks
from rag.retriever import retrieve_chunks


async def answer_question(
    company_id: str,
    question: str,
    report_id: str | None = None,
) -> dict:
    chunks = await retrieve_chunks(
        question=question,
        company_id=report_id,
        top_k=10,
    )

    reranked = await rerank_chunks(question, chunks)
    prompt = build_prompt(question, reranked)

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.0-flash",
        google_api_key=settings.gemini_api_key,
        temperature=0.1,
    )

    response = await llm.ainvoke(prompt)
    answer = response.content.strip()

    pool = await get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            INSERT INTO ai_questions (company_id, question, answer)
            VALUES ($1, $2, $3)
            RETURNING id
            """,
            company_id,
            question,
            answer,
        )
        question_id = row["id"]

    return {
        "id": str(question_id),
        "company_id": company_id,
        "question": question,
        "answer": answer,
        "sources": [
            {"chunk_index": c["chunk_index"], "score": c["score"]}
            for c in reranked
        ],
    }
