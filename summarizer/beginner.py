from langchain_google_genai import ChatGoogleGenerativeAI

from config import settings
from database import get_pool

_SYSTEM_PROMPT = """You are a financial educator explaining an annual report to a complete beginner.

Write a simple, jargon-free explanation (2-3 paragraphs) covering:
- What the company does and how it makes money (in plain terms)
- Whether the company appears to be doing well (revenue, profits, growth)
- Any concerns or risks a beginner should know about

Use analogies and simple language. Avoid financial jargon. Explain any necessary terms briefly."""


async def generate_beginner_summary(report_id: str, company_id: str) -> dict:
    pool = await get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            "SELECT chunk_text FROM report_embeddings WHERE report_id = $1 ORDER BY chunk_index",
            report_id,
        )

    if not rows:
        return {"company_id": company_id, "summary_type": "beginner", "content": None}

    text = "\n\n".join(r["chunk_text"] for r in rows)

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.0-flash",
        google_api_key=settings.gemini_api_key,
        temperature=0.3,
    )

    response = await llm.ainvoke(
        [
            ("system", _SYSTEM_PROMPT),
            ("human", f"Explain this annual report in simple terms for a beginner:\n\n{text[:100000]}"),
        ]
    )

    content = response.content.strip()

    async with pool.acquire() as conn:
        await conn.execute(
            """
            INSERT INTO ai_company_summaries (company_id, summary_type, content)
            VALUES ($1, $2, $3)
            ON CONFLICT (company_id, summary_type) DO UPDATE SET content = $3, created_at = NOW()
            """,
            company_id,
            "beginner",
            content,
        )

    return {"company_id": company_id, "summary_type": "beginner", "content": content}
