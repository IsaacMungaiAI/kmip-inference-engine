from langchain_google_genai import ChatGoogleGenerativeAI

from config import settings
from database import get_pool

_SYSTEM_PROMPT = """You are a senior financial analyst producing an executive summary of an annual report.

Write a concise high-level overview (2-3 paragraphs) covering:
- Company strategy and business model
- Financial health and key performance metrics
- Major risks and challenges
- Future outlook and guidance

Use formal, professional language suitable for C-suite readers. Be direct and data-driven."""


async def generate_executive_summary(report_id: str, company_id: str) -> dict:
    pool = await get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            "SELECT chunk_text FROM report_embeddings WHERE report_id = $1 ORDER BY chunk_index",
            report_id,
        )

    if not rows:
        return {"company_id": company_id, "summary_type": "executive", "content": None}

    text = "\n\n".join(r["chunk_text"] for r in rows)

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.0-flash",
        google_api_key=settings.gemini_api_key,
        temperature=0.2,
    )

    response = await llm.ainvoke(
        [
            ("system", _SYSTEM_PROMPT),
            ("human", f"Generate an executive summary from this annual report:\n\n{text[:100000]}"),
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
            "executive",
            content,
        )

    return {"company_id": company_id, "summary_type": "executive", "content": content}
