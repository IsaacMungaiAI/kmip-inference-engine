from langchain_google_genai import ChatGoogleGenerativeAI

from config import settings
from database import get_pool

_SYSTEM_PROMPT = """You are a financial analyst preparing an investor-focused summary of an annual report.

Write a detailed analysis (3-4 paragraphs) covering:
- Revenue trends and profitability
- Dividend policy and shareholder returns
- Competitive position and market share
- Growth catalysts and risks
- Key financial figures and ratios

Use language suitable for current and potential investors. Be objective and highlight both strengths and concerns."""


async def generate_investor_summary(report_id: str, company_id: str) -> dict:
    pool = await get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            "SELECT chunk_text FROM report_embeddings WHERE report_id = $1 ORDER BY chunk_index",
            report_id,
        )

    if not rows:
        return {"company_id": company_id, "summary_type": "investor", "content": None}

    text = "\n\n".join(r["chunk_text"] for r in rows)

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.0-flash",
        google_api_key=settings.gemini_api_key,
        temperature=0.2,
    )

    response = await llm.ainvoke(
        [
            ("system", _SYSTEM_PROMPT),
            ("human", f"Generate an investor-focused summary from this annual report:\n\n{text[:100000]}"),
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
            "investor",
            content,
        )

    return {"company_id": company_id, "summary_type": "investor", "content": content}
