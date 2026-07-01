import json

from langchain_google_genai import ChatGoogleGenerativeAI

from config import settings
from database import get_pool

_SYSTEM_PROMPT = """You are a financial analyst extracting dividend information from annual report sections.

Extract:
- Dividend policy (description of the company's approach to dividends)
- Recent dividends (array of {amount, currency, declaration_date, payment_date})
- Payout ratio (as a percentage string, e.g. "45%")

Return a JSON object with keys:
- "policy": string or null
- "recent_dividends": array of objects
- "payout_ratio": string or null

If no dividend information is present, set values to null."""


async def extract_dividends(report_id: str) -> dict:
    pool = await get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            "SELECT chunk_text FROM report_embeddings WHERE report_id = $1 ORDER BY chunk_index",
            report_id,
        )

    if not rows:
        return {"policy": None, "recent_dividends": [], "payout_ratio": None}

    text = "\n\n".join(r["chunk_text"] for r in rows)

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.0-flash",
        google_api_key=settings.gemini_api_key,
        temperature=0.1,
    )

    response = await llm.ainvoke(
        [
            ("system", _SYSTEM_PROMPT),
            ("human", f"Extract dividend information from this annual report:\n\n{text[:100000]}"),
        ]
    )

    result = json.loads(response.content.strip().removeprefix("```json").removesuffix("```").strip())
    return result
