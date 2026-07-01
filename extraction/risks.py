import json

from langchain_google_genai import ChatGoogleGenerativeAI

from config import settings
from database import get_pool

_EXTRACTION_SYSTEM_PROMPT = """You are a financial analyst extracting business risks from annual report sections.

Extract the key risks and uncertainties the company faces, including:
- Regulatory risks
- Market/competitive risks
- Operational risks
- Credit/liquidity risks
- Macroeconomic risks

Return a JSON object with a single key "risks" containing an array of strings, each describing a specific risk factor.

If no risk information is present, return {"risks": []}."""


async def extract_risks(report_id: str) -> dict:
    pool = await get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            "SELECT chunk_text FROM report_embeddings WHERE report_id = $1 ORDER BY chunk_index",
            report_id,
        )

    if not rows:
        return {"risks": []}

    text = "\n\n".join(r["chunk_text"] for r in rows)

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.0-flash",
        google_api_key=settings.gemini_api_key,
        temperature=0.1,
    )

    response = await llm.ainvoke(
        [
            ("system", _EXTRACTION_SYSTEM_PROMPT),
            ("human", f"Extract all risk factors from this annual report:\n\n{text[:100000]}"),
        ]
    )

    result = json.loads(response.content.strip().removeprefix("```json").removesuffix("```").strip())
    return result
