import json

from langchain_google_genai import ChatGoogleGenerativeAI

from config import settings
from database import get_pool

_SYSTEM_PROMPT = """You are a financial sentiment analyst examining an annual report.

Analyze the tone and sentiment of the report. Provide:
1. **Overall sentiment** — "positive", "neutral", or "negative"
2. **Tone analysis** — Describe the prevailing tone (e.g. confident, cautious, defensive, optimistic)
3. **Key language patterns** — Notable phrasing, recurring themes, hedging language, or strong assertions
4. **Sentiment shift** — Any changes in tone across sections (e.g. optimistic about revenue, cautious about risks)

Return a JSON object with keys: "overall_sentiment", "tone_analysis", "key_language_patterns" (array), "sentiment_shift" (string or null)."""


async def analyze_sentiment(report_id: str, company_id: str) -> dict:
    pool = await get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            "SELECT chunk_text FROM report_embeddings WHERE report_id = $1 ORDER BY chunk_index",
            report_id,
        )

    if not rows:
        return {"company_id": company_id, "summary_type": "sentiment", "content": None}

    text = "\n\n".join(r["chunk_text"] for r in rows)

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.0-flash",
        google_api_key=settings.gemini_api_key,
        temperature=0.2,
    )

    response = await llm.ainvoke(
        [
            ("system", _SYSTEM_PROMPT),
            ("human", f"Analyze the sentiment of this annual report:\n\n{text[:100000]}"),
        ]
    )

    content = json.loads(response.content.strip().removeprefix("```json").removesuffix("```").strip())

    async with pool.acquire() as conn:
        await conn.execute(
            """
            INSERT INTO ai_company_summaries (company_id, summary_type, content)
            VALUES ($1, $2, $3)
            ON CONFLICT (company_id, summary_type) DO UPDATE SET content = $3, created_at = NOW()
            """,
            company_id,
            "sentiment",
            json.dumps(content),
        )

    return {"company_id": company_id, "summary_type": "sentiment", "content": content}
