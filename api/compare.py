from pathlib import Path

from fastapi import APIRouter, HTTPException
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel

from config import settings
from database import get_pool

router = APIRouter(prefix="/api/v1/compare", tags=["compare"])


class CompareRequest(BaseModel):
    companyA: str
    companyB: str


_SYSTEM_PROMPT = (Path(__file__).resolve().parent.parent / "prompts" / "compare.txt").read_text()


async def _get_latest_report_id(company_id: str) -> str | None:
    pool = await get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchval(
            "SELECT id FROM financial_reports WHERE company_id = $1 ORDER BY created_at DESC LIMIT 1",
            company_id,
        )
    return row


async def _fetch_report_text(report_id: str) -> str:
    pool = await get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            "SELECT chunk_text FROM report_embeddings WHERE report_id = $1 ORDER BY chunk_index",
            report_id,
        )
    if not rows:
        raise HTTPException(status_code=404, detail="No report data found")
    return "\n\n".join(r["chunk_text"] for r in rows)


@router.post("")
async def compare(body: CompareRequest):
    report_a_id = await _get_latest_report_id(body.companyA)
    report_b_id = await _get_latest_report_id(body.companyB)

    if not report_a_id:
        raise HTTPException(status_code=404, detail=f"No report found for company {body.companyA}")
    if not report_b_id:
        raise HTTPException(status_code=404, detail=f"No report found for company {body.companyB}")

    text_a, text_b = await _fetch_report_text(report_a_id), await _fetch_report_text(report_b_id)

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.0-flash",
        google_api_key=settings.gemini_api_key,
        temperature=0.2,
    )

    response = await llm.ainvoke(
        [
            ("system", _SYSTEM_PROMPT),
            (
                "human",
                f"Company A ({body.companyA}) report:\n{text_a[:50000]}\n\n"
                f"Company B ({body.companyB}) report:\n{text_b[:50000]}\n\n"
                "Compare these two companies.",
            ),
        ]
    )

    return {
        "company_a": body.companyA,
        "company_b": body.companyB,
        "comparison": response.content.strip(),
    }
