from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from database import get_pool
from summarizer.beginner import generate_beginner_summary
from summarizer.executive import generate_executive_summary
from summarizer.investor import generate_investor_summary
from summarizer.sentiment import analyze_sentiment

router = APIRouter(prefix="/api/v1/summaries", tags=["summaries"])


class GenerateRequest(BaseModel):
    companyId: str
    summaryType: str


_GENERATORS = {
    "executive": generate_executive_summary,
    "investor": generate_investor_summary,
    "beginner": generate_beginner_summary,
    "sentiment": analyze_sentiment,
}


async def _get_latest_report_id(company_id: str) -> str | None:
    pool = await get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchval(
            "SELECT id FROM financial_reports WHERE company_id = $1 ORDER BY created_at DESC LIMIT 1",
            company_id,
        )
    return row


@router.post("/generate")
async def generate_summary(body: GenerateRequest):
    generator = _GENERATORS.get(body.summaryType)
    if not generator:
        raise HTTPException(status_code=400, detail=f"Invalid summary type: {body.summaryType}")

    report_id = await _get_latest_report_id(body.companyId)
    if not report_id:
        raise HTTPException(status_code=404, detail="No report found for this company")

    return await generator(report_id, body.companyId)


@router.get("/{company_id}")
async def get_summaries(company_id: str):
    pool = await get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            "SELECT summary_type, content, created_at FROM ai_company_summaries WHERE company_id = $1",
            company_id,
        )
    if not rows:
        raise HTTPException(status_code=404, detail="No summaries found for this company")

    return {
        "company_id": company_id,
        "summaries": [
            {"type": r["summary_type"], "content": r["content"], "created_at": r["created_at"].isoformat()}
            for r in rows
        ],
    }
