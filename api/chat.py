from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from database import get_pool
from rag.assistant import answer_question

router = APIRouter(prefix="/api/v1/chat", tags=["chat"])


class ChatRequest(BaseModel):
    companyId: str
    question: str


async def _get_latest_report_id(company_id: str) -> str | None:
    pool = await get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchval(
            "SELECT id FROM financial_reports WHERE company_id = $1 ORDER BY created_at DESC LIMIT 1",
            company_id,
        )
    return row


@router.post("")
async def chat(body: ChatRequest):
    report_id = await _get_latest_report_id(body.companyId)
    if not report_id:
        raise HTTPException(status_code=404, detail="No report found for this company")

    return await answer_question(
        company_id=body.companyId,
        question=body.question,
        report_id=report_id,
    )
