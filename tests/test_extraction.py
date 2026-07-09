import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


def _make_llm(response_content: str) -> AsyncMock:
    llm = AsyncMock()
    resp = MagicMock()
    resp.content = response_content
    llm.ainvoke = AsyncMock(return_value=resp)
    return llm


@pytest.mark.asyncio
async def test_extract_risks(mock_pool, mock_llm):
    mock_pool.acquire.return_value.__aenter__.return_value.fetch = AsyncMock(
        return_value=[{"chunk_text": "Risk factors include market volatility."}]
    )

    with patch("extraction.risks.get_pool", return_value=mock_pool), \
         patch("extraction.risks.ChatGoogleGenerativeAI", return_value=mock_llm):
        from extraction.risks import extract_risks
        result = await extract_risks("report-123")
        assert "risks" in result
        assert isinstance(result["risks"], list)


@pytest.mark.asyncio
async def test_extract_management(mock_pool):
    mock_pool.acquire.return_value.__aenter__.return_value.fetch = AsyncMock(
        return_value=[{"chunk_text": "Management discusses strategic initiatives."}]
    )
    llm = _make_llm('{"management_discussion": "Strategic initiatives discussed."}')

    with patch("extraction.management.get_pool", return_value=mock_pool), \
         patch("extraction.management.ChatGoogleGenerativeAI", return_value=llm):
        from extraction.management import extract_management_discussion
        result = await extract_management_discussion("report-123")
        assert "management_discussion" in result


@pytest.mark.asyncio
async def test_extract_dividends(mock_pool):
    mock_pool.acquire.return_value.__aenter__.return_value.fetch = AsyncMock(
        return_value=[{"chunk_text": "Dividend policy is progressive."}]
    )
    llm = _make_llm('{"policy": "Progressive dividend policy", "recent_dividends": [], "payout_ratio": "45%"}')

    with patch("extraction.dividends.get_pool", return_value=mock_pool), \
         patch("extraction.dividends.ChatGoogleGenerativeAI", return_value=llm):
        from extraction.dividends import extract_dividends
        result = await extract_dividends("report-123")
        assert "policy" in result


@pytest.mark.asyncio
async def test_extract_outlook(mock_pool):
    mock_pool.acquire.return_value.__aenter__.return_value.fetch = AsyncMock(
        return_value=[{"chunk_text": "Outlook remains positive for next year."}]
    )
    llm = _make_llm('{"outlook": "Positive outlook for next year."}')

    with patch("extraction.outlook.get_pool", return_value=mock_pool), \
         patch("extraction.outlook.ChatGoogleGenerativeAI", return_value=llm):
        from extraction.outlook import extract_outlook
        result = await extract_outlook("report-123")
        assert "outlook" in result
