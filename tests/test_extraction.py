import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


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
async def test_extract_management(mock_pool, mock_llm):
    mock_pool.acquire.return_value.__aenter__.return_value.fetch = AsyncMock(
        return_value=[{"chunk_text": "Management discusses strategic initiatives."}]
    )

    with patch("extraction.management.get_pool", return_value=mock_pool), \
         patch("extraction.management.ChatGoogleGenerativeAI", return_value=mock_llm):
        from extraction.management import extract_management_discussion
        result = await extract_management_discussion("report-123")
        assert "management_discussion" in result


@pytest.mark.asyncio
async def test_extract_dividends(mock_pool, mock_llm):
    mock_pool.acquire.return_value.__aenter__.return_value.fetch = AsyncMock(
        return_value=[{"chunk_text": "Dividend policy is progressive."}]
    )

    with patch("extraction.dividends.get_pool", return_value=mock_pool), \
         patch("extraction.dividends.ChatGoogleGenerativeAI", return_value=mock_llm):
        from extraction.dividends import extract_dividends
        result = await extract_dividends("report-123")
        assert "policy" in result


@pytest.mark.asyncio
async def test_extract_outlook(mock_pool, mock_llm):
    mock_pool.acquire.return_value.__aenter__.return_value.fetch = AsyncMock(
        return_value=[{"chunk_text": "Outlook remains positive for next year."}]
    )

    with patch("extraction.outlook.get_pool", return_value=mock_pool), \
         patch("extraction.outlook.ChatGoogleGenerativeAI", return_value=mock_llm):
        from extraction.outlook import extract_outlook
        result = await extract_outlook("report-123")
        assert "outlook" in result
