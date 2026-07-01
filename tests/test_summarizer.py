from unittest.mock import AsyncMock, MagicMock, patch

import pytest


@pytest.fixture
def mock_summarizer_llm():
    llm = AsyncMock()
    response = MagicMock()
    response.content = "Executive summary content here."
    llm.ainvoke = AsyncMock(return_value=response)
    return llm


@pytest.mark.asyncio
async def test_executive_summary(mock_pool, mock_summarizer_llm):
    mock_pool.acquire.return_value.__aenter__.return_value.fetch = AsyncMock(
        return_value=[{"chunk_text": "Company performance was strong this year."}]
    )
    mock_pool.acquire.return_value.__aenter__.return_value.execute = AsyncMock()

    with patch("summarizer.executive.get_pool", return_value=mock_pool), \
         patch("summarizer.executive.ChatGoogleGenerativeAI", return_value=mock_summarizer_llm):
        from summarizer.executive import generate_executive_summary
        result = await generate_executive_summary("report-123", "company-456")
        assert result["summary_type"] == "executive"
        assert result["company_id"] == "company-456"
        assert result["content"] == "Executive summary content here."


@pytest.mark.asyncio
async def test_investor_summary(mock_pool, mock_summarizer_llm):
    mock_pool.acquire.return_value.__aenter__.return_value.fetch = AsyncMock(
        return_value=[{"chunk_text": "Revenue grew 20% year-over-year."}]
    )
    mock_pool.acquire.return_value.__aenter__.return_value.execute = AsyncMock()

    with patch("summarizer.investor.get_pool", return_value=mock_pool), \
         patch("summarizer.investor.ChatGoogleGenerativeAI", return_value=mock_summarizer_llm):
        from summarizer.investor import generate_investor_summary
        result = await generate_investor_summary("report-123", "company-456")
        assert result["summary_type"] == "investor"


@pytest.mark.asyncio
async def test_beginner_summary(mock_pool, mock_summarizer_llm):
    mock_pool.acquire.return_value.__aenter__.return_value.fetch = AsyncMock(
        return_value=[{"chunk_text": "The company makes money by selling products."}]
    )
    mock_pool.acquire.return_value.__aenter__.return_value.execute = AsyncMock()

    with patch("summarizer.beginner.get_pool", return_value=mock_pool), \
         patch("summarizer.beginner.ChatGoogleGenerativeAI", return_value=mock_summarizer_llm):
        from summarizer.beginner import generate_beginner_summary
        result = await generate_beginner_summary("report-123", "company-456")
        assert result["summary_type"] == "beginner"
