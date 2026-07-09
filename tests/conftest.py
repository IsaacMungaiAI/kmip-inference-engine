from unittest.mock import AsyncMock, MagicMock, patch

import pytest


@pytest.fixture
def mock_pool():
    pool = MagicMock()
    conn = AsyncMock()
    conn.fetch = AsyncMock(return_value=[])
    conn.fetchrow = AsyncMock(return_value=None)
    conn.fetchval = AsyncMock(return_value=None)
    conn.execute = AsyncMock()
    conn.__aenter__.return_value = conn
    conn.__aexit__.return_value = None
    pool.acquire.return_value = conn
    return pool


@pytest.fixture
def mock_qdrant():
    client = MagicMock()
    client.get_collections.return_value = MagicMock(collections=[])
    client.upsert = MagicMock()
    client.search = MagicMock(
        return_value=[
            MagicMock(
                payload={
                    "chunk_text": "Sample financial data for testing.",
                    "chunk_index": 0,
                    "report_id": "report-123",
                },
                score=0.95,
            )
        ]
    )
    return client


@pytest.fixture
def mock_llm():
    llm = AsyncMock()
    response = MagicMock()
    response.content = '{"risks": ["Market risk", "Credit risk"]}'
    llm.ainvoke = AsyncMock(return_value=response)
    return llm


@pytest.fixture
def sample_chunks():
    return [
        {"chunk_text": "Revenue grew by 15% year-over-year.", "chunk_index": 0, "score": 0.95},
        {"chunk_text": "The company faces regulatory risks in new markets.", "chunk_index": 1, "score": 0.88},
        {"chunk_text": "Dividend payout ratio increased to 45%.", "chunk_index": 2, "score": 0.72},
    ]


@pytest.fixture(autouse=True)
def env_vars():
    with patch.dict("os.environ", {
        "DATABASE_URL": "postgresql://test:test@localhost:5432/test",
        "GEMINI_API_KEY": "test-key",
        "QDRANT_URL": "http://localhost:6333",
    }):
        yield
