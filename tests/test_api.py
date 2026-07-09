from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from main import app

client = TestClient(app)


class TestHealth:
    def test_health_returns_ok(self):
        response = client.get("/api/v1/health")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"


class TestSummarize:
    @patch("api.summarize.get_pool")
    @patch("api.summarize.generate_executive_summary")
    def test_generate_summary(self, mock_gen, mock_pool):
        mock_conn = AsyncMock()
        mock_conn.fetchval = AsyncMock(return_value="report-123")
        mock_pool.return_value.acquire = MagicMock()
        mock_pool.return_value.acquire.return_value.__aenter__.return_value = mock_conn
        mock_gen.return_value = {"summary_type": "executive", "content": "Summary."}

        with patch.dict("api.summarize._GENERATORS", {"executive": mock_gen}):
            response = client.post("/api/v1/summaries/generate", json={
                "companyId": "company-456",
                "summaryType": "executive",
            })
        assert response.status_code == 200

    def test_generate_invalid_type(self):
        response = client.post("/api/v1/summaries/generate", json={
            "companyId": "company-456",
            "summaryType": "invalid",
        })
        assert response.status_code == 400


class TestChat:
    @patch("api.chat.get_pool")
    @patch("api.chat.answer_question")
    def test_chat(self, mock_answer, mock_pool):
        mock_conn = AsyncMock()
        mock_conn.fetchval = AsyncMock(return_value="report-123")
        mock_pool.return_value.acquire = MagicMock()
        mock_pool.return_value.acquire.return_value.__aenter__.return_value = mock_conn
        mock_answer.return_value = {"answer": "Test answer."}

        response = client.post("/api/v1/chat", json={
            "companyId": "company-456",
            "question": "How is revenue?",
        })
        assert response.status_code == 200
        assert response.json()["answer"] == "Test answer."


class TestCompare:
    @patch("api.compare.get_pool")
    @patch("api.compare.ChatGoogleGenerativeAI")
    def test_compare(self, mock_llm_cls, mock_pool):
        mock_conn = AsyncMock()
        mock_conn.fetchval = AsyncMock(side_effect=["report-a", "report-b"])
        mock_conn.fetch = AsyncMock(
            side_effect=[
                [{"chunk_text": "Company A data."}],
                [{"chunk_text": "Company B data."}],
            ]
        )
        mock_pool.return_value.acquire = MagicMock()
        mock_pool.return_value.acquire.return_value.__aenter__.return_value = mock_conn

        mock_llm = AsyncMock()
        mock_response = MagicMock()
        mock_response.content = "Comparison result."
        mock_llm.ainvoke = AsyncMock(return_value=mock_response)
        mock_llm_cls.return_value = mock_llm

        response = client.post("/api/v1/compare", json={
            "companyA": "company-a",
            "companyB": "company-b",
        })
        assert response.status_code == 200
        data = response.json()
        assert data["company_a"] == "company-a"
        assert data["company_b"] == "company-b"
