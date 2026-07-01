from unittest.mock import patch

import pytest

from rag.prompt_builder import build_prompt
from rag.reranker import rerank_chunks


class TestReranker:
    @pytest.mark.asyncio
    async def test_reranks_chunks_by_relevance(self, sample_chunks):
        result = await rerank_chunks("revenue growth", sample_chunks)
        assert len(result) > 0
        assert all(isinstance(c, dict) for c in result)
        assert "chunk_text" in result[0]

    @pytest.mark.asyncio
    async def test_returns_empty_for_empty_input(self):
        result = await rerank_chunks("question", [])
        assert result == []


class TestPromptBuilder:
    def test_builds_prompt_with_context(self):
        chunks = [
            {"chunk_text": "Revenue grew 15%.", "chunk_index": 0, "score": 0.95},
            {"chunk_text": "Costs increased.", "chunk_index": 1, "score": 0.80},
        ]
        messages = build_prompt("How is revenue?", chunks)
        assert len(messages) == 2
        assert messages[0][0] == "system"
        assert messages[1][0] == "human"
        assert "Revenue grew 15%" in messages[1][1]
        assert "How is revenue?" in messages[1][1]

    def test_handles_empty_chunks(self):
        messages = build_prompt("Question?", [])
        assert len(messages) == 2
        assert "Context from annual report" in messages[1][1]
