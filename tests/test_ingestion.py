from unittest.mock import patch

import pytest

from ingestion.cleaner import clean_text
from ingestion.chunker import chunk_text


class TestCleaner:
    def test_removes_page_numbers(self):
        text = "Some content.\n\nPage 1\n\nMore content."
        result = clean_text(text)
        assert "Page 1" not in result
        assert "Some content." in result

    def test_removes_header_patterns(self):
        text = "Annual Report 2024\n\nCompany performance was strong."
        result = clean_text(text)
        assert "Annual Report" not in result

    def test_normalizes_whitespace(self):
        text = "Line1.\n\n\n\n\nLine2."
        result = clean_text(text)
        assert "\n\n\n" not in result

    def test_strips_extra_spaces(self):
        text = "Word1    Word2"
        result = clean_text(text)
        assert "    " not in result

    def test_returns_empty_string_for_empty_input(self):
        assert clean_text("") == ""

    def test_preserves_meaningful_content(self):
        text = "Header\n\nThe revenue increased by 15%."
        result = clean_text(text)
        assert "revenue increased by 15%" in result


class TestChunker:
    def test_chunks_text(self):
        text = "Paragraph one.\n\nParagraph two.\n\nParagraph three."
        chunks = chunk_text(text)
        assert len(chunks) >= 1
        assert all(isinstance(c, str) for c in chunks)

    def test_returns_list(self):
        result = chunk_text("Some text.")
        assert isinstance(result, list)

    def test_handles_empty_string(self):
        result = chunk_text("")
        assert result == []

    def test_chunks_respect_size_bound(self):
        long_text = "word " * 5000
        chunks = chunk_text(long_text)
        for chunk in chunks:
            assert len(chunk) <= 1500 + 200  # chunk_size + overlap
