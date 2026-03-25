"""Tests for summarization service."""

import pytest
from unittest.mock import MagicMock, patch

from app.services.summarization import (
    SummarizationService,
    SummarizationResult,
    SummaryLength,
)


class TestSummarizationService:
    """Test cases for SummarizationService."""

    def test_singleton_pattern(self):
        """Test that service uses singleton pattern."""
        service1 = SummarizationService()
        service2 = SummarizationService()
        assert service1 is service2

    def test_is_loaded_initially_false(self):
        """Test that model is not loaded initially."""
        service = SummarizationService()
        service._pipeline = None
        assert service.is_loaded is False

    def test_summary_length_enum(self):
        """Test SummaryLength enum values."""
        assert SummaryLength.SHORT.value == "short"
        assert SummaryLength.MEDIUM.value == "medium"
        assert SummaryLength.LONG.value == "long"

    def test_summarization_result_dataclass(self):
        """Test SummarizationResult dataclass."""
        result = SummarizationResult(
            summary="This is a summary.",
            original_length=100,
            summary_length=10,
            compression_ratio=10.0,
        )

        assert result.summary == "This is a summary."
        assert result.original_length == 100
        assert result.summary_length == 10
        assert result.compression_ratio == 10.0

    def test_get_length_params_short(self):
        """Test length parameters for short summary."""
        service = SummarizationService()
        min_len, max_len = service._get_length_params(SummaryLength.SHORT)
        assert min_len == 20
        assert max_len == 50  # Default short length

    def test_get_length_params_medium(self):
        """Test length parameters for medium summary."""
        service = SummarizationService()
        min_len, max_len = service._get_length_params(SummaryLength.MEDIUM)
        assert min_len == 50
        assert max_len == 150  # Default medium length

    def test_get_length_params_long(self):
        """Test length parameters for long summary."""
        service = SummarizationService()
        min_len, max_len = service._get_length_params(SummaryLength.LONG)
        assert min_len == 100
        assert max_len == 300  # Default long length
