"""Tests for transcription service."""

import pytest
from unittest.mock import MagicMock, patch

from app.services.transcription import TranscriptionService, TranscriptionResult


class TestTranscriptionService:
    """Test cases for TranscriptionService."""

    def test_singleton_pattern(self):
        """Test that service uses singleton pattern."""
        service1 = TranscriptionService()
        service2 = TranscriptionService()
        assert service1 is service2

    def test_is_loaded_initially_false(self):
        """Test that model is not loaded initially."""
        service = TranscriptionService()
        # Clear any cached model
        service._model = None
        assert service.is_loaded is False

    @patch("app.services.transcription.whisper.load_model")
    def test_model_lazy_loading(self, mock_load_model):
        """Test that model loads lazily on first access."""
        mock_model = MagicMock()
        mock_load_model.return_value = mock_model

        service = TranscriptionService()
        service._model = None  # Reset
        service._model_name = None

        # Access model property triggers loading
        _ = service.model

        mock_load_model.assert_called_once()

    def test_transcription_result_dataclass(self):
        """Test TranscriptionResult dataclass."""
        result = TranscriptionResult(
            text="Hello world",
            language="en",
            duration=5.0,
            segments=[{"start": 0, "end": 1, "text": "Hello"}],
        )

        assert result.text == "Hello world"
        assert result.language == "en"
        assert result.duration == 5.0
        assert len(result.segments) == 1
