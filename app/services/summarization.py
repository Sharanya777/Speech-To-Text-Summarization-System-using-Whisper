"""Summarization service using HuggingFace Transformers."""

import logging
from dataclasses import dataclass
from enum import Enum
from threading import Lock

from transformers import pipeline, AutoModelForSeq2SeqLM, AutoTokenizer

from app.core.config import get_settings
from app.core.exceptions import ModelLoadError, SummarizationError
from app.utils.text import chunk_text, estimate_token_count

logger = logging.getLogger(__name__)


class SummaryLength(str, Enum):
    """Summary length options."""

    SHORT = "short"
    MEDIUM = "medium"
    LONG = "long"


@dataclass
class SummarizationResult:
    """Result of summarization operation."""

    summary: str
    original_length: int
    summary_length: int
    compression_ratio: float


class SummarizationService:
    """Service for summarizing text using transformer models."""

    _instance = None
    _lock = Lock()
    _model = None
    _tokenizer = None
    _pipeline = None
    _model_name = None

    def __new__(cls):
        """Singleton pattern for model reuse."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance

    def _load_model(self) -> None:
        """Load summarization model lazily."""
        settings = get_settings()

        if self._pipeline is not None and self._model_name == settings.summarization_model:
            return

        try:
            logger.info(
                f"Loading summarization model: {settings.summarization_model}")

            # Load tokenizer and model
            self._tokenizer = AutoTokenizer.from_pretrained(
                settings.summarization_model)
            self._model = AutoModelForSeq2SeqLM.from_pretrained(
                settings.summarization_model)

            # Create pipeline
            self._pipeline = pipeline(
                "summarization",
                model=self._model,
                tokenizer=self._tokenizer,
                device=-1,  # CPU
            )

            self._model_name = settings.summarization_model
            logger.info("Summarization model loaded successfully")

        except Exception as e:
            raise ModelLoadError(
                f"Failed to load summarization model: {str(e)}",
                details={"model": settings.summarization_model},
            )

    @property
    def pipeline(self):
        """Get the loaded pipeline."""
        if self._pipeline is None:
            self._load_model()
        return self._pipeline

    @property
    def tokenizer(self):
        """Get the loaded tokenizer."""
        if self._tokenizer is None:
            self._load_model()
        return self._tokenizer

    @property
    def is_loaded(self) -> bool:
        """Check if model is loaded."""
        return self._pipeline is not None

    def _get_length_params(self, length: SummaryLength) -> tuple[int, int]:
        """Get min/max length parameters based on summary length setting."""
        settings = get_settings()

        if length == SummaryLength.SHORT:
            return 20, settings.summary_length_short
        elif length == SummaryLength.MEDIUM:
            return 50, settings.summary_length_medium
        else:  # LONG
            return 100, settings.summary_length_long

    def summarize(
        self,
        text: str,
        length: SummaryLength = SummaryLength.MEDIUM,
    ) -> SummarizationResult:
        """Summarize text.

        Args:
            text: Input text to summarize
            length: Desired summary length

        Returns:
            SummarizationResult with summary
        """
        if not text or not text.strip():
            raise SummarizationError(
                "Input text is empty",
                details={"text_length": 0},
            )

        original_word_count = len(text.split())
        min_length, max_length = self._get_length_params(length)

        try:
            # Check if text needs chunking
            token_count = estimate_token_count(text)

            if token_count > 1024:
                # Use recursive summarization for long text
                summary = self._summarize_long_text(text, length)
            else:
                # Direct summarization for short text
                summary = self._summarize_single(text, min_length, max_length)

            summary_word_count = len(summary.split())
            compression_ratio = (
                original_word_count / summary_word_count if summary_word_count > 0 else 0
            )

            return SummarizationResult(
                summary=summary,
                original_length=original_word_count,
                summary_length=summary_word_count,
                compression_ratio=round(compression_ratio, 2),
            )

        except SummarizationError:
            raise
        except Exception as e:
            raise SummarizationError(
                f"Summarization failed: {str(e)}",
                details={"text_length": len(text)},
            )

    def _summarize_single(self, text: str, min_length: int, max_length: int) -> str:
        """Summarize a single chunk of text."""
        result = self.pipeline(
            text,
            min_length=min_length,
            max_length=max_length,
            do_sample=False,
            truncation=True,
        )

        return result[0]["summary_text"].strip()

    def _summarize_long_text(
        self,
        text: str,
        length: SummaryLength,
    ) -> str:
        """Summarize long text using recursive summarization.

        For very long texts (10+ hours of audio), we:
        1. Split into chunks that fit the model's context
        2. Summarize each chunk
        3. Combine summaries and summarize again if needed
        """
        settings = get_settings()
        min_length, max_length = self._get_length_params(length)

        # First pass: chunk and summarize
        chunks = chunk_text(text, settings.text_chunk_size,
                            settings.text_chunk_overlap)
        chunk_summaries = []

        for chunk in chunks:
            # Use shorter summaries for intermediate chunks
            summary = self._summarize_single(chunk, 30, 100)
            chunk_summaries.append(summary)

        # Combine intermediate summaries
        combined = " ".join(chunk_summaries)

        # Check if we need another round
        if estimate_token_count(combined) > 1024:
            # Recursive summarization
            return self._summarize_long_text(combined, length)
        else:
            # Final summarization
            return self._summarize_single(combined, min_length, max_length)


# Global service instance
_summarization_service: SummarizationService | None = None


def get_summarization_service() -> SummarizationService:
    """Get the summarization service instance."""
    global _summarization_service
    if _summarization_service is None:
        _summarization_service = SummarizationService()
    return _summarization_service
