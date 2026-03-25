"""Pipeline service for end-to-end audio processing."""

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from app.core.exceptions import SpeechSummarizerError
from app.services.summarization import (
    SummarizationResult,
    SummaryLength,
    get_summarization_service,
)
from app.services.transcription import TranscriptionResult, get_transcription_service
from app.utils.text import clean_transcript

logger = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    """Result of the full processing pipeline."""

    transcript: str
    summary: str
    language: str
    audio_duration: float
    transcription_time: float
    summarization_time: float
    total_time: float
    original_word_count: int
    summary_word_count: int
    compression_ratio: float
    metadata: dict = field(default_factory=dict)


@dataclass
class PipelineProgress:
    """Progress information for the pipeline."""

    stage: str
    progress: float  # 0.0 to 1.0
    message: str


class PipelineService:
    """Service for orchestrating the full transcription-summarization pipeline."""

    def __init__(self):
        self._transcription_service = get_transcription_service()
        self._summarization_service = get_summarization_service()

    def process(
        self,
        audio_path: str | Path,
        summary_length: SummaryLength = SummaryLength.MEDIUM,
        language: str | None = None,
        include_segments: bool = False,
        progress_callback: Callable[[PipelineProgress], None] | None = None,
    ) -> PipelineResult:
        """Process audio file through the full pipeline.

        Args:
            audio_path: Path to audio file
            summary_length: Desired summary length
            language: Language code (auto-detect if None)
            include_segments: Include word-level segments in result
            progress_callback: Callback for progress updates

        Returns:
            PipelineResult with transcript and summary
        """
        start_time = time.time()
        audio_path = Path(audio_path)

        # Step 1: Transcription
        if progress_callback:
            progress_callback(
                PipelineProgress(
                    stage="transcription",
                    progress=0.0,
                    message="Starting transcription...",
                )
            )

        transcription_start = time.time()

        def transcription_progress(p: float):
            if progress_callback:
                progress_callback(
                    PipelineProgress(
                        stage="transcription",
                        progress=p * 0.7,  # Transcription is ~70% of work
                        message=f"Transcribing... {int(p * 100)}%",
                    )
                )

        try:
            transcription_result = self._transcription_service.transcribe(
                audio_path,
                language=language,
                include_segments=include_segments,
                progress_callback=transcription_progress,
            )
        except SpeechSummarizerError:
            raise
        except Exception as e:
            logger.error(f"Transcription failed: {e}")
            raise

        transcription_time = time.time() - transcription_start

        # Clean the transcript
        transcript = clean_transcript(transcription_result.text)

        # Step 2: Summarization
        if progress_callback:
            progress_callback(
                PipelineProgress(
                    stage="summarization",
                    progress=0.7,
                    message="Starting summarization...",
                )
            )

        summarization_start = time.time()

        try:
            summarization_result = self._summarization_service.summarize(
                transcript,
                length=summary_length,
            )
        except SpeechSummarizerError:
            raise
        except Exception as e:
            logger.error(f"Summarization failed: {e}")
            raise

        summarization_time = time.time() - summarization_start

        if progress_callback:
            progress_callback(
                PipelineProgress(
                    stage="complete",
                    progress=1.0,
                    message="Processing complete",
                )
            )

        total_time = time.time() - start_time

        return PipelineResult(
            transcript=transcript,
            summary=summarization_result.summary,
            language=transcription_result.language,
            audio_duration=transcription_result.duration,
            transcription_time=round(transcription_time, 2),
            summarization_time=round(summarization_time, 2),
            total_time=round(total_time, 2),
            original_word_count=summarization_result.original_length,
            summary_word_count=summarization_result.summary_length,
            compression_ratio=summarization_result.compression_ratio,
            metadata={
                "audio_file": audio_path.name,
                "summary_length": summary_length.value,
            },
        )

    def transcribe_only(
        self,
        audio_path: str | Path,
        language: str | None = None,
        include_segments: bool = False,
        progress_callback: Callable[[float], None] | None = None,
    ) -> TranscriptionResult:
        """Transcribe audio without summarization."""
        return self._transcription_service.transcribe(
            audio_path,
            language=language,
            include_segments=include_segments,
            progress_callback=progress_callback,
        )

    def summarize_only(
        self,
        text: str,
        length: SummaryLength = SummaryLength.MEDIUM,
    ) -> SummarizationResult:
        """Summarize text without transcription."""
        return self._summarization_service.summarize(text, length=length)


# Global service instance
_pipeline_service: PipelineService | None = None


def get_pipeline_service() -> PipelineService:
    """Get the pipeline service instance."""
    global _pipeline_service
    if _pipeline_service is None:
        _pipeline_service = PipelineService()
    return _pipeline_service
