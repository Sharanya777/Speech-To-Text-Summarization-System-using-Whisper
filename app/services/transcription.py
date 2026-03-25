"""Transcription service using OpenAI Whisper."""

import logging
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Callable

import whisper

from app.core.config import get_settings
from app.core.exceptions import ModelLoadError, TranscriptionError
from app.utils.audio import chunk_audio, cleanup_temp_directory, convert_to_wav, get_audio_duration
from app.utils.text import merge_transcripts

logger = logging.getLogger(__name__)


@dataclass
class TranscriptionResult:
    """Result of transcription operation."""

    text: str
    language: str
    duration: float
    segments: list[dict] | None = None


class TranscriptionService:
    """Service for transcribing audio using Whisper."""

    _instance = None
    _lock = Lock()
    _model = None
    _model_name = None

    def __new__(cls):
        """Singleton pattern for model reuse."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance

    def _load_model(self) -> None:
        """Load Whisper model lazily."""
        settings = get_settings()

        if self._model is not None and self._model_name == settings.whisper_model:
            return

        try:
            logger.info(f"Loading Whisper model: {settings.whisper_model}")
            self._model = whisper.load_model(
                settings.whisper_model,
                device=settings.whisper_device,
            )
            self._model_name = settings.whisper_model
            logger.info("Whisper model loaded successfully")
        except Exception as e:
            raise ModelLoadError(
                f"Failed to load Whisper model: {str(e)}",
                details={"model": settings.whisper_model},
            )

    @property
    def model(self):
        """Get the loaded model."""
        if self._model is None:
            self._load_model()
        return self._model

    @property
    def is_loaded(self) -> bool:
        """Check if model is loaded."""
        return self._model is not None

    def transcribe(
        self,
        audio_path: str | Path,
        language: str | None = None,
        include_segments: bool = False,
        progress_callback: Callable[[float], None] | None = None,
    ) -> TranscriptionResult:
        """Transcribe audio file to text.

        Args:
            audio_path: Path to audio file
            language: Language code (auto-detect if None)
            include_segments: Include word-level segments in result
            progress_callback: Callback function for progress updates

        Returns:
            TranscriptionResult with transcribed text
        """
        settings = get_settings()
        audio_path = Path(audio_path)

        # Get audio duration
        duration = get_audio_duration(audio_path)

        # Check if audio exceeds max duration
        if duration > settings.max_audio_duration:
            raise TranscriptionError(
                f"Audio duration ({duration}s) exceeds maximum ({settings.max_audio_duration}s)",
                details={"duration": duration,
                         "max_duration": settings.max_audio_duration},
            )

        try:
            # Convert to WAV if needed
            if audio_path.suffix.lower() != ".wav":
                wav_path = convert_to_wav(audio_path)
                cleanup_wav = True
            else:
                wav_path = str(audio_path)
                cleanup_wav = False

            # For long audio, use chunking
            if duration > settings.audio_chunk_duration * 10:  # > 5 minutes
                result = self._transcribe_chunked(
                    wav_path,
                    duration,
                    language,
                    include_segments,
                    progress_callback,
                )
            else:
                result = self._transcribe_single(
                    wav_path,
                    language,
                    include_segments,
                )

            # Clean up temporary WAV
            if cleanup_wav:
                try:
                    Path(wav_path).unlink()
                except OSError:
                    pass

            result.duration = duration
            return result

        except TranscriptionError:
            raise
        except Exception as e:
            raise TranscriptionError(
                f"Transcription failed: {str(e)}",
                details={"audio_path": str(audio_path)},
            )

    def _transcribe_single(
        self,
        audio_path: str,
        language: str | None,
        include_segments: bool,
    ) -> TranscriptionResult:
        """Transcribe a single audio file."""
        options = {"fp16": False}  # Use fp32 for CPU

        if language:
            options["language"] = language

        result = self.model.transcribe(audio_path, **options)

        return TranscriptionResult(
            text=result["text"].strip(),
            language=result.get("language", "unknown"),
            duration=0,  # Will be set by caller
            segments=result.get("segments") if include_segments else None,
        )

    def _transcribe_chunked(
        self,
        audio_path: str,
        total_duration: float,
        language: str | None,
        include_segments: bool,
        progress_callback: Callable[[float], None] | None,
    ) -> TranscriptionResult:
        """Transcribe long audio in chunks for better performance."""
        settings = get_settings()

        # Split audio into chunks
        chunk_paths = chunk_audio(audio_path, settings.audio_chunk_duration)

        transcripts = []
        all_segments = [] if include_segments else None
        detected_language = None

        try:
            for i, chunk_path in enumerate(chunk_paths):
                # Transcribe chunk
                chunk_result = self._transcribe_single(
                    chunk_path,
                    language or detected_language,
                    include_segments,
                )

                transcripts.append(chunk_result.text)

                if detected_language is None:
                    detected_language = chunk_result.language

                if include_segments and chunk_result.segments:
                    # Adjust segment timestamps for chunk offset
                    offset = i * settings.audio_chunk_duration
                    for seg in chunk_result.segments:
                        seg["start"] += offset
                        seg["end"] += offset
                    all_segments.extend(chunk_result.segments)

                # Report progress
                if progress_callback:
                    progress = (i + 1) / len(chunk_paths)
                    progress_callback(progress)

            # Merge all transcripts
            full_text = merge_transcripts(transcripts)

            return TranscriptionResult(
                text=full_text,
                language=detected_language or "unknown",
                duration=0,
                segments=all_segments,
            )

        finally:
            # Clean up chunk files
            if chunk_paths:
                chunk_dir = Path(chunk_paths[0]).parent
                cleanup_temp_directory(chunk_dir)


# Global service instance
_transcription_service: TranscriptionService | None = None


def get_transcription_service() -> TranscriptionService:
    """Get the transcription service instance."""
    global _transcription_service
    if _transcription_service is None:
        _transcription_service = TranscriptionService()
    return _transcription_service
