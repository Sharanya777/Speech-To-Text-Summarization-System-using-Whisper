"""API routes for the Speech to Text Summarization System."""

import logging
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status

from app.api.schemas import (
    ErrorResponse,
    HealthResponse,
    PipelineResponse,
    SummarizationRequest,
    SummarizationResponse,
    SummaryLengthEnum,
    TranscriptionResponse,
)
from app.core.config import get_settings
from app.core.exceptions import (
    FileTooLargeError,
    InvalidAudioFormatError,
    SpeechSummarizerError,
)
from app.services.pipeline import get_pipeline_service
from app.services.summarization import SummaryLength, get_summarization_service
from app.services.transcription import get_transcription_service
from app.utils.audio import cleanup_temp_files, get_audio_format, save_upload_file

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["API"])


def _map_summary_length(length: SummaryLengthEnum) -> SummaryLength:
    """Map API enum to service enum."""
    return SummaryLength(length.value)


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health Check",
    description="Check API health and model status",
)
async def health_check() -> HealthResponse:
    """Check API health and model loading status."""
    settings = get_settings()

    transcription_service = get_transcription_service()
    summarization_service = get_summarization_service()

    return HealthResponse(
        status="healthy",
        version=settings.app_version,
        models={
            "whisper": transcription_service.is_loaded,
            "summarization": summarization_service.is_loaded,
        },
    )


@router.post(
    "/transcribe",
    response_model=TranscriptionResponse,
    responses={400: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
    summary="Transcribe Audio",
    description="Convert audio file to text using Whisper",
)
async def transcribe_audio(
    audio_file: Annotated[UploadFile, File(description="Audio file to transcribe")],
    language: Annotated[str | None, Form(
        description="Language code (auto-detect if not provided)")] = None,
    include_segments: Annotated[bool, Form(
        description="Include word-level segments")] = False,
) -> TranscriptionResponse:
    """Transcribe an audio file to text."""
    settings = get_settings()
    temp_path = None

    try:
        # Validate file format
        get_audio_format(audio_file.filename or "unknown.wav")

        # Check file size
        audio_file.file.seek(0, 2)  # Seek to end
        file_size = audio_file.file.tell()
        audio_file.file.seek(0)  # Reset to beginning

        if file_size > settings.max_file_size:
            raise FileTooLargeError(
                f"File size ({file_size} bytes) exceeds maximum ({settings.max_file_size} bytes)"
            )

        # Save uploaded file
        temp_path = await save_upload_file(audio_file.file, audio_file.filename or "audio.wav")

        # Transcribe
        pipeline_service = get_pipeline_service()
        result = pipeline_service.transcribe_only(
            temp_path,
            language=language,
            include_segments=include_segments,
        )

        return TranscriptionResponse(
            success=True,
            text=result.text,
            language=result.language,
            duration=result.duration,
            segments=result.segments,
        )

    except InvalidAudioFormatError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": e.message, "details": e.details},
        )
    except FileTooLargeError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": e.message, "details": e.details},
        )
    except SpeechSummarizerError as e:
        logger.error(f"Transcription error: {e.message}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"error": e.message, "details": e.details},
        )
    except Exception as e:
        logger.exception("Unexpected error during transcription")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"error": str(e)},
        )
    finally:
        # Cleanup
        if temp_path:
            cleanup_temp_files([temp_path])


@router.post(
    "/summarize",
    response_model=SummarizationResponse,
    responses={400: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
    summary="Summarize Text",
    description="Generate a summary of the provided text",
)
async def summarize_text(request: SummarizationRequest) -> SummarizationResponse:
    """Summarize input text."""
    try:
        pipeline_service = get_pipeline_service()
        result = pipeline_service.summarize_only(
            request.text,
            length=_map_summary_length(request.length),
        )

        return SummarizationResponse(
            success=True,
            summary=result.summary,
            original_length=result.original_length,
            summary_length=result.summary_length,
            compression_ratio=result.compression_ratio,
        )

    except SpeechSummarizerError as e:
        logger.error(f"Summarization error: {e.message}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"error": e.message, "details": e.details},
        )
    except Exception as e:
        logger.exception("Unexpected error during summarization")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"error": str(e)},
        )


@router.post(
    "/process",
    response_model=PipelineResponse,
    responses={400: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
    summary="Process Audio",
    description="Full pipeline: transcribe audio and generate summary",
)
async def process_audio(
    audio_file: Annotated[UploadFile, File(description="Audio file to process")],
    summary_length: Annotated[SummaryLengthEnum, Form(
        description="Desired summary length")] = SummaryLengthEnum.MEDIUM,
    language: Annotated[str | None, Form(
        description="Language code (auto-detect if not provided)")] = None,
) -> PipelineResponse:
    """Process audio through the full transcription-summarization pipeline."""
    settings = get_settings()
    temp_path = None

    try:
        # Validate file format
        get_audio_format(audio_file.filename or "unknown.wav")

        # Check file size
        audio_file.file.seek(0, 2)
        file_size = audio_file.file.tell()
        audio_file.file.seek(0)

        if file_size > settings.max_file_size:
            raise FileTooLargeError(
                f"File size ({file_size} bytes) exceeds maximum ({settings.max_file_size} bytes)"
            )

        # Save uploaded file
        temp_path = await save_upload_file(audio_file.file, audio_file.filename or "audio.wav")

        # Process through pipeline
        pipeline_service = get_pipeline_service()
        result = pipeline_service.process(
            temp_path,
            summary_length=_map_summary_length(summary_length),
            language=language,
        )

        return PipelineResponse(
            success=True,
            transcript=result.transcript,
            summary=result.summary,
            language=result.language,
            audio_duration=result.audio_duration,
            transcription_time=result.transcription_time,
            summarization_time=result.summarization_time,
            total_time=result.total_time,
            original_word_count=result.original_word_count,
            summary_word_count=result.summary_word_count,
            compression_ratio=result.compression_ratio,
        )

    except InvalidAudioFormatError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": e.message, "details": e.details},
        )
    except FileTooLargeError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": e.message, "details": e.details},
        )
    except SpeechSummarizerError as e:
        logger.error(f"Pipeline error: {e.message}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"error": e.message, "details": e.details},
        )
    except Exception as e:
        logger.exception("Unexpected error during processing")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"error": str(e)},
        )
    finally:
        # Cleanup
        if temp_path:
            cleanup_temp_files([temp_path])
