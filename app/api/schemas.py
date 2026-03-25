"""Pydantic schemas for API request/response models."""

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class SummaryLengthEnum(str, Enum):
    """Summary length options."""

    SHORT = "short"
    MEDIUM = "medium"
    LONG = "long"


# Health Check
class HealthResponse(BaseModel):
    """Health check response."""

    status: str = Field(description="Service status")
    version: str = Field(description="API version")
    models: dict[str, bool] = Field(description="Model loading status")


# Transcription
class TranscriptionResponse(BaseModel):
    """Response for transcription endpoint."""

    success: bool = Field(description="Whether the operation succeeded")
    text: str = Field(description="Transcribed text")
    language: str = Field(description="Detected language")
    duration: float = Field(description="Audio duration in seconds")
    segments: list[dict[str, Any]] | None = Field(
        default=None, description="Word-level segments if requested"
    )


# Summarization
class SummarizationRequest(BaseModel):
    """Request for summarization endpoint."""

    text: str = Field(description="Text to summarize", min_length=1)
    length: SummaryLengthEnum = Field(
        default=SummaryLengthEnum.MEDIUM,
        description="Desired summary length",
    )


class SummarizationResponse(BaseModel):
    """Response for summarization endpoint."""

    success: bool = Field(description="Whether the operation succeeded")
    summary: str = Field(description="Generated summary")
    original_length: int = Field(description="Original text word count")
    summary_length: int = Field(description="Summary word count")
    compression_ratio: float = Field(description="Compression ratio")


# Pipeline (Full Processing)
class PipelineResponse(BaseModel):
    """Response for full pipeline endpoint."""

    success: bool = Field(description="Whether the operation succeeded")
    transcript: str = Field(description="Full transcribed text")
    summary: str = Field(description="Generated summary")
    language: str = Field(description="Detected language")
    audio_duration: float = Field(description="Audio duration in seconds")
    transcription_time: float = Field(
        description="Time spent transcribing (seconds)")
    summarization_time: float = Field(
        description="Time spent summarizing (seconds)")
    total_time: float = Field(description="Total processing time (seconds)")
    original_word_count: int = Field(description="Transcript word count")
    summary_word_count: int = Field(description="Summary word count")
    compression_ratio: float = Field(description="Compression ratio")


# Error Response
class ErrorResponse(BaseModel):
    """Error response model."""

    success: bool = Field(default=False, description="Always false for errors")
    error: str = Field(description="Error message")
    details: Any | None = Field(
        default=None, description="Additional error details")
