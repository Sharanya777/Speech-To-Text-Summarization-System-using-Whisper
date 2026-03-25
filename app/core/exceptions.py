"""Custom exceptions for the application."""

from typing import Any


class SpeechSummarizerError(Exception):
    """Base exception for the application."""

    def __init__(self, message: str, details: Any = None):
        self.message = message
        self.details = details
        super().__init__(self.message)


class AudioProcessingError(SpeechSummarizerError):
    """Exception raised when audio processing fails."""

    pass


class TranscriptionError(SpeechSummarizerError):
    """Exception raised when transcription fails."""

    pass


class SummarizationError(SpeechSummarizerError):
    """Exception raised when summarization fails."""

    pass


class InvalidAudioFormatError(SpeechSummarizerError):
    """Exception raised when audio format is not supported."""

    pass


class FileTooLargeError(SpeechSummarizerError):
    """Exception raised when uploaded file exceeds size limit."""

    pass


class AudioTooLongError(SpeechSummarizerError):
    """Exception raised when audio duration exceeds limit."""

    pass


class ModelLoadError(SpeechSummarizerError):
    """Exception raised when model fails to load."""

    pass
