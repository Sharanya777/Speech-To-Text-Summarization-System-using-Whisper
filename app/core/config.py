"""Application configuration settings."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings with environment variable support."""

    # Application
    app_name: str = "Speech to Text Summarization System"
    app_version: str = "1.0.0"
    debug: bool = False

    # Server
    host: str = "0.0.0.0"
    port: int = 8000

    # Whisper Configuration
    whisper_model: Literal["tiny", "base",
                           "small", "medium", "large-v3"] = "base"
    whisper_device: str = "cpu"
    whisper_compute_type: str = "float32"

    # Summarization Configuration
    summarization_model: str = "facebook/bart-large-cnn"
    summarization_device: str = "cpu"

    # Processing Configuration
    audio_chunk_duration: int = 30  # seconds
    max_audio_duration: int = 36000  # 10 hours in seconds
    text_chunk_size: int = 1024  # tokens
    text_chunk_overlap: int = 100  # tokens

    # Summary Length Configuration (in tokens)
    summary_length_short: int = 50
    summary_length_medium: int = 150
    summary_length_long: int = 300

    # File Upload
    max_file_size: int = 500 * 1024 * 1024  # 500MB
    allowed_audio_formats: list[str] = [
        "mp3", "wav", "m4a", "flac", "ogg", "wma", "aac"]
    temp_dir: Path = Path("./temp")

    class Config:
        env_prefix = "STT_"
        env_file = ".env"
        env_file_encoding = "utf-8"


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
