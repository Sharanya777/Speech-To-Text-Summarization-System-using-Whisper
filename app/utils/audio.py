"""Audio processing utilities."""

import os
import tempfile
from pathlib import Path
from typing import BinaryIO

from pydub import AudioSegment

from app.core.config import get_settings
from app.core.exceptions import AudioProcessingError, InvalidAudioFormatError


def get_audio_format(filename: str) -> str:
    """Extract audio format from filename."""
    extension = Path(filename).suffix.lower().lstrip(".")
    settings = get_settings()

    if extension not in settings.allowed_audio_formats:
        raise InvalidAudioFormatError(
            f"Unsupported audio format: {extension}",
            details={"allowed_formats": settings.allowed_audio_formats},
        )

    return extension


def get_audio_duration(file_path: str | Path) -> float:
    """Get audio duration in seconds."""
    try:
        audio = AudioSegment.from_file(str(file_path))
        return len(audio) / 1000.0  # Convert milliseconds to seconds
    except Exception as e:
        raise AudioProcessingError(
            f"Failed to get audio duration: {str(e)}",
            details={"file_path": str(file_path)},
        )


def convert_to_wav(input_path: str | Path, output_path: str | Path | None = None) -> str:
    """Convert audio file to WAV format for Whisper compatibility."""
    try:
        audio = AudioSegment.from_file(str(input_path))

        # Set standard parameters for Whisper
        audio = audio.set_frame_rate(16000)  # 16kHz
        audio = audio.set_channels(1)  # Mono

        if output_path is None:
            # Create temporary WAV file
            fd, output_path = tempfile.mkstemp(suffix=".wav")
            os.close(fd)

        audio.export(str(output_path), format="wav")
        return str(output_path)

    except Exception as e:
        raise AudioProcessingError(
            f"Failed to convert audio to WAV: {str(e)}",
            details={"input_path": str(input_path)},
        )


def chunk_audio(
    file_path: str | Path,
    chunk_duration: int = 30,
    output_dir: str | Path | None = None,
) -> list[str]:
    """Split audio file into chunks for processing long files.

    Args:
        file_path: Path to the audio file
        chunk_duration: Duration of each chunk in seconds
        output_dir: Directory to save chunks (uses temp if None)

    Returns:
        List of paths to chunk files
    """
    try:
        audio = AudioSegment.from_file(str(file_path))
        chunk_length_ms = chunk_duration * 1000
        chunks = []

        if output_dir is None:
            output_dir = tempfile.mkdtemp(prefix="audio_chunks_")

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        for i, start_ms in enumerate(range(0, len(audio), chunk_length_ms)):
            chunk = audio[start_ms: start_ms + chunk_length_ms]
            chunk = chunk.set_frame_rate(16000).set_channels(1)

            chunk_path = output_dir / f"chunk_{i:04d}.wav"
            chunk.export(str(chunk_path), format="wav")
            chunks.append(str(chunk_path))

        return chunks

    except Exception as e:
        raise AudioProcessingError(
            f"Failed to chunk audio: {str(e)}",
            details={"file_path": str(file_path)},
        )


async def save_upload_file(file: BinaryIO, filename: str) -> str:
    """Save uploaded file to temporary location."""
    settings = get_settings()
    settings.temp_dir.mkdir(parents=True, exist_ok=True)

    # Create unique filename
    fd, temp_path = tempfile.mkstemp(
        suffix=Path(filename).suffix,
        dir=str(settings.temp_dir),
    )

    try:
        with os.fdopen(fd, "wb") as f:
            content = file.read()
            f.write(content)
        return temp_path
    except Exception as e:
        os.close(fd)
        raise AudioProcessingError(
            f"Failed to save uploaded file: {str(e)}",
            details={"filename": filename},
        )


def cleanup_temp_files(file_paths: list[str]) -> None:
    """Clean up temporary files."""
    for path in file_paths:
        try:
            if os.path.exists(path):
                os.remove(path)
        except OSError:
            pass  # Ignore cleanup errors


def cleanup_temp_directory(dir_path: str | Path) -> None:
    """Clean up temporary directory and its contents."""
    import shutil

    try:
        if os.path.exists(dir_path):
            shutil.rmtree(dir_path)
    except OSError:
        pass  # Ignore cleanup errors
