"""Text processing utilities."""

from typing import Iterator

from app.core.config import get_settings


def chunk_text(
    text: str,
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> list[str]:
    """Split text into chunks for processing.

    Uses simple word-based chunking to avoid breaking mid-word.

    Args:
        text: Input text to chunk
        chunk_size: Approximate number of words per chunk
        overlap: Number of overlapping words between chunks

    Returns:
        List of text chunks
    """
    settings = get_settings()
    chunk_size = chunk_size or settings.text_chunk_size
    overlap = overlap or settings.text_chunk_overlap

    words = text.split()

    if len(words) <= chunk_size:
        return [text]

    chunks = []
    start = 0

    while start < len(words):
        end = start + chunk_size
        chunk_words = words[start:end]
        chunks.append(" ".join(chunk_words))
        start = end - overlap

    return chunks


def estimate_token_count(text: str) -> int:
    """Estimate token count (approximation: ~4 chars per token)."""
    return len(text) // 4


def clean_transcript(text: str) -> str:
    """Clean and normalize transcript text."""
    # Remove excessive whitespace
    text = " ".join(text.split())

    # Remove common transcription artifacts
    text = text.replace("[inaudible]", "")
    text = text.replace("[unclear]", "")

    return text.strip()


def merge_transcripts(transcripts: list[str], separator: str = " ") -> str:
    """Merge multiple transcript segments into one."""
    return separator.join(t.strip() for t in transcripts if t.strip())


def format_timestamp(seconds: float) -> str:
    """Format seconds into HH:MM:SS format."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)

    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def split_into_sentences(text: str) -> list[str]:
    """Split text into sentences."""
    import re

    # Simple sentence splitting
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences if s.strip()]


def calculate_word_count(text: str) -> int:
    """Calculate word count."""
    return len(text.split())


def truncate_text(text: str, max_words: int, add_ellipsis: bool = True) -> str:
    """Truncate text to a maximum number of words."""
    words = text.split()
    if len(words) <= max_words:
        return text

    truncated = " ".join(words[:max_words])
    if add_ellipsis:
        truncated += "..."
    return truncated
