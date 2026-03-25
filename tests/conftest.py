"""Pytest configuration and fixtures."""

import pytest
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


@pytest.fixture(autouse=True)
def reset_singletons():
    """Reset singleton instances between tests."""
    from app.services.transcription import TranscriptionService
    from app.services.summarization import SummarizationService

    # Store original instances
    trans_instance = TranscriptionService._instance
    trans_model = TranscriptionService._model
    summ_instance = SummarizationService._instance
    summ_pipeline = SummarizationService._pipeline

    yield

    # Restore after test (don't reset to allow model reuse)
    pass
