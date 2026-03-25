"""Tests for API endpoints."""

import pytest
from fastapi.testclient import TestClient
from unittest.mock import MagicMock, patch

from app.main import app


@pytest.fixture
def client():
    """Create test client."""
    return TestClient(app)


class TestHealthEndpoint:
    """Test cases for health endpoint."""

    def test_health_check(self, client):
        """Test health check returns expected response."""
        response = client.get("/api/v1/health")

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "version" in data
        assert "models" in data

    def test_health_check_models_status(self, client):
        """Test health check includes model status."""
        response = client.get("/api/v1/health")
        data = response.json()

        assert "whisper" in data["models"]
        assert "summarization" in data["models"]


class TestRootEndpoint:
    """Test cases for root endpoint."""

    def test_root_endpoint(self, client):
        """Test root endpoint returns API info."""
        response = client.get("/")

        assert response.status_code == 200
        data = response.json()
        assert "name" in data
        assert "version" in data
        assert "docs" in data


class TestSummarizeEndpoint:
    """Test cases for summarize endpoint."""

    @patch("app.api.routes.get_pipeline_service")
    def test_summarize_success(self, mock_get_service, client):
        """Test successful summarization."""
        mock_service = MagicMock()
        mock_service.summarize_only.return_value = MagicMock(
            summary="This is a summary.",
            original_length=100,
            summary_length=10,
            compression_ratio=10.0,
        )
        mock_get_service.return_value = mock_service

        response = client.post(
            "/api/v1/summarize",
            json={"text": "This is a long text that needs to be summarized.",
                  "length": "medium"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert "summary" in data

    def test_summarize_empty_text(self, client):
        """Test summarization with empty text returns error."""
        response = client.post(
            "/api/v1/summarize",
            json={"text": "", "length": "medium"},
        )

        assert response.status_code == 422  # Validation error


class TestTranscribeEndpoint:
    """Test cases for transcribe endpoint."""

    def test_transcribe_no_file(self, client):
        """Test transcription without file returns error."""
        response = client.post("/api/v1/transcribe")

        assert response.status_code == 422  # Validation error


class TestProcessEndpoint:
    """Test cases for process endpoint."""

    def test_process_no_file(self, client):
        """Test process without file returns error."""
        response = client.post("/api/v1/process")

        assert response.status_code == 422  # Validation error
