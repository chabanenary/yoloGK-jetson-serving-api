"""
Tests for GalleryKeeper Serving API.

Run:
    pytest tests/ -v
"""

import io
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from app.main import app

client = TestClient(app)


def _create_test_image(width=640, height=640, color="red"):
    """Helper: create a dummy JPEG image in memory."""
    img = Image.new("RGB", (width, height), color=color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    buf.seek(0)
    return buf


class TestHealthEndpoints:
    """Tests for /health and /device endpoints."""

    def test_health_returns_200(self):
        response = client.get("/health")
        assert response.status_code == 200

    def test_health_reports_model_loaded(self):
        response = client.get("/health")
        data = response.json()
        assert "status" in data
        assert "model_loaded" in data
        assert data["status"] == "healthy"

    def test_device_info(self):
        response = client.get("/device")
        assert response.status_code == 200
        data = response.json()
        assert "gpu_available" in data
        assert "available_providers" in data
        assert "active_providers" in data


class TestClassifyEndpoint:
    """Tests for /classify endpoint."""

    def test_classify_returns_200(self):
        img = _create_test_image()
        response = client.post(
            "/classify",
            files={"file": ("test.jpg", img, "image/jpeg")},
        )
        assert response.status_code == 200

    def test_classify_returns_expected_fields(self):
        img = _create_test_image()
        response = client.post(
            "/classify",
            files={"file": ("test.jpg", img, "image/jpeg")},
        )
        data = response.json()
        assert "filename" in data
        assert "classification" in data
        assert "confidence" in data
        assert "detections" in data
        assert data["filename"] == "test.jpg"

    def test_classify_with_custom_confidence(self):
        img = _create_test_image()
        response = client.post(
            "/classify?confidence=0.8",
            files={"file": ("test.jpg", img, "image/jpeg")},
        )
        assert response.status_code == 200

    def test_classify_rejects_missing_file(self):
        response = client.post("/classify")
        assert response.status_code == 422  # Validation error

    def test_classify_rejects_invalid_confidence(self):
        img = _create_test_image()
        response = client.post(
            "/classify?confidence=1.5",
            files={"file": ("test.jpg", img, "image/jpeg")},
        )
        assert response.status_code == 422


class TestBatchEndpoint:
    """Tests for /classify/batch endpoint."""

    def test_batch_returns_200(self):
        img1 = _create_test_image(color="red")
        img2 = _create_test_image(color="blue")
        response = client.post(
            "/classify/batch",
            files=[
                ("files", ("img1.jpg", img1, "image/jpeg")),
                ("files", ("img2.jpg", img2, "image/jpeg")),
            ],
        )
        assert response.status_code == 200

    def test_batch_returns_summary(self):
        img1 = _create_test_image()
        img2 = _create_test_image()
        response = client.post(
            "/classify/batch",
            files=[
                ("files", ("img1.jpg", img1, "image/jpeg")),
                ("files", ("img2.jpg", img2, "image/jpeg")),
            ],
        )
        data = response.json()
        assert "results" in data
        assert "summary" in data
        assert data["summary"]["total"] == 2
