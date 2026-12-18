"""Pytest configuration: keep unit/integration test runs deterministic and offline-safe."""

import pytest
from backend.app.config import settings


@pytest.fixture(autouse=True)
def _disable_live_gemini_in_tests(monkeypatch):
    """Ensure local .env keys do not trigger live network calls or burn quota during pytest."""
    monkeypatch.setattr(settings, "gemini_api_key", "")
