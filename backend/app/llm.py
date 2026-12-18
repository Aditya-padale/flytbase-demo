"""Gemini 2.5 Flash client wrapper with safe offline fallback."""

from __future__ import annotations

import base64
import logging
from typing import Optional

from .config import settings

logger = logging.getLogger(__name__)


class GeminiClient:
    """Thin wrapper over google-genai for text, structured JSON, vision, and embeddings."""

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        self.api_key = (api_key if api_key is not None else settings.gemini_api_key).strip()
        self.model = model or settings.gemini_model
        self.fallback_models = [m for m in [self.model, "gemini-2.5-flash", "gemini-2.5-flash-lite"] if m]
        self.embed_model = settings.gemini_embed_model
        self._client = None

        if self.api_key:
            try:
                from google import genai

                self._client = genai.Client(api_key=self.api_key)
            except Exception as exc:  # pragma: no cover - defensive import/init guard
                logger.warning("Failed to initialize Gemini client, using fallback mode: %s", exc)
                self._client = None

    @property
    def is_available(self) -> bool:
        """Return True when Gemini client is ready for live API calls."""
        return self._client is not None

    def generate_text(self, prompt: str, system_instruction: Optional[str] = None) -> Optional[str]:
        """Generate plain text with Gemini; automatically tries fallback model on 503/404."""
        if not self.is_available:
            return None
        from google.genai import types

        config = types.GenerateContentConfig(
            temperature=0.2,
            system_instruction=system_instruction,
        )
        for model_name in dict.fromkeys(self.fallback_models):
            try:
                resp = self._client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=config,
                )
                return (resp.text or "").strip()
            except Exception as exc:
                logger.warning("Gemini generate_text (%s) failed: %s", model_name, exc)
        return None

    def generate_json(self, prompt: str, system_instruction: Optional[str] = None) -> Optional[str]:
        """Generate strict JSON output with Gemini; automatically tries fallback model on 503/404."""
        if not self.is_available:
            return None
        from google.genai import types

        config = types.GenerateContentConfig(
            temperature=0.1,
            response_mime_type="application/json",
            system_instruction=system_instruction,
        )
        for model_name in dict.fromkeys(self.fallback_models):
            try:
                resp = self._client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=config,
                )
                return (resp.text or "").strip()
            except Exception as exc:
                logger.warning("Gemini generate_json (%s) failed: %s", model_name, exc)
        return None

    def describe_image(self, image_base64: str, zone_label: str, timestamp: str) -> Optional[str]:
        """Use Gemini Vision to describe a sampled drone camera JPEG frame."""
        if not self.is_available:
            return None
        from google.genai import types

        img_bytes = base64.b64decode(image_base64)
        prompt = (
            f"You are an autonomous property security drone over {zone_label} at {timestamp}. "
            "Describe visible vehicles (color, type, make/model if recognizable), people "
            "(count and activity like walking/loitering/running), and any hazards (fire, smoke, intrusion) "
            "in 1-2 concise factual sentences."
        )
        for model_name in dict.fromkeys(self.fallback_models):
            try:
                resp = self._client.models.generate_content(
                    model=model_name,
                    contents=[
                        types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"),
                        prompt,
                    ],
                )
                return (resp.text or "").strip()
            except Exception as exc:
                logger.warning("Gemini describe_image (%s) failed: %s", model_name, exc)
        return None

    def embed_text(self, text: str) -> Optional[list[float]]:
        """Compute embedding vector for semantic hybrid search when enabled."""
        if not self.is_available or not settings.enable_embeddings:
            return None
        try:
            resp = self._client.models.embed_content(
                model=self.embed_model,
                contents=text,
            )
            if resp.embeddings and len(resp.embeddings) > 0:
                return list(resp.embeddings[0].values)
            return None
        except Exception as exc:
            logger.warning("Gemini embed_text failed: %s", exc)
            return None
