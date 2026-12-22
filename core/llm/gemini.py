"""Optional Gemini multimodal AI Quality Inspector client."""

from __future__ import annotations

import base64
import io
from typing import Any

import requests
from PIL import Image

from core.config import GEMINI_API_KEY, GEMINI_MODEL, HTTPS_PROXY
from core.llm.base import BaseLLMClient


class GeminiClient(BaseLLMClient):
    """REST client for Google Gemini generateContent with optional EL image attachment."""

    provider_name = "gemini"

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str | None = None,
        https_proxy: str | None = None,
        timeout: float = 35.0,
    ) -> None:
        super().__init__(
            model_name=(model_name if model_name is not None else GEMINI_MODEL) or "gemini-2.5-flash",
            api_key=(api_key if api_key is not None else GEMINI_API_KEY),
        )
        self.https_proxy = https_proxy if https_proxy is not None else HTTPS_PROXY
        self.timeout = timeout

    def _call_api(
        self,
        system_prompt: str,
        user_prompt: str,
        image_rgb: Any = None,
    ) -> str:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model_name}:generateContent"
        parts: list[dict[str, Any]] = [{"text": f"{system_prompt}\n\n{user_prompt}"}]

        if image_rgb is not None:
            pil_im = image_rgb if isinstance(image_rgb, Image.Image) else Image.fromarray(image_rgb)
            buf = io.BytesIO()
            pil_im.convert("RGB").resize((512, 512)).save(buf, format="JPEG", quality=85)
            b64_data = base64.b64encode(buf.getvalue()).decode("ascii")
            parts.append({"inline_data": {"mime_type": "image/jpeg", "data": b64_data}})

        body = {
            "contents": [{"parts": parts}],
            "generationConfig": {
                "temperature": 0.2,
                "responseMimeType": "application/json",
            },
        }
        proxies = (
            {"https": self.https_proxy, "http": self.https_proxy}
            if self.https_proxy
            else None
        )
        resp = requests.post(
            url,
            params={"key": self.api_key},
            json=body,
            proxies=proxies,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        candidates = data.get("candidates") or []
        content_parts = (candidates[0].get("content") or {}).get("parts") or []
        return str(content_parts[0].get("text", ""))
