"""DeepSeek primary AI Quality Inspector client (direct domestic HTTPS API)."""

from __future__ import annotations

from typing import Any

import requests

from core.config import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL
from core.llm.base import BaseLLMClient


class DeepSeekClient(BaseLLMClient):
    """OpenAI-compatible chat completions client for DeepSeek."""

    provider_name = "deepseek"

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model_name: str | None = None,
        timeout: float = 30.0,
    ) -> None:
        super().__init__(
            model_name=(model_name if model_name is not None else DEEPSEEK_MODEL) or "deepseek-chat",
            api_key=(api_key if api_key is not None else DEEPSEEK_API_KEY),
        )
        self.base_url = (base_url if base_url is not None else DEEPSEEK_BASE_URL).rstrip("/")
        self.timeout = timeout

    def _call_api(
        self,
        system_prompt: str,
        user_prompt: str,
        image_rgb: Any = None,
    ) -> str:
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        body = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
        }
        resp = requests.post(url, headers=headers, json=body, timeout=self.timeout)
        resp.raise_for_status()
        data = resp.json()
        return str(data["choices"][0]["message"]["content"])
