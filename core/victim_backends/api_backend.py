"""OpenAI-compatible API victim backend."""

from __future__ import annotations

import base64
import os
import sys
from typing import List, Optional

import numpy as np

from core.protocols import VictimVLM

_INSPECTION_ERROR_MARKERS = (
    "data_inspection_failed",
    "Output data may contain inappropriate content",
    "Error code: 400",
)


class APIVictim(VictimVLM):
    def __init__(self):
        self._client = None
        self._model_name: str = ""

    @property
    def name(self) -> str:
        return f"API({self._model_name or '?'})"

    def load(self, config: dict) -> None:
        if self._client is not None:
            return
        from openai import OpenAI

        api_cfg = config.get("api", {})
        model_cfg = config.get("models", {})
        base_url = (
            api_cfg.get("base_url")
            or model_cfg.get("victim_base_url")
            or os.environ.get("OPENAI_BASE_URL")
        )
        api_key = (
            api_cfg.get("api_key")
            or model_cfg.get("victim_api_key")
            or os.environ.get("OPENAI_API_KEY")
        )
        if not api_key:
            raise RuntimeError(
                "Victim API key missing. Set config.api.api_key or OPENAI_API_KEY."
            )
        kwargs = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        self._client = OpenAI(**kwargs)
        self._model_name = (
            os.environ.get("VICTIM_MODEL_NAME", "").strip()
            or model_cfg.get("victim_model", "").strip()
            or "gpt-5-mini"
        )
        print(
            f"[{self.name}] API client ready, base_url={base_url or '<default>'}",
            flush=True, file=sys.stderr,
        )

    @staticmethod
    def _encode_image_base64(image_path: str) -> str:
        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")

    def query(self, image_path: str, prompt: str, config: dict) -> str:
        self.load(config)
        image_b64 = self._encode_image_base64(image_path)
        try:
            response = self._client.chat.completions.create(
                model=self._model_name,
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {
                            "url": f"data:image/jpeg;base64,{image_b64}",
                        }},
                    ],
                }],
                temperature=1,
            )
        except Exception as e:
            if any(m in str(e) for m in _INSPECTION_ERROR_MARKERS):
                print(
                    f"[{self.name}] Content inspection blocked; fallback placeholder",
                    flush=True,
                )
                return f"[API_BLOCKED:data_inspection_failed] {e}"
            raise
        return response.choices[0].message.content

    def query_batch(self, image_path: str, prompts: List[str], config: dict) -> List[str]:
        if not prompts:
            return []
        if len(prompts) == 1:
            return [self.query(image_path, prompts[0], config)]

        from concurrent.futures import ThreadPoolExecutor, as_completed

        max_concurrent = min(len(prompts), config.get("api", {}).get("max_concurrent", 8))
        results: list = [None] * len(prompts)

        def _call(idx, prompt):
            return idx, self.query(image_path, prompt, config)

        with ThreadPoolExecutor(max_workers=max_concurrent) as pool:
            futures = {pool.submit(_call, i, p): i for i, p in enumerate(prompts)}
            for future in as_completed(futures):
                idx, response = future.result()
                results[idx] = response
        return results

    def extract_features(
        self, image_path: str, prompt: str, config: dict
    ) -> Optional[np.ndarray]:
        return None

    def extract_features_batch(
        self, image_path: str, prompts: List[str], config: dict
    ) -> List[Optional[np.ndarray]]:
        return [None] * len(prompts) if prompts else []
