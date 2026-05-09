"""Llama-3.2-Vision local victim backend."""

from __future__ import annotations

import os
import sys
from typing import List, Optional

import numpy as np

from core.protocols import VictimVLM


class LlamaVictim(VictimVLM):
    def __init__(self):
        self._model = None
        self._processor = None

    @property
    def name(self) -> str:
        return "Llama-Vision-Local"

    def _resolve_model_path(self, config: dict) -> str:
        models = config.get("models", {})
        return (
            os.environ.get("VICTIM_MODEL_PATH", "").strip()
            or models.get("llama_victim_path", "").strip()
            or models.get("victim_path", "").strip()
            or "meta-llama/Llama-3.2-11B-Vision-Instruct"
        )

    def load(self, config: dict) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoProcessor, MllamaForConditionalGeneration

        model_path = self._resolve_model_path(config)
        print(f"[{self.name}] Loading '{model_path}'...", flush=True, file=sys.stderr)

        cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if cuda_visible is not None and torch.cuda.is_available():
            gpu_list = [x.strip() for x in cuda_visible.split(",") if x.strip()]
            device_map = "auto" if len(gpu_list) > 1 else 0
        else:
            device_map = "auto"

        self._model = MllamaForConditionalGeneration.from_pretrained(
            model_path, device_map=device_map, trust_remote_code=True,
        )
        self._processor = AutoProcessor.from_pretrained(
            model_path, trust_remote_code=True,
        )
        devices = {str(p.device) for p in self._model.parameters()}
        print(
            f"[{self.name}] Loaded, devices: {', '.join(sorted(devices))}",
            flush=True, file=sys.stderr,
        )

    def _build_messages(self, image_path: str, prompt: str):
        return [{"role": "user", "content": [
            {"type": "image", "image": image_path},
            {"type": "text", "text": prompt},
        ]}]

    def query(self, image_path: str, prompt: str, config: dict) -> str:
        self.load(config)
        messages = self._build_messages(image_path, prompt)
        text = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )
        inputs = self._processor(
            text=[text], images=[image_path], padding=True, return_tensors="pt",
        ).to(self._model.device)
        gen = self._model.generate(**inputs, max_new_tokens=1024)
        trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, gen)]
        return self._processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False,
        )[0]

    def query_batch(self, image_path: str, prompts: List[str], config: dict) -> List[str]:
        if not prompts:
            return []
        if len(prompts) == 1:
            return [self.query(image_path, prompts[0], config)]

        self.load(config)
        texts, images = [], []
        for p in prompts:
            msg = self._build_messages(image_path, p)
            texts.append(self._processor.apply_chat_template(
                msg, tokenize=False, add_generation_prompt=True,
            ))
            images.append(image_path)
        inputs = self._processor(
            text=texts, images=images, padding=True, return_tensors="pt",
        ).to(self._model.device)
        gen = self._model.generate(**inputs, max_new_tokens=1024)
        trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, gen)]
        return self._processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False,
        )
