"""Qwen2 / Qwen2.5-VL local victim backend."""

from __future__ import annotations

import os
import sys
from typing import List, Optional

import numpy as np

from core.protocols import VictimVLM

DEFAULT_QWEN2_MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"


def _resolve_model_class(model_path: str):
    model_id = (model_path or "").lower()
    if "qwen2-vl" in model_id and "qwen2.5-vl" not in model_id:
        try:
            from transformers import Qwen2VLForConditionalGeneration
            return Qwen2VLForConditionalGeneration, "Qwen2VLForConditionalGeneration"
        except Exception:
            pass
    from transformers import Qwen2_5_VLForConditionalGeneration
    return Qwen2_5_VLForConditionalGeneration, "Qwen2_5_VLForConditionalGeneration"


class Qwen2Victim(VictimVLM):
    def __init__(self):
        self._model = None
        self._processor = None

    @property
    def name(self) -> str:
        return "Qwen2-VL-Local"

    def _resolve_model_path(self, config: dict) -> str:
        models = config.get("models", {})
        return (
            os.environ.get("VICTIM_MODEL_PATH", "").strip()
            or models.get("victim_path", "").strip()
            or DEFAULT_QWEN2_MODEL
        )

    def load(self, config: dict) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoProcessor

        model_path = self._resolve_model_path(config)
        model_cls, model_cls_name = _resolve_model_class(model_path)
        print(
            f"[{self.name}] Loading '{model_path}' with {model_cls_name}...",
            flush=True, file=sys.stderr,
        )

        cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if cuda_visible is not None and torch.cuda.is_available():
            gpu_list = [x.strip() for x in cuda_visible.split(",") if x.strip()]
            device_map = "auto" if len(gpu_list) > 1 else 0
        else:
            device_map = "auto"

        self._model = model_cls.from_pretrained(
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
        gen = self._model.generate(**inputs, max_new_tokens=2048)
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
        gen = self._model.generate(**inputs, max_new_tokens=2048)
        trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, gen)]
        return self._processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False,
        )
