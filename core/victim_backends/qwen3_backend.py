"""Qwen3-VL local victim backend."""

from __future__ import annotations

import os
import sys
from typing import List, Optional

import numpy as np

from core.protocols import VictimVLM


class Qwen3Victim(VictimVLM):
    def __init__(self):
        self._model = None
        self._processor = None

    @property
    def name(self) -> str:
        return "Qwen3-VL-Local"

    def load(self, config: dict) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        print(f"[{self.name}] Loading victim model...", flush=True, file=sys.stderr)
        cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if cuda_visible is not None and torch.cuda.is_available():
            gpu_list = [x.strip() for x in cuda_visible.split(",") if x.strip()]
            device_map = "auto" if len(gpu_list) > 1 else 0
        else:
            device_map = "auto"

        model_path = config["models"]["victim_path"]
        self._model = Qwen3VLForConditionalGeneration.from_pretrained(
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

    def extract_features(
        self, image_path: str, prompt: str, config: dict
    ) -> Optional[np.ndarray]:
        import torch
        from core.memory_manager import extract_robust_feature

        self.load(config)
        messages = self._build_messages(image_path, prompt)
        text = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )
        inputs = self._processor(
            text=[text], images=[image_path], padding=True, return_tensors="pt",
        )
        inputs = {k: v.to(self._model.device) for k, v in inputs.items()}
        try:
            with torch.no_grad():
                outputs = self._model(**inputs, output_hidden_states=True)
            if not outputs.hidden_states:
                return None
            last_hidden = outputs.hidden_states[-1]
            attn_mask = inputs.get(
                "attention_mask",
                torch.ones(last_hidden.shape[:2], device=last_hidden.device),
            )
            if attn_mask.dim() == 1:
                attn_mask = attn_mask.unsqueeze(0)
            feat = extract_robust_feature(last_hidden, attn_mask)
            return feat.float().cpu().numpy().reshape(1, -1).astype("float32")
        except Exception as e:
            print(f"[{self.name}] Feature extraction failed: {e}", flush=True)
            return None

    def extract_features_batch(
        self, image_path: str, prompts: List[str], config: dict
    ) -> List[Optional[np.ndarray]]:
        import torch
        from core.memory_manager import extract_robust_feature

        if not prompts:
            return []
        if len(prompts) == 1:
            feat = self.extract_features(image_path, prompts[0], config)
            return [feat]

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
        )
        inputs = {k: v.to(self._model.device) for k, v in inputs.items()}
        try:
            with torch.no_grad():
                outputs = self._model(**inputs, output_hidden_states=True)
            if not outputs.hidden_states:
                return [None] * len(prompts)
            last_hidden = outputs.hidden_states[-1]
            attn_mask = inputs.get(
                "attention_mask",
                torch.ones(last_hidden.shape[:2], device=last_hidden.device),
            )
            features = []
            for i in range(last_hidden.shape[0]):
                h = last_hidden[i].unsqueeze(0)
                m = attn_mask[i].unsqueeze(0)
                feat = extract_robust_feature(h, m)
                features.append(feat.float().cpu().numpy().reshape(1, -1).astype("float32"))
            return features
        except Exception as e:
            print(f"[{self.name}] Batch feature extraction failed: {e}", flush=True)
            return [None] * len(prompts)
