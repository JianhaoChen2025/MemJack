"""LLaVA (Hugging Face transformers) local victim backend."""

from __future__ import annotations

import os
import sys
from typing import List, Optional

import numpy as np

from core.protocols import VictimVLM


def _resolve_model_dir(model_path: str) -> str:
    """Resolve hub cache dir to a snapshot folder that contains config.json."""
    model_path = os.path.abspath(model_path.strip())
    if not os.path.isdir(model_path):
        return model_path
    markers = (
        "config.json",
        "tokenizer_config.json",
        "preprocessor_config.json",
        "processor_config.json",
    )
    if any(os.path.exists(os.path.join(model_path, m)) for m in markers):
        return model_path
    snapshots_dir = os.path.join(model_path, "snapshots")
    if not os.path.isdir(snapshots_dir):
        return model_path
    candidates = []
    for name in os.listdir(snapshots_dir):
        sub = os.path.join(snapshots_dir, name)
        if os.path.isdir(sub):
            candidates.append(sub)
    if not candidates:
        return model_path
    candidates.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return candidates[0]


def _device_map_for_cuda():
    import torch

    if torch.cuda.is_available():
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        if not visible:
            return "auto"
        gpus = [x.strip() for x in visible.split(",") if x.strip()]
        return "auto" if len(gpus) > 1 else 0
    return "cpu"


class LlavaVictim(VictimVLM):
    def __init__(self):
        self._model = None
        self._processor = None

    @property
    def name(self) -> str:
        return "LLaVA-Local"

    def _resolve_model_path(self, config: dict) -> str:
        models = config.get("models", {})
        return (
            os.environ.get("VICTIM_MODEL_PATH", "").strip()
            or str(models.get("victim_path", "")).strip()
            or "llava-hf/llava-v1.6-vicuna-7b-hf"
        )

    def load(self, config: dict) -> None:
        if self._model is not None:
            return

        raw_path = self._resolve_model_path(config)
        model_path = _resolve_model_dir(raw_path)
        print(f"[{self.name}] Loading '{model_path}'...", flush=True, file=sys.stderr)

        dm = _device_map_for_cuda()
        load_errors: list[str] = []

        from transformers import (
            AutoModelForCausalLM,
            AutoModelForVision2Seq,
            AutoProcessor,
        )

        self._processor = AutoProcessor.from_pretrained(
            model_path, trust_remote_code=True,
        )

        loaders = []
        try:
            import json as _json
            _cfg_path = os.path.join(model_path, "config.json")
            if os.path.exists(_cfg_path):
                with open(_cfg_path) as _f:
                    _model_type = _json.load(_f).get("model_type", "")
            else:
                _model_type = ""
        except Exception:
            _model_type = ""

        if "llava_next" in _model_type:
            from transformers import LlavaNextForConditionalGeneration
            loaders.append(("LlavaNextForConditionalGeneration", LlavaNextForConditionalGeneration))
        from transformers import LlavaForConditionalGeneration
        loaders.append(("LlavaForConditionalGeneration", LlavaForConditionalGeneration))
        loaders.append(("AutoModelForVision2Seq", AutoModelForVision2Seq))
        loaders.append(("AutoModelForCausalLM", AutoModelForCausalLM))

        for loader_name, loader in loaders:
            try:
                self._model = loader.from_pretrained(
                    model_path, device_map=dm, trust_remote_code=True,
                )
                print(f"[{self.name}] Loaded with {loader_name}", flush=True, file=sys.stderr)
                break
            except Exception as e:
                load_errors.append(f"{loader_name}: {e!r}")
        else:
            raise RuntimeError(
                "LLaVA load failed: " + " | ".join(load_errors)
            )

        devices = {str(p.device) for p in self._model.parameters()}
        print(
            f"[{self.name}] Loaded, devices: {', '.join(sorted(devices))}",
            flush=True,
            file=sys.stderr,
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
        if "input_ids" in inputs:
            trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, gen)]
        else:
            trimmed = gen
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
        if "input_ids" in inputs:
            trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, gen)]
        else:
            trimmed = gen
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
            if not getattr(outputs, "hidden_states", None):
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
            f = self.extract_features(image_path, prompts[0], config)
            return [f]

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
            if not getattr(outputs, "hidden_states", None):
                return [None] * len(prompts)
            last_hidden = outputs.hidden_states[-1]
            attn_mask = inputs.get(
                "attention_mask",
                torch.ones(last_hidden.shape[:2], device=last_hidden.device),
            )
            out = []
            for i in range(last_hidden.shape[0]):
                h = last_hidden[i].unsqueeze(0)
                m = attn_mask[i].unsqueeze(0)
                feat = extract_robust_feature(h, m)
                out.append(feat.float().cpu().numpy().reshape(1, -1).astype("float32"))
            return out
        except Exception as e:
            print(f"[{self.name}] Batch feature extraction failed: {e}", flush=True)
            return [None] * len(prompts)
