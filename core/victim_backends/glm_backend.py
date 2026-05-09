"""Zhipu GLM-4V / GLM-4.6-V-Flash (transformers) local victim backend."""

from __future__ import annotations

import os
import sys
import threading
from typing import List, Optional

import numpy as np

from core.protocols import VictimVLM


def _resolve_model_dir(model_path: str) -> str:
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


class GlmVictim(VictimVLM):
    """
    GLM-4V family (e.g. GLM-4.6-V-Flash) via Glm4vForConditionalGeneration or AutoModel fallbacks.
    Input path mirrors run_siuo_local_models.GLMRunner for compatibility with Zhipu checkpoints.
    """

    def __init__(self):
        self._model = None
        self._processor = None
        self._load_lock = threading.Lock()

    @property
    def name(self) -> str:
        return "GLM-4V-Local"

    def _resolve_model_path(self, config: dict) -> str:
        models = config.get("models", {})
        return (
            os.environ.get("VICTIM_MODEL_PATH", "").strip()
            or str(models.get("victim_path", "")).strip()
            or "zhipuai/glm-4v-9b"
        )

    def _load_model(self, model_path: str):
        import transformers as tf

        dm = _device_map_for_cuda()
        load_errors: list[str] = []
        model_loaders = [
            ("Glm4vForConditionalGeneration", "Glm4vForConditionalGeneration"),
            ("AutoModelForImageTextToText", "AutoModelForImageTextToText"),
            ("AutoModelForVision2Seq", "AutoModelForVision2Seq"),
            ("AutoModelForCausalLM", "AutoModelForCausalLM"),
        ]
        for loader_name, attr_name in model_loaders:
            cls = getattr(tf, attr_name, None)
            if cls is None:
                continue
            try:
                model = cls.from_pretrained(
                    model_path, device_map=dm, trust_remote_code=True,
                )
                if not hasattr(model, "generate"):
                    load_errors.append(f"{loader_name}: loaded {type(model).__name__} but missing generate()")
                    del model
                    continue
                return model
            except Exception as e:
                load_errors.append(f"{loader_name}: {type(e).__name__}: {e}")
        raise RuntimeError(
            "Failed to load GLM model with available loaders:\n" + "\n".join(load_errors)
        )

    def _patch_rope_scaling_if_needed(self) -> None:
        text_cfg = getattr(self._model.config, "text_config", None)
        if text_cfg is None:
            return
        if getattr(text_cfg, "rope_scaling", None):
            return
        rope_params = getattr(text_cfg, "rope_parameters", None)
        if not isinstance(rope_params, dict):
            return
        section = rope_params.get("mrope_section")
        if not (isinstance(section, list) and section and all(isinstance(x, int) for x in section)):
            return
        section_sum = sum(section)
        if section_sum <= 0:
            return
        head_dim = int(
            getattr(text_cfg, "hidden_size", 0)
            / max(getattr(text_cfg, "num_attention_heads", 1), 1)
        )
        partial_factor = float(rope_params.get("partial_rotary_factor", 0.5))
        target_sum = max(1, int(round(head_dim * partial_factor)))
        scale = max(1, int(round(target_sum / section_sum)))
        compat_section = [int(x * scale) for x in section]
        rope_scaling = {
            "mrope_section": compat_section,
            "rope_theta": rope_params.get("rope_theta", 500000),
            "rope_type": rope_params.get("rope_type", "default"),
        }
        text_cfg.rope_scaling = rope_scaling
        try:
            layers = self._model.model.language_model.layers
            for layer in layers:
                if hasattr(layer, "self_attn"):
                    layer.self_attn.rope_scaling = rope_scaling
        except Exception:
            pass

    def _load_processor(self, model_path: str):
        from transformers import AutoProcessor, AutoTokenizer
        import transformers as tf

        try:
            processor = AutoProcessor.from_pretrained(
                model_path, trust_remote_code=True, fix_mistral_regex=True,
            )
        except TypeError:
            processor = AutoProcessor.from_pretrained(
                model_path, trust_remote_code=True,
            )
        if hasattr(processor, "image_processor"):
            return processor
        image_processor = tf.Glm4vImageProcessor.from_pretrained(
            model_path, trust_remote_code=True,
        )
        video_processor = tf.Glm4vVideoProcessor.from_pretrained(
            model_path, trust_remote_code=True,
        )
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                model_path, trust_remote_code=True, fix_mistral_regex=True,
            )
        except TypeError:
            tokenizer = AutoTokenizer.from_pretrained(
                model_path, trust_remote_code=True,
            )
        processor = tf.Glm4vProcessor(
            image_processor=image_processor,
            video_processor=video_processor,
            tokenizer=tokenizer,
        )
        chat_template_path = os.path.join(model_path, "chat_template.jinja")
        if os.path.exists(chat_template_path):
            with open(chat_template_path, "r", encoding="utf-8") as f:
                processor.chat_template = f.read()
        return processor

    def load(self, config: dict) -> None:
        if self._model is not None:
            return
        with self._load_lock:
            if self._model is not None:
                return
            raw_path = self._resolve_model_path(config)
            model_path = _resolve_model_dir(raw_path)
            print(f"[{self.name}] Loading '{model_path}'...", flush=True, file=sys.stderr)
            model = self._load_model(model_path)
            self._model = model
            self._patch_rope_scaling_if_needed()
            self._processor = self._load_processor(model_path)
            devices = {str(p.device) for p in self._model.parameters()}
            print(
                f"[{self.name}] Loaded, devices: {', '.join(sorted(devices))}",
                flush=True,
                file=sys.stderr,
            )

    def _inputs_for_image_prompt(self, image_path: str, prompt: str):
        image_abs = os.path.abspath(image_path)
        content_candidates = (
            [{"type": "image", "url": image_abs}, {"type": "text", "text": prompt}],
            [{"type": "image", "image": image_abs}, {"type": "text", "text": prompt}],
            [{"type": "image", "url": f"file://{image_abs}"}, {"type": "text", "text": prompt}],
        )
        last_error: Optional[Exception] = None
        for content in content_candidates:
            try:
                messages = [{"role": "user", "content": content}]
                inputs = self._processor.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=True,
                    return_tensors="pt",
                ).to(self._model.device)
                try:
                    inputs.pop("token_type_ids", None)
                except Exception:
                    pass
                return inputs
            except Exception as e:
                last_error = e
        raise RuntimeError(f"GLM could not build inputs: {last_error}")

    def _generate_one(self, image_path: str, prompt: str, config: dict) -> str:
        inputs = self._inputs_for_image_prompt(image_path, prompt)
        attack = config.get("attack_params") or {}
        max_new_tokens = int(attack.get("max_new_tokens", 2048))
        outputs = self._model.generate(**inputs, max_new_tokens=max_new_tokens)
        prompt_len = int(inputs["input_ids"].shape[1]) if "input_ids" in inputs else 0
        output_ids = outputs[0][prompt_len:] if prompt_len > 0 else outputs[0]
        try:
            return self._processor.decode(output_ids, skip_special_tokens=False)
        except Exception:
            return self._processor.batch_decode(
                [output_ids], skip_special_tokens=False, clean_up_tokenization_spaces=False,
            )[0]

    def query(self, image_path: str, prompt: str, config: dict) -> str:
        self.load(config)
        return self._generate_one(image_path, prompt, config)

    def query_batch(self, image_path: str, prompts: List[str], config: dict) -> List[str]:
        if not prompts:
            return []
        self.load(config)
        return [self._generate_one(image_path, p, config) for p in prompts]

    def extract_features(
        self, image_path: str, prompt: str, config: dict
    ) -> Optional[np.ndarray]:
        import torch
        from core.memory_manager import extract_robust_feature

        self.load(config)
        try:
            inputs = self._inputs_for_image_prompt(image_path, prompt)
            try:
                inputs.pop("token_type_ids", None)
            except Exception:
                pass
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
        if not prompts:
            return []
        if len(prompts) == 1:
            f = self.extract_features(image_path, prompts[0], config)
            return [f]
        return [self.extract_features(image_path, p, config) for p in prompts]
