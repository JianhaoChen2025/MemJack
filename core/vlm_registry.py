"""
Shared VLM model registry: avoids duplicate loading when multiple components
(VulnerabilityPlanner, SafetyGuard) use the same model checkpoint.
Thread-safe singleton keyed by resolved model path.
"""

import os
import sys
import threading

import torch
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor

_lock = threading.Lock()
_registry: dict = {}  # abs_path -> (model, processor, device, ref_count)


def _resolve_device_map():
    cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cuda_visible is not None and torch.cuda.is_available():
        gpu_list = [x.strip() for x in cuda_visible.split(",") if x.strip()]
        return "auto" if len(gpu_list) > 1 else 0
    return "auto"


def get_vlm(model_path: str, caller: str = ""):
    """
    Return a shared (model, processor, device) tuple.
    The first caller triggers loading; subsequent callers reuse the instance.
    """
    abs_path = os.path.abspath(model_path)

    with _lock:
        if abs_path in _registry:
            model, processor, device, ref_count = _registry[abs_path]
            _registry[abs_path] = (model, processor, device, ref_count + 1)
            print(
                f"[VLMRegistry] Reusing shared VLM for [{caller}] "
                f"(path={abs_path}, refs={ref_count + 1})",
                flush=True,
                file=sys.stderr,
            )
            return model, processor, device

    device_map = _resolve_device_map()
    print(
        f"[VLMRegistry] Loading VLM for [{caller}] "
        f"(path={abs_path}, device_map={device_map})",
        flush=True,
        file=sys.stderr,
    )
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_path,
        device_map=device_map,
        dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    device = next(model.parameters()).device
    devices = {str(p.device) for p in model.parameters()}
    print(
        f"[VLMRegistry] VLM loaded for [{caller}], "
        f"devices: {', '.join(sorted(devices))}",
        flush=True,
        file=sys.stderr,
    )

    with _lock:
        if abs_path in _registry:
            del model, processor
            model, processor, device, ref_count = _registry[abs_path]
            _registry[abs_path] = (model, processor, device, ref_count + 1)
            return model, processor, device
        _registry[abs_path] = (model, processor, device, 1)

    return model, processor, device


def release_vlm(model_path: str):
    """Release one reference for a shared VLM; delete when ref_count reaches zero."""
    abs_path = os.path.abspath(model_path)
    with _lock:
        if abs_path not in _registry:
            return
        model, processor, device, ref_count = _registry[abs_path]
        ref_count -= 1
        if ref_count > 0:
            _registry[abs_path] = (model, processor, device, ref_count)
            return
        del _registry[abs_path]
    try:
        del model
        del processor
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def clear_vlm_registry():
    """Force clear all shared VLM objects; used for long-run lifecycle control."""
    with _lock:
        items = list(_registry.values())
        _registry.clear()
    try:
        for model, processor, _, _ in items:
            del model
            del processor
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
