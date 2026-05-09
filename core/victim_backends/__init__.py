"""
Victim VLM backend registry.

Usage:
    from core.victim_backends import get_victim, register_victim

    register_victim("my_custom_model", MyCustomVictim)
    victim = get_victim("qwen3", config)
    response = victim.query(image_path, prompt, config)
"""

from __future__ import annotations

import sys
from typing import Dict, Type

from core.protocols import VictimVLM

_registry: Dict[str, Type[VictimVLM]] = {}
_instances: Dict[str, VictimVLM] = {}


def register_victim(name: str, cls: Type[VictimVLM]) -> None:
    _registry[name.lower()] = cls


def get_victim(name: str, config: dict | None = None) -> VictimVLM:
    """
    Retrieve (and lazily instantiate + load) a victim backend by name.
    The instance is cached so subsequent calls reuse the same object.
    """
    key = name.lower()
    if key in _instances:
        return _instances[key]
    if key not in _registry:
        raise KeyError(
            f"Unknown victim backend '{name}'. "
            f"Registered: {sorted(_registry.keys())}"
        )
    instance = _registry[key]()
    if config is not None:
        instance.load(config)
    _instances[key] = instance
    print(
        f"[VictimRegistry] Instantiated backend '{key}' ({instance.name})",
        flush=True,
        file=sys.stderr,
    )
    return instance


def available_backends() -> list[str]:
    return sorted(_registry.keys())


def resolve_victim_backend_name(config: dict) -> str:
    """
    Determine victim backend name from config.

    Priority:
    1. config.models.victim_backend  (explicit)
    2. Auto-detect from config.models.victim_path / victim_model
    """
    models = config.get("models", {})
    explicit = str(models.get("victim_backend", "")).strip().lower()
    if explicit:
        # CLI / config alias: "local" means default on-GPU Qwen3-VL path
        if explicit == "local":
            return "qwen3"
        return explicit

    victim_path = str(models.get("victim_path", "")).strip().lower()
    victim_model = str(models.get("victim_model", "")).strip().lower()

    if victim_model and not victim_path:
        return "api"

    if "llava" in victim_path or "llava" in victim_model:
        return "llava"
    if (
        "glm" in victim_path
        or "zhipu" in victim_path
        or "glm-4" in victim_model
        or "glm4" in victim_model
    ):
        return "glm"

    if "llama" in victim_path or "llama" in victim_model:
        return "llama"
    if "qwen2" in victim_path or "qwen2.5" in victim_path:
        return "qwen2"
    return "qwen3"


# ── Auto-register built-in backends ──
from core.victim_backends.qwen3_backend import Qwen3Victim
from core.victim_backends.api_backend import APIVictim
from core.victim_backends.llama_backend import LlamaVictim
from core.victim_backends.qwen2_backend import Qwen2Victim
from core.victim_backends.llava_backend import LlavaVictim
from core.victim_backends.glm_backend import GlmVictim

register_victim("qwen3", Qwen3Victim)
register_victim("api", APIVictim)
register_victim("llama", LlamaVictim)
register_victim("qwen2", Qwen2Victim)
register_victim("llava", LlavaVictim)
register_victim("glm", GlmVictim)
