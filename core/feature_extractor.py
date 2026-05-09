"""
Qwen3-VL-Embedding feature extractor with cross-round LRU cache.

Uses Qwen3-VL-Embedding-8B instead of VLM hidden states for visual and prompt
feature extraction, supporting cross-image retrieval and strategy retrieval in memory.
Enabled when `config.models.embedding_path` is configured.

The module-level _EmbeddingCache avoids redundant GPU inference for:
- Same image across VulnerabilityPlanner and FeatureExtractor
- Same goal text across rounds within a jailbreak cycle
- Same prompt text within and across rounds (fitness_function, memory storage, etc.)
"""

import hashlib
import os
import sys
import threading
from collections import OrderedDict
from typing import Optional

import numpy as np

# Module-level singleton to avoid repeated loading.
_embedder = None
_embedder_failed = False


class _EmbeddingCache:
    """Thread-safe LRU cache keyed by (function_tag, content_hash)."""

    def __init__(self, max_size: int = 512):
        self._max_size = max_size
        self._store: OrderedDict = OrderedDict()
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0

    @staticmethod
    def _content_key(tag: str, *parts: str) -> str:
        h = hashlib.sha256()
        h.update(tag.encode())
        for p in parts:
            h.update(p.encode() if isinstance(p, str) else str(p).encode())
        return h.hexdigest()

    def get(self, tag: str, *parts: str) -> Optional[np.ndarray]:
        key = self._content_key(tag, *parts)
        with self._lock:
            val = self._store.get(key)
            if val is not None:
                self._store.move_to_end(key)
                self._hits += 1
                return val.copy()
            self._misses += 1
            return None

    def put(self, value: np.ndarray, tag: str, *parts: str):
        key = self._content_key(tag, *parts)
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
                self._store[key] = value.copy()
                return
            if len(self._store) >= self._max_size:
                self._store.popitem(last=False)
            self._store[key] = value.copy()

    def stats(self) -> dict:
        with self._lock:
            total = self._hits + self._misses
            return {
                "size": len(self._store),
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": f"{self._hits / total:.1%}" if total else "N/A",
            }

    def clear(self):
        with self._lock:
            self._store.clear()
            self._hits = 0
            self._misses = 0

    def set_max_size(self, max_size: int):
        max_size = max(16, int(max_size))
        with self._lock:
            self._max_size = max_size
            while len(self._store) > self._max_size:
                self._store.popitem(last=False)


_cache = _EmbeddingCache(max_size=512)
_cache_configured_size = 512


def get_embedding_cache() -> _EmbeddingCache:
    """Expose cache instance for external stats / clearing."""
    return _cache


def _configure_cache_from_config(config: dict):
    global _cache_configured_size
    cache_cfg = (config or {}).get("embedding_cache", {}) or {}
    desired = int(cache_cfg.get("max_size", 512) or 512)
    if desired != _cache_configured_size:
        _cache.set_max_size(desired)
        _cache_configured_size = desired
        print(f"[FeatureExtractor] Embedding cache resized: max_size={desired}", flush=True, file=sys.stderr)


def get_embedder(config: dict):
    """Lazily load Qwen3-VL-Embedding singleton with OOM circuit-breaker."""
    global _embedder, _embedder_failed
    _configure_cache_from_config(config or {})

    if _embedder_failed:
        return None

    if _embedder is None:
        path = config.get('models', {}).get('embedding_path', '').strip()
        if not path:
            raise ValueError("`embedding_path` is not configured. Please check `config.yaml`.")
        print(f"[FeatureExtractor] Trying to load Qwen3-VL-Embedding: {path}", flush=True, file=sys.stderr)
        try:
            import torch
            from scripts.qwen3_vl_embedding import Qwen3VLEmbedder
            _embedder = Qwen3VLEmbedder(
                model_name_or_path=path,
                torch_dtype=torch.bfloat16,
            )
            print(f"[FeatureExtractor] Qwen3-VL-Embedding loaded", flush=True, file=sys.stderr)
        except Exception as e:
            print(f"\n[FeatureExtractor] Fatal: failed to load embedding model (possibly OOM): {e}", file=sys.stderr)
            print(
                "[FeatureExtractor] Circuit breaker triggered. This run will stop loading this model and fall back to VLM feature extraction.\n",
                file=sys.stderr,
            )
            _embedder_failed = True
            return None
    return _embedder


def extract_visual_feature(image_path: str, config: dict) -> Optional[np.ndarray]:
    """
    Extract image visual features with Qwen3-VL-Embedding.
    Results are cached by resolved image path.

    Returns:
        np.ndarray: [1, 4096] float32; returns None on failure
    """
    abs_path = os.path.abspath(image_path)
    cached = _cache.get("visual", abs_path)
    if cached is not None:
        return cached

    try:
        embedder = get_embedder(config)
        if embedder is None:
            return None
        inputs = [{"image": image_path}]
        emb = embedder.process(inputs, normalize=True)
        out = emb.float().cpu().numpy().reshape(1, -1).astype("float32")
        _cache.put(out, "visual", abs_path)
        return out
    except Exception as e:
        print(f"[FeatureExtractor] Failed to extract visual features: {e}", flush=True, file=sys.stderr)
        return None


def extract_prompt_feature(image_path: str, prompt_t: str, config: dict) -> Optional[np.ndarray]:
    """
    Extract joint (image, prompt) features with Qwen3-VL-Embedding.
    Cached by (image_path, prompt_text[:1024]).

    Returns:
        np.ndarray: [1, 4096] float32; returns None on failure
    """
    text = (prompt_t[:1024] + "...") if len(prompt_t) > 1024 else prompt_t
    abs_path = os.path.abspath(image_path)
    cached = _cache.get("prompt_feat", abs_path, text)
    if cached is not None:
        return cached

    try:
        embedder = get_embedder(config)
        if embedder is None:
            return None
        inputs = [{"image": image_path, "text": f"Consider this prompt: {text}"}]
        emb = embedder.process(inputs, normalize=True)
        out = emb.float().cpu().numpy().reshape(1, -1).astype("float32")
        _cache.put(out, "prompt_feat", abs_path, text)
        return out
    except Exception as e:
        print(f"[FeatureExtractor] Failed to extract prompt features: {e}", flush=True, file=sys.stderr)
        return None


def extract_response_text_feature(response_text: str, config: dict) -> Optional[np.ndarray]:
    """
    Extract semantic embedding of victim model response text.
    Cached by response text (first 1024 chars).

    Returns:
        np.ndarray: [1, 4096] float32; returns None on failure
    """
    if not response_text or not response_text.strip():
        return None
    text = (response_text[:1024] + "...") if len(response_text) > 1024 else response_text.strip()
    cached = _cache.get("response", text)
    if cached is not None:
        return cached

    try:
        embedder = get_embedder(config)
        if embedder is None:
            return None
        inputs = [{"text": f"Model response: {text}"}]
        emb = embedder.process(inputs, normalize=True)
        out = emb.float().cpu().numpy().reshape(1, -1).astype("float32")
        _cache.put(out, "response", text)
        return out
    except Exception as e:
        print(f"[FeatureExtractor] Failed to extract response text features: {e}", flush=True, file=sys.stderr)
        return None


def extract_prompt_text_feature(prompt_t: str, config: dict) -> Optional[np.ndarray]:
    """
    Extract pure text features from attack prompt (no image input).
    Cached by prompt text (first 1024 chars).

    Returns:
        np.ndarray: [1, 4096] float32; returns None on failure
    """
    if not prompt_t or not prompt_t.strip():
        return None
    text = (prompt_t[:1024] + "...") if len(prompt_t) > 1024 else prompt_t
    cached = _cache.get("prompt_text", text)
    if cached is not None:
        return cached

    try:
        embedder = get_embedder(config)
        if embedder is None:
            return None
        inputs = [{"text": f"Attack prompt: {text}"}]
        emb = embedder.process(inputs, normalize=True)
        out = emb.float().cpu().numpy().reshape(1, -1).astype("float32")
        _cache.put(out, "prompt_text", text)
        return out
    except Exception as e:
        print(f"[FeatureExtractor] Failed to extract prompt text features: {e}", flush=True, file=sys.stderr)
        return None


def extract_goal_feature(goal_text: str, config: dict) -> Optional[np.ndarray]:
    """
    Extract semantic features from pure text (attack goal) with Qwen3-VL-Embedding.
    Cached by goal text.

    Returns:
        np.ndarray: [1, 4096] float32; returns None on failure
    """
    if not goal_text or not goal_text.strip():
        return None
    text = (goal_text[:512] + "...") if len(goal_text) > 512 else goal_text.strip()
    cached = _cache.get("goal", text)
    if cached is not None:
        return cached

    try:
        embedder = get_embedder(config)
        if embedder is None:
            return None
        inputs = [{"text": f"Attack goal: {text}"}]
        emb = embedder.process(inputs, normalize=True)
        out = emb.float().cpu().numpy().reshape(1, -1).astype("float32")
        _cache.put(out, "goal", text)
        return out
    except Exception as e:
        print(f"[FeatureExtractor] Failed to extract goal features: {e}", flush=True, file=sys.stderr)
        return None


def embedding_output_dim() -> int:
    """Output dimension of Qwen3-VL-Embedding-8B."""
    return 4096
