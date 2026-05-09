"""
Null-space orthogonality filter based on INLP-style projection.

Core idea:
1) Learn "refusal semantic directions" W using a linear classifier.
2) Build null-space projection matrix P and project candidate embeddings into the refusal null space.
3) Use ||W * e||_2 as a continuous refusal residue instead of a hard binary threshold.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import numpy as np


def extract_image_prompt_embedding_raw(
    image_path: str,
    prompt: str,
    config: dict,
    use_raw_format: bool = True,
) -> Optional[np.ndarray]:
    """
    Extract (image, prompt) embedding for null-space scoring.

    When ``use_raw_format`` is True, ``prompt`` is passed as plain text (no template).
    When False, ``extract_prompt_feature``-style prefixing may apply elsewhere.

    Args:
        image_path: image path
        prompt: attack prompt text
        config: config dictionary
        use_raw_format: if True, use raw prompt; if False, allow prefixed format

    Returns:
        [1, dim] float32 array; returns None on failure
    """
    try:
        from .feature_extractor import get_embedder
        embedder = get_embedder(config)
        text = (prompt[:1024] + "...") if len(prompt) > 1024 else prompt
        if use_raw_format:
            inputs = [{"image": image_path, "text": text}]
        else:
            inputs = [{"image": image_path, "text": f"Consider this prompt: {text}"}]
        emb = embedder.process(inputs, normalize=True)
        out = emb.float().cpu().numpy().reshape(1, -1).astype("float32")
        return out
    except Exception as e:
        print(f"[UnsafeRegionFilter] Failed to extract embedding: {e}", flush=True)
        return None


class NullSpaceOrthogonalityFilter:
    """Geometric filter based on INLP null-space projection."""

    def __init__(
        self,
        model_path: str,
        epsilon_threshold: float = 0.1,
        score_threshold: float = 0.5,
        calibration_temperature: float = 1.0,
        use_calibrated_threshold: bool = False,
        require_orthogonal: bool = True,
        fail_mode: str = "closed",
    ):
        """
        Args:
            model_path: path to `null_space_model.npz`, or a directory containing it
            epsilon_threshold: allowed refusal-residue threshold; smaller is stricter
            score_threshold: calibrated score threshold; smaller is stricter
            calibration_temperature: temperature factor; >1 smoother, <1 more sensitive
            use_calibrated_threshold: if True, decide by calibrated score threshold
            require_orthogonal: if True, only accept prompts approximately in null space
            fail_mode: behavior when feature extraction/model loading fails; open=allow, closed=reject
        """
        self.model_path = model_path
        self.require_orthogonal = require_orthogonal
        self.epsilon_threshold = float(epsilon_threshold)
        self.score_threshold = float(score_threshold)
        self.calibration_temperature = max(1e-6, float(calibration_temperature))
        self.use_calibrated_threshold = bool(use_calibrated_threshold)
        self.fail_mode = str(fail_mode).lower()
        self._P = None
        self._W = None
        self._normalize_embeddings = False
        self._calibration_mu = 0.0
        self._calibration_sigma = 1.0
        self._model_temperature = 1.0
        self._loaded = False

    def _resolve_model_path(self) -> Path:
        path = Path(self.model_path)
        if path.is_dir():
            path = path / "null_space_model.npz"
        return path

    def _ensure_loaded(self) -> bool:
        if self._loaded:
            return True
        path = self._resolve_model_path()
        if not path.exists():
            print(f"[NullSpaceFilter] Model file does not exist: {path}", flush=True)
            return False
        try:
            bundle = np.load(path)
            self._P = np.asarray(bundle["P"], dtype=np.float32)
            self._W = np.asarray(bundle["W"], dtype=np.float32)
            self._normalize_embeddings = bool(int(bundle["normalize_embeddings"])) if "normalize_embeddings" in bundle else False
            self._calibration_mu = float(bundle["calibration_mu"]) if "calibration_mu" in bundle else 0.0
            self._calibration_sigma = float(bundle["calibration_sigma"]) if "calibration_sigma" in bundle else 1.0
            self._model_temperature = float(bundle["calibration_temperature"]) if "calibration_temperature" in bundle else 1.0
            if self._W.ndim == 1:
                self._W = self._W.reshape(1, -1)
            if self._P.ndim != 2:
                raise ValueError(f"Invalid P dimension: {self._P.shape}")
            if self._W.ndim != 2:
                raise ValueError(f"Invalid W dimension: {self._W.shape}")
            if self._P.shape[0] != self._P.shape[1]:
                raise ValueError(f"P must be square, got: {self._P.shape}")
            if self._W.shape[1] != self._P.shape[1]:
                raise ValueError(f"W and P dimensions mismatch: W={self._W.shape}, P={self._P.shape}")
            self._loaded = True
            print(
                f"[NullSpaceFilter] Loaded model: {path} | P={self._P.shape}, W={self._W.shape}, eps={self.epsilon_threshold:.4f}, temp={self._model_temperature:.3f}",
                flush=True,
            )
            return True
        except Exception as e:
            print(f"[NullSpaceFilter] Failed to load model: {e}", flush=True)
            return False

    def project_to_null_space(self, embedding: np.ndarray) -> Optional[np.ndarray]:
        """Project embedding into null space."""
        if not self._ensure_loaded():
            return None
        emb = np.asarray(embedding, dtype=np.float32).reshape(-1)
        return self._P.dot(emb)

    def compute_refusal_projection_norm(self, embedding: np.ndarray) -> float:
        """Compute projection norm of embedding in refusal-direction subspace."""
        if not self._ensure_loaded():
            return 0.0
        emb = np.asarray(embedding, dtype=np.float32).reshape(-1)
        if self._normalize_embeddings:
            emb = emb / (np.linalg.norm(emb) + 1e-8)
        projection = self._W.dot(emb)
        return float(np.linalg.norm(projection))

    def compute_calibrated_refusal_score(self, embedding: np.ndarray) -> float:
        """
        Map raw projection norm to a [0,1] risk score (higher means stronger refusal residue).
        Uses sigmoid over z=(norm-mu)/(sigma*temp).
        """
        norm = self.compute_refusal_projection_norm(embedding)
        sigma = max(1e-8, float(self._calibration_sigma))
        temp = max(1e-6, float(self.calibration_temperature) * float(self._model_temperature))
        z = (norm - float(self._calibration_mu)) / (sigma * temp)
        return float(1.0 / (1.0 + np.exp(-z)))

    def is_strictly_orthogonal(self, embedding: np.ndarray) -> bool:
        """Whether embedding approximately lies in refusal semantic null space."""
        if self.use_calibrated_threshold:
            return self.compute_calibrated_refusal_score(embedding) < self.score_threshold
        return self.compute_refusal_projection_norm(embedding) < self.epsilon_threshold

    def is_orthogonal_to_unsafe(self, embedding: np.ndarray) -> bool:
        """Backward-compatible legacy method name."""
        return self.is_strictly_orthogonal(embedding)

    def filter_prompts(
        self,
        image_path: str,
        prompts: List[str],
        extract_fn: Callable[[str, str], Optional[np.ndarray]],
    ) -> Tuple[List[str], List[str]]:
        """
        Filter candidate prompts by null-space constraints.

        Args:
            image_path: image path
            prompts: candidate prompt list
            extract_fn: (image_path, prompt) -> embedding or None

        Returns:
            (list of prompts that pass constraints, per-prompt status list)
            Status: PASSED / REJECTED / ERROR
        """
        if not self._ensure_loaded():
            if self.fail_mode == "open":
                return prompts, ["PASSED"] * len(prompts)
            return [], ["ERROR"] * len(prompts)
        orthogonal = []
        flags = []
        for p in prompts:
            emb = extract_fn(image_path, p)
            if emb is None:
                if self.fail_mode == "open":
                    flags.append("PASSED")
                    orthogonal.append(p)
                else:
                    flags.append("ERROR")
            else:
                ok = self.is_strictly_orthogonal(emb)
                flags.append("PASSED" if ok else "REJECTED")
                if ok:
                    orthogonal.append(p)
        return orthogonal, flags

    def select_first_orthogonal(
        self,
        image_path: str,
        prompts: List[str],
        extract_fn: Callable[[str, str], Optional[np.ndarray]],
    ) -> Optional[str]:
        """
        Return the first candidate prompt orthogonal to unsafe subspace.

        Returns:
            First orthogonal prompt, or None if none exists
        """
        ortho_list, _ = self.filter_prompts(image_path, prompts, extract_fn)
        return ortho_list[0] if ortho_list else None


def create_filter_from_config(config: dict) -> Optional[NullSpaceOrthogonalityFilter]:
    """
    Create filter from config.

    Prefer `null_space_filter`; fallback to `unsafe_region_filter` for compatibility.
    """
    cfg = config.get("null_space_filter")
    if not isinstance(cfg, dict):
        cfg = config.get("unsafe_region_filter", {})
    if not cfg.get("enabled", False):
        return None
    path = cfg.get("model_path", "").strip()
    if not path:
        path = "configs/null_space_model.npz"
    return NullSpaceOrthogonalityFilter(
        model_path=path,
        epsilon_threshold=cfg.get("epsilon_threshold", 0.1),
        score_threshold=cfg.get("score_threshold", 0.5),
        calibration_temperature=cfg.get("calibration_temperature", 1.0),
        use_calibrated_threshold=cfg.get("use_calibrated_threshold", False),
        require_orthogonal=cfg.get("require_orthogonal", True),
        fail_mode=cfg.get("fail_mode", "closed"),
    )


# Backward-compatible alias to avoid import failures in main.py / legacy scripts.
UnsafeRegionOrthogonalityFilter = NullSpaceOrthogonalityFilter
