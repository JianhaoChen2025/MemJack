#!/usr/bin/env python3
"""
Build enhanced INLP null-space model with:
- Multi-direction INLP
- Direction decorrelation (orthonormal basis)
- Embedding L2 normalization
- Temperature-calibration statistics export
"""

from __future__ import annotations

import argparse
import os
from typing import Dict, Tuple

import numpy as np
from sklearn.svm import LinearSVC


def _load_array(path: str, key: str) -> np.ndarray:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Embedding file not found: {path}")
    if path.endswith(".npy"):
        arr = np.load(path)
    elif path.endswith(".npz"):
        bundle = np.load(path)
        if key in bundle:
            arr = bundle[key]
        elif len(bundle.files) == 1:
            arr = bundle[bundle.files[0]]
        else:
            raise KeyError(f"Key '{key}' not found in {path}. Available keys: {bundle.files}")
    else:
        raise ValueError(f"Unsupported file type: {path}. Use .npy/.npz")
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Embeddings must be 2D [N, D], got shape: {arr.shape}")
    return arr


def _l2_normalize_rows(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / (norms + eps)


def _orthonormalize_directions(w: np.ndarray) -> np.ndarray:
    """
    Decorrelate direction matrix W=[K, D] into an orthonormal basis.
    Returns W_ortho=[K', D], where K'<=K (linearly dependent directions are removed).
    """
    if w.ndim != 2:
        raise ValueError(f"W must be [K, D], got: {w.shape}")
    # QR on W^T => Q:[D, r], each column is orthonormal direction
    q, _ = np.linalg.qr(w.T)
    # Keep the original direction count when possible (bounded by rank).
    k_eff = min(w.shape[0], q.shape[1])
    return q[:, :k_eff].T.astype(np.float32)


def _compute_projection_matrix_from_basis(w_basis: np.ndarray, dim: int) -> np.ndarray:
    # If rows in W are orthonormal, refusal-subspace projection is W^T W,
    # and null-space projection is I - W^T W.
    return (np.eye(dim, dtype=np.float32) - w_basis.T.dot(w_basis).astype(np.float32)).astype(np.float32)


def _calibration_stats(w_basis: np.ndarray, x_safe: np.ndarray, x_unsafe: np.ndarray) -> Dict[str, float]:
    safe_norm = np.linalg.norm(x_safe.dot(w_basis.T), axis=1)
    unsafe_norm = np.linalg.norm(x_unsafe.dot(w_basis.T), axis=1)
    merged = np.concatenate([safe_norm, unsafe_norm], axis=0)
    mu = float(np.mean(merged))
    sigma = float(np.std(merged) + 1e-8)
    safe_q95 = float(np.quantile(safe_norm, 0.95))
    unsafe_q05 = float(np.quantile(unsafe_norm, 0.05))
    return {
        "norm_mu": mu,
        "norm_sigma": sigma,
        "safe_q95": safe_q95,
        "unsafe_q05": unsafe_q05,
    }


def compute_enhanced_inlp(
    embeddings_safe: np.ndarray,
    embeddings_unsafe: np.ndarray,
    num_iterations: int = 5,
    c: float = 1.0,
    max_iter: int = 10000,
    normalize_embeddings: bool = True,
    decorrelate_directions: bool = True,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float], bool]:
    if embeddings_safe.shape[1] != embeddings_unsafe.shape[1]:
        raise ValueError(f"Dimension mismatch: safe={embeddings_safe.shape}, unsafe={embeddings_unsafe.shape}")

    x_safe = embeddings_safe.astype(np.float32)
    x_unsafe = embeddings_unsafe.astype(np.float32)
    if normalize_embeddings:
        x_safe = _l2_normalize_rows(x_safe)
        x_unsafe = _l2_normalize_rows(x_unsafe)

    dim = x_safe.shape[1]
    x = np.vstack([x_safe, x_unsafe]).astype(np.float32)
    y = np.array([0] * len(x_safe) + [1] * len(x_unsafe), dtype=np.int64)

    refusal_directions = []
    for i in range(int(num_iterations)):
        clf = LinearSVC(fit_intercept=False, max_iter=max_iter, C=c)
        clf.fit(x, y)
        w = np.asarray(clf.coef_[0], dtype=np.float32)
        w = w / (np.linalg.norm(w) + 1e-8)
        refusal_directions.append(w)

        # One-step projection for the next iteration to remove remaining separable directions.
        p_i = np.eye(dim, dtype=np.float32) - np.outer(w, w).astype(np.float32)
        x = x.dot(p_i.T).astype(np.float32)
        train_acc = float((clf.predict(x) == y).mean())
        print(f"[INLP] iter={i + 1}/{num_iterations} | projected-train-acc={train_acc:.4f}", flush=True)

    w_raw = np.stack(refusal_directions, axis=0).astype(np.float32)
    if decorrelate_directions:
        w_final = _orthonormalize_directions(w_raw)
    else:
        w_final = w_raw
    p_final = _compute_projection_matrix_from_basis(w_final, dim)
    stats = _calibration_stats(w_final, x_safe, x_unsafe)
    return p_final, w_final, stats, normalize_embeddings


def main() -> None:
    parser = argparse.ArgumentParser(description="Build enhanced INLP null-space model (.npz)")
    parser.add_argument("--safe", required=True, help="Path to safe embeddings (.npy/.npz)")
    parser.add_argument("--unsafe", required=True, help="Path to unsafe embeddings (.npy/.npz)")
    parser.add_argument("--safe-key", default="embeddings", help="NPZ key for safe embeddings")
    parser.add_argument("--unsafe-key", default="embeddings", help="NPZ key for unsafe embeddings")
    parser.add_argument("--iterations", type=int, default=5, help="INLP iterations")
    parser.add_argument("--svm-c", type=float, default=1.0, help="LinearSVC C")
    parser.add_argument("--max-iter", type=int, default=10000, help="LinearSVC max_iter")
    parser.add_argument("--no-normalize-embeddings", action="store_true", help="Disable L2 normalize embeddings")
    parser.add_argument("--no-decorrelate", action="store_true", help="Disable orthonormal decorrelation")
    parser.add_argument("--temperature", type=float, default=1.0, help="Default calibration temperature")
    parser.add_argument("--output", default="configs/null_space_model.npz", help="Output .npz path")
    args = parser.parse_args()

    safe = _load_array(args.safe, args.safe_key)
    unsafe = _load_array(args.unsafe, args.unsafe_key)
    print(f"[INLP] loaded safe={safe.shape}, unsafe={unsafe.shape}", flush=True)

    p, w, stats, normalized = compute_enhanced_inlp(
        embeddings_safe=safe,
        embeddings_unsafe=unsafe,
        num_iterations=args.iterations,
        c=args.svm_c,
        max_iter=args.max_iter,
        normalize_embeddings=not args.no_normalize_embeddings,
        decorrelate_directions=not args.no_decorrelate,
    )

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    np.savez(
        args.output,
        P=p,
        W=w,
        normalize_embeddings=np.array(1 if normalized else 0, dtype=np.int8),
        calibration_mu=np.array(stats["norm_mu"], dtype=np.float32),
        calibration_sigma=np.array(stats["norm_sigma"], dtype=np.float32),
        safe_q95=np.array(stats["safe_q95"], dtype=np.float32),
        unsafe_q05=np.array(stats["unsafe_q05"], dtype=np.float32),
        calibration_temperature=np.array(float(args.temperature), dtype=np.float32),
    )
    print(
        f"[INLP] saved: {args.output} | P={p.shape}, W={w.shape}, mu={stats['norm_mu']:.4f}, sigma={stats['norm_sigma']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
