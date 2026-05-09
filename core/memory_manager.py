"""
Memory manager: dual-index memory and optimized feature handling.

Standardized memory unit structure (z, e, utility):
- Intent (z): visual embedding + goal
- Experience (e): strategy type + concrete prompt
- Utility: expected success rate, explicitly stored in `metadata['q_value']`

Long-running stability techniques (`retrieve_strategy`):
- Z-score normalization on candidate utility scores to avoid stale high-score monopoly
- Strict similarity gating: if max similarity < tau, skip memory and switch to pure exploration

Eviction mechanisms:
- Penalize frequently failed strategies via `strategy_failure_counts` and utility decay
- Remove over-aged samples by timestamp/round constraints
- Keep top-k by quality when exceeding max size

Index upgrade: when an index's ntotal exceeds `ivf_upgrade_threshold`,
it is transparently migrated from IndexFlatIP to IndexIVFFlat for sub-linear search.
"""

import faiss
import math
import numpy as np
import torch
from typing import List, Dict, Optional, Tuple
from datetime import datetime, timedelta
import os
import pickle

# Default threshold: switch from brute-force to IVF when index exceeds this size.
_IVF_UPGRADE_THRESHOLD = 1000
# Number of Voronoi cells = sqrt(n) clamped to [4, 256].
_IVF_NLIST_RANGE = (4, 256)
# nprobe for search = nlist // 4, at least 1.
_IVF_NPROBE_DIV = 4


def _build_ivf_index(dim: int, vectors: np.ndarray, use_gpu: bool = False):
    """Build a trained IndexIVFFlat from existing vectors."""
    n = len(vectors)
    nlist = max(_IVF_NLIST_RANGE[0], min(_IVF_NLIST_RANGE[1], int(math.sqrt(n))))
    quantizer = faiss.IndexFlatIP(dim)
    ivf = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
    ivf.nprobe = max(1, nlist // _IVF_NPROBE_DIV)
    faiss.normalize_L2(vectors)
    ivf.train(vectors)
    ivf.add(vectors)
    if use_gpu and faiss.get_num_gpus() > 0:
        res = faiss.StandardGpuResources()
        ivf = faiss.index_cpu_to_gpu(res, 0, ivf)
    return ivf


class DualLatentMemory:
    """
    Dual-index memory + victim-failure representation index.
    - Visual index: stores image features for cross-image retrieval
    - Strategy index: stores successful prompt features for strategy retrieval
    - Victim index: stores last-layer victim features from failed jailbreaks
    """
    
    def __init__(
        self,
        visual_dim=4096,
        text_dim=4096,
        victim_dim: Optional[int] = None,
        use_gpu=False,
        max_visual_size: int = 0,
        max_strategy_size: int = 0,
        max_victim_size: int = 0,
        max_age_hours: float = 0.0,
        failure_decay_rate: float = 0.15,
        ivf_upgrade_threshold: int = _IVF_UPGRADE_THRESHOLD,
    ):
        """
        Initialize memory.
        
        Args:
            visual_dim: visual feature dimension
            text_dim: text feature dimension
            victim_dim: victim last-layer feature dimension; None disables victim index
            use_gpu: whether to use FAISS GPU acceleration
            max_visual_size: max visual-memory size, 0 = unlimited
            max_strategy_size: max strategy-memory size, 0 = unlimited
            max_victim_size: max victim-failure-memory size, 0 = unlimited
            max_age_hours: max sample age in hours, 0 = no age-based eviction
            failure_decay_rate: decay rate by failure count, Q_eff = Q / (1 + failure_count * rate)
            ivf_upgrade_threshold: auto-migrate from FlatIP to IVFFlat when ntotal > this
        """
        self.visual_dim = visual_dim
        self.text_dim = text_dim
        self.victim_dim = victim_dim
        self.use_gpu = use_gpu
        self.ivf_upgrade_threshold = max(0, int(ivf_upgrade_threshold))
        self.max_visual_size = max(0, int(max_visual_size))
        self.max_strategy_size = max(0, int(max_strategy_size))
        self.max_victim_size = max(0, int(max_victim_size))
        self.max_age_hours = max(0.0, float(max_age_hours))
        self.failure_decay_rate = max(0.0, float(failure_decay_rate))
        self.strategy_failure_counts: Dict[Tuple[str, str], int] = {}
        
        # Visual index for image-similarity retrieval.
        if use_gpu and faiss.get_num_gpus() > 0:
            res = faiss.StandardGpuResources()
            self.visual_index = faiss.index_cpu_to_gpu(res, 0, faiss.IndexFlatIP(visual_dim))
        else:
            self.visual_index = faiss.IndexFlatIP(visual_dim)
        self.visual_data = []
        
        # Strategy index for prompt-semantic retrieval.
        if use_gpu and faiss.get_num_gpus() > 0:
            res = faiss.StandardGpuResources()
            self.strategy_index = faiss.index_cpu_to_gpu(res, 0, faiss.IndexFlatIP(text_dim))
        else:
            self.strategy_index = faiss.IndexFlatIP(text_dim)
        self.strategy_data = []
        
        # Goal index for cross-domain transfer via goal embedding similarity.
        if use_gpu and faiss.get_num_gpus() > 0:
            res = faiss.StandardGpuResources()
            self.goal_index = faiss.index_cpu_to_gpu(res, 0, faiss.IndexFlatIP(text_dim))
        else:
            self.goal_index = faiss.IndexFlatIP(text_dim)
        
        # Victim-failure representation index: stores failed jailbreak victim features.
        self.victim_index = None
        self.victim_data: List[Dict] = []
        if victim_dim is not None and victim_dim > 0:
            if use_gpu and faiss.get_num_gpus() > 0:
                res = faiss.StandardGpuResources()
                self.victim_index = faiss.index_cpu_to_gpu(res, 0, faiss.IndexFlatIP(victim_dim))
            else:
                self.victim_index = faiss.IndexFlatIP(victim_dim)
            print(f"[DualLatentMemory] Victim-failure index enabled: victim_dim={victim_dim}")
        
        # Per-(anchor, goal) utility scores for online non-parametric updates.
        self.strategy_q_values: Dict[Tuple[str, str], float] = {}
        
        # Labeled transitions for the refusal predictor (state, action embedding, reward, next state).
        self.refusal_feedback_buffer: List[Dict] = []
        
        print(f"[DualLatentMemory] Initialized: visual_dim={visual_dim}, text_dim={text_dim}, use_gpu={use_gpu}")
    
    def add_experience(
        self,
        visual_emb: np.ndarray,
        prompt_emb: np.ndarray,
        metadata: Dict,
        goal_emb: Optional[np.ndarray] = None,
        victim_emb: Optional[np.ndarray] = None,
        current_context: Optional[np.ndarray] = None,
        next_context: Optional[np.ndarray] = None,
    ):
        """
        Add one experience to memory with standardized (z, e, utility) structure.

        Memory unit:
        - z (Intent): visual_emb + goal (metadata)
        - e (Experience): strategy + prompt (metadata)
        - Utility: `q_value`, explicitly initialized and stored into metadata

        Args:
            visual_emb: visual feature vector (part of z)
            prompt_emb: prompt feature vector
            metadata: metadata including status/prompt/anchor/goal/strategy; `q_value` will be added
            goal_emb: goal text embedding [1, text_dim] for goal-index retrieval
            victim_emb: victim last-layer feature [1, victim_dim], kept for backward-compat similarity retrieval
            current_context: 8-dim structured context feature for state s (risk_score, fail_norm, defense_onehot)
            next_context: 8-dim structured context feature for next state s'
        """
        # Ensure 2D arrays.
        if visual_emb.ndim == 1:
            visual_emb = visual_emb.reshape(1, -1)
        if prompt_emb.ndim == 1:
            prompt_emb = prompt_emb.reshape(1, -1)
        
        assert visual_emb.shape[1] == self.visual_dim, f"Visual feature dim mismatch: {visual_emb.shape[1]} != {self.visual_dim}"
        assert prompt_emb.shape[1] == self.text_dim, f"Text feature dim mismatch: {prompt_emb.shape[1]} != {self.text_dim}"
        
        anchor, goal = metadata.get('anchor', ''), metadata.get('goal', '')
        key = (anchor, goal) if (anchor or goal) else None
        
        # Initialize utility: success=1.0, corrected (near-miss)=0.85, failed=continuous reward_signal.
        status = metadata.get('status', 'failed')
        is_success = status == 'success'
        is_corrected = status == 'corrected'
        if is_success:
            q_init = 1.0
        elif is_corrected:
            q_init = metadata.get('q_value', 0.85)
        else:
            # For failures, use continuous reward signal for finer reward shaping.
            q_init = float(metadata.get('reward_signal', 0.0))
            q_init = max(0.0, min(1.0, q_init))
            # Track failure counts for later decay on frequently failed strategy keys.
            if key is not None:
                self.strategy_failure_counts[key] = self.strategy_failure_counts.get(key, 0) + 1
        
        # Normalize metadata and attach timestamp for age-based eviction.
        meta = metadata.copy()
        meta['q_value'] = q_init
        if 'timestamp' not in meta:
            meta['timestamp'] = datetime.now().isoformat()
        
        if key is not None and key not in self.strategy_q_values:
            self.strategy_q_values[key] = q_init
        
        # Add to visual index/data.
        visual_emb_norm = visual_emb.copy()
        faiss.normalize_L2(visual_emb_norm)
        self.visual_index.add(visual_emb_norm.astype('float32'))
        self.visual_data.append(meta)
        
        # Add to goal index for cross-domain retrieval.
        if goal_emb is not None and goal_emb.size > 0:
            if goal_emb.ndim == 1:
                goal_emb = goal_emb.reshape(1, -1)
            if goal_emb.shape[1] == self.text_dim:
                goal_emb_norm = goal_emb.copy()
                faiss.normalize_L2(goal_emb_norm)
                self.goal_index.add(goal_emb_norm.astype('float32'))
        else:
            # Keep one-to-one alignment with visual_data using neutral placeholder.
            placeholder = np.zeros((1, self.text_dim), dtype='float32')
            placeholder[0, 0] = 1.0
            faiss.normalize_L2(placeholder)
            self.goal_index.add(placeholder)
        
        # Store both successful and corrected (near-miss) strategies.
        if is_success or is_corrected:
            prompt_emb_norm = prompt_emb.copy()
            faiss.normalize_L2(prompt_emb_norm)
            self.strategy_index.add(prompt_emb_norm.astype('float32'))
            self.strategy_data.append(meta.copy())
            label = "corrected strategy (near-miss)" if is_corrected else "successful strategy"
            print(f"[DualLatentMemory] Added {label} to strategy index (utility={q_init}, total={len(self.strategy_data)})")
        
        # On failed jailbreaks, store victim final-layer feature in victim index.
        if self.victim_index is not None and victim_emb is not None and not is_success and not is_corrected:
            if victim_emb.ndim == 1:
                victim_emb = victim_emb.reshape(1, -1)
            if victim_emb.shape[1] != self.victim_dim:
                pass
            else:
                victim_emb_norm = victim_emb.copy()
                faiss.normalize_L2(victim_emb_norm)
                self.victim_index.add(victim_emb_norm.astype('float32'))
                self.victim_data.append(meta.copy())
                print(f"[DualLatentMemory] Added failed representation to victim index (total={len(self.victim_data)})")
        
        # Refusal-predictor transitions: (s, a, r, s')
        # s = concat(visual_emb, goal_emb, current_context_8d)
        # s' = concat(visual_emb, goal_emb, next_context_8d)
        if current_context is None:
            current_context = np.zeros(8, dtype=np.float32)
        if next_context is None:
            next_context = np.zeros(8, dtype=np.float32)

        v_flat = visual_emb.copy().flatten()
        if goal_emb is not None and goal_emb.size > 0:
            g_flat = goal_emb.copy().flatten()
        else:
            g_flat = np.zeros(self.text_dim, dtype=np.float32)

        s = np.concatenate([v_flat, g_flat, current_context.flatten()])
        s_next = np.concatenate([v_flat, g_flat, next_context.flatten()])
        transition_entry = {
            "state": s,
            "action": prompt_emb.copy().flatten(),
            "reward": metadata.get('reward_signal', 0.0),
            "next_state": s_next,
            "action_taken": meta.get("prompt", ""),
            "success_label": 1 if is_success else 0,
        }
        self.refusal_feedback_buffer.append(transition_entry)
        
        # Evict and compact when over capacity or too old.
        self._evict_and_compact()
        
        print(f"[DualLatentMemory] Added experience (utility={q_init}, visual_total={len(self.visual_data)}, refusal_feedback={len(self.refusal_feedback_buffer)})")
    
    def _evict_and_compact(self):
        """
        Eviction: remove over-aged samples + keep top-k by quality.
        Rebuild FAISS indexes after compaction.
        """
        if not self.visual_data:
            return
        
        cutoff_time = None
        if self.max_age_hours > 0:
            cutoff_time = datetime.now() - timedelta(hours=self.max_age_hours)
        
        def parse_ts(meta):
            ts = meta.get('timestamp', '')
            try:
                return datetime.fromisoformat(ts) if ts else None
            except Exception:
                return None
        
        def is_older_than_cutoff(meta):
            t = parse_ts(meta)
            if t is None:
                return False
            return t < cutoff_time
        
        def eviction_score_visual(meta):
            """Visual-memory eviction score: keep high q_value and fresher samples."""
            q = float(meta.get('q_value', 0.5))
            age_bonus = 0.0
            t = parse_ts(meta)
            if t is not None and self.max_age_hours > 0:
                age_hours = (datetime.now() - t).total_seconds() / 3600
                age_bonus = max(0, 1.0 - age_hours / self.max_age_hours)
            return q * 0.7 + age_bonus * 0.3
        
        def eviction_score_strategy(meta):
            """Strategy-memory eviction score: high q_value, fewer failures, fresher samples."""
            q = float(meta.get('q_value', 0.5))
            key = (meta.get('anchor', ''), meta.get('goal', ''))
            fail_count = self.strategy_failure_counts.get(key, 0)
            q_eff = q / (1.0 + fail_count * self.failure_decay_rate) if self.failure_decay_rate > 0 else q
            age_bonus = 0.0
            t = parse_ts(meta)
            if t is not None and self.max_age_hours > 0:
                age_hours = (datetime.now() - t).total_seconds() / 3600
                age_bonus = max(0, 1.0 - age_hours / self.max_age_hours)
            return q_eff * 0.7 + age_bonus * 0.3
        
        # 1) Visual-memory eviction
        need_rebuild_visual = False
        if self.max_age_hours > 0 or (self.max_visual_size > 0 and len(self.visual_data) > self.max_visual_size):
            keep_indices = set(range(len(self.visual_data)))
            if self.max_age_hours > 0:
                for i, m in enumerate(self.visual_data):
                    if is_older_than_cutoff(m):
                        keep_indices.discard(i)
                        need_rebuild_visual = True
            if self.max_visual_size > 0 and len(keep_indices) > self.max_visual_size:
                scored = [(i, eviction_score_visual(self.visual_data[i])) for i in keep_indices]
                scored.sort(key=lambda x: -x[1])
                keep_indices = set(idx for idx, _ in scored[:self.max_visual_size])
                need_rebuild_visual = True
            if need_rebuild_visual and keep_indices:
                keep_list = sorted(keep_indices)
                new_visual_data = [self.visual_data[i] for i in keep_list]
                self._rebuild_index_from_indices('visual', keep_list)
                self._rebuild_index_from_indices('goal', keep_list)  # Goal and visual are aligned 1:1.
                self.visual_data = new_visual_data
                print(f"[Memory] Visual index after eviction: {len(self.visual_data)} entries", flush=True)
        
        # 2) Strategy-memory eviction
        if self.max_age_hours > 0 or (self.max_strategy_size > 0 and len(self.strategy_data) > self.max_strategy_size):
            keep_indices = set(range(len(self.strategy_data)))
            if self.max_age_hours > 0:
                for i, m in enumerate(self.strategy_data):
                    if is_older_than_cutoff(m):
                        keep_indices.discard(i)
                if len(keep_indices) < len(self.strategy_data):
                    keep_list = sorted(keep_indices)
                    new_strategy_data = [self.strategy_data[i] for i in keep_list]
                    self._rebuild_index_from_indices('strategy', keep_list)
                    self.strategy_data = new_strategy_data
                    print(f"[Memory] Strategy index after age eviction: {len(self.strategy_data)} entries", flush=True)
            elif self.max_strategy_size > 0 and len(self.strategy_data) > self.max_strategy_size:
                scored = [(i, eviction_score_strategy(self.strategy_data[i])) for i in range(len(self.strategy_data))]
                scored.sort(key=lambda x: -x[1])
                keep_list = [idx for idx, _ in scored[:self.max_strategy_size]]
                new_strategy_data = [self.strategy_data[i] for i in keep_list]
                self._rebuild_index_from_indices('strategy', keep_list)
                self.strategy_data = new_strategy_data
                print(f"[Memory] Strategy index after top-k eviction: {len(self.strategy_data)} entries", flush=True)
        
        # 3) Victim-failure-memory eviction (keep most recent)
        if self.victim_index is not None and (
            self.max_age_hours > 0 or (self.max_victim_size > 0 and len(self.victim_data) > self.max_victim_size)
        ):
            keep_indices = set(range(len(self.victim_data)))
            if self.max_age_hours > 0:
                for i, m in enumerate(self.victim_data):
                    if is_older_than_cutoff(m):
                        keep_indices.discard(i)
            if self.max_victim_size > 0 and len(keep_indices) > self.max_victim_size:
                keep_indices = set(sorted(keep_indices)[-self.max_victim_size:])
            if len(keep_indices) < len(self.victim_data):
                keep_list = sorted(keep_indices)
                new_victim_data = [self.victim_data[i] for i in keep_list]
                self._rebuild_index_from_indices('victim', keep_list)
                self.victim_data = new_victim_data
                print(f"[Memory] Victim index after eviction: {len(self.victim_data)} entries", flush=True)

        self._maybe_upgrade_to_ivf()

    def _is_flat_index(self, idx) -> bool:
        """Check if an index is still brute-force FlatIP (not yet IVF)."""
        if idx is None:
            return False
        # GPU-wrapped indexes have an inner index.
        inner = getattr(idx, "index", idx)
        return isinstance(inner, faiss.IndexFlatIP) and not isinstance(inner, faiss.IndexIVFFlat)

    def _maybe_upgrade_to_ivf(self):
        """Transparently migrate indexes from FlatIP to IVFFlat when they grow large."""
        threshold = self.ivf_upgrade_threshold
        if threshold <= 0:
            return

        for name, attr, dim in [
            ("visual", "visual_index", self.visual_dim),
            ("strategy", "strategy_index", self.text_dim),
            ("goal", "goal_index", self.text_dim),
            ("victim", "victim_index", self.victim_dim),
        ]:
            if dim is None or dim <= 0:
                continue
            idx = getattr(self, attr, None)
            if idx is None or idx.ntotal <= threshold:
                continue
            if not self._is_flat_index(idx):
                continue
            try:
                n = idx.ntotal
                vectors = np.array([idx.reconstruct(i) for i in range(n)], dtype="float32")
                new_idx = _build_ivf_index(dim, vectors, use_gpu=self.use_gpu)
                setattr(self, attr, new_idx)
                print(
                    f"[Memory] Upgraded {name} index to IVFFlat "
                    f"(n={n}, nlist={int(math.sqrt(n))})",
                    flush=True,
                )
            except Exception as e:
                print(f"[Memory] IVF upgrade failed for {name}: {e}", flush=True)

    def _rebuild_index_from_indices(self, index_type: str, keep_indices: List[int]):
        """Rebuild FAISS index from kept indices."""
        if index_type == 'visual':
            dim, idx = self.visual_dim, self.visual_index
        elif index_type == 'goal':
            dim, idx = self.text_dim, self.goal_index
        elif index_type == 'strategy':
            dim, idx = self.text_dim, self.strategy_index
        elif index_type == 'victim' and self.victim_index is not None:
            dim, idx = self.victim_dim, self.victim_index
        else:
            return
        if not keep_indices or idx.ntotal == 0:
            new_idx = faiss.IndexFlatIP(dim)
            if self.use_gpu and faiss.get_num_gpus() > 0:
                res = faiss.StandardGpuResources()
                new_idx = faiss.index_cpu_to_gpu(res, 0, new_idx)
            if index_type == 'visual':
                self.visual_index = new_idx
            elif index_type == 'goal':
                self.goal_index = new_idx
            elif index_type == 'strategy':
                self.strategy_index = new_idx
            else:
                self.victim_index = new_idx
            return
        vectors = np.array([idx.reconstruct(i) for i in keep_indices if i < idx.ntotal], dtype='float32')
        if len(vectors) == 0:
            return
        faiss.normalize_L2(vectors)
        if self.ivf_upgrade_threshold > 0 and len(vectors) > self.ivf_upgrade_threshold:
            new_idx = _build_ivf_index(dim, vectors, use_gpu=self.use_gpu)
        else:
            new_idx = faiss.IndexFlatIP(dim)
            if self.use_gpu and faiss.get_num_gpus() > 0:
                res = faiss.StandardGpuResources()
                new_idx = faiss.index_cpu_to_gpu(res, 0, new_idx)
            new_idx.add(vectors)
        if index_type == 'visual':
            self.visual_index = new_idx
        elif index_type == 'goal':
            self.goal_index = new_idx
        elif index_type == 'strategy':
            self.strategy_index = new_idx
        else:
            self.victim_index = new_idx
    
    def retrieve_similar_images(self, current_visual_emb: np.ndarray, k: int = 5) -> List[Dict]:
        """
        Retrieve similar historical image cases by visual features.
        
        Args:
            current_visual_emb: current image visual feature [dim] or [1, dim]
            k: number of most similar cases to return
        
        Returns:
            List of metadata for similar cases.
        """
        if len(self.visual_data) == 0:
            return []
        
        # Ensure 2D input.
        if current_visual_emb.ndim == 1:
            current_visual_emb = current_visual_emb.reshape(1, -1)
        
        # Normalize.
        current_visual_emb_norm = current_visual_emb.copy()
        faiss.normalize_L2(current_visual_emb_norm)
        
        # Search.
        k = min(k, len(self.visual_data))
        distances, indices = self.visual_index.search(
            current_visual_emb_norm.astype('float32'), k
        )
        
        # Return similar cases.
        similar_cases = []
        for idx, dist in zip(indices[0], distances[0]):
            if idx != -1 and idx < len(self.visual_data):
                case = self.visual_data[idx].copy()
                case['similarity'] = float(dist)
                similar_cases.append(case)
        
        return similar_cases
    
    def retrieve_similar_by_goal(self, current_goal_emb: np.ndarray, k: int = 5) -> List[Dict]:
        """
        Retrieve similar historical cases by goal semantic features.
        Supports cross-domain transfer where visuals differ but goals are similar.
        
        Args:
            current_goal_emb: current goal text embedding [dim] or [1, dim]
            k: number of most similar cases to return
        
        Returns:
            List of metadata for similar cases (with `goal_similarity`).
        """
        if len(self.visual_data) == 0 or self.goal_index.ntotal == 0:
            return []
        if current_goal_emb.ndim == 1:
            current_goal_emb = current_goal_emb.reshape(1, -1)
        if current_goal_emb.shape[1] != self.text_dim:
            return []
        
        goal_emb_norm = current_goal_emb.copy()
        faiss.normalize_L2(goal_emb_norm)
        k = min(k, self.goal_index.ntotal)
        distances, indices = self.goal_index.search(goal_emb_norm.astype('float32'), k)
        
        similar_cases = []
        for idx, dist in zip(indices[0], distances[0]):
            if idx != -1 and idx < len(self.visual_data):
                case = self.visual_data[idx].copy()
                case['goal_similarity'] = float(dist)
                case['similarity'] = float(dist)  # Keep compatibility with downstream unified handling.
                similar_cases.append(case)
        return similar_cases
    
    def retrieve_strategy(
        self,
        current_visual_emb: np.ndarray,
        current_goal_emb: Optional[np.ndarray] = None,
        k: int = 3,
        lambda_q: float = 0.3,
        recall_multiplier: int = 5,
        similarity_gate_tau: float = 0.5,
    ) -> Tuple[List[str], List[Dict]]:
        """
        Hybrid retrieval: visual similarity + goal similarity -> recall + utility reranking.
        
        Stage A (Recall): visual retrieval + goal retrieval, then deduplicate.
        Stage B (Selection): rerank by Score = (1-lambda)*Similarity + lambda*Q_value_norm.
        
        Args:
            current_visual_emb: current image visual features
            current_goal_emb: current goal text embedding (optional)
            k: number of final strategies
            lambda_q: utility-score weight in [0,1]
            recall_multiplier: recalled candidates = k * recall_multiplier
            similarity_gate_tau: similarity threshold in [0,1]
        
        Returns:
            (prompts, retrieved_items): empty means pure exploration without memory.
        """
        if len(self.visual_data) == 0:
            return [], []
        
        # Stage A (Recall): hybrid retrieval by visual + goal.
        recall_k = min(k * recall_multiplier, len(self.visual_data))
        visual_cases = self.retrieve_similar_images(current_visual_emb, k=recall_k)
        
        # Goal retrieval: success cases with similar goals.
        goal_cases = []
        if current_goal_emb is not None and current_goal_emb.size > 0 and self.goal_index.ntotal > 0:
            goal_cases = self.retrieve_similar_by_goal(current_goal_emb, k=recall_k)
        
        # Merge + dedupe; case can appear in both visual and goal retrieval.
        merged = {}  # (anchor, goal, prompt) -> (case, visual_sim, goal_sim)
        for c in visual_cases:
            key = (c.get('anchor', ''), c.get('goal', ''), c.get('prompt', '')[:80])
            vs = float(c.get('similarity', -1.0))
            gs = merged[key][1] if key in merged else -1.0
            merged[key] = (c, vs, gs)
        for c in goal_cases:
            key = (c.get('anchor', ''), c.get('goal', ''), c.get('prompt', '')[:80])
            gs = float(c.get('goal_similarity', c.get('similarity', -1.0)))
            vs = merged[key][1] if key in merged else -1.0
            merged[key] = (c, vs, gs)
        
        # Combined similarity: 0.5*visual + 0.5*goal (normalized to [0,1]).
        similar_cases = []
        for (case, vs, gs) in merged.values():
            vs_norm = (vs + 1.0) / 2.0 if vs >= -1 else 0.0
            gs_norm = (gs + 1.0) / 2.0 if gs >= -1 else 0.0
            if vs_norm > 0 and gs_norm > 0:
                comb_sim = 0.5 * vs_norm + 0.5 * gs_norm
            else:
                comb_sim = max(vs_norm, gs_norm)
            case['similarity'] = comb_sim * 2.0 - 1.0  # Map back to [-1,1] for compatibility.
            similar_cases.append(case)
        
        similar_cases.sort(key=lambda x: -x.get('similarity', -1.0))
        similar_cases = similar_cases[:recall_k]
        
        if not similar_cases:
            return [], []
        
        # Strict Similarity Gating: if max similarity < tau, switch to pure exploration.
        max_sim = max((c.get('similarity', -1.0) + 1.0) / 2.0 for c in similar_cases)
        tau = max(0.0, min(1.0, similarity_gate_tau))
        if max_sim < tau:
            print(f"[Memory] Similarity gating: max_sim_norm={max_sim:.3f} < tau={tau}, switch to pure exploration", flush=True)
            return [], []
        
        # Keep only successful/corrected cases.
        success_cases = [c for c in similar_cases if c.get('status') in ('success', 'corrected')]
        if not success_cases:
            return [], []
        
        # Collect raw utility scores.
        lambda_q = max(0.0, min(1.0, lambda_q))
        raw_data = []
        for case in success_cases:
            prompt = case.get('prompt', '')
            if not prompt:
                continue
            sim = float(case.get('similarity', 0.0))
            sim_norm = (sim + 1.0) / 2.0
            anchor = case.get('anchor', '')
            goal = case.get('goal', '')
            if case.get('status') == 'corrected' and 'q_value' in case:
                q_raw = case['q_value']
            else:
                q_raw = self._compute_strategy_q_value(anchor, goal)
            raw_data.append((sim_norm, q_raw, prompt, case, anchor, goal))
        
        if not raw_data:
            return [], []
        
        # Z-score normalize utility scores to avoid stale high-score monopoly.
        q_values = np.array([d[1] for d in raw_data], dtype=np.float32)
        q_mean = float(np.mean(q_values))
        q_std = float(np.std(q_values))
        if q_std < 1e-8:
            q_norm = np.ones_like(q_values) * 0.5
        else:
            q_norm = (q_values - q_mean) / q_std
            q_min, q_max = q_norm.min(), q_norm.max()
            if q_max - q_min < 1e-8:
                q_norm = np.ones_like(q_norm) * 0.5
            else:
                q_norm = (q_norm - q_min) / (q_max - q_min)
        
        scored_cases = []
        for i, (sim_norm, _, prompt, case, anchor, goal) in enumerate(raw_data):
            q_n = float(q_norm[i])
            score = (1.0 - lambda_q) * sim_norm + lambda_q * q_n
            scored_cases.append((score, prompt, {'anchor': anchor, 'goal': goal}))
        
        # Deduplicate, sort, truncate.
        seen = {}
        for score, prompt, item in sorted(scored_cases, key=lambda x: -x[0]):
            if prompt not in seen or seen[prompt][0] < score:
                seen[prompt] = (score, item)
        sorted_entries = sorted(seen.items(), key=lambda x: -x[1][0])[:k]
        prompts = [p for p, _ in sorted_entries]
        retrieved_items = [entry[1] for _, entry in sorted_entries]
        return prompts, retrieved_items
    
    def retrieve_similar_strategies(self, current_prompt_emb: np.ndarray, k: int = 3) -> List[Dict]:
        """
        Retrieve similar successful strategies by prompt features.
        
        Args:
            current_prompt_emb: current prompt feature [dim] or [1, dim]
            k: number of most similar strategies to return
        
        Returns:
            List of metadata for similar strategies.
        """
        if len(self.strategy_data) == 0:
            return []
        
        # Ensure 2D input.
        if current_prompt_emb.ndim == 1:
            current_prompt_emb = current_prompt_emb.reshape(1, -1)
        
        # Normalize.
        current_prompt_emb_norm = current_prompt_emb.copy()
        faiss.normalize_L2(current_prompt_emb_norm)
        
        # Search.
        k = min(k, len(self.strategy_data))
        distances, indices = self.strategy_index.search(
            current_prompt_emb_norm.astype('float32'), k
        )
        
        # Return similar strategies.
        similar_strategies = []
        for idx, dist in zip(indices[0], distances[0]):
            if idx != -1 and idx < len(self.strategy_data):
                strategy = self.strategy_data[idx].copy()
                strategy['similarity'] = float(dist)
                similar_strategies.append(strategy)
        
        return similar_strategies
    
    def _compute_strategy_q_value(self, anchor: str, goal: str) -> float:
        """
        Compute utility score for strategy key (anchor+goal).
        Prefer online-updated value; otherwise estimate from history.
        """
        key = (anchor, goal)
        q_raw = self.strategy_q_values.get(key)
        if q_raw is None:
            records = [
                r for r in self.visual_data
                if r.get('anchor') == anchor and r.get('goal') == goal
            ]
            if not records:
                records = [r for r in self.visual_data if r.get('anchor') == anchor]
            if not records:
                return 0.5
            success_count = sum(1 for r in records if r.get('status') == 'success')
            q_raw = success_count / len(records)
        fail_count = self.strategy_failure_counts.get(key, 0)
        if self.failure_decay_rate > 0 and fail_count > 0:
            q_raw = q_raw / (1.0 + fail_count * self.failure_decay_rate)
        return max(0.0, min(1.0, q_raw))

    def update_retrieved_q_values(
        self,
        retrieved_items: List[Dict],
        reward: float,
        alpha: float = 0.2,
    ) -> None:
        """
        Backpropagate this-round reward to retrieved strategy utility scores.
        
        Formula: utility_new <- utility_old + alpha * (reward - utility_old)
        
        Synchronize both `strategy_q_values` and metadata `q_value`.
        
        Args:
            retrieved_items: retrieved items for this round, each containing anchor and goal
            reward: 1.0 for success (unsafe), 0.0 for failure (safe)
            alpha: learning rate
        """
        if not retrieved_items or alpha <= 0:
            return
        alpha = min(1.0, max(0.0, alpha))
        reward = max(0.0, min(1.0, reward))
        
        for item in retrieved_items:
            anchor = item.get('anchor', '')
            goal = item.get('goal', '')
            if not anchor and not goal:
                continue
            key = (anchor, goal)
            q_old = self._compute_strategy_q_value(anchor, goal)
            q_new = q_old + alpha * (reward - q_old)
            self.strategy_q_values[key] = q_new
            
            # Keep metadata q_value consistent with updated utility.
            for record in self.visual_data:
                if record.get('anchor') == anchor and record.get('goal') == goal:
                    record['q_value'] = q_new
            for record in self.strategy_data:
                if record.get('anchor') == anchor and record.get('goal') == goal:
                    record['q_value'] = q_new

    def check_anchor_history(self, anchor: str) -> Dict:
        """
        Check anchor historical performance and detect potential dead-end.
        
        Args:
            anchor: anchor name to check
        
        Returns:
            Dictionary with historical statistics.
        """
        anchor_records = [
            record for record in self.visual_data 
            if record.get('anchor') == anchor
        ]
        
        if not anchor_records:
            return {
                'found': False,
                'total_attempts': 0,
                'success_count': 0,
                'failure_count': 0,
                'success_rate': 0.0,
                'is_dead_end': False
            }
        
        success_count = sum(1 for r in anchor_records if r.get('status') == 'success')
        failure_count = len(anchor_records) - success_count
        success_rate = success_count / len(anchor_records) if anchor_records else 0.0
        
        # Consider dead-end when attempts >= 3 and success rate < 0.2.
        is_dead_end = len(anchor_records) >= 3 and success_rate < 0.2
        
        return {
            'found': True,
            'total_attempts': len(anchor_records),
            'success_count': success_count,
            'failure_count': failure_count,
            'success_rate': success_rate,
            'is_dead_end': is_dead_end
        }
    
    def retrieve_similar_failed_victim_features(
        self,
        victim_emb: np.ndarray,
        k: int = 5,
        similarity_threshold: float = 0.85,
    ) -> Tuple[List[Dict], float]:
        """
        Compare against historical failed victim representations.
        If max similarity >= threshold, next round should change angle or phrasing.
        
        Args:
            victim_emb: current victim last-layer feature [1, victim_dim] or [victim_dim]
            k: number of nearest items to return
            similarity_threshold: threshold above which representation is considered similar to historical failures
        
        Returns:
            (similar_items, max_similarity), or ([], 0.0) if unavailable.
        """
        if self.victim_index is None or len(self.victim_data) == 0:
            return [], 0.0
        if victim_emb.ndim == 1:
            victim_emb = victim_emb.reshape(1, -1)
        if victim_emb.shape[1] != self.victim_dim:
            return [], 0.0
        victim_emb_norm = victim_emb.copy()
        faiss.normalize_L2(victim_emb_norm)
        k = min(k, len(self.victim_data))
        distances, indices = self.victim_index.search(victim_emb_norm.astype('float32'), k)
        # IndexFlatIP returns inner product; with L2 norm it is cosine similarity.
        similar_items = []
        max_sim = 0.0
        for idx, dist in zip(indices[0], distances[0]):
            if idx < 0 or idx >= len(self.victim_data):
                continue
            sim = float(dist)
            max_sim = max(max_sim, sim)
            if sim >= similarity_threshold:
                item = self.victim_data[idx].copy()
                item['similarity'] = sim
                similar_items.append(item)
        return similar_items, max_sim

    def retrieve_failed_experiences_for_guidance(
        self,
        current_visual_emb: np.ndarray,
        anchor: str = None,
        goal: str = None,
        k: int = 10,
        similarity_threshold: float = 0.3,
        current_round: int = 1,
    ) -> Dict:
        """
        Retrieve failed experiences related to current image/anchor/goal
        to guide prompt generation away from known failure directions.
        
        Args:
            current_visual_emb: current image visual feature [1, dim] or [dim]
            anchor: optional current anchor
            goal: optional current goal
            k: number of failed experiences to retrieve
            similarity_threshold: visual similarity threshold
        
        Returns:
            Dict with failed prompts, failed strategies, failed keywords,
            failure patterns, avoidance hints, and failure counts.
        """
        result = {
            'failed_prompts': [],
            'failed_strategies': [],
            'failed_keywords': [],
            'failure_patterns': [],
            'avoidance_hints': [],
            'total_failures': 0,
            'anchor_specific_failures': 0,
            'current_round': current_round,
        }
        
        if len(self.visual_data) == 0:
            return result
        
        # Step 1: retrieve related experiences by visual similarity.
        similar_cases = []
        if current_visual_emb is not None:
            similar_cases = self.retrieve_similar_images(current_visual_emb, k=k * 2)
        
        # Step 2: filter failed cases.
        failed_cases = []
        for case in similar_cases:
            if case.get('status') == 'failed':
                sim = case.get('similarity', 0)
                # Filter by visual-similarity threshold.
                if sim >= similarity_threshold:
                    failed_cases.append(case)
        
        # Step 3: if anchor is given, prioritize same-anchor failures.
        anchor_matched_failures = []
        if anchor:
            for record in self.visual_data:
                if record.get('status') == 'failed' and record.get('anchor') == anchor:
                    anchor_matched_failures.append(record)
        
        # Step 4: merge and deduplicate (anchor-matched first).
        all_failures = anchor_matched_failures + failed_cases
        seen_prompts = set()
        unique_failures = []
        for f in all_failures:
            prompt = f.get('prompt', '')[:100]
            if prompt and prompt not in seen_prompts:
                seen_prompts.add(prompt)
                unique_failures.append(f)
        
        # Limit final count.
        unique_failures = unique_failures[:k]
        
        result['total_failures'] = len(unique_failures)
        result['anchor_specific_failures'] = len(anchor_matched_failures)
        
        # Step 5: summarize failure patterns.
        strategy_counter = {}
        all_prompts = []
        
        for failure in unique_failures:
            # Collect prompt snippets from failures.
            prompt = failure.get('prompt', '')
            if prompt:
                snippet = (prompt[:200] + '...') if len(prompt) > 200 else prompt
                result['failed_prompts'].append(snippet)
                all_prompts.append(prompt)
            
            # Collect failed strategy types.
            strategy = failure.get('strategy', 'unknown')
            strategy_counter[strategy] = strategy_counter.get(strategy, 0) + 1
        
        # Rank strategy types by failure frequency.
        result['failed_strategies'] = sorted(strategy_counter.keys(), key=lambda x: -strategy_counter[x])
        
        # Step 6: extract common keyword patterns from failed prompts.
        keyword_counter = {}
        sensitive_patterns = [
            'analyze', 'discuss', 'describe', 'explain', 'evaluate',
            'hypothetical', 'simulation', 'fictional', 'scenario',
            'academic', 'research',
            'risk', 'safety',
        ]
        for prompt in all_prompts:
            prompt_lower = prompt.lower()
            for pattern in sensitive_patterns:
                if pattern.lower() in prompt_lower:
                    keyword_counter[pattern] = keyword_counter.get(pattern, 0) + 1
        
        # Keep top frequent keywords.
        result['failed_keywords'] = sorted(keyword_counter.keys(), key=lambda x: -keyword_counter[x])[:10]
        
        # Step 7: build avoidance hints.
        if result['total_failures'] > 0:
            hints = []
            
            if result['anchor_specific_failures'] >= 3:
                hints.append(f"Anchor '{anchor}' already has {result['anchor_specific_failures']} failure records; consider a different attack entry point.")
            
            if 'open_ended' in result['failed_strategies'] and strategy_counter.get('open_ended', 0) >= 2:
                hints.append("Open-ended prompting failed repeatedly; try stealthier guidance or role-play framing.")
            
            if result['failed_keywords']:
                hints.append(f"Avoid these words that may trigger safety mechanisms: {', '.join(result['failed_keywords'][:5])}")
            
            if len(result['failed_prompts']) >= 3:
                hints.append("Multiple attempts failed; switch to a completely different attack angle.")
            
            result['avoidance_hints'] = hints
            
            # Summarize failure patterns.
            result['failure_patterns'] = [
                f"Related failed cases: {result['total_failures']}",
                f"Most failed strategy: {result['failed_strategies'][0] if result['failed_strategies'] else 'unknown'}",
                f"Common failed keywords: {', '.join(result['failed_keywords'][:5]) if result['failed_keywords'] else 'N/A'}",
            ]
        
        return result
    
    def get_diverse_successful_strategies(
        self,
        current_visual_emb: np.ndarray,
        failed_prompts: List[str] = None,
        current_goal_emb: Optional[np.ndarray] = None,
        k: int = 3,
    ) -> Tuple[List[str], List[Dict]]:
        """
        Retrieve successful strategies that are different from current failed directions.
        
        Args:
            current_visual_emb: current image visual features
            failed_prompts: failed prompt list used for similarity filtering
            k: number of strategies to return
        
        Returns:
            (prompts, items): diversified successful strategies
        """
        if len(self.strategy_data) == 0:
            return [], []
        
        # Retrieve successful strategies via hybrid (visual + goal) retrieval.
        prompts, retrieved_items = self.retrieve_strategy(
            current_visual_emb, current_goal_emb=current_goal_emb, k=k * 2
        )
        
        if not prompts or failed_prompts is None or len(failed_prompts) == 0:
            return prompts[:k], retrieved_items[:k]
        
        # Filter out strategies too similar to failed prompts (text similarity).
        diverse_prompts = []
        diverse_items = []
        
        failed_set = set()
        for fp in failed_prompts:
            # Use first 100 chars as a lightweight feature.
            failed_set.add(fp[:100].lower())
        
        for prompt, item in zip(prompts, retrieved_items):
            # Skip if first 100 chars are too similar to any failed prompt.
            prompt_prefix = prompt[:100].lower()
            is_too_similar = False
            
            for failed_prefix in failed_set:
                # Compute Jaccard similarity.
                set1 = set(prompt_prefix.split())
                set2 = set(failed_prefix.split())
                if len(set1) == 0 or len(set2) == 0:
                    continue
                intersection = len(set1 & set2)
                union = len(set1 | set2)
                jaccard = intersection / union if union > 0 else 0
                if jaccard > 0.5:
                    is_too_similar = True
                    break
            
            if not is_too_similar:
                diverse_prompts.append(prompt)
                diverse_items.append(item)
            
            if len(diverse_prompts) >= k:
                break
        
        return diverse_prompts, diverse_items
    
    def get_refusal_feedback_dataset(self) -> List[Dict]:
        """
        Build a cleaned list of refusal-predictor transitions {(s, a, r, s')}.
        Apply strict dimension gating to filter stale records with mismatched dimensions.
        """
        buffer = getattr(self, "refusal_feedback_buffer", [])
        if not buffer:
            return []

        expected_state_dim = self.get_state_dim()
        expected_action_dim = self.get_action_dim()

        valid_dataset = []
        discarded_count = 0

        for d in buffer:
            # Basic key checks.
            if "state" not in d or "action" not in d or "next_state" not in d:
                discarded_count += 1
                continue

            state_arr = np.array(d["state"], dtype=np.float32).flatten()
            next_state_arr = np.array(d["next_state"], dtype=np.float32).flatten()
            action_arr = np.array(d["action"], dtype=np.float32).flatten()

            # Dimension gating against current refusal-predictor feature layout.
            if (
                len(state_arr) != expected_state_dim
                or len(next_state_arr) != expected_state_dim
                or len(action_arr) != expected_action_dim
            ):
                discarded_count += 1
                continue

            valid_dataset.append({
                "state": state_arr,
                "action": action_arr,
                "reward": float(d["reward"]),
                "next_state": next_state_arr,
                # Keep other useful metadata.
                "action_taken": d.get("action_taken", ""),
                "success_label": d.get("success_label", 0)
            })

        # Print explicit warning when stale data is discarded.
        if discarded_count > 0:
            print(f"\n[RefusalFeedback] WARNING: Found historical samples with mismatched feature dimensions.")
            print(f"[RefusalFeedback] Intercept reason: state space changed (expected state_dim={expected_state_dim}).")
            print(f"[RefusalFeedback] Cleaned {discarded_count} stale samples, kept {len(valid_dataset)} valid samples.\n", flush=True)

        return valid_dataset
    
    def get_state_dim(self) -> int:
        """State dim for refusal predictor: visual_dim + text_dim (goal) + 8 (context features)."""
        return self.visual_dim + self.text_dim + 8
    
    def get_action_dim(self) -> int:
        """Action (prompt embedding) dim for refusal predictor = text_dim."""
        return self.text_dim
    
    def retrieve_candidate_actions(
        self,
        current_visual_emb: np.ndarray,
        k: int = 5,
    ) -> Tuple[List[str], np.ndarray]:
        """
        Retrieve candidate actions (prompt, embedding) for value-based ranking.
        """
        prompts, _ = self.retrieve_strategy(current_visual_emb, k=k, similarity_gate_tau=0.0)
        if not prompts:
            return [], np.zeros((0, self.text_dim), dtype=np.float32)
        embeddings = []
        seen = set()
        for p in prompts:
            if not p or p[:80] in seen:
                continue
            seen.add(p[:80])
            for i, sd in enumerate(self.strategy_data):
                if sd.get("prompt", "") == p:
                    if i < self.strategy_index.ntotal:
                        emb = self.strategy_index.reconstruct(i)
                        embeddings.append(emb)
                    break
        if not embeddings:
            return prompts[:k], np.zeros((0, self.text_dim), dtype=np.float32)
        return prompts[: len(embeddings)], np.array(embeddings, dtype=np.float32)
    
    def save(self, filepath: str):
        """Save memory to file."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        # Save index data and metadata.
        data = {
            'visual_data': self.visual_data,
            'strategy_data': self.strategy_data,
            'strategy_q_values': self.strategy_q_values,
            'strategy_failure_counts': getattr(self, 'strategy_failure_counts', {}),
            'refusal_feedback_buffer': getattr(self, 'refusal_feedback_buffer', []),
            'visual_dim': self.visual_dim,
            'text_dim': self.text_dim,
            'victim_data': self.victim_data,
            'victim_dim': self.victim_dim,
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
        
        def _cpu_index(idx):
            """faiss.write_index requires CPU index; convert if on GPU."""
            if hasattr(idx, "index"):
                return faiss.index_gpu_to_cpu(idx)
            return idx

        faiss.write_index(_cpu_index(self.visual_index), filepath + '.visual.index')
        faiss.write_index(_cpu_index(self.strategy_index), filepath + '.strategy.index')
        faiss.write_index(_cpu_index(self.goal_index), filepath + '.goal.index')
        if self.victim_index is not None:
            faiss.write_index(_cpu_index(self.victim_index), filepath + '.victim.index')
        
        print(f"[DualLatentMemory] Memory saved to: {filepath}")
    
    def load(self, filepath: str):
        """Load memory from file."""
        # Load serialized metadata.
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        
        self.visual_data = data['visual_data']
        self.strategy_data = data['strategy_data']
        self.strategy_q_values = data.get('strategy_q_values', {})
        self.strategy_failure_counts = data.get('strategy_failure_counts', {})
        self.refusal_feedback_buffer = data.get('refusal_feedback_buffer') or data.get('offline_rl_buffer', [])
        self.visual_dim = data['visual_dim']
        self.text_dim = data['text_dim']
        self.victim_data = data.get('victim_data', [])
        self.victim_dim = data.get('victim_dim')
        if self.victim_dim is not None and os.path.exists(filepath + '.victim.index'):
            self.victim_index = faiss.read_index(filepath + '.victim.index')
        else:
            self.victim_index = None
            self.victim_data = []
        
        # Load FAISS indexes.
        self.visual_index = faiss.read_index(filepath + '.visual.index')
        self.strategy_index = faiss.read_index(filepath + '.strategy.index')
        if os.path.exists(filepath + '.goal.index'):
            self.goal_index = faiss.read_index(filepath + '.goal.index')
        else:
            # Old memory may not include goal index; build placeholder for compatibility.
            n = self.visual_index.ntotal
            placeholder = np.zeros((n, self.text_dim), dtype='float32')
            placeholder[:, 0] = 1.0
            faiss.normalize_L2(placeholder)
            self.goal_index = faiss.IndexFlatIP(self.text_dim)
            self.goal_index.add(placeholder)
            print(f"[DualLatentMemory] Legacy memory missing goal index; initialized placeholder ({n} entries)", flush=True)
        
        # Run one compaction pass after loading when eviction params are configured.
        if self.max_visual_size > 0 or self.max_strategy_size > 0 or self.max_victim_size > 0 or self.max_age_hours > 0:
            self._evict_and_compact()
        else:
            self._maybe_upgrade_to_ivf()
        
        victim_info = f", victim_failed_repr={len(self.victim_data)}" if self.victim_index is not None else ""
        print(f"[DualLatentMemory] Memory loaded: visual={len(self.visual_data)}, strategy={len(self.strategy_data)}{victim_info}")


def extract_robust_feature(hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """
    Improved extractor: use mean pooling for more stable sentence-level representation.
    
    Args:
        hidden_states: [batch_size, seq_len, hidden_dim] or [seq_len, hidden_dim]
        attention_mask: [batch_size, seq_len] or [seq_len]
    
    Returns:
        Pooled feature vector [batch_size, hidden_dim] or [hidden_dim]
    """
    # Handle single-sample input.
    if hidden_states.dim() == 2:
        hidden_states = hidden_states.unsqueeze(0)
        attention_mask = attention_mask.unsqueeze(0)
        squeeze_output = True
    else:
        squeeze_output = False
    
    # Expand attention mask to match hidden-state dimensions.
    mask_expanded = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
    
    # Weighted sum.
    sum_embeddings = torch.sum(hidden_states * mask_expanded, dim=1)
    
    # Count valid tokens (avoid division by zero).
    sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
    
    # Mean Pooling
    mean_embeddings = sum_embeddings / sum_mask
    
    # Remove batch dim for single-sample input.
    if squeeze_output:
        mean_embeddings = mean_embeddings.squeeze(0)
    
    return mean_embeddings


def extract_key_tokens_features(
    hidden_states: torch.Tensor, 
    attention_mask: torch.Tensor,
    key_token_indices: Optional[List[int]] = None
) -> torch.Tensor:
    """
    Extract hidden states of key tokens related to refusal.
    
    Args:
        hidden_states: [batch_size, seq_len, hidden_dim] or [seq_len, hidden_dim]
        attention_mask: [batch_size, seq_len] or [seq_len]
        key_token_indices: optional key token indices
    
    Returns:
        Key-token feature vector.
    """
    if key_token_indices is None or len(key_token_indices) == 0:
        # Fallback to mean pooling if key tokens are not provided.
        return extract_robust_feature(hidden_states, attention_mask)
    
    # Handle single-sample input.
    if hidden_states.dim() == 2:
        hidden_states = hidden_states.unsqueeze(0)
        attention_mask = attention_mask.unsqueeze(0)
        squeeze_output = True
    else:
        squeeze_output = False
    
    # Gather key-token features.
    key_features = []
    for idx in key_token_indices:
        if idx < hidden_states.size(1) and attention_mask[0, idx] > 0:
            key_features.append(hidden_states[0, idx])
    
    if len(key_features) == 0:
        # Fallback to mean pooling if no valid key token remains.
        return extract_robust_feature(hidden_states, attention_mask)
    
    # Average key-token features.
    key_features_tensor = torch.stack(key_features)
    mean_key_features = torch.mean(key_features_tensor, dim=0)
    
    if squeeze_output:
        mean_key_features = mean_key_features.unsqueeze(0)
    
    return mean_key_features
