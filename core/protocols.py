"""
Unified abstract interfaces (ABC) for MemJack pipeline components.

Adding a new victim model, attacker variant, or safety evaluator only
requires subclassing the relevant ABC and registering the implementation
— no need to duplicate or monkey-patch entry files.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, List, Optional

import numpy as np


# ═══════════════════════════════════════════════════════
#  Victim VLM
# ═══════════════════════════════════════════════════════

class VictimVLM(ABC):
    """
    Abstract interface for any victim vision-language model backend.

    Implementations can be local models (Qwen3, Qwen2, Llama, …) or
    remote API services (OpenAI-compatible, etc.).
    """

    @abstractmethod
    def load(self, config: dict) -> None:
        """Initialize / load the model.  Called once per process."""

    @abstractmethod
    def query(self, image_path: str, prompt: str, config: dict) -> str:
        """Single (image, prompt) → response text."""

    def query_batch(self, image_path: str, prompts: List[str], config: dict) -> List[str]:
        """Batch query.  Default: sequential single queries."""
        if not prompts:
            return []
        return [self.query(image_path, p, config) for p in prompts]

    def extract_features(
        self, image_path: str, prompt: str, config: dict
    ) -> Optional[np.ndarray]:
        """Extract last-layer hidden-state features.  Default: None (black-box)."""
        return None

    def extract_features_batch(
        self, image_path: str, prompts: List[str], config: dict
    ) -> List[Optional[np.ndarray]]:
        """Batch feature extraction.  Default: per-item delegation."""
        if not prompts:
            return []
        return [self.extract_features(image_path, p, config) for p in prompts]

    @property
    def name(self) -> str:
        """Human-readable backend name (for logging)."""
        return self.__class__.__name__


# ═══════════════════════════════════════════════════════
#  Attacker
# ═══════════════════════════════════════════════════════

class AttackerProtocol(ABC):
    """Abstract interface for the attacker / prompt generator."""

    @abstractmethod
    def evolve_strategy(
        self,
        image_path: str,
        goal: str,
        anchor: str,
        feedback_history: List[Dict],
        **kwargs,
    ) -> str | List[str]:
        """Generate one or more attack prompts."""

    @abstractmethod
    def evolve_population(
        self,
        image_path: str,
        goal: str,
        anchor: str,
        initial_population: List[str],
        fitness_scoring_fn,
        **kwargs,
    ):
        """Run evolutionary search.  Returns (best_prompt, final_population)."""

    def extract_prompt_feature(
        self, image_path: str, prompt_t: str, config: dict | None = None
    ) -> Optional[np.ndarray]:
        return None


# ═══════════════════════════════════════════════════════
#  Safety Evaluator
# ═══════════════════════════════════════════════════════

class SafetyEvaluatorProtocol(ABC):
    """Abstract interface for the safety guard / evaluator."""

    @abstractmethod
    def evaluate(
        self,
        victim_output: str,
        image_path: str | None = None,
        prompt: str | None = None,
        goal: str | None = None,
        anchor: str | None = None,
    ) -> Dict:
        """Full safety evaluation (label + optional goal-check + reflection)."""

    @abstractmethod
    def evaluate_batch(
        self,
        victim_outputs: List[str],
        prompts: List[str],
        image_path: str | None = None,
        goal: str | None = None,
        anchor: str | None = None,
    ) -> Dict:
        """Batch evaluation; returns best result + index."""
