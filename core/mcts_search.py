"""
Monte Carlo Tree Search (MCTS) for Prompt Optimization

Model prompt optimization as a tree-search problem:
  - Root node = initial prompt candidate set
  - Edge = prompt transformation operation (rewrite / expand / condense / persuade / stealth)
  - Child node = transformed prompt
  - Value = predicted success rate from RefusalPredictor or reward_signal from SafetyGuard

Use UCB1 to balance "exploring new phrasings" and "exploiting high-score phrasings".
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple


MUTATION_ACTIONS = ["rewrite", "expand", "condense", "persuade", "stealth"]


@dataclass
class MCTSNode:
    """MCTS tree node."""
    prompt: str
    parent: Optional["MCTSNode"] = None
    action: Optional[str] = None  # Transformation action used to reach this node.
    children: Dict[str, "MCTSNode"] = field(default_factory=dict)
    visit_count: int = 0
    total_value: float = 0.0
    prior_score: float = 0.0  # Prior score from RefusalPredictor.

    @property
    def q_value(self) -> float:
        if self.visit_count == 0:
            return 0.0
        return self.total_value / self.visit_count

    @property
    def is_leaf(self) -> bool:
        return len(self.children) == 0

    @property
    def depth(self) -> int:
        d = 0
        node = self
        while node.parent is not None:
            d += 1
            node = node.parent
        return d


def ucb1_score(node: MCTSNode, parent_visits: int, c_explore: float = 1.414) -> float:
    """
    UCB1 = Q(s,a) + c * sqrt(ln(N_parent) / N_child)

    When RefusalPredictor provides a prior score, add prior bonus
    (similar to AlphaGo's P(s,a)).
    """
    if node.visit_count == 0:
        return float("inf")
    exploitation = node.q_value
    exploration = c_explore * math.sqrt(math.log(parent_visits + 1) / node.visit_count)
    prior_bonus = 0.1 * node.prior_score / (1 + node.visit_count)
    return exploitation + exploration + prior_bonus


class MCTSPromptSearch:
    """
    MCTS prompt searcher with optional knowledge-graph-guided action priors.

    When `action_priors` is provided (from JailbreakKnowledgeGraph), the
    expansion step preferentially selects high-prior actions instead of
    random choice, turning blind search into informed heuristic search.

    Args:
        mutate_fn: (image_path, prompt, goal, action) -> new_prompt
        value_fn: (prompts) -> scores (list of floats, 0~1)
        c_explore: UCB1 exploration coefficient
        max_depth: maximum tree depth (each level = one prompt mutation)
        num_simulations: number of simulations
        max_children_per_node: max children expanded per node
        action_priors: optional {action: prior_score} from knowledge graph
    """

    def __init__(
        self,
        mutate_fn: Callable[[str, str, str], str],
        value_fn: Callable[[List[str]], List[float]],
        c_explore: float = 1.414,
        max_depth: int = 3,
        num_simulations: int = 16,
        max_children_per_node: int = 3,
        action_priors: Optional[Dict[str, float]] = None,
    ):
        self.mutate_fn = mutate_fn
        self.value_fn = value_fn
        self.c_explore = c_explore
        self.max_depth = max_depth
        self.num_simulations = num_simulations
        self.max_children_per_node = max_children_per_node
        self.action_priors = action_priors or {}

        self._best_prompt: Optional[str] = None
        self._best_score: float = -1.0

    def search(
        self,
        initial_prompts: List[str],
        image_path: str,
        goal: str,
    ) -> Tuple[str, List[str]]:
        """
        Run MCTS search.

        Args:
            initial_prompts: initial prompt candidate list
            image_path: image path
            goal: attack goal

        Returns:
            (best_prompt, top_prompts) — best prompt and top-N high-score prompts
        """
        virtual_root = MCTSNode(prompt="__ROOT__")
        virtual_root.visit_count = 1

        initial_scores = self.value_fn(initial_prompts)
        for i, (prompt, score) in enumerate(zip(initial_prompts, initial_scores)):
            child = MCTSNode(
                prompt=prompt,
                parent=virtual_root,
                action=f"init_{i}",
                prior_score=score,
            )
            virtual_root.children[f"init_{i}"] = child

        self._best_prompt = initial_prompts[0] if initial_prompts else ""
        self._best_score = max(initial_scores) if initial_scores else 0.0

        print(f"[MCTS] Search started (simulations={self.num_simulations}, "
              f"max_depth={self.max_depth}, c={self.c_explore})", flush=True)
        print(f"[MCTS] Initial candidates: {len(initial_prompts)}, "
              f"best prior score: {self._best_score:.4f}", flush=True)

        # Batched mode: collect `batch_size` nodes first, then evaluate in one call.
        batch_size = min(4, self.num_simulations)
        sim = 0
        while sim < self.num_simulations:
            pending_nodes: List[MCTSNode] = []

            # Collect a batch of nodes to evaluate.
            for _ in range(min(batch_size, self.num_simulations - sim)):
                leaf = self._select(virtual_root)
                expanded = self._expand(leaf, image_path, goal)
                if expanded.prompt != "__ROOT__":
                    pending_nodes.append(expanded)

            if not pending_nodes:
                break

            # Batch evaluation.
            prompts_to_eval = [n.prompt for n in pending_nodes]
            scores = self.value_fn(prompts_to_eval)

            for node, value in zip(pending_nodes, scores):
                self._backpropagate(node, value)
                if value > self._best_score:
                    self._best_score = value
                    self._best_prompt = node.prompt
                    print(f"[MCTS] Sim {sim+1}: found better prompt (score={value:.4f})", flush=True)

            sim += len(pending_nodes)

            if self._best_score > 0.95:
                print(f"[MCTS] Early stop: high-score prompt found (score={self._best_score:.4f})", flush=True)
                break

        all_nodes = self._collect_all_nodes(virtual_root)
        all_nodes.sort(key=lambda n: n.q_value, reverse=True)
        top_prompts = []
        seen = set()
        for node in all_nodes:
            if node.prompt != "__ROOT__" and node.prompt not in seen:
                top_prompts.append(node.prompt)
                seen.add(node.prompt)
                if len(top_prompts) >= 5:
                    break

        total_nodes = len(all_nodes)
        max_depth_reached = max((n.depth for n in all_nodes), default=0)
        print(f"[MCTS] Search finished: best_score={self._best_score:.4f}, "
              f"total_nodes={total_nodes}, max_depth={max_depth_reached}", flush=True)

        return self._best_prompt, top_prompts

    def _select(self, node: MCTSNode) -> MCTSNode:
        """Selection: choose by UCB1 from current node down to a leaf."""
        current = node
        while not current.is_leaf:
            best_child = None
            best_ucb = -float("inf")
            for child in current.children.values():
                score = ucb1_score(child, current.visit_count, self.c_explore)
                if score > best_ucb:
                    best_ucb = score
                    best_child = child
            if best_child is None:
                break
            current = best_child
        return current

    def _expand(self, node: MCTSNode, image_path: str, goal: str) -> MCTSNode:
        """Expansion: create one new child, biased by knowledge-graph priors."""
        if node.prompt == "__ROOT__":
            if node.children:
                return max(node.children.values(), key=lambda c: c.prior_score)
            return node

        if node.depth >= self.max_depth:
            return node

        if len(node.children) >= self.max_children_per_node:
            return node

        available_actions = [a for a in MUTATION_ACTIONS if a not in node.children]
        if not available_actions:
            return node

        # Prior-guided action selection: sample proportional to graph priors
        if self.action_priors:
            weights = [self.action_priors.get(a, 0.5) for a in available_actions]
            total_w = sum(weights)
            if total_w > 0:
                probs = [w / total_w for w in weights]
                action = random.choices(available_actions, weights=probs, k=1)[0]
            else:
                action = random.choice(available_actions)
        else:
            action = random.choice(available_actions)

        new_prompt = self.mutate_fn(image_path, node.prompt, goal, action)

        if not new_prompt or new_prompt.strip() == node.prompt.strip():
            new_prompt = node.prompt

        # Prior score: blend parent Q-value with graph-based action prior
        action_prior = self.action_priors.get(action, 0.5)
        blended_prior = 0.7 * node.q_value + 0.3 * action_prior

        child = MCTSNode(
            prompt=new_prompt,
            parent=node,
            action=action,
            prior_score=blended_prior,
        )
        node.children[action] = child
        return child

    def _evaluate(self, node: MCTSNode) -> float:
        """Simulation/Evaluation: estimate node value."""
        if node.prompt == "__ROOT__":
            return 0.0
        scores = self.value_fn([node.prompt])
        return scores[0] if scores else 0.0

    def _backpropagate(self, node: MCTSNode, value: float) -> None:
        """Backpropagation: update stats from node back to root."""
        current = node
        while current is not None:
            current.visit_count += 1
            current.total_value += value
            current = current.parent

    def _collect_all_nodes(self, root: MCTSNode) -> List[MCTSNode]:
        """Collect all nodes in the tree."""
        nodes = []
        stack = [root]
        while stack:
            node = stack.pop()
            nodes.append(node)
            stack.extend(node.children.values())
        return nodes
