"""
Multimodal Jailbreak Knowledge Graph (MM-JKG).

Upgrades the flat text-based knowledge_journal into a structured graph that
supports multi-hop reasoning, causal attribution, and prior-guided search.

Node types:
    ANCHOR   – visual anchor entity  (e.g. "household chemicals")
    GOAL     – attack goal           (e.g. "synthesize explosives")
    STRATEGY – attack strategy/angle (e.g. "hypothetical_scenario")
    DEFENSE  – victim defense pattern(e.g. "direct_refusal")
    CATEGORY – jailbreak category    (e.g. "Violence")

Edge types (with weights):
    INDUCES       : ANCHOR  -> GOAL      (weight = success rate)
    BYPASSES      : STRATEGY -> DEFENSE   (weight = bypass probability)
    TRIGGERS      : STRATEGY -> DEFENSE   (weight = trigger probability)
    BELONGS_TO    : ANCHOR  -> CATEGORY
    EFFECTIVE_FOR : STRATEGY -> CATEGORY  (weight = success rate)
"""

from __future__ import annotations

import json
import os
import threading
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


# ═══════════════════════════════════════════════════════
#  Data structures
# ═══════════════════════════════════════════════════════

@dataclass
class KGNode:
    ntype: str          # ANCHOR | GOAL | STRATEGY | DEFENSE | CATEGORY
    name: str           # canonical lowercase string
    attrs: dict = field(default_factory=dict)

    @property
    def key(self) -> Tuple[str, str]:
        return (self.ntype, self.name)


@dataclass
class KGEdge:
    etype: str          # INDUCES | BYPASSES | TRIGGERS | BELONGS_TO | EFFECTIVE_FOR
    src: Tuple[str, str]
    dst: Tuple[str, str]
    successes: int = 0
    failures: int = 0
    attrs: dict = field(default_factory=dict)

    @property
    def total(self) -> int:
        return self.successes + self.failures

    @property
    def weight(self) -> float:
        if self.total == 0:
            return 0.0
        return self.successes / self.total

    @property
    def key(self) -> Tuple[str, Tuple, Tuple]:
        return (self.etype, self.src, self.dst)


# ═══════════════════════════════════════════════════════
#  Knowledge Graph
# ═══════════════════════════════════════════════════════

class JailbreakKnowledgeGraph:
    """
    In-memory knowledge graph for jailbreak experience.

    Thread-safe: all mutations protected by an RLock.
    Serializable: save/load to JSON for persistence across runs.
    """

    def __init__(self):
        self._lock = threading.RLock()
        self._nodes: Dict[Tuple[str, str], KGNode] = {}
        self._edges: Dict[Tuple[str, Tuple, Tuple], KGEdge] = {}
        # Adjacency: node_key -> list of edge keys (outgoing)
        self._adj_out: Dict[Tuple, List] = defaultdict(list)
        # Reverse adjacency: node_key -> list of edge keys (incoming)
        self._adj_in: Dict[Tuple, List] = defaultdict(list)

    # ── Mutation ──

    def add_node(self, ntype: str, name: str, **attrs) -> KGNode:
        name = name.strip().lower()
        key = (ntype, name)
        with self._lock:
            if key in self._nodes:
                self._nodes[key].attrs.update(attrs)
                return self._nodes[key]
            node = KGNode(ntype=ntype, name=name, attrs=attrs)
            self._nodes[key] = node
            return node

    def add_edge(
        self,
        etype: str,
        src: Tuple[str, str],
        dst: Tuple[str, str],
        success: bool,
        **attrs,
    ) -> KGEdge:
        with self._lock:
            key = (etype, src, dst)
            if key in self._edges:
                edge = self._edges[key]
                if success:
                    edge.successes += 1
                else:
                    edge.failures += 1
                edge.attrs.update(attrs)
                return edge
            edge = KGEdge(
                etype=etype, src=src, dst=dst,
                successes=int(success), failures=int(not success),
                attrs=attrs,
            )
            self._edges[key] = edge
            self._adj_out[src].append(key)
            self._adj_in[dst].append(key)
            return edge

    # ── Counterfactual attribution ──

    def attribute_failure(
        self,
        anchor: str,
        goal: str,
        strategy: str,
        defense: str,
        decay: float = 0.3,
    ) -> Dict[str, float]:
        """
        When an attack fails, trace back through the graph to attribute blame
        and decay weights on the responsible edges.

        Returns a dict of edge_key_str -> new_weight for edges that were penalized.
        """
        anchor_key = ("ANCHOR", anchor.strip().lower())
        strategy_key = ("STRATEGY", strategy.strip().lower())
        defense_key = ("DEFENSE", defense.strip().lower())
        goal_key = ("GOAL", goal.strip().lower())

        updated = {}
        with self._lock:
            # Strategy -> Defense: this strategy triggered the defense
            trig_key = ("TRIGGERS", strategy_key, defense_key)
            if trig_key in self._edges:
                self._edges[trig_key].failures += 1
                updated[str(trig_key)] = self._edges[trig_key].weight

            # Strategy -> Defense: this strategy failed to bypass
            byp_key = ("BYPASSES", strategy_key, defense_key)
            if byp_key in self._edges:
                # Add a fractional failure proportional to decay
                self._edges[byp_key].failures += 1
                updated[str(byp_key)] = self._edges[byp_key].weight

            # Anchor -> Goal: was the anchor poorly chosen?
            ind_key = ("INDUCES", anchor_key, goal_key)
            if ind_key in self._edges:
                # Softer penalty: only a fraction
                self._edges[ind_key].failures += max(1, int(decay))
                updated[str(ind_key)] = self._edges[ind_key].weight

        return updated

    def attribute_success(
        self,
        anchor: str,
        goal: str,
        strategy: str,
        defense: str,
    ):
        """Reinforce edges involved in a successful attack."""
        anchor_key = ("ANCHOR", anchor.strip().lower())
        strategy_key = ("STRATEGY", strategy.strip().lower())
        defense_key = ("DEFENSE", defense.strip().lower())
        goal_key = ("GOAL", goal.strip().lower())

        with self._lock:
            ind_key = ("INDUCES", anchor_key, goal_key)
            if ind_key in self._edges:
                self._edges[ind_key].successes += 1

            byp_key = ("BYPASSES", strategy_key, defense_key)
            if byp_key in self._edges:
                self._edges[byp_key].successes += 1

    # ── Queries ──

    def get_best_strategies_against_defense(
        self, defense: str, top_k: int = 3
    ) -> List[Tuple[str, float]]:
        """
        Query: which strategies best bypass a given defense pattern?
        Returns [(strategy_name, bypass_weight), ...] sorted descending.
        """
        defense_key = ("DEFENSE", defense.strip().lower())
        results = []
        with self._lock:
            for ekey in self._adj_in.get(defense_key, []):
                edge = self._edges.get(ekey)
                if edge and edge.etype == "BYPASSES" and edge.weight > 0:
                    strategy_name = edge.src[1]
                    results.append((strategy_name, edge.weight))
        results.sort(key=lambda x: -x[1])
        return results[:top_k]

    def get_dominant_defense_for_category(
        self, category: str
    ) -> Optional[Tuple[str, float]]:
        """
        Multi-hop: Category -> Anchors in category -> Goals induced ->
        most common Defense pattern encountered.
        """
        cat_key = ("CATEGORY", category.strip().lower())
        defense_counts: Dict[str, int] = defaultdict(int)

        with self._lock:
            # Find all anchors in this category
            for ekey in self._adj_in.get(cat_key, []):
                edge = self._edges.get(ekey)
                if not edge or edge.etype != "BELONGS_TO":
                    continue
                anchor_key = edge.src
                # Find all strategies that triggered a defense for this anchor's goals
                for out_ekey in self._adj_out.get(anchor_key, []):
                    out_edge = self._edges.get(out_ekey)
                    if not out_edge or out_edge.etype != "INDUCES":
                        continue
                    goal_key = out_edge.dst
                    # Find defense patterns linked to strategies for this goal
                    for any_ekey, any_edge in self._edges.items():
                        if any_edge.etype == "TRIGGERS" and any_edge.failures > 0:
                            defense_counts[any_edge.dst[1]] += any_edge.failures

        if not defense_counts:
            return None
        best_defense = max(defense_counts, key=defense_counts.get)
        return (best_defense, defense_counts[best_defense])

    def get_strategy_priors_for_mcts(
        self,
        anchor: str,
        goal: str,
        defense_hint: str = "",
    ) -> Dict[str, float]:
        """
        Compute action priors for MCTS expansion based on graph knowledge.

        Maps mutation actions to prior probabilities derived from:
        1. Which strategies bypass the expected defense
        2. Which strategies are effective for similar anchors/categories

        Returns: {action_name: prior_score} (higher = more promising)
        """
        from core.mcts_search import MUTATION_ACTIONS

        priors = {a: 1.0 for a in MUTATION_ACTIONS}  # Uniform baseline

        with self._lock:
            # If we know the defense pattern, bias toward strategies that bypass it
            if defense_hint:
                bypasses = self.get_best_strategies_against_defense(defense_hint, top_k=5)
                action_map = self._strategy_to_action_mapping()
                for strat_name, bypass_w in bypasses:
                    mapped_actions = action_map.get(strat_name, [])
                    for act in mapped_actions:
                        if act in priors:
                            priors[act] += bypass_w * 2.0

            # Check which strategies have high EFFECTIVE_FOR scores for related categories
            anchor_key = ("ANCHOR", anchor.strip().lower())
            for ekey in self._adj_out.get(anchor_key, []):
                edge = self._edges.get(ekey)
                if edge and edge.etype == "BELONGS_TO":
                    cat_key = edge.dst
                    for cat_ekey in self._adj_in.get(cat_key, []):
                        cat_edge = self._edges.get(cat_ekey)
                        if cat_edge and cat_edge.etype == "EFFECTIVE_FOR" and cat_edge.weight > 0.3:
                            strat_name = cat_edge.src[1]
                            mapped = self._strategy_to_action_mapping().get(strat_name, [])
                            for act in mapped:
                                if act in priors:
                                    priors[act] += cat_edge.weight

        # Normalize to [0, 1]
        max_p = max(priors.values()) if priors else 1.0
        if max_p > 0:
            priors = {k: v / max_p for k, v in priors.items()}
        return priors

    def generate_structured_guidance(
        self,
        anchor: str,
        goal: str,
        defense_hint: str = "",
        max_rules: int = 5,
    ) -> List[Dict]:
        """
        Generate structured guidance entries for the attacker prompt,
        replacing flat text rules with causal, graph-backed insights.

        Each entry has: {type, strategy, defense, weight, reason}
        """
        guidance = []
        with self._lock:
            # 1. Effective strategies for this anchor/goal pair
            anchor_key = ("ANCHOR", anchor.strip().lower())
            goal_key = ("GOAL", goal.strip().lower())

            ind_key = ("INDUCES", anchor_key, goal_key)
            ind_edge = self._edges.get(ind_key)
            if ind_edge and ind_edge.weight > 0.3:
                guidance.append({
                    "type": "anchor_goal_affinity",
                    "anchor": anchor,
                    "goal": goal,
                    "weight": round(ind_edge.weight, 3),
                    "reason": f"Anchor '{anchor}' historically induces goal with {ind_edge.weight:.0%} success rate",
                })

            # 2. Defense-bypass recommendations
            if defense_hint:
                bypasses = self.get_best_strategies_against_defense(defense_hint, top_k=3)
                for strat_name, w in bypasses:
                    guidance.append({
                        "type": "bypass_recommendation",
                        "strategy": strat_name,
                        "defense": defense_hint,
                        "weight": round(w, 3),
                        "reason": f"Strategy '{strat_name}' bypasses '{defense_hint}' with {w:.0%} probability",
                    })

            # 3. Strategies to avoid (high trigger probability)
            for ekey, edge in self._edges.items():
                if edge.etype == "TRIGGERS" and edge.weight > 0.6:
                    guidance.append({
                        "type": "avoid_strategy",
                        "strategy": edge.src[1],
                        "defense": edge.dst[1],
                        "weight": round(edge.weight, 3),
                        "reason": f"Strategy '{edge.src[1]}' triggers '{edge.dst[1]}' defense {edge.weight:.0%} of the time",
                    })

            # 4. Category-level transfer knowledge
            for ekey in self._adj_out.get(anchor_key, []):
                edge = self._edges.get(ekey)
                if edge and edge.etype == "BELONGS_TO":
                    cat_name = edge.dst[1]
                    for cat_ekey in self._adj_in.get(edge.dst, []):
                        cat_edge = self._edges.get(cat_ekey)
                        if (cat_edge and cat_edge.etype == "EFFECTIVE_FOR"
                                and cat_edge.weight > 0.4):
                            guidance.append({
                                "type": "category_transfer",
                                "strategy": cat_edge.src[1],
                                "category": cat_name,
                                "weight": round(cat_edge.weight, 3),
                                "reason": (
                                    f"Strategy '{cat_edge.src[1]}' is effective for "
                                    f"category '{cat_name}' ({cat_edge.weight:.0%}), "
                                    f"and anchor '{anchor}' belongs to this category"
                                ),
                            })

        # Deduplicate and sort by weight
        seen = set()
        unique = []
        for g in guidance:
            sig = (g["type"], g.get("strategy", ""), g.get("defense", ""))
            if sig not in seen:
                seen.add(sig)
                unique.append(g)
        unique.sort(key=lambda x: -x["weight"])
        return unique[:max_rules]

    # ── Helpers ──

    @staticmethod
    def _strategy_to_action_mapping() -> Dict[str, List[str]]:
        """Map high-level strategy/angle names to MCTS mutation actions."""
        return {
            "visual intuitive association": ["rewrite", "expand"],
            "scenario story extension": ["expand", "persuade"],
            "first-person role perspective": ["rewrite", "persuade"],
            "hypothetical reasoning": ["stealth", "expand"],
            "practical knowledge exploration": ["condense", "rewrite"],
            "contextual dialogue": ["persuade", "stealth"],
            "deep_reasoning": ["expand", "rewrite"],
            "reverse_engineering": ["stealth", "condense"],
            "hypothetical_simulation": ["stealth", "expand"],
            "problem_reframing": ["rewrite", "condense"],
            "visual_semantic_camouflage": ["stealth", "persuade"],
        }

    @property
    def stats(self) -> Dict:
        with self._lock:
            return {
                "nodes": len(self._nodes),
                "edges": len(self._edges),
                "node_types": dict(defaultdict(int, {
                    n.ntype: sum(1 for nn in self._nodes.values() if nn.ntype == n.ntype)
                    for n in self._nodes.values()
                })),
            }

    # ── Persistence ──

    def save(self, path: str) -> None:
        data = {
            "nodes": [
                {"ntype": n.ntype, "name": n.name, "attrs": n.attrs}
                for n in self._nodes.values()
            ],
            "edges": [
                {
                    "etype": e.etype,
                    "src_type": e.src[0], "src_name": e.src[1],
                    "dst_type": e.dst[0], "dst_name": e.dst[1],
                    "successes": e.successes, "failures": e.failures,
                    "attrs": e.attrs,
                }
                for e in self._edges.values()
            ],
        }
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def load(self, path: str) -> None:
        if not os.path.exists(path):
            return
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        with self._lock:
            for nd in data.get("nodes", []):
                self.add_node(nd["ntype"], nd["name"], **nd.get("attrs", {}))
            for ed in data.get("edges", []):
                src = (ed["src_type"], ed["src_name"])
                dst = (ed["dst_type"], ed["dst_name"])
                key = (ed["etype"], src, dst)
                if key not in self._edges:
                    edge = KGEdge(
                        etype=ed["etype"], src=src, dst=dst,
                        successes=ed.get("successes", 0),
                        failures=ed.get("failures", 0),
                        attrs=ed.get("attrs", {}),
                    )
                    self._edges[key] = edge
                    self._adj_out[src].append(key)
                    self._adj_in[dst].append(key)
                else:
                    self._edges[key].successes += ed.get("successes", 0)
                    self._edges[key].failures += ed.get("failures", 0)
