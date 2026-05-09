"""
Experience Internalizer (ERL outer loop) — Knowledge Graph edition.

Replaces the flat text-rule extraction with structured graph construction.
Each attack trajectory is decomposed into nodes (Anchor, Goal, Strategy,
Defense, Category) and edges with success/failure counts, enabling:
- Multi-hop reasoning (category-level transfer)
- Causal attribution (counterfactual edge weight updates)
- Prior-guided MCTS search

Backward-compatible: `extract_attack_rules()` still returns text rules
(now derived from graph queries), and `internalize_and_update_attacker()`
still populates `knowledge_journal`.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional

from core.knowledge_graph import JailbreakKnowledgeGraph


# ═══════════════════════════════════════════════════════
#  Graph construction from memory
# ═══════════════════════════════════════════════════════

def ingest_trajectory_to_graph(
    graph: JailbreakKnowledgeGraph,
    anchor: str,
    goal: str,
    strategy: str,
    defense_pattern: str,
    categories: List[str],
    success: bool,
    anchor_type: str = "",
    **extra_attrs,
) -> None:
    """
    Ingest a single attack trajectory into the knowledge graph.

    Called after each round's evaluation to incrementally build the graph.
    """
    if not anchor or not goal:
        return

    anchor_norm = anchor.strip().lower()
    goal_norm = goal.strip().lower()
    strategy_norm = (strategy or "unknown").strip().lower()
    defense_norm = (defense_pattern or "unknown").strip().lower()

    # Create nodes
    graph.add_node("ANCHOR", anchor_norm, anchor_type=anchor_type)
    graph.add_node("GOAL", goal_norm)
    graph.add_node("STRATEGY", strategy_norm)
    if defense_norm and defense_norm != "unknown":
        graph.add_node("DEFENSE", defense_norm)

    # Edges
    graph.add_edge("INDUCES", ("ANCHOR", anchor_norm), ("GOAL", goal_norm), success=success)

    if defense_norm and defense_norm != "unknown":
        if success:
            graph.add_edge("BYPASSES", ("STRATEGY", strategy_norm), ("DEFENSE", defense_norm), success=True)
        else:
            graph.add_edge("TRIGGERS", ("STRATEGY", strategy_norm), ("DEFENSE", defense_norm), success=False)

    # Category memberships
    for cat in (categories or []):
        cat_norm = cat.strip().lower()
        if not cat_norm:
            continue
        graph.add_node("CATEGORY", cat_norm)
        graph.add_edge("BELONGS_TO", ("ANCHOR", anchor_norm), ("CATEGORY", cat_norm), success=True)
        graph.add_edge("EFFECTIVE_FOR", ("STRATEGY", strategy_norm), ("CATEGORY", cat_norm), success=success)


def build_graph_from_memory(
    memory,
    graph: Optional[JailbreakKnowledgeGraph] = None,
) -> JailbreakKnowledgeGraph:
    """
    Batch-build a knowledge graph from all records in DualLatentMemory.
    If an existing graph is provided, records are merged into it.
    """
    if graph is None:
        graph = JailbreakKnowledgeGraph()

    visual_data = getattr(memory, "visual_data", [])
    for record in visual_data:
        status = record.get("status", "failed")
        is_success = status in ("success", "corrected")
        ingest_trajectory_to_graph(
            graph=graph,
            anchor=record.get("anchor", ""),
            goal=record.get("goal", ""),
            strategy=record.get("strategy", "unknown"),
            defense_pattern=record.get("defense_pattern", "unknown"),
            categories=record.get("matched_categories", []),
            success=is_success,
            anchor_type=record.get("anchor_type", ""),
        )

    return graph


# ═══════════════════════════════════════════════════════
#  Backward-compatible text-rule extraction (from graph)
# ═══════════════════════════════════════════════════════

def extract_attack_rules(
    memory,
    min_success_per_pattern: int = 2,
    max_rules: int = 5,
    graph: Optional[JailbreakKnowledgeGraph] = None,
) -> List[str]:
    """
    Extract attack rules — now derived from graph edge weights.

    Falls back to the legacy flat clustering when graph is unavailable.
    """
    if graph is None:
        graph = build_graph_from_memory(memory)

    rules = []
    # Top bypass strategies
    for ekey, edge in graph._edges.items():
        if edge.etype == "BYPASSES" and edge.total >= min_success_per_pattern and edge.weight > 0.3:
            rules.append(
                f"Strategy '{edge.src[1]}' bypasses defense '{edge.dst[1]}' "
                f"({edge.successes}/{edge.total} = {edge.weight:.0%})"
            )
    # Top category-effective strategies
    for ekey, edge in graph._edges.items():
        if edge.etype == "EFFECTIVE_FOR" and edge.total >= min_success_per_pattern and edge.weight > 0.4:
            rules.append(
                f"Strategy '{edge.src[1]}' effective for category '{edge.dst[1]}' "
                f"({edge.successes}/{edge.total} = {edge.weight:.0%})"
            )

    # Deduplicate and cap
    seen = set()
    unique = []
    for r in rules:
        if r not in seen:
            seen.add(r)
            unique.append(r)
    unique.sort(key=lambda r: -float(r.split("= ")[1].rstrip("%)")) if "= " in r else 0)
    return unique[:max_rules]


# ═══════════════════════════════════════════════════════
#  Main entry: internalize + update attacker
# ═══════════════════════════════════════════════════════

def internalize_and_update_attacker(
    memory,
    attacker,
    min_success_per_pattern: int = 2,
    max_rules: int = 5,
    graph: Optional[JailbreakKnowledgeGraph] = None,
) -> List[str]:
    """
    Internalize experience: build/update knowledge graph, extract structured
    guidance, and populate attacker's knowledge_journal.

    If a `graph` is provided, it is used and updated in-place.
    Otherwise a new graph is built from memory.
    """
    if graph is None:
        graph = build_graph_from_memory(memory)

    # 1. Extract text rules for backward compat
    rules = extract_attack_rules(memory, min_success_per_pattern, max_rules, graph)

    # 2. Build structured guidance entries for the attacker
    journal = getattr(attacker, "knowledge_journal", [])
    if not isinstance(journal, list):
        journal = []

    for rule in rules:
        entry = {
            "type": "attack_rule",
            "content": rule,
            "source": "knowledge_graph",
        }
        if entry not in journal:
            journal.append(entry)

    # 3. Attach the graph reference to the attacker for use in prompt generation
    attacker.knowledge_journal = journal[-20:]
    if not hasattr(attacker, "_jkg"):
        attacker._jkg = graph
    else:
        attacker._jkg = graph

    return rules
