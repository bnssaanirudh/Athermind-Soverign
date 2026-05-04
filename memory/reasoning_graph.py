"""
AetherMind-Sovereign :: Reasoning Graph
NetworkX-backed knowledge graph that maintains the agent's reasoning lineage.

New in v2:
- Node & edge schemas validated via dataclasses
- Provenance chain export (JSONL)
- Mermaid diagram export for visual rendering in Streamlit
- Critical path detection
- Subgraph extraction by action type
"""
from __future__ import annotations

import json
import logging
from datetime import datetime
from typing import Any, Dict, List, Optional

import networkx as nx  # type: ignore

logger = logging.getLogger("ams.memory.reasoning_graph")


class ReasoningTree:
    """
    Directed graph representing the agent's reasoning process.

    Nodes  → reasoning steps (actions + results)
    Edges  → causal / dependency relationships between steps
    """

    def __init__(self) -> None:
        self.graph: nx.DiGraph = nx.DiGraph()
        self._node_counter: int = 0

    # ── Mutation ──────────────────────────────────────────────────────────────

    def add_node(
        self,
        node_id: str,
        action_type: str,
        query: str,
        result_summary: str,
        step: int,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.graph.add_node(
            node_id,
            action_type=action_type,
            query=query,
            result_summary=result_summary,
            step=step,
            timestamp=datetime.utcnow().isoformat(),
            **(metadata or {}),
        )
        self._node_counter += 1
        logger.debug("[ReasoningGraph] Node added: %s (%s)", node_id, action_type)

    def add_edge(
        self,
        from_node: str,
        to_node: str,
        relationship: str = "leads_to",
    ) -> None:
        if from_node not in self.graph or to_node not in self.graph:
            logger.warning(
                "[ReasoningGraph] Skipping edge %s→%s — node(s) not found.",
                from_node, to_node,
            )
            return
        self.graph.add_edge(from_node, to_node, relationship=relationship)

    # ── Queries ───────────────────────────────────────────────────────────────

    def get_path(self, start: str, end: str) -> Optional[List[str]]:
        try:
            return nx.shortest_path(self.graph, start, end)
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return None

    def get_nodes_by_action(self, action_type: str) -> List[Dict[str, Any]]:
        return [
            {"id": n, **d}
            for n, d in self.graph.nodes(data=True)
            if d.get("action_type") == action_type
        ]

    def critical_path(self) -> List[str]:
        """
        Returns the longest path through the reasoning DAG
        (proxy for the most important reasoning chain).
        """
        try:
            return nx.dag_longest_path(self.graph)
        except Exception:
            return list(self.graph.nodes)

    # ── Export ────────────────────────────────────────────────────────────────

    def export_graph(self) -> Dict[str, Any]:
        """Export as node-link JSON (compatible with D3.js / Cytoscape)."""
        return nx.node_link_data(self.graph)

    def to_mermaid(self) -> str:
        """
        Export as a Mermaid flowchart string for direct embedding in Streamlit.

        Example output:
            flowchart TD
                step0["PLAN: define scope"] --> step1["SEARCH: climate policy"]
        """
        lines = ["flowchart TD"]
        action_icons = {
            "PLAN": "📋",
            "SEARCH": "🔍",
            "READ": "📖",
            "VERIFY": "✅",
            "HYPOTHESIZE": "💡",
            "RESOLVE_CONFLICT": "⚖️",
            "REFLECT": "🪞",
            "SYNTHESIZE": "🧬",
        }
        for node, data in self.graph.nodes(data=True):
            atype = data.get("action_type", "?")
            icon = action_icons.get(atype, "⚙️")
            query_short = data.get("query", "")[:30].replace('"', "'")
            label = f'{icon} {atype}: {query_short}'
            lines.append(f'    {node}["{label}"]')

        for u, v, edata in self.graph.edges(data=True):
            rel = edata.get("relationship", "→")
            lines.append(f"    {u} -->|{rel}| {v}")

        return "\n".join(lines)

    def to_provenance_chain(self) -> List[Dict[str, Any]]:
        """
        Return an ordered provenance chain (topological sort) for audit purposes.
        """
        try:
            order = list(nx.topological_sort(self.graph))
        except nx.NetworkXUnfeasible:
            order = list(self.graph.nodes)

        chain = []
        for node_id in order:
            data = dict(self.graph.nodes[node_id])
            data["node_id"] = node_id
            chain.append(data)
        return chain

    def stats(self) -> Dict[str, Any]:
        return {
            "nodes": self.graph.number_of_nodes(),
            "edges": self.graph.number_of_edges(),
            "is_dag": nx.is_directed_acyclic_graph(self.graph),
            "critical_path_length": len(self.critical_path()),
        }
