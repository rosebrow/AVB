"""Typed causal graph: nodes, typed directed relationships, mechanistic paths.

The graph is what lets HSI reason about mechanisms instead of correlations:
a hypothesis is anchored to a path through this graph, and a counterfactual is
a walk along the same edges with signs multiplied.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum


class NodeType(Enum):
    STATE = "STATE"
    """A latent condition of the system (e.g. recovery status)."""

    OBSERVABLE = "OBSERVABLE"
    """Something that can actually be measured."""

    OUTCOME = "OUTCOME"
    """The variable under investigation."""

    CONTEXT = "CONTEXT"
    """An external condition acting on the system (e.g. heat, altitude)."""

    ARTIFACT = "ARTIFACT"
    """A property of the measurement process rather than of the athlete."""


class RelationType(Enum):
    CAUSES = "CAUSES"
    MODULATES = "MODULATES"
    CONSTRAINS = "CONSTRAINS"
    INDICATES = "INDICATES"
    """Node is a readout of another node, not a cause of it."""

    BIASES = "BIASES"
    """Node distorts the recorded value without changing the true value."""


@dataclass(frozen=True)
class Node:
    id: str
    label: str
    type: NodeType
    description: str = ""


@dataclass(frozen=True)
class Edge:
    source: str
    target: str
    relation: RelationType
    sign: int = 1
    """+1 if an increase in source increases target, -1 if it decreases it."""

    strength: float = 1.0
    """Relative magnitude of the mechanism, in [0, 1]."""

    note: str = ""

    def __post_init__(self) -> None:
        if self.sign not in (1, -1):
            raise ValueError("sign must be +1 or -1")
        if not 0.0 <= self.strength <= 1.0:
            raise ValueError("strength must be in [0, 1]")


@dataclass(frozen=True)
class CausalPath:
    """A directed chain of edges from a source node to a target node."""

    edges: tuple[Edge, ...]

    @property
    def nodes(self) -> tuple[str, ...]:
        if not self.edges:
            return ()
        return (self.edges[0].source,) + tuple(edge.target for edge in self.edges)

    @property
    def sign(self) -> int:
        total = 1
        for edge in self.edges:
            total *= edge.sign
        return total

    @property
    def strength(self) -> float:
        total = 1.0
        for edge in self.edges:
            total *= edge.strength
        return total

    def render(self, graph: CausalGraph, indent: str = "") -> str:
        lines = []
        for position, node_id in enumerate(self.nodes):
            if position:
                edge = self.edges[position - 1]
                arrow = "↓" if edge.sign > 0 else "↓ (inverse)"
                lines.append(f"{indent}      {arrow}  [{edge.relation.value.lower()}]")
            lines.append(f"{indent}{graph.node(node_id).label}")
        return "\n".join(lines)


class CausalGraph:
    def __init__(self) -> None:
        self._nodes: dict[str, Node] = {}
        self._edges: list[Edge] = []
        self._out: dict[str, list[Edge]] = {}

    @property
    def nodes(self) -> tuple[Node, ...]:
        return tuple(self._nodes.values())

    @property
    def edges(self) -> tuple[Edge, ...]:
        return tuple(self._edges)

    def add_node(self, node: Node) -> Node:
        if node.id in self._nodes:
            raise ValueError(f"duplicate node id: {node.id}")
        self._nodes[node.id] = node
        self._out[node.id] = []
        return node

    def add_edge(self, edge: Edge) -> Edge:
        for endpoint in (edge.source, edge.target):
            if endpoint not in self._nodes:
                raise KeyError(f"unknown node: {endpoint}")
        self._edges.append(edge)
        self._out[edge.source].append(edge)
        return edge

    def node(self, node_id: str) -> Node:
        try:
            return self._nodes[node_id]
        except KeyError as exc:
            raise KeyError(f"unknown node: {node_id}") from exc

    def nodes_of_type(self, node_type: NodeType) -> tuple[Node, ...]:
        return tuple(n for n in self._nodes.values() if n.type is node_type)

    def successors(self, node_id: str) -> tuple[Edge, ...]:
        self.node(node_id)
        return tuple(self._out[node_id])

    def paths(self, source: str, target: str, max_length: int = 8) -> list[CausalPath]:
        """All simple directed paths from `source` to `target`."""
        self.node(source)
        self.node(target)
        found: list[CausalPath] = []
        queue: deque[tuple[str, tuple[Edge, ...], frozenset[str]]] = deque(
            [(source, (), frozenset({source}))]
        )
        while queue:
            current, walked, seen = queue.popleft()
            if current == target and walked:
                found.append(CausalPath(walked))
                continue
            if len(walked) >= max_length:
                continue
            for edge in self._out[current]:
                if edge.target in seen:
                    continue
                queue.append((edge.target, walked + (edge,), seen | {edge.target}))
        found.sort(key=lambda path: (len(path.edges), -path.strength))
        return found

    def downstream(self, node_id: str) -> dict[str, int]:
        """Reachable nodes mapped to the sign of their strongest path."""
        effects: dict[str, tuple[int, float]] = {}
        for node in self._nodes:
            if node == node_id:
                continue
            for path in self.paths(node_id, node):
                current = effects.get(node)
                if current is None or path.strength > current[1]:
                    effects[node] = (path.sign, path.strength)
        return {node: sign for node, (sign, _) in effects.items()}

    def describe_mechanisms(self, target: str) -> list[CausalPath]:
        """Every path that terminates at `target`, longest mechanism first."""
        paths: list[CausalPath] = []
        for node in self._nodes:
            if node == target:
                continue
            paths.extend(self.paths(node, target))
        paths.sort(key=lambda path: (-len(path.edges), -path.strength))
        return paths


@dataclass
class GraphBuilder:
    """Small convenience wrapper for declaring a graph in one expression."""

    graph: CausalGraph = field(default_factory=CausalGraph)

    def node(
        self, node_id: str, label: str, node_type: NodeType, description: str = ""
    ) -> GraphBuilder:
        self.graph.add_node(Node(node_id, label, node_type, description))
        return self

    def edge(
        self,
        source: str,
        target: str,
        relation: RelationType,
        sign: int = 1,
        strength: float = 1.0,
        note: str = "",
    ) -> GraphBuilder:
        self.graph.add_edge(Edge(source, target, relation, sign, strength, note))
        return self

    def build(self) -> CausalGraph:
        return self.graph
