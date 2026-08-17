"""Counterfactual Engine: what should happen if a mechanism were true.

An intervention is applied to the causal graph and propagated along signed
edges, producing a prediction per observable. Because every hypothesis owns a
mechanism, the same intervention yields different predictions under different
hypotheses — and the observables where those predictions disagree are exactly
the ones worth measuring.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .causal_graph import CausalGraph, NodeType, RelationType
from .hypotheses import HypothesisEngine


class Direction(Enum):
    INCREASE = 1
    NO_CHANGE = 0
    DECREASE = -1

    @classmethod
    def of(cls, value: int) -> Direction:
        if value > 0:
            return cls.INCREASE
        if value < 0:
            return cls.DECREASE
        return cls.NO_CHANGE

    @property
    def arrow(self) -> str:
        return {1: "↑", 0: "·", -1: "↓"}[self.value]


@dataclass(frozen=True)
class Intervention:
    """A hypothetical manipulation of one node, e.g. 'remove the constraint'."""

    node: str
    direction: Direction
    description: str = ""


@dataclass(frozen=True)
class Prediction:
    node: str
    label: str
    direction: Direction
    magnitude: float
    """Strongest path strength from the intervened node, in [0, 1]."""


@dataclass(frozen=True)
class Counterfactual:
    hypothesis_id: str
    intervention: Intervention
    predictions: tuple[Prediction, ...]

    def on(self, node: str) -> Prediction | None:
        for prediction in self.predictions:
            if prediction.node == node:
                return prediction
        return None

    def render(self) -> str:
        head = (
            f"If {self.intervention.description or self.intervention.node} "
            f"({self.hypothesis_id}):"
        )
        rows = [
            f"  {prediction.direction.arrow} {prediction.label}"
            f"  (strength {prediction.magnitude:.2f})"
            for prediction in self.predictions
        ]
        return "\n".join([head, *rows]) if rows else f"{head}\n  no predicted effect"


@dataclass(frozen=True)
class Discriminator:
    """An observable whose predicted direction differs between two hypotheses."""

    node: str
    label: str
    predictions: dict[str, Direction]
    separation: float
    """Largest magnitude difference across the disagreeing hypotheses."""


class CounterfactualEngine:
    def __init__(self, engine: HypothesisEngine) -> None:
        if engine.graph is None:
            raise ValueError("counterfactual reasoning requires a causal graph")
        self.engine = engine
        self.graph: CausalGraph = engine.graph

    def simulate(
        self, hypothesis_id: str, intervention: Intervention
    ) -> Counterfactual:
        """Propagate `intervention` through the mechanism this hypothesis claims.

        Only nodes lying on (or downstream of) the hypothesis's mechanism are
        affected: under a hypothesis, the other mechanisms are held fixed.
        """
        hypothesis = self.engine[hypothesis_id]
        scope = self._scope(hypothesis.mechanism)
        effects = self.graph.downstream(intervention.node)
        predictions: list[Prediction] = []
        for node_id, sign in effects.items():
            if scope and node_id not in scope:
                continue
            paths = self.graph.paths(intervention.node, node_id)
            magnitude = max((path.strength for path in paths), default=0.0)
            predictions.append(
                Prediction(
                    node=node_id,
                    label=self.graph.node(node_id).label,
                    direction=Direction.of(sign * intervention.direction.value),
                    magnitude=magnitude,
                )
            )
        predictions.sort(key=lambda prediction: prediction.magnitude, reverse=True)
        return Counterfactual(hypothesis_id, intervention, tuple(predictions))

    def _scope(self, mechanism: tuple[str, ...]) -> set[str]:
        """Mechanism nodes plus the readouts that report on them."""
        if not mechanism:
            return set()
        scope = set(mechanism)
        readouts = (RelationType.INDICATES, RelationType.BIASES)
        for node_id in mechanism:
            for edge in self.graph.successors(node_id):
                if edge.relation in readouts:
                    scope.add(edge.target)
        return scope

    def compare(self, interventions: dict[str, Intervention]) -> list[Counterfactual]:
        """Simulate one intervention per hypothesis, in belief order."""
        order = [belief.id for belief in self.engine.beliefs()]
        return [
            self.simulate(hypothesis_id, interventions[hypothesis_id])
            for hypothesis_id in order
            if hypothesis_id in interventions
        ]

    def discriminators(
        self, interventions: dict[str, Intervention]
    ) -> list[Discriminator]:
        """Observables that separate the competing mechanisms.

        These are the counterfactual counterpart of information gain: nodes
        where two hypotheses predict opposite (or unequal) responses.
        """
        counterfactuals = self.compare(interventions)
        observable_types = (NodeType.OBSERVABLE, NodeType.OUTCOME)
        rows: list[Discriminator] = []
        for node in self.graph.nodes:
            if node.type not in observable_types:
                continue
            directions: dict[str, Direction] = {}
            magnitudes: list[float] = []
            for counterfactual in counterfactuals:
                prediction = counterfactual.on(node.id)
                directions[counterfactual.hypothesis_id] = (
                    prediction.direction if prediction else Direction.NO_CHANGE
                )
                magnitudes.append(prediction.magnitude if prediction else 0.0)
            if len(set(directions.values())) < 2:
                continue
            rows.append(
                Discriminator(
                    node=node.id,
                    label=node.label,
                    predictions=directions,
                    separation=max(magnitudes) - min(magnitudes),
                )
            )
        rows.sort(
            key=lambda row: (len(set(row.predictions.values())), row.separation),
            reverse=True,
        )
        return rows
