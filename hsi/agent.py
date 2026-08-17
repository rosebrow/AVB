"""HSI agent: the loop that ties evidence, causality and action selection together.

observe evidence -> update hypotheses -> rank what to measure next
                 -> predict counterfactual signatures -> repeat
"""

from __future__ import annotations

from .causal_graph import CausalGraph, NodeType
from .counterfactual import Counterfactual, CounterfactualEngine, Intervention
from .evidence import Evidence, EvidenceEngine
from .hypotheses import Belief, Hypothesis, HypothesisEngine
from .information_gain import InformationGainEngine, Measurement, MeasurementValue
from .reporting import (
    CAVEAT,
    belief_table,
    heading,
    measurement_table,
    mechanisms,
)


class HSIAgent:
    """Evidence-aware causal reasoning agent.

    The agent never collapses to a single answer: competing explanations stay
    in the belief state, and its primary output is the next question worth
    asking rather than a verdict.
    """

    def __init__(
        self,
        name: str,
        question: str,
        graph: CausalGraph,
        hypotheses: list[Hypothesis],
        measurements: list[Measurement] | None = None,
        interventions: dict[str, Intervention] | None = None,
    ) -> None:
        self.name = name
        self.question = question
        self.graph = graph
        self.hypothesis_engine = HypothesisEngine(
            hypotheses, EvidenceEngine(), graph=graph
        )
        self.information_gain = InformationGainEngine(
            self.hypothesis_engine, measurements or []
        )
        self.counterfactual = CounterfactualEngine(self.hypothesis_engine)
        self.interventions = dict(interventions or {})

    # -- inputs ---------------------------------------------------------
    def observe(self, *evidence: Evidence) -> HSIAgent:
        for item in evidence:
            self.hypothesis_engine.observe(item)
        return self

    def consider(self, *measurements: Measurement) -> HSIAgent:
        for measurement in measurements:
            self.information_gain.add(measurement)
        return self

    # -- outputs --------------------------------------------------------
    def beliefs(self) -> list[Belief]:
        return self.hypothesis_engine.beliefs()

    def leading(self) -> Belief:
        return self.hypothesis_engine.leading()

    def explain(self, hypothesis_id: str) -> str:
        return self.hypothesis_engine.explain(hypothesis_id)

    def next_actions(self, limit: int = 5) -> list[MeasurementValue]:
        return self.information_gain.rank()[:limit]

    def counterfactuals(self) -> list[Counterfactual]:
        return self.counterfactual.compare(self.interventions)

    def report(self, limit: int = 5) -> str:
        """Full human-readable state of the investigation."""
        sections = [
            heading(self.name),
            f"Question: {self.question}",
            "",
            heading("Mechanistic paths"),
            mechanisms(self.graph, self._mechanism_paths()),
            "",
            heading("Hypotheses"),
            belief_table(self.beliefs()),
            "",
            f"note: {CAVEAT}",
            "",
            heading("What to acquire next"),
            measurement_table(self.next_actions(limit)),
        ]
        counterfactuals = self.counterfactuals()
        if counterfactuals:
            sections += ["", heading("Counterfactual signatures")]
            sections += [item.render() for item in counterfactuals]
            discriminators = self.counterfactual.discriminators(self.interventions)
            if discriminators:
                sections += ["", "Observables that separate the mechanisms:"]
                sections += [
                    "  "
                    + row.label
                    + ": "
                    + ", ".join(
                        f"{hypothesis_id} {direction.arrow}"
                        for hypothesis_id, direction in row.predictions.items()
                    )
                    for row in discriminators
                ]
        return "\n".join(sections)

    def _mechanism_paths(self, limit: int = 2):
        """The most distinct mechanisms terminating at the outcome.

        Longest first, then whichever remaining path overlaps least with the
        mechanisms already shown, so the summary spans the graph instead of
        repeating sub-chains of one route.
        """
        outcomes = self.graph.nodes_of_type(NodeType.OUTCOME)
        if not outcomes:
            return []
        candidates = self.graph.describe_mechanisms(outcomes[0].id)
        if not candidates:
            return []
        chosen = [candidates[0]]
        covered = set(candidates[0].nodes)
        for _ in range(limit - 1):
            remaining = [path for path in candidates if path not in chosen]
            if not remaining:
                break
            best = min(
                remaining,
                key=lambda path: (len(covered & set(path.nodes)), -len(path.edges)),
            )
            chosen.append(best)
            covered |= set(best.nodes)
        return chosen
