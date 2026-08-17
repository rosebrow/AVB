"""Hypotheses and transparent Bayesian-style updating.

Two views of belief are reported side by side and both are kept honest:

* `posterior` — each hypothesis updated independently against its own
  complement. Values do not sum to 1, which is correct when the explanations
  are not mutually exclusive (an athlete can be both under-recovered and
  mechanically constrained).
* `normalized` — the same posteriors renormalised over the hypothesis set,
  used wherever an actual distribution is required (entropy, information gain).

These are prototype Bayesian-style scores, not validated probabilities.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .causal_graph import CausalGraph, CausalPath
from .evidence import Evidence, EvidenceEngine


@dataclass(frozen=True)
class Hypothesis:
    id: str
    label: str
    prior: float
    mechanism: tuple[str, ...] = field(default_factory=tuple)
    """Node ids, source → outcome, naming the mechanism this hypothesis claims."""

    description: str = ""

    def __post_init__(self) -> None:
        if not 0.0 < self.prior < 1.0:
            raise ValueError(f"prior for {self.id} must be in (0, 1)")


@dataclass(frozen=True)
class Belief:
    hypothesis: Hypothesis
    prior: float
    posterior: float
    normalized: float
    likelihood_ratio: float

    @property
    def id(self) -> str:
        return self.hypothesis.id

    @property
    def label(self) -> str:
        return self.hypothesis.label

    @property
    def delta(self) -> float:
        return self.posterior - self.prior

    @property
    def direction(self) -> str:
        if abs(self.delta) < 1e-9:
            return "unchanged"
        return "raised" if self.delta > 0 else "lowered"


def odds(probability: float) -> float:
    return probability / (1.0 - probability)


def probability(odds_value: float) -> float:
    return odds_value / (1.0 + odds_value)


class HypothesisEngine:
    """Holds the hypothesis set, the evidence, and (optionally) the graph."""

    def __init__(
        self,
        hypotheses: list[Hypothesis],
        evidence: EvidenceEngine | None = None,
        graph: CausalGraph | None = None,
    ) -> None:
        if not hypotheses:
            raise ValueError("at least one hypothesis is required")
        seen: set[str] = set()
        for hypothesis in hypotheses:
            if hypothesis.id in seen:
                raise ValueError(f"duplicate hypothesis id: {hypothesis.id}")
            seen.add(hypothesis.id)
        self.hypotheses = list(hypotheses)
        self.evidence = evidence or EvidenceEngine()
        self.graph = graph

    def __getitem__(self, hypothesis_id: str) -> Hypothesis:
        for hypothesis in self.hypotheses:
            if hypothesis.id == hypothesis_id:
                return hypothesis
        raise KeyError(f"unknown hypothesis: {hypothesis_id}")

    def observe(self, item: Evidence) -> Evidence:
        unknown = [t for t in item.targets if t not in {h.id for h in self.hypotheses}]
        if unknown:
            raise KeyError(f"evidence targets unknown hypotheses: {unknown}")
        return self.evidence.add(item)

    def beliefs(self) -> list[Belief]:
        """Current belief state, strongest posterior first."""
        raw: list[tuple[Hypothesis, float, float]] = []
        for hypothesis in self.hypotheses:
            ratio = self.evidence.net_ratio(hypothesis.id)
            posterior = probability(odds(hypothesis.prior) * ratio)
            raw.append((hypothesis, posterior, ratio))
        total = sum(posterior for _, posterior, _ in raw)
        beliefs = [
            Belief(
                hypothesis=hypothesis,
                prior=hypothesis.prior,
                posterior=posterior,
                normalized=posterior / total if total else 0.0,
                likelihood_ratio=ratio,
            )
            for hypothesis, posterior, ratio in raw
        ]
        beliefs.sort(key=lambda belief: belief.posterior, reverse=True)
        return beliefs

    def distribution(self) -> dict[str, float]:
        """Normalised belief over the hypothesis set."""
        return {belief.id: belief.normalized for belief in self.beliefs()}

    def leading(self) -> Belief:
        return self.beliefs()[0]

    def surviving(self, floor: float = 0.05) -> list[Belief]:
        """Hypotheses the evidence has not yet ruled out.

        Nothing is deleted from the engine; this is a reporting filter, so a
        suppressed explanation can be revived by later contradicting evidence.
        """
        return [belief for belief in self.beliefs() if belief.posterior >= floor]

    def explain(self, hypothesis_id: str) -> str:
        """Human-readable audit trail of how one hypothesis moved."""
        hypothesis = self[hypothesis_id]
        belief = next(b for b in self.beliefs() if b.id == hypothesis_id)
        lines = [
            f"{hypothesis.label}",
            f"  Prior      {belief.prior:.3f}",
            f"  Posterior  {belief.posterior:.3f}  ({belief.direction})",
            f"  Net likelihood ratio  {belief.likelihood_ratio:.3f}",
        ]
        contributions = self.evidence.contributions(hypothesis_id)
        if contributions:
            lines.append("  Evidence:")
            for item, ratio in contributions:
                lines.append(
                    f"    [{item.polarity.value:<11}] LR x{ratio:.3f}"
                    f"  (q={item.quality:.2f} r={item.relevance:.2f})"
                    f"  {item.description}"
                )
        else:
            lines.append("  Evidence: none bearing on this hypothesis")
        if hypothesis.mechanism:
            lines.append(f"  Mechanism: {' -> '.join(hypothesis.mechanism)}")
        return "\n".join(lines)

    def mechanism_path(self, hypothesis_id: str) -> CausalPath | None:
        """The graph path backing a hypothesis, if the graph contains one."""
        hypothesis = self[hypothesis_id]
        if self.graph is None or len(hypothesis.mechanism) < 2:
            return None
        candidates = self.graph.paths(hypothesis.mechanism[0], hypothesis.mechanism[-1])
        wanted = tuple(hypothesis.mechanism)
        for path in candidates:
            if path.nodes == wanted:
                return path
        return candidates[0] if candidates else None
