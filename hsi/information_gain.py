"""Information-Gain Engine: what should we measure next, and why.

Rather than emitting a fixed checklist, each candidate measurement is scored by
how much it is expected to move the hypothesis distribution:

    hypotheses -> candidate measurement -> possible outcomes
      -> posterior under each outcome -> expected information gain
      -> cost / feasibility -> next best action
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import log2

from .hypotheses import HypothesisEngine


def entropy(distribution: dict[str, float]) -> float:
    """Shannon entropy in bits of a (normalised) belief distribution."""
    total = sum(distribution.values())
    if total <= 0:
        return 0.0
    return -sum((p / total) * log2(p / total) for p in distribution.values() if p > 0)


@dataclass(frozen=True)
class Outcome:
    """One possible result of a measurement, with its per-hypothesis likelihood."""

    id: str
    description: str
    likelihoods: dict[str, float]
    """P(outcome | hypothesis) for each hypothesis id."""


@dataclass(frozen=True)
class Measurement:
    id: str
    label: str
    outcomes: tuple[Outcome, ...]
    cost: float = 1.0
    """Relative burden of acquiring it (time, money, athlete load). Must be > 0."""

    feasibility: float = 1.0
    """Probability the measurement can actually be obtained, in (0, 1]."""

    rationale: str = ""
    tags: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if len(self.outcomes) < 2:
            raise ValueError("a measurement needs at least two possible outcomes")
        if self.cost <= 0:
            raise ValueError("cost must be > 0")
        if not 0.0 < self.feasibility <= 1.0:
            raise ValueError("feasibility must be in (0, 1]")


@dataclass(frozen=True)
class OutcomeProjection:
    outcome: Outcome
    probability: float
    posterior: dict[str, float]
    entropy: float


@dataclass(frozen=True)
class MeasurementValue:
    measurement: Measurement
    prior_entropy: float
    expected_entropy: float
    projections: tuple[OutcomeProjection, ...]

    @property
    def expected_information_gain(self) -> float:
        """Mutual information between the measurement and the hypothesis set."""
        return max(0.0, self.prior_entropy - self.expected_entropy)

    @property
    def utility(self) -> float:
        """Information gain adjusted for how hard the measurement is to get."""
        return (
            self.expected_information_gain
            * self.measurement.feasibility
            / self.measurement.cost
        )

    @property
    def most_discriminating(self) -> OutcomeProjection:
        return min(self.projections, key=lambda projection: projection.entropy)


class InformationGainEngine:
    """Ranks candidate measurements by expected information gain."""

    def __init__(
        self, engine: HypothesisEngine, measurements: list[Measurement] | None = None
    ) -> None:
        self.engine = engine
        self.measurements: list[Measurement] = []
        for measurement in measurements or []:
            self.add(measurement)

    def add(self, measurement: Measurement) -> Measurement:
        known = {hypothesis.id for hypothesis in self.engine.hypotheses}
        for outcome in measurement.outcomes:
            unknown = set(outcome.likelihoods) - known
            if unknown:
                raise KeyError(
                    f"{measurement.id}/{outcome.id} references unknown "
                    f"hypotheses: {sorted(unknown)}"
                )
            if any(value < 0 for value in outcome.likelihoods.values()):
                raise ValueError("likelihoods must be non-negative")
        self.measurements.append(measurement)
        return measurement

    def value_of(self, measurement: Measurement) -> MeasurementValue:
        belief = self.engine.distribution()
        prior_entropy = entropy(belief)

        projections: list[OutcomeProjection] = []
        for outcome in measurement.outcomes:
            joint = {
                hypothesis_id: belief[hypothesis_id]
                * outcome.likelihoods.get(hypothesis_id, 1.0)
                for hypothesis_id in belief
            }
            marginal = sum(joint.values())
            if marginal <= 0:
                continue
            posterior = {key: value / marginal for key, value in joint.items()}
            projections.append(
                OutcomeProjection(
                    outcome=outcome,
                    probability=marginal,
                    posterior=posterior,
                    entropy=entropy(posterior),
                )
            )

        total = sum(projection.probability for projection in projections)
        if total <= 0:
            raise ValueError(f"{measurement.id} has zero total outcome probability")
        normalized = [
            OutcomeProjection(
                outcome=projection.outcome,
                probability=projection.probability / total,
                posterior=projection.posterior,
                entropy=projection.entropy,
            )
            for projection in projections
        ]
        expected_entropy = sum(
            projection.probability * projection.entropy for projection in normalized
        )
        return MeasurementValue(
            measurement=measurement,
            prior_entropy=prior_entropy,
            expected_entropy=expected_entropy,
            projections=tuple(normalized),
        )

    def rank(self, by: str = "utility") -> list[MeasurementValue]:
        if by not in ("utility", "information"):
            raise ValueError("by must be 'utility' or 'information'")
        values = [self.value_of(measurement) for measurement in self.measurements]
        key = (
            (lambda value: value.utility)
            if by == "utility"
            else (lambda value: value.expected_information_gain)
        )
        values.sort(key=key, reverse=True)
        return values

    def next_best_action(self, by: str = "utility") -> MeasurementValue:
        ranked = self.rank(by=by)
        if not ranked:
            raise ValueError("no candidate measurements registered")
        return ranked[0]
