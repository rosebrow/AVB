"""Evidence representation and likelihood-ratio computation.

Evidence is explicit about three things V0.1 collapsed into a single weight:
what direction it points (polarity), how much the observation can be trusted
(quality) and how much it bears on a given hypothesis (relevance).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from math import log


class Polarity(Enum):
    SUPPORTS = "SUPPORTS"
    CONTRADICTS = "CONTRADICTS"
    NEUTRAL = "NEUTRAL"


def _validate_unit(name: str, value: float) -> float:
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {value}")
    return value


@dataclass(frozen=True)
class Evidence:
    """A single observation and its diagnostic strength.

    `likelihood_ratio` is the raw strength of the observation, expressed as
    P(observation | hypothesis) / P(observation | not hypothesis) for
    supporting evidence. It must be > 1: direction is carried by `polarity`,
    never by a ratio below one, so that a piece of evidence cannot silently
    flip meaning.

    `targets` lists the hypothesis ids the evidence speaks to. Evidence is
    inert (ratio 1.0) for every hypothesis outside that set.
    """

    id: str
    description: str
    polarity: Polarity
    likelihood_ratio: float
    targets: tuple[str, ...]
    quality: float = 1.0
    relevance: float = 1.0
    source: str = "unspecified"
    tags: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.likelihood_ratio <= 1.0:
            raise ValueError(
                "likelihood_ratio must be > 1; use polarity to express direction"
            )
        _validate_unit("quality", self.quality)
        _validate_unit("relevance", self.relevance)
        if not self.targets:
            raise ValueError("evidence must target at least one hypothesis")

    @property
    def credibility(self) -> float:
        """How much of the raw strength survives quality and relevance."""
        return self.quality * self.relevance

    def effective_ratio(self, hypothesis_id: str) -> float:
        """Likelihood ratio actually applied to `hypothesis_id`.

        Discounting is exponential in credibility, so a worthless observation
        (credibility 0) collapses to a ratio of 1.0 and moves nothing, while a
        perfect one applies its full strength.
        """
        if hypothesis_id not in self.targets or self.polarity is Polarity.NEUTRAL:
            return 1.0
        discounted = self.likelihood_ratio**self.credibility
        if self.polarity is Polarity.CONTRADICTS:
            return 1.0 / discounted
        return discounted


class EvidenceEngine:
    """Collects evidence and reports the net ratio applied per hypothesis."""

    def __init__(self, evidence: list[Evidence] | None = None) -> None:
        self._evidence: list[Evidence] = []
        for item in evidence or []:
            self.add(item)

    def __len__(self) -> int:
        return len(self._evidence)

    def __iter__(self):
        return iter(self._evidence)

    @property
    def items(self) -> tuple[Evidence, ...]:
        return tuple(self._evidence)

    def add(self, item: Evidence) -> Evidence:
        if any(existing.id == item.id for existing in self._evidence):
            raise ValueError(f"duplicate evidence id: {item.id}")
        self._evidence.append(item)
        return item

    def for_hypothesis(self, hypothesis_id: str) -> list[Evidence]:
        return [e for e in self._evidence if hypothesis_id in e.targets]

    def net_ratio(self, hypothesis_id: str) -> float:
        ratio = 1.0
        for item in self._evidence:
            ratio *= item.effective_ratio(hypothesis_id)
        return ratio

    def contributions(self, hypothesis_id: str) -> list[tuple[Evidence, float]]:
        """Per-evidence audit trail for one hypothesis, strongest effect first."""
        rows = [
            (item, item.effective_ratio(hypothesis_id))
            for item in self._evidence
            if hypothesis_id in item.targets
        ]
        rows.sort(key=lambda row: abs(log(row[1])), reverse=True)
        return rows
