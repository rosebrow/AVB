"""Plain-text rendering helpers for HSI output."""

from __future__ import annotations

from collections.abc import Sequence

from .causal_graph import CausalGraph, CausalPath
from .hypotheses import Belief
from .information_gain import MeasurementValue

CAVEAT = (
    "Prototype Bayesian-style scores, not validated probabilities. Posteriors are "
    "computed per hypothesis and are not mutually exclusive, so they do not sum to 1."
)


def table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    widths = [len(header) for header in headers]
    for row in rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))

    def line(cells: Sequence[str]) -> str:
        return "  ".join(cell.ljust(widths[index]) for index, cell in enumerate(cells))

    rule = "  ".join("-" * width for width in widths)
    return "\n".join([line(headers), rule, *(line(row).rstrip() for row in rows)])


def belief_table(beliefs: Sequence[Belief]) -> str:
    rows = [
        [
            belief.label,
            f"{belief.prior:.3f}",
            f"{belief.posterior:.3f}",
            f"{belief.normalized:.3f}",
            f"x{belief.likelihood_ratio:.2f}",
        ]
        for belief in beliefs
    ]
    return table(["Hypothesis", "Prior", "Posterior", "Normalized", "Net LR"], rows)


def measurement_table(values: Sequence[MeasurementValue]) -> str:
    rows = [
        [
            f"{index}.",
            value.measurement.label,
            f"{value.expected_information_gain:.3f}",
            f"{value.measurement.cost:.2f}",
            f"{value.measurement.feasibility:.2f}",
            f"{value.utility:.3f}",
        ]
        for index, value in enumerate(values, start=1)
    ]
    return table(["#", "Measurement", "EIG (bits)", "Cost", "Feas.", "Utility"], rows)


def mechanisms(graph: CausalGraph, paths: Sequence[CausalPath]) -> str:
    blocks = [path.render(graph) for path in paths]
    return "\n\nand:\n\n".join(blocks)


def heading(text: str) -> str:
    return f"{text}\n{'=' * len(text)}"
