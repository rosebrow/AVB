"""Command line entry point: `python -m hsi <command>`."""

from __future__ import annotations

import argparse
import json
import sys

from .agent import HSIAgent
from .reporting import CAVEAT
from .scenarios.performance_decline import build_agent


def _agent(_: argparse.Namespace) -> HSIAgent:
    return build_agent()


def cmd_report(args: argparse.Namespace) -> int:
    print(_agent(args).report(limit=args.limit))
    return 0


def cmd_explain(args: argparse.Namespace) -> int:
    agent = _agent(args)
    target = args.hypothesis or agent.leading().id
    print(agent.explain(target))
    return 0


def cmd_next(args: argparse.Namespace) -> int:
    agent = _agent(args)
    for index, value in enumerate(agent.next_actions(args.limit), start=1):
        measurement = value.measurement
        print(f"{index}. {measurement.label}")
        print(
            f"     expected information gain {value.expected_information_gain:.3f} bits"
            f" | cost {measurement.cost:.2f} | utility {value.utility:.3f}"
        )
        if measurement.rationale:
            print(f"     {measurement.rationale}")
    return 0


def cmd_counterfactuals(args: argparse.Namespace) -> int:
    agent = _agent(args)
    for counterfactual in agent.counterfactuals():
        print(counterfactual.render())
        print()
    return 0


def cmd_json(args: argparse.Namespace) -> int:
    agent = _agent(args)
    payload = {
        "question": agent.question,
        "caveat": CAVEAT,
        "beliefs": [
            {
                "id": belief.id,
                "label": belief.label,
                "prior": round(belief.prior, 6),
                "posterior": round(belief.posterior, 6),
                "normalized": round(belief.normalized, 6),
                "likelihood_ratio": round(belief.likelihood_ratio, 6),
            }
            for belief in agent.beliefs()
        ],
        "next_actions": [
            {
                "id": value.measurement.id,
                "label": value.measurement.label,
                "expected_information_gain": round(value.expected_information_gain, 6),
                "cost": value.measurement.cost,
                "feasibility": value.measurement.feasibility,
                "utility": round(value.utility, 6),
            }
            for value in agent.next_actions(args.limit)
        ],
    }
    print(json.dumps(payload, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hsi", description=__doc__)
    parser.add_argument(
        "--limit", type=int, default=5, help="how many next actions to show"
    )
    subparsers = parser.add_subparsers(dest="command")

    subparsers.add_parser("report", help="full investigation report").set_defaults(
        func=cmd_report
    )
    explain = subparsers.add_parser("explain", help="audit trail for one hypothesis")
    explain.add_argument("hypothesis", nargs="?", help="hypothesis id")
    explain.set_defaults(func=cmd_explain)
    subparsers.add_parser("next", help="ranked next measurements").set_defaults(
        func=cmd_next
    )
    subparsers.add_parser(
        "counterfactuals", help="predicted signature of each mechanism"
    ).set_defaults(func=cmd_counterfactuals)
    subparsers.add_parser("json", help="machine-readable state").set_defaults(
        func=cmd_json
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        args.func = cmd_report
        args.hypothesis = None
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
