"""The published HSI V0.2 output is a regression test."""

import json

import pytest

from hsi.cli import main
from hsi.scenarios.performance_decline import build_agent

PUBLISHED = {
    "mechanical_constraint": (0.200, 0.387),
    "training_load_mismatch": (0.180, 0.356),
    "recovery_limitation": (0.180, 0.356),
    "neuromuscular_fatigue": (0.140, 0.291),
    "metabolic_nutritional": (0.100, 0.219),
    "environmental": (0.080, 0.180),
    "measurement_artifact": (0.120, 0.064),
}

PUBLISHED_PRIORITIES = [
    "standardized_retest",
    "load_trajectory",
    "nm_readiness",
    "recovery_profile",
    "mechanical_assessment",
]


def test_scenario_reproduces_published_posteriors():
    beliefs = {belief.id: belief for belief in build_agent().beliefs()}
    for hypothesis_id, (prior, posterior) in PUBLISHED.items():
        assert beliefs[hypothesis_id].prior == pytest.approx(prior)
        assert beliefs[hypothesis_id].posterior == pytest.approx(posterior, abs=5e-4)


def test_evidence_demotes_the_artifact_without_eliminating_it():
    artifact = next(
        belief
        for belief in build_agent().beliefs()
        if belief.id == "measurement_artifact"
    )
    assert artifact.posterior < artifact.prior
    assert artifact.posterior > 0.0


def test_all_competing_explanations_stay_alive():
    agent = build_agent()
    assert len(agent.beliefs()) == len(PUBLISHED)
    assert len(agent.hypothesis_engine.surviving(floor=0.05)) == len(PUBLISHED)
    assert [belief.id for belief in agent.hypothesis_engine.surviving(floor=0.10)] == [
        key for key in PUBLISHED if key != "measurement_artifact"
    ]
    assert agent.leading().id == "mechanical_constraint"


def test_information_gain_reproduces_the_published_priority_order():
    ranked = [value.measurement.id for value in build_agent().next_actions(5)]
    assert ranked == PUBLISHED_PRIORITIES


def test_report_and_cli_render(capsys):
    report = build_agent().report()
    assert "Mechanistic paths" in report
    assert "not validated probabilities" in report

    assert main(["json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["beliefs"][0]["posterior"] == pytest.approx(0.387, abs=5e-4)
