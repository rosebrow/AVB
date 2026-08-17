"""Reference scenario: an unexplained decline in sprint performance.

This is the worked example behind the HSI V0.2 write-up. The evidence in hand
confirms that the decline is real and not an artifact, but it does *not*
separate the physiological explanations from each other — which is precisely
why the information-gain engine matters.
"""

from __future__ import annotations

from ..agent import HSIAgent
from ..causal_graph import CausalGraph, GraphBuilder, NodeType, RelationType
from ..counterfactual import Direction, Intervention
from ..evidence import Evidence, Polarity
from ..hypotheses import Hypothesis
from ..information_gain import Measurement, Outcome

OUTCOME = "performance"


def build_graph() -> CausalGraph:
    builder = GraphBuilder()
    (
        builder.node("training_load", "Training Load", NodeType.STATE)
        .node("recovery", "Recovery", NodeType.STATE)
        .node("neuromuscular_state", "Neuromuscular State", NodeType.STATE)
        .node("mechanical_state", "Mechanical State", NodeType.STATE)
        .node("metabolic_state", "Metabolic / Nutritional State", NodeType.STATE)
        .node("environment", "Environmental Load", NodeType.CONTEXT)
        .node("measurement_process", "Measurement Process", NodeType.ARTIFACT)
        .node(OUTCOME, "Performance", NodeType.OUTCOME)
        .node("sprint_time", "Recorded Sprint Time", NodeType.OBSERVABLE)
        .node(
            "force_expression",
            "Countermovement Jump / Force Plate",
            NodeType.OBSERVABLE,
        )
        .node("recovery_markers", "HRV & Sleep Markers", NodeType.OBSERVABLE)
        .node("joint_rom", "Ankle / Hip Range of Motion", NodeType.OBSERVABLE)
        .node("load_trajectory", "Weekly Load Trajectory", NodeType.OBSERVABLE)
    )
    (
        builder.edge(
            "training_load",
            "recovery",
            RelationType.CAUSES,
            -1,
            0.8,
            "excess load erodes recovery",
        )
        .edge("recovery", "neuromuscular_state", RelationType.CAUSES, 1, 0.85)
        .edge("neuromuscular_state", OUTCOME, RelationType.CAUSES, 1, 0.9)
        .edge(
            "mechanical_state",
            OUTCOME,
            RelationType.CONSTRAINS,
            1,
            0.75,
            "restricted mechanics cap acceleration",
        )
        .edge("metabolic_state", "neuromuscular_state", RelationType.CAUSES, 1, 0.6)
        .edge(
            "environment",
            OUTCOME,
            RelationType.MODULATES,
            -1,
            0.5,
            "heat and altitude blunt output",
        )
        .edge(
            OUTCOME,
            "sprint_time",
            RelationType.INDICATES,
            -1,
            0.95,
            "better performance means lower time",
        )
        .edge(
            "measurement_process",
            "sprint_time",
            RelationType.BIASES,
            1,
            0.9,
            "timing method shifts the recorded value only",
        )
        .edge("neuromuscular_state", "force_expression", RelationType.INDICATES, 1, 0.8)
        .edge("recovery", "recovery_markers", RelationType.INDICATES, 1, 0.7)
        .edge("mechanical_state", "joint_rom", RelationType.INDICATES, 1, 0.8)
        .edge("training_load", "load_trajectory", RelationType.INDICATES, 1, 0.9)
    )
    return builder.build()


HYPOTHESES = [
    Hypothesis(
        "mechanical_constraint",
        "Mechanical constraint",
        0.200,
        ("mechanical_state", OUTCOME),
        "Restricted mechanics are capping acceleration.",
    ),
    Hypothesis(
        "training_load_mismatch",
        "Training-load mismatch",
        0.180,
        ("training_load", "recovery", "neuromuscular_state", OUTCOME),
        "Prescribed load has outrun the athlete's capacity to absorb it.",
    ),
    Hypothesis(
        "recovery_limitation",
        "Recovery limitation",
        0.180,
        ("recovery", "neuromuscular_state", OUTCOME),
        "Recovery is the binding constraint regardless of load.",
    ),
    Hypothesis(
        "neuromuscular_fatigue",
        "Neuromuscular fatigue",
        0.140,
        ("neuromuscular_state", OUTCOME),
        "Force expression itself is depressed.",
    ),
    Hypothesis(
        "metabolic_nutritional",
        "Metabolic/nutritional",
        0.100,
        ("metabolic_state", "neuromuscular_state", OUTCOME),
        "Energy availability is limiting output.",
    ),
    Hypothesis(
        "environmental",
        "Environmental",
        0.080,
        ("environment", OUTCOME),
        "External conditions account for the drop.",
    ),
    Hypothesis(
        "measurement_artifact",
        "Measurement artifact",
        0.120,
        ("measurement_process", "sprint_time"),
        "The decline is in the measurement, not the athlete.",
    ),
]

PHYSIOLOGICAL = tuple(
    hypothesis.id
    for hypothesis in HYPOTHESES
    if hypothesis.id != "measurement_artifact"
)

EVIDENCE = [
    Evidence(
        id="decline_vs_baseline",
        description="Sprint performance is down against a six-week baseline.",
        polarity=Polarity.SUPPORTS,
        likelihood_ratio=1.8,
        targets=PHYSIOLOGICAL,
        source="training log",
    ),
    Evidence(
        id="decline_persists",
        description="The decline persists across sessions; it is not a one-off.",
        polarity=Polarity.SUPPORTS,
        likelihood_ratio=1.4,
        targets=PHYSIOLOGICAL,
        source="training log",
    ),
    Evidence(
        id="two_timing_systems",
        description="Decline reproduced on two independent timing systems.",
        polarity=Polarity.CONTRADICTS,
        likelihood_ratio=2.0,
        targets=("measurement_artifact",),
        source="timing gates + video",
    ),
]


def _binary(
    measurement_id: str,
    label: str,
    positive: tuple[str, str],
    negative_description: str,
    likelihoods: dict[str, float],
    cost: float,
    feasibility: float,
    rationale: str,
) -> Measurement:
    """Build a two-outcome measurement from P(positive outcome | hypothesis)."""
    positive_id, positive_description = positive
    return Measurement(
        id=measurement_id,
        label=label,
        outcomes=(
            Outcome(positive_id, positive_description, dict(likelihoods)),
            Outcome(
                f"not_{positive_id}",
                negative_description,
                {key: 1.0 - value for key, value in likelihoods.items()},
            ),
        ),
        cost=cost,
        feasibility=feasibility,
        rationale=rationale,
    )


MEASUREMENTS = [
    _binary(
        "standardized_retest",
        "Standardize and repeat the performance measurement",
        ("reproduced", "Decline reproduced under a standardized protocol"),
        "Decline disappears under a standardized protocol",
        {
            "mechanical_constraint": 0.92,
            "training_load_mismatch": 0.90,
            "recovery_limitation": 0.90,
            "neuromuscular_fatigue": 0.90,
            "metabolic_nutritional": 0.88,
            "environmental": 0.55,
            "measurement_artifact": 0.10,
        },
        cost=0.20,
        feasibility=0.95,
        rationale="Cheapest available test; closes out artifact and environment.",
    ),
    _binary(
        "load_trajectory",
        "Quantify the training-load trajectory",
        ("load_spike", "Recent load spike or sharp ramp identified"),
        "Load has been stable across the window",
        {
            "mechanical_constraint": 0.25,
            "training_load_mismatch": 0.88,
            "recovery_limitation": 0.55,
            "neuromuscular_fatigue": 0.50,
            "metabolic_nutritional": 0.30,
            "environmental": 0.20,
            "measurement_artifact": 0.20,
        },
        cost=0.30,
        feasibility=0.90,
        rationale="Retrospective data already exists; separates load from recovery.",
    ),
    _binary(
        "nm_readiness",
        "Obtain an independent neuromuscular readiness measure",
        ("depressed_force", "Force expression depressed vs. athlete's norm"),
        "Force expression within normal range",
        {
            "mechanical_constraint": 0.30,
            "training_load_mismatch": 0.75,
            "recovery_limitation": 0.78,
            "neuromuscular_fatigue": 0.92,
            "metabolic_nutritional": 0.60,
            "environmental": 0.25,
            "measurement_artifact": 0.15,
        },
        cost=0.50,
        feasibility=0.85,
        rationale="Reads the shared neuromuscular node the mechanisms route through.",
    ),
    _binary(
        "recovery_profile",
        "Characterize recovery changes",
        ("impaired_recovery", "HRV and sleep markers degraded"),
        "Recovery markers unchanged",
        {
            "mechanical_constraint": 0.20,
            "training_load_mismatch": 0.72,
            "recovery_limitation": 0.90,
            "neuromuscular_fatigue": 0.45,
            "metabolic_nutritional": 0.50,
            "environmental": 0.30,
            "measurement_artifact": 0.15,
        },
        cost=0.60,
        feasibility=0.85,
        rationale="Distinguishes a recovery limiter from pure load mismatch.",
    ),
    _binary(
        "mechanical_assessment",
        "Measure mechanical variables that could constrain acceleration",
        ("restricted", "Range of motion or kinetics restricted"),
        "Mechanics within normal range",
        {
            "mechanical_constraint": 0.88,
            "training_load_mismatch": 0.25,
            "recovery_limitation": 0.22,
            "neuromuscular_fatigue": 0.25,
            "metabolic_nutritional": 0.15,
            "environmental": 0.15,
            "measurement_artifact": 0.15,
        },
        cost=0.95,
        feasibility=0.70,
        rationale="Directly tests the leading hypothesis but needs lab access.",
    ),
]

INTERVENTIONS = {
    "mechanical_constraint": Intervention(
        "mechanical_state", Direction.INCREASE, "the mechanical constraint were removed"
    ),
    "training_load_mismatch": Intervention(
        "training_load", Direction.DECREASE, "training load were cut back"
    ),
    "recovery_limitation": Intervention(
        "recovery", Direction.INCREASE, "recovery were restored"
    ),
    "neuromuscular_fatigue": Intervention(
        "neuromuscular_state", Direction.INCREASE, "neuromuscular state were restored"
    ),
    "metabolic_nutritional": Intervention(
        "metabolic_state", Direction.INCREASE, "energy availability were corrected"
    ),
    "environmental": Intervention(
        "environment", Direction.DECREASE, "environmental load were removed"
    ),
    "measurement_artifact": Intervention(
        "measurement_process", Direction.DECREASE, "the measurement bias were removed"
    ),
}


def build_agent(with_evidence: bool = True) -> HSIAgent:
    agent = HSIAgent(
        name="HSI V0.2 — Evidence + Causal Graph",
        question="Why has this athlete's sprint performance declined?",
        graph=build_graph(),
        hypotheses=list(HYPOTHESES),
        measurements=list(MEASUREMENTS),
        interventions=dict(INTERVENTIONS),
    )
    if with_evidence:
        agent.observe(*EVIDENCE)
    return agent
