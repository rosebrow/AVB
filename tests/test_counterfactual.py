from hsi import CounterfactualEngine, Direction
from hsi.scenarios.performance_decline import INTERVENTIONS, build_agent


def test_removing_a_constraint_predicts_the_outcome_improves():
    agent = build_agent()
    engine = CounterfactualEngine(agent.hypothesis_engine)
    result = engine.simulate(
        "mechanical_constraint", INTERVENTIONS["mechanical_constraint"]
    )
    assert result.on("performance").direction is Direction.INCREASE
    assert result.on("sprint_time").direction is Direction.DECREASE


def test_inverse_edges_flip_the_predicted_direction():
    agent = build_agent()
    engine = CounterfactualEngine(agent.hypothesis_engine)
    result = engine.simulate(
        "training_load_mismatch", INTERVENTIONS["training_load_mismatch"]
    )
    assert result.on("recovery").direction is Direction.INCREASE
    assert result.on("performance").direction is Direction.INCREASE


def test_a_hypothesis_only_predicts_along_its_own_mechanism():
    agent = build_agent()
    engine = CounterfactualEngine(agent.hypothesis_engine)
    mechanical = engine.simulate(
        "mechanical_constraint", INTERVENTIONS["mechanical_constraint"]
    )
    assert mechanical.on("recovery_markers") is None
    assert mechanical.on("joint_rom").direction is Direction.INCREASE


def test_measurement_artifact_moves_the_reading_but_not_the_athlete():
    agent = build_agent()
    engine = CounterfactualEngine(agent.hypothesis_engine)
    artifact = engine.simulate(
        "measurement_artifact", INTERVENTIONS["measurement_artifact"]
    )
    assert artifact.on("performance") is None
    assert artifact.on("sprint_time").direction is Direction.DECREASE


def test_discriminators_separate_competing_mechanisms():
    agent = build_agent()
    engine = CounterfactualEngine(agent.hypothesis_engine)
    rows = {row.node: row for row in engine.discriminators(INTERVENTIONS)}
    assert rows["joint_rom"].predictions["mechanical_constraint"] is Direction.INCREASE
    assert rows["joint_rom"].predictions["recovery_limitation"] is Direction.NO_CHANGE
    assert rows["performance"].predictions["measurement_artifact"] is (
        Direction.NO_CHANGE
    )
