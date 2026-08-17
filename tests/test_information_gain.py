import pytest

from hsi import (
    Hypothesis,
    HypothesisEngine,
    InformationGainEngine,
    Measurement,
    Outcome,
    entropy,
)


@pytest.fixture
def engine():
    return HypothesisEngine(
        [Hypothesis("h1", "First", 0.5), Hypothesis("h2", "Second", 0.5)]
    )


def binary(measurement_id, p_h1, p_h2, cost=1.0, feasibility=1.0):
    return Measurement(
        id=measurement_id,
        label=measurement_id,
        outcomes=(
            Outcome("yes", "positive", {"h1": p_h1, "h2": p_h2}),
            Outcome("no", "negative", {"h1": 1 - p_h1, "h2": 1 - p_h2}),
        ),
        cost=cost,
        feasibility=feasibility,
    )


def test_uninformative_measurement_has_zero_gain(engine):
    flat = binary("flat", 0.5, 0.5)
    value = InformationGainEngine(engine, [flat]).value_of(flat)
    assert value.expected_information_gain == pytest.approx(0.0, abs=1e-12)


def test_perfectly_discriminating_measurement_gains_one_bit(engine):
    gain = InformationGainEngine(engine).value_of(binary("sharp", 1.0, 0.0))
    assert gain.expected_information_gain == pytest.approx(1.0)
    assert gain.most_discriminating.entropy == pytest.approx(0.0)


def test_gain_never_exceeds_prior_entropy(engine):
    value = InformationGainEngine(engine).value_of(binary("sharp", 0.95, 0.05))
    assert value.expected_information_gain <= entropy(engine.distribution()) + 1e-12


def test_cost_and_feasibility_shape_the_ranking(engine):
    gain_engine = InformationGainEngine(
        engine,
        [
            binary("expensive_but_sharp", 1.0, 0.0, cost=10.0),
            binary("cheap_and_decent", 0.9, 0.1, cost=0.5),
        ],
    )
    by_information = gain_engine.rank(by="information")
    by_utility = gain_engine.rank(by="utility")
    assert by_information[0].measurement.id == "expensive_but_sharp"
    assert by_utility[0].measurement.id == "cheap_and_decent"
    assert gain_engine.next_best_action().measurement.id == "cheap_and_decent"


def test_measurements_must_reference_known_hypotheses(engine):
    bogus = Measurement(
        id="bogus",
        label="bogus",
        outcomes=(
            Outcome("yes", "positive", {"nope": 0.9}),
            Outcome("no", "negative", {"nope": 0.1}),
        ),
    )
    with pytest.raises(KeyError):
        InformationGainEngine(engine, [bogus])
