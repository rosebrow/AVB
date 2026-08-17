import pytest

from hsi import Evidence, Hypothesis, HypothesisEngine, Polarity


@pytest.fixture
def engine():
    return HypothesisEngine(
        [
            Hypothesis("h1", "First", 0.2),
            Hypothesis("h2", "Second", 0.1),
        ]
    )


def test_no_evidence_leaves_priors_untouched(engine):
    for belief in engine.beliefs():
        assert belief.posterior == pytest.approx(belief.prior)


def test_supporting_evidence_raises_only_its_targets(engine):
    engine.observe(
        Evidence("e", "supports h1", Polarity.SUPPORTS, 3.0, targets=("h1",))
    )
    beliefs = {belief.id: belief for belief in engine.beliefs()}
    assert beliefs["h1"].posterior == pytest.approx(0.42857, abs=1e-5)
    assert beliefs["h1"].direction == "raised"
    assert beliefs["h2"].posterior == pytest.approx(0.1)


def test_contradicting_evidence_lowers_without_erasing(engine):
    engine.observe(
        Evidence("e", "argues against h1", Polarity.CONTRADICTS, 4.0, targets=("h1",))
    )
    belief = next(b for b in engine.beliefs() if b.id == "h1")
    assert belief.posterior < belief.prior
    assert belief.posterior > 0.0
    assert engine.surviving(floor=0.05) != []


def test_normalized_view_is_a_distribution(engine):
    engine.observe(
        Evidence("e", "supports h1", Polarity.SUPPORTS, 3.0, targets=("h1",))
    )
    assert sum(engine.distribution().values()) == pytest.approx(1.0)


def test_evidence_for_unknown_hypothesis_is_rejected(engine):
    with pytest.raises(KeyError):
        engine.observe(
            Evidence("e", "unknown target", Polarity.SUPPORTS, 2.0, targets=("nope",))
        )


def test_explain_shows_the_audit_trail(engine):
    engine.observe(
        Evidence(
            "e",
            "supports h1",
            Polarity.SUPPORTS,
            3.0,
            targets=("h1",),
            quality=0.8,
            relevance=0.9,
        )
    )
    text = engine.explain("h1")
    assert "Prior" in text and "Posterior" in text
    assert "supports h1" in text
    assert "SUPPORTS" in text
