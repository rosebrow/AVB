import pytest

from hsi import Evidence, EvidenceEngine, Polarity


def make(polarity=Polarity.SUPPORTS, ratio=3.0, quality=1.0, relevance=1.0, id="e1"):
    return Evidence(
        id=id,
        description="test observation",
        polarity=polarity,
        likelihood_ratio=ratio,
        targets=("h1",),
        quality=quality,
        relevance=relevance,
    )


def test_polarity_sets_direction():
    assert make().effective_ratio("h1") == pytest.approx(3.0)
    assert make(Polarity.CONTRADICTS).effective_ratio("h1") == pytest.approx(1 / 3)
    assert make(Polarity.NEUTRAL).effective_ratio("h1") == pytest.approx(1.0)


def test_untargeted_hypotheses_are_untouched():
    assert make().effective_ratio("other") == pytest.approx(1.0)


def test_quality_and_relevance_discount_strength():
    full = make().effective_ratio("h1")
    partial = make(quality=0.5).effective_ratio("h1")
    worthless = make(quality=0.0).effective_ratio("h1")
    assert 1.0 < partial < full
    assert worthless == pytest.approx(1.0)


def test_ratio_must_encode_strength_not_direction():
    with pytest.raises(ValueError):
        make(ratio=0.5)


def test_net_ratio_composes_and_contradiction_can_cancel_support():
    engine = EvidenceEngine(
        [
            make(id="support", ratio=4.0),
            make(id="against", polarity=Polarity.CONTRADICTS, ratio=4.0),
        ]
    )
    assert engine.net_ratio("h1") == pytest.approx(1.0)
    assert len(engine.contributions("h1")) == 2


def test_duplicate_evidence_is_rejected():
    engine = EvidenceEngine([make()])
    with pytest.raises(ValueError):
        engine.add(make())
