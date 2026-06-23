import numpy as np
import pytest

from fascia.detect import classify_speed, measure
from fascia.physics import TISSUES


def test_classify_speed_bands():
    assert classify_speed(1.0) == "fat / non-fascia"
    assert classify_speed(3.0) == "muscle or soft fascia"
    assert classify_speed(6.5) == "healthy fascia"
    assert classify_speed(11.0) == "stiff / restricted fascia"


@pytest.mark.parametrize("preset", ["healthy_fascia", "stiff_fascia"])
def test_fascia_is_detected_accurately(preset):
    tissue = TISSUES[preset]
    _, result = measure(tissue, seed=0)
    assert result.is_fascia
    assert result.confidence > 0.8
    rel_err = abs(result.speed_ms - tissue.shear_speed_ms) / tissue.shear_speed_ms
    assert rel_err < 0.1


def test_stiff_fascia_reads_stiffer_than_healthy():
    _, healthy = measure(TISSUES["healthy_fascia"], seed=1)
    _, stiff = measure(TISSUES["stiff_fascia"], seed=1)
    assert stiff.stiffness_kpa > healthy.stiffness_kpa
    assert stiff.speed_ms > healthy.speed_ms


def test_soft_tissue_not_classified_as_fascia():
    _, result = measure(TISSUES["fat"], seed=0)
    assert not result.is_fascia


def test_results_are_deterministic_for_fixed_seed():
    _, a = measure(TISSUES["healthy_fascia"], seed=42)
    _, b = measure(TISSUES["healthy_fascia"], seed=42)
    assert np.isclose(a.speed_ms, b.speed_ms)
