import numpy as np

from fascia.physics import TISSUES, Tissue, simulate, tone_burst


def test_tissue_modulus_relations():
    t = Tissue("x", shear_speed_ms=3.0, density_kg_m3=1000.0)
    assert t.shear_modulus_pa == 1000.0 * 9.0
    # E = 3 * mu, expressed in kPa
    assert np.isclose(t.youngs_modulus_kpa, 3.0 * 9000.0 / 1000.0)


def test_tone_burst_windowed_and_bounded():
    t = np.linspace(0, 0.05, 2000)
    burst = tone_burst(t, frequency_hz=200.0, n_cycles=4)
    assert np.all(np.abs(burst) <= 1.0 + 1e-9)
    # Burst is zero before t=0 region end and after its duration.
    duration = 4 / 200.0
    assert np.allclose(burst[t > duration * 1.2], 0.0)
    assert np.any(np.abs(burst) > 0.1)


def test_simulation_is_stable_and_finite():
    field = simulate(
        TISSUES["healthy_fascia"],
        frequency_hz=200.0,
        n_cycles=4,
        length_m=0.06,
        duration_s=0.02,
    )
    assert np.all(np.isfinite(field.displacement))
    # Source amplitude bounds the field (driven boundary, attenuating medium).
    assert np.max(np.abs(field.displacement)) <= 1.0 + 1e-6


def test_wave_arrives_later_at_farther_position():
    tissue = TISSUES["healthy_fascia"]
    field = simulate(
        tissue,
        frequency_hz=200.0,
        n_cycles=4,
        length_m=0.08,
        duration_s=0.03,
        source_amplitude_m=1.0,
    )
    near = field.sample_at(np.array([0.01]), acceleration=False)[:, 0]
    far = field.sample_at(np.array([0.05]), acceleration=False)[:, 0]
    t_near = field.t[int(np.argmax(np.abs(near)))]
    t_far = field.t[int(np.argmax(np.abs(far)))]
    assert t_far > t_near
    measured_speed = (0.05 - 0.01) / (t_far - t_near)
    # Within 25% of the true shear speed.
    assert abs(measured_speed - tissue.shear_speed_ms) / tissue.shear_speed_ms < 0.25
