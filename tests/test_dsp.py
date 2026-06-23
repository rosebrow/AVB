import numpy as np

from fascia.dsp import estimate_speed_phase, estimate_speed_tof, stiffness_kpa
from fascia.sensors import SensorData


def _synthetic_array(speed_ms: float, f0: float = 200.0, fs: float = 16000.0) -> SensorData:
    """Ideal delayed tone bursts across a 6-sensor array at known speed."""
    positions = 0.006 + 0.008 * np.arange(6)
    n = int(0.04 * fs)
    t = np.arange(n) / fs
    duration = 4 / f0
    traces = np.zeros((n, positions.size))
    for j, x in enumerate(positions):
        delay = x / speed_ms
        tt = t - delay
        active = (tt >= 0) & (tt <= duration)
        win = 0.5 * (1 - np.cos(2 * np.pi * tt[active] / duration))
        traces[active, j] = win * np.sin(2 * np.pi * f0 * tt[active])
    return SensorData(t=t, positions_m=positions, traces=traces, sample_rate_hz=fs)


def test_stiffness_formula():
    assert np.isclose(stiffness_kpa(3.0, 1000.0), 3.0 * 1000.0 * 9.0 / 1000.0)


def test_tof_recovers_known_speed():
    data = _synthetic_array(speed_ms=6.5)
    est = estimate_speed_tof(data, f0=200.0)
    assert abs(est.speed_ms - 6.5) / 6.5 < 0.08
    assert est.r_squared > 0.95


def test_phase_recovers_known_speed_when_not_aliased():
    # lambda = 8 / 200 = 40 mm; pitch 8 mm < 20 mm so no spatial aliasing.
    data = _synthetic_array(speed_ms=8.0)
    est = estimate_speed_phase(data, f0=200.0)
    assert abs(est.speed_ms - 8.0) / 8.0 < 0.1
    assert est.r_squared > 0.95
