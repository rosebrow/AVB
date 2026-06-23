"""Turn an ideal simulated wavefield into realistic digitized sensor traces.

Models the accelerometer array + analog front-end + ADC: resampling to the ADC
rate, additive band-limited sensor noise (ADXL355) and uniform 24-bit
quantization over the configured full-scale range.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import HardwareConfig
from .physics import WaveField

G = 9.80665  # m/s^2


@dataclass
class SensorData:
    """Digitized acceleration traces from the array."""

    t: np.ndarray
    positions_m: np.ndarray
    traces: np.ndarray  # shape (n_time, n_sensors), units of g
    sample_rate_hz: float


def _resample_to(t_src: np.ndarray, y_src: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    duration = float(t_src[-1])
    n = int(np.floor(duration * fs)) + 1
    t_dst = np.arange(n) / fs
    y_dst = np.empty((n, y_src.shape[1]))
    for j in range(y_src.shape[1]):
        y_dst[:, j] = np.interp(t_dst, t_src, y_src[:, j])
    return t_dst, y_dst


def digitize(
    field: WaveField,
    hw: HardwareConfig,
    *,
    rng: np.random.Generator | None = None,
) -> SensorData:
    rng = rng if rng is not None else np.random.default_rng()
    positions = hw.array.positions_m

    acc_ms2 = field.sample_at(positions, acceleration=True)
    acc_g = acc_ms2 / G

    t, acc_g = _resample_to(field.t, acc_g, hw.adc.sample_rate_hz)

    # Sensor noise: noise_density (g/sqrt(Hz)) over the Nyquist bandwidth.
    bandwidth = hw.adc.sample_rate_hz / 2.0
    noise_rms_g = hw.array.noise_density_g_per_rthz * np.sqrt(bandwidth)
    acc_g = acc_g + rng.normal(0.0, noise_rms_g, size=acc_g.shape)

    # Uniform mid-tread quantization over +/- full_scale_g.
    fs_g = hw.adc.full_scale_g
    levels = 2**hw.adc.bits
    lsb = (2.0 * fs_g) / levels
    acc_g = np.clip(acc_g, -fs_g, fs_g - lsb)
    acc_g = np.round(acc_g / lsb) * lsb

    return SensorData(
        t=t,
        positions_m=positions,
        traces=acc_g,
        sample_rate_hz=hw.adc.sample_rate_hz,
    )
