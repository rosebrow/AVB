"""Shear-wave-speed estimation from a digitized sensor array.

Two independent estimators are provided and cross-checked:

* **Time-of-flight (cross-correlation):** the wave's arrival time advances
  linearly with sensor position; the slope of arrival-time vs. position is
  ``1 / c``. Inter-sensor lags are found by cross-correlation with sub-sample
  parabolic interpolation.
* **Phase gradient:** at the excitation frequency the cross-spectral phase
  varies linearly with position with slope ``-k = -2*pi*f / c``.

Speed is converted to stiffness via ``E = 3 * rho * c^2``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal

from .sensors import SensorData


@dataclass
class SpeedEstimate:
    speed_ms: float
    r_squared: float
    method: str


def bandpass(traces: np.ndarray, fs: float, f0: float, frac: float = 0.6) -> np.ndarray:
    """Zero-phase Butterworth bandpass around the excitation tone ``f0``."""
    low = max(f0 * (1.0 - frac), 1.0)
    high = min(f0 * (1.0 + frac), fs / 2.0 * 0.99)
    sos = signal.butter(4, [low, high], btype="band", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, traces, axis=0)


def _parabolic_peak(corr: np.ndarray, peak: int) -> float:
    """Sub-sample peak offset via 3-point parabolic interpolation."""
    if peak <= 0 or peak >= corr.size - 1:
        return float(peak)
    a, b, c = corr[peak - 1], corr[peak], corr[peak + 1]
    denom = a - 2.0 * b + c
    if denom == 0.0:
        return float(peak)
    return peak + 0.5 * (a - c) / denom


def _lag_seconds(ref: np.ndarray, other: np.ndarray, fs: float) -> float:
    corr = signal.correlate(other, ref, mode="full")
    lags = signal.correlation_lags(other.size, ref.size, mode="full")
    peak = int(np.argmax(corr))
    sub = _parabolic_peak(corr, peak)
    lag_samples = lags[0] + sub
    return lag_samples / fs


def estimate_speed_tof(data: SensorData, f0: float) -> SpeedEstimate:
    """Speed from a linear fit of cumulative arrival time vs. position."""
    filt = bandpass(data.traces, data.sample_rate_hz, f0)
    ref = filt[:, 0]
    arrival = np.array([_lag_seconds(ref, filt[:, j], data.sample_rate_hz)
                        for j in range(filt.shape[1])])
    pos = data.positions_m - data.positions_m[0]

    slope, intercept = np.polyfit(pos, arrival, 1)
    pred = slope * pos + intercept
    ss_res = float(np.sum((arrival - pred) ** 2))
    ss_tot = float(np.sum((arrival - arrival.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    speed = 1.0 / slope if slope > 0 else float("inf")
    return SpeedEstimate(speed_ms=float(speed), r_squared=r2, method="time-of-flight")


def estimate_speed_phase(data: SensorData, f0: float) -> SpeedEstimate:
    """Speed from the slope of unwrapped cross-spectral phase vs. position."""
    filt = bandpass(data.traces, data.sample_rate_hz, f0)
    n = filt.shape[0]
    freqs = np.fft.rfftfreq(n, d=1.0 / data.sample_rate_hz)
    bin_idx = int(np.argmin(np.abs(freqs - f0)))

    spectra = np.fft.rfft(filt, axis=0)
    ref = spectra[bin_idx, 0]
    cross = spectra[bin_idx, :] * np.conj(ref)
    phase = np.unwrap(np.angle(cross))
    pos = data.positions_m - data.positions_m[0]

    slope, intercept = np.polyfit(pos, phase, 1)  # slope = -k
    pred = slope * pos + intercept
    ss_res = float(np.sum((phase - pred) ** 2))
    ss_tot = float(np.sum((phase - phase.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    k = -slope
    speed = 2.0 * np.pi * f0 / k if k > 0 else float("inf")
    return SpeedEstimate(speed_ms=float(speed), r_squared=r2, method="phase-gradient")


def stiffness_kpa(speed_ms: float, density_kg_m3: float = 1000.0) -> float:
    """Young's modulus in kPa for incompressible tissue: E = 3 * rho * c^2."""
    return 3.0 * density_kg_m3 * speed_ms**2 / 1000.0
