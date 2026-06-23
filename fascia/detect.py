"""High-level fascia detection: run a measurement and classify the tissue.

Combines the two speed estimators, derives stiffness and maps the result onto a
fascia-state classification with a confidence score. The confidence reflects how
well the two independent estimators agree and the linearity (R^2) of each fit --
a low score flags poor skin coupling or motion artifact.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import HardwareConfig
from .dsp import estimate_speed_phase, estimate_speed_tof, stiffness_kpa
from .physics import Tissue, simulate
from .sensors import SensorData, digitize

# Shear-speed (m/s) decision bands for surface fascia screening.
SPEED_BANDS: list[tuple[str, float, float]] = [
    ("fat / non-fascia", 0.0, 2.0),
    ("muscle or soft fascia", 2.0, 4.5),
    ("healthy fascia", 4.5, 8.5),
    ("stiff / restricted fascia", 8.5, np.inf),
]


def classify_speed(speed_ms: float) -> str:
    for label, lo, hi in SPEED_BANDS:
        if lo <= speed_ms < hi:
            return label
    return "unknown"


@dataclass
class MeasurementResult:
    speed_tof_ms: float
    speed_phase_ms: float
    speed_ms: float
    stiffness_kpa: float
    youngs_modulus_kpa: float
    classification: str
    is_fascia: bool
    confidence: float
    r_squared_tof: float
    r_squared_phase: float

    def summary(self) -> str:
        return (
            f"{self.classification} | c = {self.speed_ms:.2f} m/s | "
            f"E = {self.stiffness_kpa:.1f} kPa | confidence {self.confidence:.0%}"
        )


R2_MIN = 0.9  # minimum linearity for an estimator to be trusted


def analyze(data: SensorData, f0: float, density_kg_m3: float = 1000.0) -> MeasurementResult:
    tof = estimate_speed_tof(data, f0)
    phase = estimate_speed_phase(data, f0)

    pitch = float(np.mean(np.diff(data.positions_m)))

    # Validity gates. The phase estimator spatially aliases when the array pitch
    # exceeds half a shear wavelength (Nyquist) -- this bounds the slowest wave a
    # given pitch can measure, so we reject aliased phase estimates.
    valid: list[tuple[float, float]] = []  # (speed, weight)
    if np.isfinite(tof.speed_ms) and tof.speed_ms > 0 and tof.r_squared >= R2_MIN:
        valid.append((tof.speed_ms, tof.r_squared))
    if np.isfinite(phase.speed_ms) and phase.speed_ms > 0 and phase.r_squared >= R2_MIN:
        wavelength = phase.speed_ms / f0
        if pitch <= 0.5 * wavelength:
            valid.append((phase.speed_ms, phase.r_squared))

    if valid:
        weights = np.array([w for _, w in valid])
        vals = np.array([s for s, _ in valid])
        speed = float(np.average(vals, weights=weights))
    else:
        speed = 0.0

    # Agreement between the two independent estimators (1.0 == identical).
    if len(valid) == 2 and speed > 0:
        agreement = 1.0 - min(abs(valid[0][0] - valid[1][0]) / speed, 1.0)
    else:
        agreement = 0.0
    fit_quality = max(w for _, w in valid) if valid else 0.0
    if len(valid) == 2:
        confidence = float(np.clip(0.5 * agreement + 0.5 * fit_quality, 0.0, 1.0))
    elif len(valid) == 1:
        confidence = float(np.clip(0.5 * fit_quality, 0.0, 0.6))
    else:
        confidence = 0.0

    if valid:
        classification = classify_speed(speed)
    else:
        classification = "indeterminate (poor coupling / out of band)"
    is_fascia = "fascia" in classification and bool(valid)

    return MeasurementResult(
        speed_tof_ms=tof.speed_ms,
        speed_phase_ms=phase.speed_ms,
        speed_ms=speed,
        stiffness_kpa=stiffness_kpa(speed, density_kg_m3),
        youngs_modulus_kpa=stiffness_kpa(speed, density_kg_m3),
        classification=classification,
        is_fascia=is_fascia,
        confidence=confidence,
        r_squared_tof=tof.r_squared,
        r_squared_phase=phase.r_squared,
    )


def measure(
    tissue: Tissue,
    hw: HardwareConfig | None = None,
    *,
    seed: int | None = None,
) -> tuple[SensorData, MeasurementResult]:
    """End-to-end: simulate -> digitize -> analyze for one tissue under the array."""
    hw = hw if hw is not None else HardwareConfig()
    f0 = hw.exciter.frequency_hz

    # Simulate long enough for the wave to cross the full aperture, with margin.
    travel = hw.aperture_m / tissue.shear_speed_ms
    duration = travel * 2.5 + hw.exciter.n_cycles / f0
    length = hw.aperture_m * 1.5

    field = simulate(
        tissue,
        frequency_hz=f0,
        n_cycles=hw.exciter.n_cycles,
        length_m=length,
        duration_s=duration,
        source_amplitude_m=hw.exciter.amplitude_m,
    )
    rng = np.random.default_rng(seed)
    data = digitize(field, hw, rng=rng)
    result = analyze(data, f0, density_kg_m3=tissue.density_kg_m3)
    return data, result
