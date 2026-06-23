"""fascia-swe: shear-wave elastography pipeline for a fascia-detecting wearable."""

from __future__ import annotations

from .config import (
    ADCConfig,
    ExciterConfig,
    HardwareConfig,
    SensorArrayConfig,
)
from .detect import MeasurementResult, analyze, classify_speed, measure
from .dsp import estimate_speed_phase, estimate_speed_tof, stiffness_kpa
from .physics import TISSUES, Tissue, WaveField, simulate
from .sensors import SensorData, digitize

__all__ = [
    "ADCConfig",
    "ExciterConfig",
    "HardwareConfig",
    "SensorArrayConfig",
    "Tissue",
    "TISSUES",
    "WaveField",
    "simulate",
    "SensorData",
    "digitize",
    "estimate_speed_tof",
    "estimate_speed_phase",
    "stiffness_kpa",
    "MeasurementResult",
    "analyze",
    "classify_speed",
    "measure",
]
