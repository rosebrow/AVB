"""Hardware-matched configuration for the fascia shear-wave wearable.

The values here mirror the real signal chain so that the simulation and DSP
behave like the physical device and the firmware port stays close to 1:1:

    LRA / voice-coil  --(DRV2605L)-->  tissue            (shear-wave exciter)
    ADXL355 array     --(OPA2227)-->   ADS131M0x (24-bit, simultaneous)
    ADS131M0x         --(SPI)------->  ESP32-S3          (DSP + BLE streaming)

Note on the user's BOM: the ADS1256 multiplexes a single ADC core across
channels, which destroys the inter-channel phase relationship that elastography
relies on. ``ADC_SIMULTANEOUS`` documents the required behaviour; use a
simultaneous-sampling part (ADS131M04/M08).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class ExciterConfig:
    """Mechanical shear-wave exciter (LRA / voice-coil via DRV2605L)."""

    frequency_hz: float = 200.0
    """Drive tone. 50-500 Hz is the practical band for surface vibration SWE."""

    n_cycles: int = 4
    """Tone-burst length in cycles. Short burst -> better time-of-flight."""

    amplitude_m: float = 5e-6
    """Peak skin displacement at the source (~microns for a wearable LRA)."""


@dataclass(frozen=True)
class SensorArrayConfig:
    """Array of MEMS accelerometers (ADXL355) coupled to the skin."""

    n_sensors: int = 6
    spacing_m: float = 0.008
    """Center-to-center pitch. 8 mm fits a wrist/forearm wearable footprint."""

    offset_m: float = 0.006
    """Distance from exciter to the first sensor."""

    noise_density_g_per_rthz: float = 25e-6
    """ADXL355 acceleration noise density (25 ug/sqrt(Hz))."""

    @property
    def positions_m(self) -> np.ndarray:
        return self.offset_m + self.spacing_m * np.arange(self.n_sensors)


@dataclass(frozen=True)
class ADCConfig:
    """Front-end + ADC (OPA2227 gain into ADS131M0x, 24-bit simultaneous)."""

    sample_rate_hz: float = 16000.0
    """Per-channel sample rate. ADS131M0x supports this comfortably."""

    bits: int = 24
    vref_v: float = 2.5
    """REF3125 precision reference."""

    full_scale_g: float = 2.0
    """ADXL355 +/-2 g range."""

    ADC_SIMULTANEOUS: bool = True
    """Channels MUST sample simultaneously (see module docstring)."""


@dataclass(frozen=True)
class HardwareConfig:
    exciter: ExciterConfig = field(default_factory=ExciterConfig)
    array: SensorArrayConfig = field(default_factory=SensorArrayConfig)
    adc: ADCConfig = field(default_factory=ADCConfig)
    mcu: str = "ESP32-S3"

    @property
    def aperture_m(self) -> float:
        """Total span from exciter to the farthest sensor."""
        return float(self.array.positions_m[-1])
