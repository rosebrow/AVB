# fascia-swe

Software brain for a **fascia-detecting wearable** based on **shear-wave
elastography (SWE)**. A small skin-coupled exciter launches a shear wave into
tissue; an array of accelerometers tracks how fast it propagates laterally.
Shear-wave speed maps directly to stiffness, and fascia is markedly stiffer than
the fat and relaxed muscle around it — so speed becomes a fascia detector.

```
shear speed  c = sqrt(mu / rho)
stiffness    E = 3 * mu = 3 * rho * c^2     (incompressible soft tissue)
```

This repo is the **simulation + DSP + visualization** stack. It models the real
signal chain end-to-end so the firmware port stays close to 1:1.

## Target hardware signal chain

```
LRA / voice-coil --(DRV2605L)--> tissue                 shear-wave exciter
ADXL355 array    --(OPA2227)---> ADS131M0x (24-bit, simultaneous sampling)
ADS131M0x        --(SPI)-------> ESP32-S3               DSP + BLE streaming
power: LiPo -> TP4056 -> MCP1700 LDO ; REF3125 ADC reference
```

> **BOM note:** the ADS1256 multiplexes one ADC core across channels, which
> destroys the inter-channel phase relationship SWE depends on. Use a
> **simultaneous-sampling** part (ADS131M04/M08). You also need an **exciter**
> (LRA + DRV2605L or piezo bender) and a **motion-sensor array** (ADXL355 or
> PVDF film) — these are the parts missing from the initial BOM.

## How it works

1. `fascia.physics.simulate` integrates a 1-D **Kelvin-Voigt viscoelastic
   shear-wave equation** with a driven exciter boundary and an absorbing far
   boundary (explicit leapfrog FD, CFL- and diffusion-stable).
2. `fascia.sensors.digitize` resamples to the ADC rate and adds realistic
   accelerometer noise (ADXL355) + 24-bit quantization.
3. `fascia.dsp` estimates shear-wave speed two independent ways:
   - **time-of-flight** (cross-correlation with sub-sample interpolation),
   - **phase gradient** (cross-spectral phase slope at the excitation tone).
4. `fascia.detect.analyze` rejects spatially-aliased estimates, fuses the two by
   fit quality, converts to stiffness, and classifies the fascia state with a
   confidence score.

## Usage

```bash
pip install -e ".[dev,dashboard]"

# one-shot measurement against a tissue preset
python -m fascia.cli healthy_fascia
python -m fascia.cli stiff_fascia --frequency 250

# interactive dashboard at http://127.0.0.1:8050
python -m app.dashboard

pytest
```

### Library

```python
from fascia import TISSUES, measure

data, result = measure(TISSUES["healthy_fascia"])
print(result.summary())
# healthy fascia | c = 6.33 m/s | E = 120 kPa | confidence 97%
```

## Design limits (honest)

The 8 mm array pitch sets a spatial Nyquist limit: the phase estimator only
resolves waves with `wavelength > 2 * pitch`. At 200 Hz that means the device is
tuned for the **fascia band (~4.5–10+ m/s)**, where it is accurate and
high-confidence. Slow tissue (fat ~1.2 m/s) is correctly reported as
out-of-band / not-fascia rather than guessed. Finer pitch or a lower exciter
tone would extend the measurable range downward.
