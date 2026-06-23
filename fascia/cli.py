"""Command-line entry point: run a measurement against a named tissue."""

from __future__ import annotations

import argparse

from .config import HardwareConfig
from .detect import measure
from .physics import TISSUES


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fascia shear-wave measurement")
    parser.add_argument(
        "tissue",
        nargs="?",
        default="healthy_fascia",
        choices=sorted(TISSUES),
        help="Tissue preset to place under the array.",
    )
    parser.add_argument("--frequency", type=float, default=None, help="Exciter tone (Hz).")
    parser.add_argument("--seed", type=int, default=0, help="Noise RNG seed.")
    args = parser.parse_args(argv)

    hw = HardwareConfig()
    if args.frequency is not None:
        from dataclasses import replace

        hw = replace(hw, exciter=replace(hw.exciter, frequency_hz=args.frequency))

    tissue = TISSUES[args.tissue]
    _, result = measure(tissue, hw, seed=args.seed)

    print(f"Tissue preset : {tissue.name}")
    print(f"True speed     : {tissue.shear_speed_ms:.2f} m/s")
    print(f"Estimated      : {result.summary()}")
    print(f"  time-of-flight: {result.speed_tof_ms:.2f} m/s (R^2 {result.r_squared_tof:.3f})")
    print(f"  phase-gradient: {result.speed_phase_ms:.2f} m/s (R^2 {result.r_squared_phase:.3f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
