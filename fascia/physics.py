"""Physically-grounded shear-wave propagation in soft tissue.

We model lateral shear-wave propagation along a tissue layer (the plane the
wearable's array sits over) with a 1-D Kelvin-Voigt viscoelastic wave equation:

    rho * u_tt = mu * u_xx + eta * u_xxt

where ``u(x, t)`` is shear (transverse) displacement, ``mu`` is the shear
modulus, ``eta`` the shear viscosity and ``rho`` the density. The ``eta`` term
produces realistic frequency-dependent attenuation and dispersion. The shear
phase speed is ``c = sqrt(mu / rho)`` and Young's modulus (incompressible
tissue) is ``E = 3 * mu = 3 * rho * c^2``.

The equation is integrated with an explicit leapfrog finite-difference scheme,
a driven displacement boundary at the exciter and a first-order Mur absorbing
boundary on the far side.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Tissue:
    """A homogeneous tissue described by its mechanical properties."""

    name: str
    shear_speed_ms: float
    density_kg_m3: float = 1000.0
    viscosity_pa_s: float = 1.5

    @property
    def shear_modulus_pa(self) -> float:
        return self.density_kg_m3 * self.shear_speed_ms**2

    @property
    def youngs_modulus_kpa(self) -> float:
        return 3.0 * self.shear_modulus_pa / 1000.0


# Representative shear-wave speeds (m/s) for surface vibration elastography.
# Fascia is markedly stiffer/faster than the fat above and (relaxed) muscle.
TISSUES: dict[str, Tissue] = {
    "fat": Tissue("subcutaneous fat", shear_speed_ms=1.2, density_kg_m3=950.0, viscosity_pa_s=1.0),
    "relaxed_muscle": Tissue("relaxed muscle", shear_speed_ms=3.0, viscosity_pa_s=2.0),
    "healthy_fascia": Tissue("healthy fascia", shear_speed_ms=6.5, viscosity_pa_s=2.5),
    "stiff_fascia": Tissue("stiff/restricted fascia", shear_speed_ms=10.5, viscosity_pa_s=3.0),
}


def tone_burst(t: np.ndarray, frequency_hz: float, n_cycles: int) -> np.ndarray:
    """Hann-windowed sinusoidal tone burst, normalized to unit peak amplitude."""
    duration = n_cycles / frequency_hz
    burst = np.zeros_like(t)
    active = (t >= 0.0) & (t <= duration)
    phase = 2.0 * np.pi * frequency_hz * t[active]
    window = 0.5 * (1.0 - np.cos(2.0 * np.pi * t[active] / duration))
    burst[active] = window * np.sin(phase)
    return burst


@dataclass
class WaveField:
    """Result of a propagation simulation."""

    t: np.ndarray
    x: np.ndarray
    displacement: np.ndarray  # shape (n_time, n_x)

    def acceleration(self) -> np.ndarray:
        """Second time derivative of displacement (what an accelerometer sees)."""
        dt = float(self.t[1] - self.t[0])
        acc = np.zeros_like(self.displacement)
        acc[1:-1] = (self.displacement[2:] - 2.0 * self.displacement[1:-1]
                     + self.displacement[:-2]) / dt**2
        return acc

    def sample_at(self, positions_m: np.ndarray, *, acceleration: bool = True) -> np.ndarray:
        """Interpolate traces at the given x positions. Shape (n_time, n_pos)."""
        field = self.acceleration() if acceleration else self.displacement
        out = np.empty((field.shape[0], positions_m.size))
        for k in range(field.shape[0]):
            out[k, :] = np.interp(positions_m, self.x, field[k, :])
        return out


def simulate(
    tissue: Tissue,
    *,
    frequency_hz: float,
    n_cycles: int,
    length_m: float,
    duration_s: float,
    source_amplitude_m: float = 1.0,
    points_per_wavelength: int = 24,
    cfl: float = 0.4,
) -> WaveField:
    """Integrate the 1-D viscoelastic shear-wave equation.

    Grid resolution is chosen from the shear wavelength; the time step satisfies
    the CFL condition for stability.
    """
    c = tissue.shear_speed_ms
    rho = tissue.density_kg_m3
    eta = tissue.viscosity_pa_s
    mu = tissue.shear_modulus_pa

    wavelength = c / frequency_hz
    dx = wavelength / points_per_wavelength
    nx = max(int(np.ceil(length_m / dx)) + 1, 8)
    x = np.linspace(0.0, length_m, nx)
    dx = float(x[1] - x[0])

    # Time step must satisfy both the wave CFL limit and the diffusion limit
    # imposed by the explicit Kelvin-Voigt (viscous) term.
    dt_wave = cfl * dx / c
    dt_visco = cfl * dx**2 * rho / eta if eta > 0 else np.inf
    dt = float(min(dt_wave, dt_visco))
    nt = max(int(np.ceil(duration_s / dt)) + 1, 8)
    t = np.arange(nt) * dt

    src = source_amplitude_m * tone_burst(t, frequency_hz, n_cycles)

    u_prev = np.zeros(nx)
    u_curr = np.zeros(nx)
    field = np.zeros((nt, nx))

    r2 = (c * dt / dx) ** 2
    visco_coeff = eta * dt / (rho * dx**2)
    mur = (c * dt - dx) / (c * dt + dx)

    field[0] = u_curr
    for n in range(1, nt):
        lap_curr = np.zeros(nx)
        lap_prev = np.zeros(nx)
        lap_curr[1:-1] = u_curr[2:] - 2.0 * u_curr[1:-1] + u_curr[:-2]
        lap_prev[1:-1] = u_prev[2:] - 2.0 * u_prev[1:-1] + u_prev[:-2]

        u_next = np.zeros(nx)
        u_next[1:-1] = (
            2.0 * u_curr[1:-1]
            - u_prev[1:-1]
            + r2 * lap_curr[1:-1]
            + visco_coeff * (lap_curr[1:-1] - lap_prev[1:-1])
        )

        # Driven displacement boundary at the exciter (left edge).
        u_next[0] = src[n]
        # First-order Mur absorbing boundary (right edge) to suppress reflections.
        u_next[-1] = u_curr[-2] + mur * (u_next[-2] - u_curr[-1])

        field[n] = u_next
        u_prev, u_curr = u_curr, u_next

    # mu retained for clarity / future heterogeneous extension.
    _ = mu
    return WaveField(t=t, x=x, displacement=field)
