"""Armature-controlled DC motor physical model and linear system helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
from scipy import signal


RAD_PER_SEC_TO_RPM = 60.0 / (2.0 * np.pi)
RPM_TO_RAD_PER_SEC = (2.0 * np.pi) / 60.0


@dataclass(frozen=True)
class DCMotorParams:
    """Physical parameters for a 24 V industrial DC motor."""

    v_dc: float = 24.0   # Supply bus voltage (V)
    r_a: float = 1.0     # Armature resistance (Ohm)
    l_a: float = 0.005   # Armature inductance (H)
    k_t: float = 0.1     # Torque constant (N*m/A)
    k_b: float = 0.1     # Back-EMF constant (V*s/rad)
    j: float = 0.002     # Rotor + load inertia (kg*m^2)
    b: float = 0.001     # Viscous friction coefficient (N*m*s/rad)


class DCMotorPlant:
    """State-space and transfer-function representation of a DC motor."""

    def __init__(self, params: DCMotorParams | None = None) -> None:
        self.params = params or DCMotorParams()

    def transfer_function(self) -> signal.TransferFunction:
        """Return the speed-to-voltage transfer function omega(s) / V_a(s)."""
        p = self.params
        num = [p.k_t]
        den = [
            p.j * p.l_a,
            p.j * p.r_a + p.b * p.l_a,
            p.b * p.r_a + p.k_t * p.k_b,
        ]
        return signal.TransferFunction(num, den)

    def poles(self) -> np.ndarray:
        """Return open-loop poles of the motor transfer function."""
        return self.transfer_function().poles

    def dc_gain_rad_per_v(self) -> float:
        """Return steady-state angular velocity per volt (rad/s per V)."""
        p = self.params
        return p.k_t / (p.b * p.r_a + p.k_t * p.k_b)

    def derivatives(
        self,
        state: np.ndarray,
        v_a: float,
        t_load: float = 0.0,
    ) -> np.ndarray:
        """Compute [dI_a/dt, domega/dt] for state = [I_a, omega]."""
        i_a, omega = float(state[0]), float(state[1])
        p = self.params
        di_dt = (v_a - i_a * p.r_a - p.k_b * omega) / p.l_a
        domega_dt = (p.k_t * i_a - p.b * omega - t_load) / p.j
        return np.array([di_dt, domega_dt], dtype=float)

    def rk4_step(
        self,
        state: np.ndarray,
        v_a: float,
        t_load: float,
        dt: float,
    ) -> np.ndarray:
        """Advance motor state [I_a, omega] by one fixed RK4 step."""
        k1 = self.derivatives(state, v_a, t_load)
        k2 = self.derivatives(state + 0.5 * dt * k1, v_a, t_load)
        k3 = self.derivatives(state + 0.5 * dt * k2, v_a, t_load)
        k4 = self.derivatives(state + dt * k3, v_a, t_load)
        return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    def open_loop_voltage_for_rpm(self, target_rpm: float) -> float:
        """Compute ideal no-load steady-state voltage required for target RPM."""
        omega_ref = target_rpm * RPM_TO_RAD_PER_SEC
        return omega_ref / self.dc_gain_rad_per_v()

    def steady_state_under_load(
        self,
        v_a: float,
        t_load: float,
    ) -> Tuple[float, float]:
        """Return analytical steady-state (I_a, omega_rpm) for constant v_a and t_load."""
        p = self.params
        denom = p.b * p.r_a + p.k_t * p.k_b
        omega = (p.k_t * v_a - p.r_a * t_load) / denom
        i_a = (v_a - p.k_b * omega) / p.r_a
        return i_a, omega * RAD_PER_SEC_TO_RPM
