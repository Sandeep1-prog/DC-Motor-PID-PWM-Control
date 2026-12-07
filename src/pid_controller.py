"""Discrete PID controller with anti-windup and filtered derivative."""

from __future__ import annotations

from dataclasses import dataclass

from scipy import signal


@dataclass(frozen=True)
class PIDGains:
    """PID controller parameters and actuator limits."""

    kp: float
    ki: float
    kd: float
    tau_d: float = 0.01    # Derivative low-pass filter time constant (s)
    u_min: float = 0.0     # Minimum control voltage (V)
    u_max: float = 24.0    # Maximum control voltage (V)


class PIDController:
    """Industrial PID controller with anti-windup and derivative-on-measurement."""

    def __init__(self, gains: PIDGains) -> None:
        self.gains = gains
        self.integral = 0.0
        self.prev_meas: float | None = None
        self.deriv_filtered = 0.0

    def reset(self) -> None:
        """Reset internal controller states."""
        self.integral = 0.0
        self.prev_meas = None
        self.deriv_filtered = 0.0

    def update(self, setpoint: float, measurement: float, dt: float) -> float:
        """Compute saturated control signal u(t) for one sample period dt."""
        if dt <= 0.0:
            raise ValueError("dt must be positive.")

        g = self.gains
        error = setpoint - measurement

        # Derivative-on-measurement avoids setpoint step kick.
        if self.prev_meas is None:
            raw_deriv = 0.0
        else:
            raw_deriv = -(measurement - self.prev_meas) / dt
        self.prev_meas = measurement

        if g.tau_d > 0.0:
            alpha = dt / (g.tau_d + dt)
            self.deriv_filtered += alpha * (raw_deriv - self.deriv_filtered)
        else:
            self.deriv_filtered = raw_deriv

        p_term = g.kp * error
        d_term = g.kd * self.deriv_filtered
        candidate_integral = self.integral + g.ki * error * dt
        u_unsat = p_term + candidate_integral + d_term

        # Conditional integration anti-windup: freeze integrator if saturated
        # and error tries to drive the actuator further into saturation.
        if u_unsat > g.u_max:
            u_sat = g.u_max
            if error < 0.0:
                self.integral = candidate_integral
        elif u_unsat < g.u_min:
            u_sat = g.u_min
            if error > 0.0:
                self.integral = candidate_integral
        else:
            u_sat = u_unsat
            self.integral = candidate_integral

        return u_sat

    def transfer_function(self) -> signal.TransferFunction:
        """Return continuous-time controller C(s) for Bode / stability analysis."""
        g = self.gains
        if g.ki == 0.0 and g.kd == 0.0:
            return signal.TransferFunction([g.kp], [1.0])

        # C(s) = Kp + Ki/s + (Kd * s)/(tau_d * s + 1)
        tau = g.tau_d
        num = [
            g.kp * tau + g.kd,
            g.kp + g.ki * tau,
            g.ki,
        ]
        den = [tau, 1.0, 0.0]
        return signal.TransferFunction(num, den)
