"""PWM chopper drive stage converting voltage command to switching pulses."""

from __future__ import annotations

import numpy as np


class PWMChopper:
    """Unipolar DC chopper with sawtooth carrier comparison."""

    def __init__(self, v_dc: float = 24.0, switching_freq_hz: float = 5000.0) -> None:
        if v_dc <= 0.0:
            raise ValueError("v_dc must be positive.")
        if switching_freq_hz <= 0.0:
            raise ValueError("switching_freq_hz must be positive.")
        self.v_dc = v_dc
        self.switching_freq_hz = switching_freq_hz

    def duty_cycle(self, u_cmd: float) -> float:
        """Convert commanded armature voltage to bounded duty cycle [0, 1]."""
        return float(np.clip(u_cmd / self.v_dc, 0.0, 1.0))

    def output_voltage(self, t: float, u_cmd: float) -> float:
        """Return instantaneous PWM voltage (0 or V_dc) at time t."""
        duty = self.duty_cycle(u_cmd)
        carrier_phase = (t * self.switching_freq_hz) % 1.0
        return self.v_dc if carrier_phase < duty else 0.0
