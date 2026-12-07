"""Unit tests for DC motor plant, PID controller, PWM drive, and simulations."""

from __future__ import annotations

import numpy as np

from src.motor_model import DCMotorParams, DCMotorPlant, RPM_TO_RAD_PER_SEC
from src.pid_controller import PIDController, PIDGains
from src.pwm_drive import PWMChopper
from src.simulate import (
    compute_frequency_margins,
    compute_step_metrics,
    load_profile_step,
    run_closed_loop,
    run_open_loop,
)


def test_motor_steady_state_and_poles() -> None:
    """Verify open-loop poles are stable and analytical steady state matches simulation."""
    plant = DCMotorPlant(DCMotorParams())
    poles = plant.poles()
    assert np.all(poles.real < 0.0)

    v_test = plant.open_loop_voltage_for_rpm(1500.0)
    res = run_open_loop(plant, v_const=v_test, t_end=3.0, dt=2e-4, setpoint_rpm=1500.0)
    _, expected_rpm = plant.steady_state_under_load(v_test, t_load=0.0)
    assert abs(res.speed_rpm[-1] - expected_rpm) < 0.1


def test_pid_anti_windup_and_saturation() -> None:
    """Ensure PID controller respects voltage limits and resets cleanly."""
    gains = PIDGains(kp=1.0, ki=5.0, kd=0.05, u_min=0.0, u_max=24.0)
    pid = PIDController(gains)

    for _ in range(100):
        u = pid.update(setpoint=200.0, measurement=0.0, dt=0.01)
        assert 0.0 <= u <= 24.0

    # Integral should not wind up excessively during saturation
    assert pid.integral <= 24.0
    pid.reset()
    assert pid.integral == 0.0
    assert pid.prev_meas is None


def test_pwm_chopper_duty_and_switching() -> None:
    """Check PWM chopper duty bounds and carrier pulse generation."""
    chopper = PWMChopper(v_dc=24.0, switching_freq_hz=5000.0)
    assert chopper.duty_cycle(-5.0) == 0.0
    assert chopper.duty_cycle(12.0) == 0.5
    assert chopper.duty_cycle(30.0) == 1.0

    # At 5 kHz, T = 200 us. For 50% duty, t=20 us is ON (24 V), t=150 us is OFF (0 V).
    assert chopper.output_voltage(20e-6, 12.0) == 24.0
    assert chopper.output_voltage(150e-6, 12.0) == 0.0


def test_closed_loop_pid_tracks_and_rejects_load() -> None:
    """Closed-loop PID must beat open-loop on load rejection with <5% overshoot."""
    plant = DCMotorPlant(DCMotorParams())
    gains = PIDGains(kp=0.45, ki=2.8, kd=0.012, tau_d=0.008)
    load_fn = lambda t: load_profile_step(t, step_time=2.0, torque_nm=0.5)

    v_open = plant.open_loop_voltage_for_rpm(1500.0)
    open_res = run_open_loop(plant, v_const=v_open, load_fn=load_fn, setpoint_rpm=1500.0)
    pid_res = run_closed_loop("PID", plant, gains, setpoint_rpm=1500.0, load_fn=load_fn)

    open_metrics = compute_step_metrics(open_res)
    pid_metrics = compute_step_metrics(pid_res)
    margins, _, _, _ = compute_frequency_margins(plant, gains)

    assert pid_metrics["overshoot_pct"] < 5.0
    assert pid_metrics["settling_time_s"] < 0.5
    assert pid_metrics["pre_load_ss_error_pct"] < 0.5
    assert pid_metrics["post_load_ss_error_pct"] < 0.5
    assert pid_metrics["post_load_ss_error_pct"] < open_metrics["post_load_ss_error_pct"]
    assert margins["phase_margin_deg"] > 45.0


def test_pwm_drive_tracks_speed_with_bounded_ripple() -> None:
    """Verify 5 kHz PWM drive tracks 1500 RPM with small steady-state ripple."""
    plant = DCMotorPlant(DCMotorParams())
    gains = PIDGains(kp=0.45, ki=2.8, kd=0.012, tau_d=0.008)
    chopper = PWMChopper(v_dc=plant.params.v_dc, switching_freq_hz=5000.0)
    res = run_closed_loop(
        "PID+PWM",
        plant,
        gains,
        setpoint_rpm=1500.0,
        t_end=1.5,
        dt_sim=1e-5,
        dt_ctrl=2e-4,
        chopper=chopper,
    )
    tail = res.time_s >= 1.4
    mean_rpm = float(np.mean(res.speed_rpm[tail]))
    i_ripple_pp = float(np.max(res.current_a[tail]) - np.min(res.current_a[tail]))
    assert abs(mean_rpm - 1500.0) < 5.0
    assert i_ripple_pp < 0.5
