"""Simulation runner for DC motor speed control (Open-Loop, P, PI, PID, and PWM)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Callable, Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

from src.motor_model import (
    DCMotorParams,
    DCMotorPlant,
    RAD_PER_SEC_TO_RPM,
    RPM_TO_RAD_PER_SEC,
)
from src.pid_controller import PIDController, PIDGains
from src.pwm_drive import PWMChopper


@dataclass
class SimulationResult:
    """Time-series outputs of a motor speed simulation."""

    name: str
    time_s: np.ndarray
    speed_rpm: np.ndarray
    setpoint_rpm: np.ndarray
    current_a: np.ndarray
    voltage_cmd_v: np.ndarray
    voltage_applied_v: np.ndarray
    load_torque_nm: np.ndarray


def load_profile_step(t: float, step_time: float = 2.0, torque_nm: float = 0.5) -> float:
    """Apply a sudden mechanical load torque step at t >= step_time."""
    return torque_nm if t >= step_time else 0.0


def run_open_loop(
    plant: DCMotorPlant,
    v_const: float,
    t_end: float = 4.0,
    dt: float = 2e-4,
    load_fn: Callable[[float], float] | None = None,
    setpoint_rpm: float = 1500.0,
) -> SimulationResult:
    """Simulate open-loop motor response under constant armature voltage."""
    n_steps = int(round(t_end / dt)) + 1
    time_s = np.linspace(0.0, t_end, n_steps)
    state = np.zeros(2, dtype=float)

    speed_rpm = np.zeros(n_steps)
    current_a = np.zeros(n_steps)
    v_arr = np.full(n_steps, v_const, dtype=float)
    t_load_arr = np.zeros(n_steps)

    for idx, t in enumerate(time_s):
        t_load = load_fn(t) if load_fn is not None else 0.0
        current_a[idx] = state[0]
        speed_rpm[idx] = state[1] * RAD_PER_SEC_TO_RPM
        t_load_arr[idx] = t_load
        if idx < n_steps - 1:
            state = plant.rk4_step(state, v_const, t_load, dt)

    return SimulationResult(
        name="Open-Loop",
        time_s=time_s,
        speed_rpm=speed_rpm,
        setpoint_rpm=np.full(n_steps, setpoint_rpm),
        current_a=current_a,
        voltage_cmd_v=v_arr,
        voltage_applied_v=v_arr.copy(),
        load_torque_nm=t_load_arr,
    )


def run_closed_loop(
    name: str,
    plant: DCMotorPlant,
    gains: PIDGains,
    setpoint_rpm: float = 1500.0,
    t_end: float = 4.0,
    dt_sim: float = 2e-4,
    dt_ctrl: float = 2e-4,
    chopper: PWMChopper | None = None,
    load_fn: Callable[[float], float] | None = None,
) -> SimulationResult:
    """Simulate closed-loop speed control with optional PWM chopper stage."""
    ctrl_ratio = max(1, int(round(dt_ctrl / dt_sim)))
    actual_dt_ctrl = ctrl_ratio * dt_sim
    n_steps = int(round(t_end / dt_sim)) + 1
    time_s = np.linspace(0.0, t_end, n_steps)

    controller = PIDController(gains)
    setpoint_rad = setpoint_rpm * RPM_TO_RAD_PER_SEC
    speed_rpm = np.zeros(n_steps)
    current_a = np.zeros(n_steps)
    v_cmd_arr = np.zeros(n_steps)
    v_app_arr = np.zeros(n_steps)
    t_load_arr = np.zeros(n_steps)

    p = plant.params
    inv_l = 1.0 / p.l_a
    inv_j = 1.0 / p.j
    r_a, k_b, k_t, b = p.r_a, p.k_b, p.k_t, p.b
    half_dt = 0.5 * dt_sim
    sixth_dt = dt_sim / 6.0

    i_a = 0.0
    omega = 0.0
    u_cmd = 0.0
    for idx in range(n_steps):
        t = float(time_s[idx])
        t_load = load_fn(t) if load_fn is not None else 0.0
        if idx % ctrl_ratio == 0:
            u_cmd = controller.update(setpoint_rad, omega, actual_dt_ctrl)

        v_applied = chopper.output_voltage(t, u_cmd) if chopper is not None else u_cmd

        current_a[idx] = i_a
        speed_rpm[idx] = omega * RAD_PER_SEC_TO_RPM
        v_cmd_arr[idx] = u_cmd
        v_app_arr[idx] = v_applied
        t_load_arr[idx] = t_load

        if idx < n_steps - 1:
            k1_i = (v_applied - i_a * r_a - k_b * omega) * inv_l
            k1_w = (k_t * i_a - b * omega - t_load) * inv_j

            i2 = i_a + half_dt * k1_i
            w2 = omega + half_dt * k1_w
            k2_i = (v_applied - i2 * r_a - k_b * w2) * inv_l
            k2_w = (k_t * i2 - b * w2 - t_load) * inv_j

            i3 = i_a + half_dt * k2_i
            w3 = omega + half_dt * k2_w
            k3_i = (v_applied - i3 * r_a - k_b * w3) * inv_l
            k3_w = (k_t * i3 - b * w3 - t_load) * inv_j

            i4 = i_a + dt_sim * k3_i
            w4 = omega + dt_sim * k3_w
            k4_i = (v_applied - i4 * r_a - k_b * w4) * inv_l
            k4_w = (k_t * i4 - b * w4 - t_load) * inv_j

            i_a += sixth_dt * (k1_i + 2.0 * k2_i + 2.0 * k3_i + k4_i)
            omega += sixth_dt * (k1_w + 2.0 * k2_w + 2.0 * k3_w + k4_w)

    return SimulationResult(
        name=name,
        time_s=time_s,
        speed_rpm=speed_rpm,
        setpoint_rpm=np.full(n_steps, setpoint_rpm),
        current_a=current_a,
        voltage_cmd_v=v_cmd_arr,
        voltage_applied_v=v_app_arr,
        load_torque_nm=t_load_arr,
    )


def compute_step_metrics(
    res: SimulationResult,
    load_step_time: float = 2.0,
) -> Dict[str, float]:
    """Compute transient, steady-state, and disturbance recovery metrics."""
    mask_pre = res.time_s < load_step_time
    t_pre = res.time_s[mask_pre]
    y_pre = res.speed_rpm[mask_pre]
    i_pre = res.current_a[mask_pre]
    ref = float(res.setpoint_rpm[0])

    # Final pre-disturbance steady state (last 10% before load step)
    tail_idx = max(1, int(0.9 * len(y_pre)))
    y_ss_pre = float(np.mean(y_pre[tail_idx:]))
    ss_error_pct = abs(ref - y_ss_pre) / ref * 100.0

    # Overshoot relative to reference
    y_peak = float(np.max(y_pre))
    overshoot_pct = max(0.0, (y_peak - ref) / ref * 100.0)

    # Rise time (10% to 90% of reference)
    idx_10 = np.argmax(y_pre >= 0.1 * ref)
    idx_90 = np.argmax(y_pre >= 0.9 * ref)
    rise_time_s = float(t_pre[idx_90] - t_pre[idx_10]) if np.any(y_pre >= 0.9 * ref) else float("nan")

    # Settling time (stays within +-2% of reference before load step)
    band = 0.02 * ref
    out_of_band = np.where(np.abs(y_pre - ref) > band)[0]
    if len(out_of_band) == 0:
        settling_time_s = 0.0
    elif out_of_band[-1] == len(t_pre) - 1:
        settling_time_s = float("nan")
    else:
        settling_time_s = float(t_pre[out_of_band[-1] + 1])

    # Post-disturbance analysis (t >= load_step_time)
    mask_post = res.time_s >= load_step_time
    t_post = res.time_s[mask_post] - load_step_time
    y_post = res.speed_rpm[mask_post]
    max_dip_rpm = float(ref - np.min(y_post))
    y_ss_post = float(np.mean(y_post[int(0.85 * len(y_post)):]))
    post_ss_error_pct = abs(ref - y_ss_post) / ref * 100.0

    out_post = np.where(np.abs(y_post - ref) > band)[0]
    if len(out_post) == 0:
        recovery_time_s = 0.0
    elif out_post[-1] == len(t_post) - 1:
        recovery_time_s = float("nan")
    else:
        recovery_time_s = float(t_post[out_post[-1] + 1])

    return {
        "rise_time_s": round(rise_time_s, 4),
        "settling_time_s": round(settling_time_s, 4),
        "overshoot_pct": round(overshoot_pct, 3),
        "pre_load_ss_error_pct": round(ss_error_pct, 4),
        "peak_start_current_a": round(float(np.max(i_pre)), 3),
        "load_speed_dip_rpm": round(max_dip_rpm, 2),
        "post_load_recovery_s": round(recovery_time_s, 4),
        "post_load_ss_error_pct": round(post_ss_error_pct, 4),
    }


def _series_tf(
    c_tf: signal.TransferFunction,
    g_tf: signal.TransferFunction,
) -> signal.TransferFunction:
    """Compute open-loop transfer function L(s) = C(s) * G(s)."""
    num = np.polymul(c_tf.num, g_tf.num)
    den = np.polymul(c_tf.den, g_tf.den)
    return signal.TransferFunction(num, den)


def compute_frequency_margins(
    plant: DCMotorPlant,
    gains: PIDGains,
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
    """Compute gain/phase margins and Bode response of L(s) = C(s)G(s)."""
    g_tf = plant.transfer_function()
    c_tf = PIDController(gains).transfer_function()
    l_tf = _series_tf(c_tf, g_tf)

    w = np.logspace(-1, 4, 2000)
    w, mag_db, phase_deg = signal.bode(l_tf, w=w)

    # Gain crossover: |L(jw)| = 0 dB
    gc_idx = np.where(np.diff(np.signbit(mag_db)))[0]
    if len(gc_idx) > 0:
        i = gc_idx[0]
        frac = -mag_db[i] / (mag_db[i + 1] - mag_db[i])
        w_gc = float(w[i] + frac * (w[i + 1] - w[i]))
        phase_at_gc = float(phase_deg[i] + frac * (phase_deg[i + 1] - phase_deg[i]))
        phase_margin_deg = 180.0 + phase_at_gc
    else:
        w_gc = float("nan")
        phase_margin_deg = float("nan")

    # Phase crossover: phase = -180 deg
    pc_idx = np.where(np.diff(np.signbit(phase_deg + 180.0)))[0]
    if len(pc_idx) > 0:
        i = pc_idx[0]
        frac = (-180.0 - phase_deg[i]) / (phase_deg[i + 1] - phase_deg[i])
        w_pc = float(w[i] + frac * (w[i + 1] - w[i]))
        mag_at_pc = float(mag_db[i] + frac * (mag_db[i + 1] - mag_db[i]))
        gain_margin_db = -mag_at_pc
    else:
        w_pc = float("inf")
        gain_margin_db = float("inf")

    margins = {
        "gain_crossover_rad_s": round(w_gc, 3),
        "phase_margin_deg": round(phase_margin_deg, 2),
        "phase_crossover_rad_s": float("inf") if np.isinf(w_pc) else round(w_pc, 3),
        "gain_margin_db": float("inf") if np.isinf(gain_margin_db) else round(gain_margin_db, 2),
    }
    return margins, w, mag_db, phase_deg


def generate_plots(
    results: Dict[str, SimulationResult],
    pwm_res: SimulationResult,
    plant: DCMotorPlant,
    pid_gains: PIDGains,
    out_dir: Path,
) -> None:
    """Save 4 publication-quality plots in out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.3, "font.size": 10})

    # Plot 1: Step response & load disturbance comparison
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ref_res = results["PID"]
    ax.plot(ref_res.time_s, ref_res.setpoint_rpm, "k--", lw=1.5, label="Setpoint (1500 RPM)")
    colors = {
        "Open-Loop": "#7f8c8d",
        "P-Only": "#e67e22",
        "PI": "#2980b9",
        "PID": "#27ae60",
    }
    for key in ["Open-Loop", "P-Only", "PI", "PID"]:
        r = results[key]
        ax.plot(r.time_s, r.speed_rpm, color=colors[key], lw=2.0, label=r.name)
    ax.axvline(2.0, color="#c0392b", ls=":", lw=1.4, label="Load Step (+0.5 N·m)")
    ax.set_title("DC Motor Speed Control: Open-Loop vs. P vs. PI vs. Anti-Windup PID")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Speed (RPM)")
    ax.set_xlim(0.0, 4.0)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_dir / "speed_comparison.png", dpi=180)
    plt.close(fig)

    # Plot 2: PID Ideal vs. 5 kHz PWM Chopper Drive (Speed & Load Disturbance Zoom)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
    ax1.plot(ref_res.time_s, ref_res.setpoint_rpm, "k--", lw=1.3, label="Setpoint (1500 RPM)")
    ax1.plot(ref_res.time_s, ref_res.speed_rpm, color="#27ae60", lw=2.0, label="PID (Ideal Voltage)")
    ax1.plot(pwm_res.time_s, pwm_res.speed_rpm, color="#8e44ad", lw=1.5, alpha=0.85, label="PID + 5 kHz PWM Drive")
    ax1.axvline(2.0, color="#c0392b", ls=":", lw=1.3, label="Load Step (+0.5 N·m)")
    ax1.set_ylabel("Speed (RPM)")
    ax1.set_title("Closed-Loop PID vs. 5 kHz PWM Chopper Drive Response")
    ax1.legend(loc="lower right")

    ax2.plot(ref_res.time_s, ref_res.voltage_cmd_v, color="#27ae60", lw=2.0, label="PID Command Voltage (V)")
    ax2.plot(pwm_res.time_s, pwm_res.voltage_cmd_v, color="#8e44ad", lw=1.3, ls="--", label="PWM Avg Voltage Command (V)")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Control Voltage (V)")
    ax2.set_xlim(0.0, 4.0)
    ax2.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_dir / "pwm_vs_ideal_response.png", dpi=180)
    plt.close(fig)

    # Plot 3: Armature Current & High-Frequency PWM Switching Ripple Zoom
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.5))
    ax1.plot(ref_res.time_s, ref_res.current_a, color="#27ae60", lw=1.8, label="PID Ideal Current")
    ax1.plot(pwm_res.time_s, pwm_res.current_a, color="#8e44ad", lw=1.0, alpha=0.75, label="5 kHz PWM Current")
    ax1.axvline(2.0, color="#c0392b", ls=":", lw=1.3, label="Load Step (+0.5 N·m)")
    ax1.set_title("Armature Current Profile & PWM Switching Ripple")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Armature Current (A)")
    ax1.set_xlim(0.0, 4.0)
    ax1.legend(loc="upper right")

    # Zoom 1 ms window in steady state (t in [3.500, 3.501])
    zoom_mask = (pwm_res.time_s >= 3.500) & (pwm_res.time_s <= 3.501)
    ax2_v = ax2.twinx()
    ax2.plot(pwm_res.time_s[zoom_mask] * 1e3, pwm_res.current_a[zoom_mask], color="#8e44ad", lw=2.0, label="Armature Current Ripple (A)")
    ax2_v.step(pwm_res.time_s[zoom_mask] * 1e3, pwm_res.voltage_applied_v[zoom_mask], where="post", color="#e67e22", lw=1.1, alpha=0.6, label="PWM Voltage (V)")
    ax2.set_xlabel("Time (ms)")
    ax2.set_ylabel("Current (A)", color="#8e44ad")
    ax2_v.set_ylabel("PWM Voltage (V)", color="#e67e22")
    ax2.set_title("Steady-State Zoom (5 PWM Cycles at t = 3.500–3.501 s)")
    fig.tight_layout()
    fig.savefig(out_dir / "armature_current_pwm_ripple.png", dpi=180)
    plt.close(fig)

    # Plot 4: Bode Plot of Plant G(s) vs. Compensated Open-Loop L(s) = C(s)G(s)
    w = np.logspace(-1, 4, 2000)
    _, g_mag, g_phase = signal.bode(plant.transfer_function(), w=w)
    margins, _, l_mag, l_phase = compute_frequency_margins(plant, pid_gains)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
    ax1.semilogx(w, g_mag, color="#7f8c8d", lw=1.8, ls="--", label="Uncompensated Plant G(s)")
    ax1.semilogx(w, l_mag, color="#2980b9", lw=2.2, label="Compensated Loop L(s) = C(s)G(s)")
    ax1.axhline(0.0, color="k", lw=0.9, ls=":")
    ax1.set_ylabel("Magnitude (dB)")
    ax1.set_title(
        f"Bode Plot (Gain Crossover = {margins['gain_crossover_rad_s']} rad/s, "
        f"Phase Margin = {margins['phase_margin_deg']}°)"
    )
    ax1.legend(loc="upper right")

    ax2.semilogx(w, g_phase, color="#7f8c8d", lw=1.8, ls="--", label="Plant G(s)")
    ax2.semilogx(w, l_phase, color="#2980b9", lw=2.2, label="Compensated L(s)")
    ax2.axhline(-180.0, color="#c0392b", lw=1.0, ls=":", label="-180° Stability Limit")
    ax2.set_xlabel("Frequency (rad/s)")
    ax2.set_ylabel("Phase (deg)")
    ax2.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(out_dir / "bode_stability_margins.png", dpi=180)
    plt.close(fig)


def run_all(out_dir: Path | None = None) -> Dict[str, object]:
    """Execute full benchmark suite, save plots & JSON summary, and return metrics."""
    out_dir = out_dir or Path("results")
    plant = DCMotorPlant(DCMotorParams())
    setpoint_rpm = 1500.0
    load_fn = lambda t: load_profile_step(t, step_time=2.0, torque_nm=0.5)

    # Gains tuned for <5% overshoot, <0.5s settling, >60 deg phase margin
    p_gains = PIDGains(kp=0.35, ki=0.0, kd=0.0, tau_d=0.01)
    pi_gains = PIDGains(kp=0.35, ki=2.2, kd=0.0, tau_d=0.01)
    pid_gains = PIDGains(kp=0.45, ki=2.8, kd=0.012, tau_d=0.008)

    v_open = plant.open_loop_voltage_for_rpm(setpoint_rpm)
    results = {
        "Open-Loop": run_open_loop(plant, v_const=v_open, load_fn=load_fn, setpoint_rpm=setpoint_rpm),
        "P-Only": run_closed_loop("P-Only", plant, p_gains, setpoint_rpm=setpoint_rpm, load_fn=load_fn),
        "PI": run_closed_loop("PI", plant, pi_gains, setpoint_rpm=setpoint_rpm, load_fn=load_fn),
        "PID": run_closed_loop("PID", plant, pid_gains, setpoint_rpm=setpoint_rpm, load_fn=load_fn),
    }

    chopper = PWMChopper(v_dc=plant.params.v_dc, switching_freq_hz=5000.0)
    pwm_res = run_closed_loop(
        "PID + 5 kHz PWM",
        plant,
        pid_gains,
        setpoint_rpm=setpoint_rpm,
        dt_sim=2e-6,
        dt_ctrl=2e-4,
        chopper=chopper,
        load_fn=load_fn,
    )

    metrics = {name: compute_step_metrics(res) for name, res in results.items()}
    metrics["PID + 5 kHz PWM"] = compute_step_metrics(pwm_res)

    # Steady-state PWM current ripple (peak-to-peak over last 50 ms)
    ss_mask = pwm_res.time_s >= 3.95
    i_ripple_pp = float(np.max(pwm_res.current_a[ss_mask]) - np.min(pwm_res.current_a[ss_mask]))
    speed_ripple_pp = float(np.max(pwm_res.speed_rpm[ss_mask]) - np.min(pwm_res.speed_rpm[ss_mask]))

    freq_margins, _, _, _ = compute_frequency_margins(plant, pid_gains)
    summary = {
        "motor_params": asdict(plant.params),
        "pid_gains": asdict(pid_gains),
        "open_loop_poles": [round(float(p.real), 3) for p in plant.poles()],
        "frequency_margins": freq_margins,
        "pwm_steady_state_ripple": {
            "current_ripple_pp_a": round(i_ripple_pp, 4),
            "speed_ripple_pp_rpm": round(speed_ripple_pp, 4),
        },
        "step_metrics": metrics,
    }

    generate_plots(results, pwm_res, plant, pid_gains, out_dir)
    with (out_dir / "metrics.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    return summary


if __name__ == "__main__":
    summary = run_all(Path("results"))
    print(json.dumps(summary, indent=2))
