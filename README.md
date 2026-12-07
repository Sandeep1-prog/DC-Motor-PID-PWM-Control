# Closed-Loop DC Motor Speed Control with Anti-Windup PID & PWM Drive

Simulation and frequency-domain stability analysis of a **24 V armature-controlled DC motor** driven by an **anti-windup PID controller** and a **5 kHz PWM DC chopper**, implemented in Python using `NumPy`, `SciPy`, and `Matplotlib`.

---

## System Architecture

```
Setpoint (1500 RPM) ──(+)──► [ Anti-Windup PID ] ──u(t)──► [ 5 kHz PWM Chopper ] ──V_pwm──► [ DC Motor Plant ] ──► Speed (RPM)
                       ▲                                                                                                │
                       └─────────────────────────────────────── Speed Feedback ─────────────────────────────────────────┘
```

### Motor Mathematical Model
- **Electrical dynamics:** $V_a(t) = I_a(t) R_a + L_a \frac{dI_a}{dt} + K_b \omega(t)$
- **Mechanical dynamics:** $J \frac{d\omega}{dt} + B \omega(t) = K_t I_a(t) - T_L(t)$
- **Transfer function:**

$$G(s) = \frac{\omega(s)}{V_a(s)} = \frac{K_t}{(Js + B)(L_a s + R_a) + K_t K_b}$$

| Parameter | Symbol | Value |
| :--- | :---: | :--- |
| DC Bus Voltage | $V_{\text{dc}}$ | `24.0 V` |
| Armature Resistance | $R_a$ | `1.0 Ω` |
| Armature Inductance | $L_a$ | `0.005 H` |
| Torque / Back-EMF Constants | $K_t, K_b$ | `0.1 N·m/A`, `0.1 V·s/rad` |
| Rotor Inertia | $J$ | `0.002 kg·m²` |
| Viscous Friction | $B$ | `0.001 N·m·s/rad` |
| Open-Loop Poles | $s_1, s_2$ | `-5.645`, `-194.855 rad/s` |

---

## Controller & PWM Drive Design

- **PID Controller (`src/pid_controller.py`):**
  - Gains: $K_p = 0.45$, $K_i = 2.8$, $K_d = 0.012$, derivative filter $\tau_d = 0.008\text{ s}$
  - Derivative-on-measurement to eliminate setpoint kick
  - Conditional-integration **anti-windup** with `[0, 24 V]` actuator saturation
- **PWM Chopper (`src/pwm_drive.py`):**
  - Unipolar `5 kHz` sawtooth carrier converting voltage command $u(t)$ into duty cycle $D \in [0, 1]$
  - Simulated with `2 µs` fixed RK4 sub-steps (`100` steps per PWM period) to capture switching ripple

---

## Key Simulation Results

Scenario: Step reference to **1500 RPM** at $t = 0\text{ s}$, followed by a sudden **+0.5 N·m mechanical load torque step** at $t = 2.0\text{ s}$.

| Controller | Rise Time (s) | Settling Time (s) | Overshoot (%) | Pre-Load SS Error (%) | Load Speed Dip (RPM) | Post-Load Recovery (s) | Post-Load SS Error (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Open-Loop** | 0.3892 | 0.6982 | 0.000 | 0.0024 | 434.05 | — (unrecovered) | 28.9363 |
| **P-Only** | — | — | 0.000 | 23.9130 | 462.49 | — (unrecovered) | 30.8328 |
| **PI** | 0.2430 | 0.4934 | 0.000 | 0.0002 | 81.83 | 0.2982 | 0.0001 |
| **Anti-Windup PID (Ideal)** | **0.2082** | **0.3342** | **0.352** | **0.0000** | **61.42** | **0.2806** | **0.0000** |
| **PID + 5 kHz PWM Drive** | **0.2078** | **0.3338** | **0.404** | **0.0004** | **60.88** | **0.2820** | **0.0285** |

- **Frequency-Domain Margins ($L(s) = C(s)G(s)$):**
  - Gain Crossover Frequency: **28.394 rad/s**
  - Phase Margin: **116.24°**
  - Gain Margin: **∞ dB**
- **Steady-State 5 kHz PWM Ripple:**
  - Armature Current Ripple (pk-pk): **0.1282 A**
  - Speed Ripple (pk-pk): **0.0718 RPM**

---

## Visualizations

### 1. Speed Tracking & Load Disturbance Comparison
![Speed Comparison](results/speed_comparison.png)

### 2. Ideal PID vs. 5 kHz PWM Chopper Drive
![PWM vs Ideal](results/pwm_vs_ideal_response.png)

### 3. Armature Current & PWM Switching Ripple
![Armature Current Ripple](results/armature_current_pwm_ripple.png)

### 4. Bode Plot & Stability Margins
![Bode Plot](results/bode_stability_margins.png)

---

## Project Structure

```
DC-Motor-PID-PWM-Control/
├── src/
│   ├── __init__.py
│   ├── motor_model.py        # 24 V DC motor ODEs, RK4 integrator, transfer function
│   ├── pid_controller.py     # Anti-windup PID with derivative filter & C(s) model
│   ├── pwm_drive.py          # 5 kHz PWM chopper stage
│   └── simulate.py           # Benchmark runner, metrics, Bode analysis, plots
├── tests/
│   └── test_simulation.py    # Unit & integration tests (pytest)
├── results/
│   ├── speed_comparison.png
│   ├── pwm_vs_ideal_response.png
│   ├── armature_current_pwm_ripple.png
│   ├── bode_stability_margins.png
│   └── metrics.json
├── requirements.txt
└── README.md
```

---

## How to Run

```bash
pip install -r requirements.txt
python -m src.simulate
python -m pytest -v
```
