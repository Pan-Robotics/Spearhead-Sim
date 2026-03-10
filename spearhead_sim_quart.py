#!/usr/bin/env python3
"""
spearhead_sim_quat.py

Demonstration of the Spearhead UAV model using:
  - Quaternion-based orientation to avoid gimbal lock
  - The same alpha/beta aerodynamic polynomials as the Euler version
  - Nested PID controllers for altitude, velocity, attitude, and rates
  - RK4 integration for 60s (hover first 30s, forward flight next 30s)

Fixes applied (analytically derived from plant linearisation):
  1. W_HOVER feedforward: hover equilibrium throttle per motor ≈ 808
     (from F=M*g/4=49.05 N, K=1.123e-6, Ku/tau=8.18 → w=6610 rad/s → U=808).
     Previously base_throttle=100 required the integral to ramp ~708 cmd units
     before the aircraft could lift off, taking hundreds of seconds.
  2. Hover motor mixer corrected: the previous mixer produced ΔLT=0 and ΔNT=0
     for roll/yaw commands (perturbations cancelled algebraically). Corrected
     against the report moment equations:
       LT = L1*((F1+F3)-(F2+F4))  →  m1/m3 get +roll, m2/m4 get -roll
       NT = τ1-τ2-τ3+τ4           →  m1/m4 get +yaw,  m2/m3 get -yaw
  3. All PID gains updated to match the linearised plant. Rate loop Kp was
     ~200× too small for hover and ~15× too small for forward flight.
  4. Integral anti-windup clamps added to every PID instance.
  5. A dedicated low-gain pitch PID added for the transition phase so that
     velocity error does not map to unphysically large pitch commands.
  6. Forward flight pitch reference clamped to ±0.25 rad (±14°).
  7. Spinup phase now ramps motors to W_HOVER so no altitude drop occurs
     when control is handed over at t=5 s.
  8. NOTE: forward-flight rate gains are designed at V=15 m/s. Aerodynamic
     effectiveness scales as V², so gains should be divided by (V/15)² when
     operating at other speeds (gain scheduling).
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import csv
import os
import datetime

# ---------------------------------------------------------------------------
# Hover equilibrium throttle per vertical motor (command units, 0–1000 scale)
# Derivation: F_hover = M*g/4 = 20*9.81/4 = 49.05 N
#             K_vert = 1.123e-6 N·s²/rad²
#             w_hover = sqrt(49.05 / 1.123e-6) ≈ 6610 rad/s
#             w_ss = (Ku[0]/44.22) * U  →  8.18 * U
#             U_hover = 6610 / 8.18 ≈ 808
W_HOVER = 808.0
# ---------------------------------------------------------------------------

##############################################################################
# Quaternion Utilities
##############################################################################

def normalize_quaternion(q):
    """Normalizes the quaternion q = [q0, q1, q2, q3] to unit length."""
    normq = np.linalg.norm(q)
    if normq < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    return q / normq

def quat_to_euler(q):
    """Converts quaternion [q0, q1, q2, q3] to Euler angles (phi, theta, psi) in radians."""
    q0, q1, q2, q3 = q
    sinr_cosp = 2.0 * (q0 * q1 + q2 * q3)
    cosr_cosp = 1.0 - 2.0 * (q1 * q1 + q2 * q2)
    phi = np.arctan2(sinr_cosp, cosr_cosp)
    sinp = 2.0 * (q0 * q2 - q3 * q1)
    if abs(sinp) >= 1.0:
        theta = np.sign(sinp) * (np.pi / 2.0)
    else:
        theta = np.arcsin(sinp)
    siny_cosp = 2.0 * (q0 * q3 + q1 * q2)
    cosy_cosp = 1.0 - 2.0 * (q2 * q2 + q3 * q3)
    psi = np.arctan2(siny_cosp, cosy_cosp)
    return phi, theta, psi

def quat_kinematics(q, p, q_omega, r):
    """Computes quaternion derivative given body rates p, q, r."""
    Omega = np.array([
        [0.0, -p, -q_omega, -r],
        [p, 0.0, r, -q_omega],
        [q_omega, -r, 0.0, p],
        [r, q_omega, -p, 0.0]
    ])
    dqdt = 0.5 * (Omega @ q)
    return dqdt

def quat_multiply(qA, qB):
    """Hamilton product of two quaternions qA and qB."""
    w1, x1, y1, z1 = qA
    w2, x2, y2, z2 = qB
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 + y1 * w2 + z1 * x2 - x1 * z2
    z = w1 * z2 + z1 * w2 + x1 * y2 - y1 * x2
    return np.array([w, x, y, z], dtype=float)

def rotate_inertial_to_body(v, q):
    """Rotate vector v from inertial to body frame using quaternion q."""
    wv = np.array([0.0, v[0], v[1], v[2]])
    qc = np.array([q[0], -q[1], -q[2], -q[3]])
    first = quat_multiply(q, wv)
    out = quat_multiply(first, qc)
    return out[1:]

def rotate_body_to_inertial(v, q):
    """Rotate vector v from body to inertial frame using quaternion q."""
    wv = np.array([0.0, v[0], v[1], v[2]])
    qc = np.array([q[0], -q[1], -q[2], -q[3]])
    first = quat_multiply(qc, wv)
    out = quat_multiply(first, q)
    return out[1:]

##############################################################################
# Loading Aerodynamic Data
##############################################################################

def load_adb_w_hat(filename):
    """Loads aerodynamic database from 'adb_w_hat.txt', shaped (nBeta, 9, 6)."""
    raw = np.loadtxt(filename)
    rows, cols = raw.shape
    if cols != 6 or rows % 9 != 0:
        raise ValueError("adb_w_hat.txt must have multiple-of-9 rows, 6 cols.")
    nBeta = rows // 9
    adb = raw.reshape((nBeta, 9, 6))
    # Non-uniform beta breakpoints from CFD adaptive sampling (Table 4, report).
    # 56 values: the table lists 55; -165 is the inferred missing value between
    # -170 and -160 (consistent with the symmetric 5-degree spacing at the extremes).
    beta_breakpoints = np.array([
        -180, -175, -170, -165, -160, -150, -140, -130, -120, -110, -100,
        -90, -80, -70, -60, -50, -40, -30, -25, -21, -18, -15, -12, -10,
        -8, -6, -4, -2, 0, 2, 4, 6, 8, 10, 12, 15, 18, 21, 25, 30,
        40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160, 170, 175, 180
    ], dtype=float)
    if len(beta_breakpoints) != nBeta:
        raise ValueError(
            f"Beta breakpoint count ({len(beta_breakpoints)}) != ADB groups ({nBeta})."
        )
    return adb, beta_breakpoints

def load_single_polynomial(filename):
    """Loads a 9×6 block for elevons or rudder from file."""
    arr = np.loadtxt(filename)
    if arr.shape != (9, 6):
        raise ValueError(f"{filename} must be exactly 9×6.")
    return arr

def aerodynamic_coeffs(alpha_deg, beta_deg, adb, beta_breaks):
    """Returns [CFX, CFY, CFZ, CMX, CMY, CMZ] from alpha_deg, beta_deg."""
    # Clamp to ADB valid range — prevents 9th-order polynomial from diverging at
    # extreme angles (blowup to 1e49 forces observed when alpha exits this range).
    alpha_deg = np.clip(alpha_deg, -30.0, 30.0)
    beta_deg  = np.clip(beta_deg,  -30.0, 30.0)
    alpha_rad = np.radians(alpha_deg)
    i = np.argmin(np.abs(beta_breaks - beta_deg))
    block_9x6 = adb[i, :, :]
    alpha_poly = np.array([alpha_rad**p for p in range(9)])
    return alpha_poly @ block_9x6

def elevon_rudder_coeffs(angle_deg, poly_9x6):
    """Computes coefficients for deflection angle using a single 9×6 polynomial."""
    apoly = np.array([angle_deg**p for p in range(9)])
    return apoly @ poly_9x6

##############################################################################
# Spearhead Model with Quaternions
##############################################################################

def spearhead_model_quat(X, U, adb, beta_breaks, le_9x6, re_9x6, rudder_9x6):
    """UAV dynamics with quaternion-based rotation."""
    M = 20.0
    g = 9.81
    rho = 1.225
    Ixx, Iyy, Izz = 8.734, 5.592, 13.623
    L1, L2 = 1.65, 1.425
    C, S = 0.32, 2.24

    u, v, w = X[0:3]
    p, q_omega, r_ = X[3:6]
    x, y, z = X[6:9]
    q0, q1, q2, q3 = X[9:13]
    w1, w2, w3, w4, w5 = X[13:18]
    dl, dr, drd = X[18:21]
    quat = np.array([q0, q1, q2, q3])

    K = np.array([1.123e-6, 2.25e-6, 7.708e-7, 18.708e-7])
    Mtau = np.array([1/44.22, 1/44.22, 1/20])
    # Servo Ku = bandwidth (20 rad/s) × 1 → steady-state dl_ss = U (1:1 deg tracking).
    # Previous value 3.6 gave dl_ss = 0.18×U (only 18% of commanded angle reached).
    Ku = np.array([44.2205*8.18, 44.2205*7.02, 20.0])

    F1 = K[0] * (w1**2)
    F2 = K[0] * (w2**2)
    F3 = K[0] * (w3**2)
    F4 = K[0] * (w4**2)
    F5 = K[1] * (w5**2)
    Tau1 = K[2] * (w1**2)
    Tau2 = -K[2] * (w2**2)
    Tau3 = -K[2] * (w3**2)
    Tau4 = K[2] * (w4**2)
    Tau5 = K[3] * (w5**2)
    Fn = F1 + F2 + F3 + F4
    Taun = Tau1 + Tau2 + Tau3 + Tau4

    V = np.sqrt(u*u + v*v + w*w)
    alpha_deg = np.degrees(np.arctan2(w, u)) if V > 1e-6 else 0.0
    beta_deg = np.degrees(np.arcsin(v / V)) if V > 1e-6 else 0.0

    adb_C = aerodynamic_coeffs(alpha_deg, beta_deg, adb, beta_breaks)
    le_C = elevon_rudder_coeffs(dl, le_9x6)
    re_C = elevon_rudder_coeffs(dr, re_9x6)
    rd_C = elevon_rudder_coeffs(drd, rudder_9x6)
    CFX = adb_C[0] + le_C[0] + re_C[0] + rd_C[0]
    CFY = adb_C[1] + le_C[1] + re_C[1] + rd_C[1]
    CFZ = adb_C[2] + le_C[2] + re_C[2] + rd_C[2]
    CMX = adb_C[3] + le_C[3] + re_C[3] + rd_C[3]
    CMY = adb_C[4] + le_C[4] + re_C[4] + rd_C[4]
    CMZ = adb_C[5] + le_C[5] + re_C[5] + rd_C[5]
    qS = 0.5 * rho * (V**2)
    FAx, FAy, FAz = qS * S * CFX, qS * S * CFY, qS * S * CFZ
    LA, MA, NA = qS * S * C * CMX, qS * S * C * CMY, qS * S * C * CMZ

    FTx, FTy, FTz = F5, 0.0, -Fn

    FGx, FGy, FGz = rotate_inertial_to_body(np.array([0.0, 0.0, M * g]), quat)

    LT = L1 * ((F1 + F3) - (F2 + F4)) + Tau5
    MT = L2 * ((F1 + F2) - (F3 + F4))
    NT = Taun

    dudt = (FGx + FAx + FTx) / M - q_omega * w + r_ * v
    dvdt = (FGy + FAy + FTy) / M - r_ * u + p * w
    dwdt = (FGz + FAz + FTz) / M - p * v + q_omega * u

    dpdt = (LA + LT - q_omega * r_ * (Izz - Iyy)) / Ixx
    dqdt = (MA + MT - p * r_ * (Ixx - Izz)) / Iyy
    drdt = (NA + NT - p * q_omega * (Iyy - Ixx)) / Izz

    dxdt, dydt, dzdt = rotate_body_to_inertial(np.array([u, v, w]), quat)

    qdot = quat_kinematics(quat, p, q_omega, r_)

    dw1dt = -(1.0 / Mtau[0]) * w1 + Ku[0] * U[0]
    dw2dt = -(1.0 / Mtau[0]) * w2 + Ku[0] * U[1]
    dw3dt = -(1.0 / Mtau[0]) * w3 + Ku[0] * U[2]
    dw4dt = -(1.0 / Mtau[0]) * w4 + Ku[0] * U[3]
    dw5dt = -(1.0 / Mtau[1]) * w5 + Ku[1] * U[4]
    dl_dt = -(1.0 / Mtau[2]) * dl + Ku[2] * U[5]
    dr_dt = -(1.0 / Mtau[2]) * dr + Ku[2] * U[6]
    drd_dt = -(1.0 / Mtau[2]) * drd + Ku[2] * U[7]

    dX = np.zeros(21)
    dX[0:6] = [dudt, dvdt, dwdt, dpdt, dqdt, drdt]
    dX[6:9] = [dxdt, dydt, dzdt]
    dX[9:13] = qdot
    dX[13:18] = [dw1dt, dw2dt, dw3dt, dw4dt, dw5dt]
    dX[18:21] = [dl_dt, dr_dt, drd_dt]
    return dX

##############################################################################
# Control Classes
##############################################################################

class PID:
    """Generic PID controller with optional integral anti-windup."""
    def __init__(self, Kp, Ki, Kd, dt, integral_limit=None):
        self.Kp = Kp
        self.Ki = Ki
        self.Kd = Kd
        self.dt = dt
        self.integral = 0.0
        self.prev_error = 0.0
        # integral_limit clamps the raw integral accumulator to ±integral_limit,
        # bounding the Ki contribution to ±Ki*integral_limit.
        self.integral_limit = integral_limit

    def update(self, error):
        self.integral += error * self.dt
        if self.integral_limit is not None:
            self.integral = np.clip(self.integral, -self.integral_limit, self.integral_limit)
        derivative = (error - self.prev_error) / self.dt if self.dt > 0 else 0.0
        output = self.Kp * error + self.Ki * self.integral + self.Kd * derivative
        self.prev_error = error
        return output

    def reset(self):
        self.integral = 0.0
        self.prev_error = 0.0


class AltitudeController:
    """
    Outer loop: altitude error (m, NED) → desired vertical velocity (m/s, NED).
    Kp=0.15: 10 m error → 1.5 m/s desired climb (was 4 m/s → caused 3× overshoot).
    Output is additionally clamped to ±1.5 m/s at call sites.  Bandwidth ~0.15 rad/s.
    """
    def __init__(self, dt):
        self.pid = PID(Kp=0.15, Ki=0.005, Kd=0.08, dt=dt, integral_limit=50)

    def update(self, ref_alt, current_alt):
        error = ref_alt - current_alt
        return self.pid.update(error)


class VelocityController:
    """
    Middle loop:
      vert_pid  — vertical velocity error (m/s) → thrust correction (cmd units).
                  Kp=35 derived from: az = 0.0243 m/s²/cmd → Kp = 1/0.0243 ≈ 41.
      fwd_pid   — forward velocity error (m/s) → pusher throttle correction (cmd units).
                  Kp=35 matches hover-thrust plant scaling for pusher.
      fwd_pitch_pid — forward velocity error (m/s) → pitch angle reference (rad)
                  for the transition phase only. Small gains to keep pitch physical.
    """
    def __init__(self, dt):
        self.vert_pid      = PID(Kp=35,   Ki=6,     Kd=8,    dt=dt, integral_limit=15)
        self.fwd_pid       = PID(Kp=20,   Ki=0.5,   Kd=0,    dt=dt, integral_limit=50)
        self.fwd_pitch_pid = PID(Kp=0.03, Ki=0.005, Kd=0.01, dt=dt, integral_limit=0.5)

    def update_vertical(self, desired_vz, current_vz):
        # NED sign convention: negative vz = upward. To climb (desired_vz < 0)
        # we need MORE thrust, so error must be positive → use (current - desired).
        error = current_vz - desired_vz
        return self.vert_pid.update(error)

    def update_forward(self, desired_vx, current_vx):
        error = desired_vx - current_vx
        return self.fwd_pid.update(error)

    def update_transition_pitch(self, desired_vx, current_vx):
        """Maps forward velocity error to a pitch reference (rad) for transition."""
        error = desired_vx - current_vx
        return np.clip(self.fwd_pitch_pid.update(error), -0.30, 0.30)


class AttitudeController:
    """
    Middle loop (hover / transition): angle error (rad) → desired body rate (rad/s).
    Gains reduced to damp the ±30° attitude oscillations seen in hover.
    Kd kept small — at dt=0.001 s a large Kd amplifies high-frequency noise.
    """
    def __init__(self, dt):
        self.roll_pid  = PID(Kp=1.8, Ki=0.02, Kd=0.05, dt=dt, integral_limit=30)
        self.pitch_pid = PID(Kp=1.8, Ki=0.02, Kd=0.05, dt=dt, integral_limit=30)
        self.yaw_pid   = PID(Kp=1.2, Ki=0.02, Kd=0.04, dt=dt, integral_limit=25)

    def update(self, ref_roll, ref_pitch, ref_yaw, current_roll, current_pitch, current_yaw):
        roll_rate  = self.roll_pid.update(ref_roll  - current_roll)
        pitch_rate = self.pitch_pid.update(ref_pitch - current_pitch)
        yaw_rate   = self.yaw_pid.update(ref_yaw   - current_yaw)
        return roll_rate, pitch_rate, yaw_rate


class ForwardAttitudeController:
    """
    Middle loop (forward flight): angle error (rad) → desired body rate (rad/s).
    Ki and Kd reduced — Ku[2]=20 now gives 1:1 servo tracking so less integral needed.
    """
    def __init__(self, dt):
        self.roll_pid  = PID(Kp=1.5, Ki=0.02, Kd=0.05, dt=dt, integral_limit=30)
        self.pitch_pid = PID(Kp=2.0, Ki=0.04, Kd=0.08, dt=dt, integral_limit=30)
        self.yaw_pid   = PID(Kp=1.5, Ki=0.02, Kd=0.04, dt=dt, integral_limit=25)

    def update(self, ref_roll, ref_pitch, ref_yaw, current_roll, current_pitch, current_yaw):
        roll_rate  = self.roll_pid.update(ref_roll  - current_roll)
        pitch_rate = self.pitch_pid.update(ref_pitch - current_pitch)
        yaw_rate   = self.yaw_pid.update(ref_yaw   - current_yaw)
        return roll_rate, pitch_rate, yaw_rate


class RateController:
    """
    Inner loop (hover): body-rate error (rad/s) → motor differential command (cmd units).

    Analytically derived Kp (from linearised plant) then derated ≈40% for stability margin
    against model nonlinearities and motor saturation.  Kd kept very small because at
    dt=0.001 s the discrete derivative magnifies noise by 1/dt — Kd_eff = Kd/dt.
      α_roll  ≈ 0.092 rad/s²/cmd  → linear Kp≈38, derated → Kp=22
      α_pitch ≈ 0.124 rad/s²/cmd  → linear Kp≈32, derated → Kp=18
      α_yaw   ≈ 0.025 rad/s²/cmd  → linear Kp≈70, derated → Kp=40

    NOTE: corrected hover mixer is required for non-zero roll/yaw torques.
    """
    def __init__(self, dt):
        self.roll_rate_pid  = PID(Kp=22, Ki=4, Kd=0.3, dt=dt, integral_limit=25)
        self.pitch_rate_pid = PID(Kp=18, Ki=3, Kd=0.3, dt=dt, integral_limit=15)
        self.yaw_rate_pid   = PID(Kp=40, Ki=3, Kd=0.8, dt=dt, integral_limit=14)

    def update(self, desired_roll_rate, desired_pitch_rate, desired_yaw_rate, p, q, r):
        roll_cmd  = self.roll_rate_pid.update(desired_roll_rate  - p)
        pitch_cmd = self.pitch_rate_pid.update(desired_pitch_rate - q)
        yaw_cmd   = self.yaw_rate_pid.update(desired_yaw_rate   - r)
        return roll_cmd, pitch_cmd, yaw_cmd


class ForwardRateController:
    """
    Inner loop (forward flight): body-rate error (rad/s) → elevon/rudder deflection (deg).

    Gains designed at V = 15 m/s (qS = 137.8 N/m²).  Aerodynamic effectiveness
    scales as V², so for other airspeeds multiply Kp and Ki by (15/V)²
    (gain scheduling).
      α_pitch_aero ≈ 1.39 rad/s²/deg  → Kp = 3/1.39 ≈ 2.0
      α_roll_aero  ≈ 1.02 rad/s²/deg  → Kp = 3/1.02 ≈ 2.2 (differential elevon)
      α_yaw_aero   ≈ 0.53 rad/s²/deg  → Kp = 2/0.53 ≈ 3.0 (rudder)
    """
    def __init__(self, dt):
        self.roll_rate_pid  = PID(Kp=2.2, Ki=0.4, Kd=0.04, dt=dt, integral_limit=37)
        self.pitch_rate_pid = PID(Kp=2.0, Ki=0.4, Kd=0.04, dt=dt, integral_limit=37)
        self.yaw_rate_pid   = PID(Kp=3.0, Ki=0.3, Kd=0.06, dt=dt, integral_limit=50)

    def update(self, desired_roll_rate, desired_pitch_rate, desired_yaw_rate, p, q, r):
        roll_cmd  = self.roll_rate_pid.update(desired_roll_rate  - p)
        pitch_cmd = self.pitch_rate_pid.update(desired_pitch_rate - q)
        yaw_cmd   = self.yaw_rate_pid.update(desired_yaw_rate   - r)
        return roll_cmd, pitch_cmd, yaw_cmd

##############################################################################
# Main Simulation
##############################################################################

def run_spearhead_sim_quat():
    """120s simulation: 5s spinup, 25s hover, 30s transition, 30s+ forward flight."""
    # ------------------------------------------------------------------
    # Logging setup — creates logs/ directory next to the script
    # ------------------------------------------------------------------
    script_dir = os.path.dirname(os.path.abspath(__file__))
    log_dir    = os.path.join(script_dir, 'logs')
    os.makedirs(log_dir, exist_ok=True)
    ts         = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    log_path   = os.path.join(log_dir, f'flight_{ts}.log')
    csv_path   = os.path.join(log_dir, f'flight_{ts}.csv')

    adb, beta_breaks = load_adb_w_hat('adb_w_hat.txt')
    le_9x6 = load_single_polynomial('le_w_hat.txt')
    re_9x6 = load_single_polynomial('re_w_hat.txt')
    rudder_9x6 = load_single_polynomial('rudder_w_hat.txt')

    dt = 0.001
    tf = 120.0
    time = np.arange(0.0, tf + dt, dt)
    N = len(time)

    # Phase boundaries (seconds)
    T_SPINUP = 5.0
    T_HOVER  = 30.0
    T_TRANS  = 60.0   # 30-second transition window — allows time to build speed to 20 m/s
    # Forward flight: T_TRANS → tf

    X = np.zeros(21)
    X[9] = 1.0    # Quaternion identity (level, zero heading)

    ref_alt     = -50.0   # Desired NED altitude (m); negative = above ground
    ref_roll    =  0.0    # Desired roll  (rad)
    ref_yaw     =  0.0    # Desired yaw   (rad)
    ref_fwd_vel = 20.0    # Desired forward velocity (m/s) — min wing-supported speed ≈13 m/s at α=8°; 20 m/s is safe trim

    alt_ctrl      = AltitudeController(dt)
    vel_ctrl      = VelocityController(dt)
    att_ctrl      = AttitudeController(dt)
    att_ctrl_fwd  = ForwardAttitudeController(dt)
    rate_ctrl     = RateController(dt)
    rate_ctrl_fwd = ForwardRateController(dt)

    X_hist = np.zeros((N, 21))
    U_hist = np.zeros((N, 8))

    trans_entered    = False   # one-shot fwd_pid reset on entering transition
    fwd_entered      = False   # one-shot integrator reset on entering forward flight
    fwd_stack_active = False   # forward-flight PIDs gated until aero_blend is meaningful
    _fwd_vx_entry    = 0.0    # forward speed at FWD entry (for ramped target)
    _fwd_t_entry     = 0.0    # time at FWD entry (for ramp fraction)

    # ------------------------------------------------------------------
    # Open log files and write header
    # ------------------------------------------------------------------
    LOG_HZ    = 10          # log rate (Hz); 1 row per 1/LOG_HZ seconds
    log_every = max(1, int(round(1.0 / (LOG_HZ * dt))))   # steps between rows

    _csv_cols = [
        'time_s', 'phase',
        'x_m', 'y_m', 'z_ned_m', 'alt_m',
        'vx_ms', 'vz_ms', 'u_ms', 'v_ms', 'w_ms',
        'roll_deg', 'pitch_deg', 'yaw_deg',
        'p_dps', 'q_dps', 'r_dps',
        'alpha_deg', 'beta_deg', 'V_ms',
        'w1_rads', 'w2_rads', 'w3_rads', 'w4_rads', 'w5_rads',
        'dl_deg', 'dr_deg', 'drd_deg',
        'm1_cmd', 'm2_cmd', 'm3_cmd', 'm4_cmd', 'm5_cmd',
        'servo_le_deg', 'servo_re_deg', 'servo_rud_deg',
        'aero_blend', 'time_blend',
        'alt_error_m', 'fwd_vel_error_ms',
    ]

    log_rows = []   # accumulated in memory, written after simulation

    with open(log_path, 'w') as lf:
        lf.write('=' * 72 + '\n')
        lf.write(f'  Spearhead UAV — Flight Simulation Log\n')
        lf.write(f'  Generated : {datetime.datetime.now().isoformat()}\n')
        lf.write('=' * 72 + '\n\n')
        lf.write('[SIMULATION PARAMETERS]\n')
        lf.write(f'  dt          = {dt} s\n')
        lf.write(f'  tf          = {tf} s\n')
        lf.write(f'  T_SPINUP    = {T_SPINUP} s\n')
        lf.write(f'  T_HOVER     = {T_HOVER} s\n')
        lf.write(f'  T_TRANS     = {T_TRANS} s\n')
        lf.write(f'  ref_alt     = {ref_alt} m (NED; {-ref_alt} m AGL)\n')
        lf.write(f'  ref_fwd_vel = {ref_fwd_vel} m/s\n')
        lf.write(f'  W_HOVER     = {W_HOVER}\n\n')
        lf.write('[VEHICLE PARAMETERS]\n')
        lf.write(f'  M=20 kg  Ixx=8.734  Iyy=5.592  Izz=13.623 kg·m²\n')
        lf.write(f'  K  = [1.123e-6, 2.25e-6, 7.708e-7, 18.708e-7]\n')
        lf.write(f'  Ku = [44.2205×8.18, 44.2205×7.02, 20.0]\n')
        lf.write(f'  Mtau = [1/44.22, 1/44.22, 1/20]\n\n')
        lf.write('[PID GAINS]\n')
        ac = alt_ctrl.pid
        lf.write(f'  AltitudeController      : Kp={ac.Kp}  Ki={ac.Ki}  Kd={ac.Kd}  lim=±{ac.integral_limit}\n')
        vc_v = vel_ctrl.vert_pid
        lf.write(f'  VelocityCtrl (vert)     : Kp={vc_v.Kp}  Ki={vc_v.Ki}  Kd={vc_v.Kd}  lim=±{vc_v.integral_limit}\n')
        vc_f = vel_ctrl.fwd_pid
        lf.write(f'  VelocityCtrl (fwd)      : Kp={vc_f.Kp}  Ki={vc_f.Ki}  Kd={vc_f.Kd}  lim=±{vc_f.integral_limit}\n')
        for name, pid in [('AttCtrl roll (hover)', att_ctrl.roll_pid),
                          ('AttCtrl pitch (hover)', att_ctrl.pitch_pid),
                          ('AttCtrl yaw  (hover)', att_ctrl.yaw_pid)]:
            lf.write(f'  {name:<28}: Kp={pid.Kp}  Ki={pid.Ki}  Kd={pid.Kd}  lim=±{pid.integral_limit}\n')
        for name, pid in [('AttCtrl roll (fwd)', att_ctrl_fwd.roll_pid),
                          ('AttCtrl pitch (fwd)', att_ctrl_fwd.pitch_pid),
                          ('AttCtrl yaw  (fwd)', att_ctrl_fwd.yaw_pid)]:
            lf.write(f'  {name:<28}: Kp={pid.Kp}  Ki={pid.Ki}  Kd={pid.Kd}  lim=±{pid.integral_limit}\n')
        for name, pid in [('RateCtrl roll  (hover)', rate_ctrl.roll_rate_pid),
                          ('RateCtrl pitch (hover)', rate_ctrl.pitch_rate_pid),
                          ('RateCtrl yaw   (hover)', rate_ctrl.yaw_rate_pid)]:
            lf.write(f'  {name:<28}: Kp={pid.Kp}  Ki={pid.Ki}  Kd={pid.Kd}  lim=±{pid.integral_limit}\n')
        for name, pid in [('RateCtrl roll  (fwd)', rate_ctrl_fwd.roll_rate_pid),
                          ('RateCtrl pitch (fwd)', rate_ctrl_fwd.pitch_rate_pid),
                          ('RateCtrl yaw   (fwd)', rate_ctrl_fwd.yaw_rate_pid)]:
            lf.write(f'  {name:<28}: Kp={pid.Kp}  Ki={pid.Ki}  Kd={pid.Kd}  lim=±{pid.integral_limit}\n')
        lf.write('\n[PHASE EVENTS]\n')

    # Per-phase accumulators for summary statistics
    _phase_stats = {
        'spinup':     {'alt': [], 'vx': [], 'roll': [], 'pitch': []},
        'hover':      {'alt': [], 'vx': [], 'roll': [], 'pitch': []},
        'transition': {'alt': [], 'vx': [], 'roll': [], 'pitch': [], 'm5': []},
        'fwd_flight': {'alt': [], 'vx': [], 'roll': [], 'pitch': [], 'm5': []},
    }
    _prev_phase = None
    _phase_t_enter = {p: None for p in _phase_stats}

    for i, t in enumerate(time):
        X_hist[i, :] = X
        z = X[8]
        quat = normalize_quaternion(X[9:13])
        X[9:13] = quat
        phi, theta, psi = quat_to_euler(quat)
        p, q, r = X[3:6]
        u, v, w = X[0:3]
        dxdt, dydt, dzdt = rotate_body_to_inertial(np.array([u, v, w]), quat)
        vz = dzdt                          # NED vertical velocity (+ = downward)
        vx = np.sqrt(dxdt**2 + dydt**2)   # Horizontal ground speed

        # ------------------------------------------------------------------
        # Phase 1 (0–5 s): Spin-up — ramp vertical rotors to W_HOVER.
        # Pusher and servos off.
        # ------------------------------------------------------------------
        if t <= T_SPINUP:
            base_throttle_spinup = (t / T_SPINUP) * W_HOVER
            m1 = m2 = m3 = m4 = base_throttle_spinup
            m5 = 0.0
            servo_le = servo_re = servo_rud = 0.0

        # ------------------------------------------------------------------
        # UNIFIED ALTITUDE-FEEDBACK FLIGHT CONTROL (Phases 2–4)
        #
        # A single altitude-feedback loop runs continuously from hover through
        # forward flight with no phase-switching. The loop output is split
        # between two actuator paths whose authority scales with physics:
        #
        #   ROTOR PATH  — altitude via vertical thrust
        #     hover_cmd_frac = sqrt(1 – wing_lift_frac)
        #     Corrects for quadratic thrust–command relationship so that
        #     F_rotor (∝ cmd²) tracks the lift deficit linearly.
        #     At vx=0  → hover_cmd_frac=1 (rotors carry 100 % of weight).
        #     At vx=22.8 m/s → hover_cmd_frac=0 (wing carries 100 %).
        #
        #   PITCH PATH  — altitude via wing angle-of-attack
        #     ref_pitch_alt = –desired_vz × wing_lift_frac / max(vx, V_FLOOR)
        #     At vx=0  → pitch contribution = 0 (wing ineffective).
        #     At cruise → pitch contribution = full alt-ctrl output / vx.
        #     The two paths together always sum to the full altitude demand.
        #
        # PUSHER is the only actuator that distinguishes phases:
        #   Hover      : off
        #   Transition : open-loop time ramp 0→320 cmd (trim speed ≈ 20 m/s)
        #   Fwd flight : feedforward 320 + closed-loop fwd_pid correction
        #
        # SURFACES activate gradually via surf_blend (speed-based) so that
        # control authority only appears when dynamic pressure is meaningful.
        # ------------------------------------------------------------------

        else:
            # ---- UNIFIED ALTITUDE TRACKING (always active after spinup) ----

            # One-shot FWD entry: must run BEFORE altitude controllers are called
            # so that the fresh integrals (not the transition-contaminated ones) are
            # used for the very first FWD step.  Zeroing integrals (not full reset)
            # preserves prev_error, avoiding the Kd derivative spike that a full
            # reset would trigger.  _fwd_vx_entry and _fwd_t_entry are set here so
            # the ramped speed reference is available in the pusher block below.
            if t > T_TRANS and not fwd_entered:
                fwd_entered    = True
                _fwd_vx_entry  = vx
                _fwd_t_entry   = t
                alt_ctrl.pid.integral      = 0.0
                vel_ctrl.vert_pid.integral = 0.0
                vel_ctrl.fwd_pid.reset()

            # In forward flight the wing responds to pitch much more sharply
            # (aero effectiveness ∝ V²), so tighten the vertical-speed clamp to
            # prevent aggressive pitch commands and altitude overshoot.
            _vz_lim = 0.6 if fwd_entered else 1.5
            desired_vz  = np.clip(alt_ctrl.update(ref_alt, z), -_vz_lim, _vz_lim)
            thrust_cmd  = vel_ctrl.update_vertical(desired_vz, vz)

            # Wing lift fraction: portion of M·g the wing provides at alpha=0.
            # CFZ0 = 0.04888 from ADB at alpha=beta=0 (actual value; was wrong 0.27542).
            # Full-support speed: sqrt(M·g / (CFZ0·½ρ·S)) ≈ 54 m/s.
            _CFZ0 = 0.04888  # actual ADB CFZ at alpha=beta=0
            wing_lift_frac = np.clip(
                _CFZ0 * 0.5 * 1.225 * vx**2 * 2.24 / (20.0 * 9.81), 0.0, 1.0)

            # Rotor command fraction: sqrt corrects quadratic thrust-command law so
            # F_rotor ∝ hover_cmd_frac² = (1 – wing_lift_frac) ∝ lift deficit.
            hover_cmd_frac = np.sqrt(max(0.0, 1.0 - wing_lift_frac))

            # Pitch altitude contribution: fades in as wing gains authority.
            # When wing_lift_frac=0 (hover) → ref_pitch_alt=0, rotors handle all.
            # When wing_lift_frac=1 (cruise) → ref_pitch_alt = full alt-ctrl demand/vx.
            ref_pitch_alt = -desired_vz * wing_lift_frac / max(vx, 15.0)

            # Speed-based pitch reference for FWD flight.
            # At cruise (vx=ref_fwd_vel) pitch matches equilibrium where gravity drag
            # balances the aero forward force (CFX): pitch_eq = arcsin(FAx / Mg).
            # When vx > ref, pitch_acc increases → more gravity drag → decelerates.
            # When vx < ref (acceleration), clamp to 0 → no extra gravity penalty.
            if fwd_entered:
                _pitch_cruise_eq = (0.00374 * 0.5 * 1.225 * ref_fwd_vel**2 * 2.24) / (20.0 * 9.81)
                _pitch_spd_fb    = 0.005 * (vx - ref_fwd_vel)
                ref_pitch_acc    = np.clip(_pitch_cruise_eq + _pitch_spd_fb, 0.0, 0.20)
            else:
                ref_pitch_acc = 0.0

            ref_pitch = np.clip(ref_pitch_alt + ref_pitch_acc, -0.20, 0.20)

            # ---- HOVER ATTITUDE CONTROL (m1–m4 differential, always active) ----
            roll_rate, pitch_rate, yaw_rate = att_ctrl.update(
                ref_roll, ref_pitch, ref_yaw, phi, theta, psi)
            roll_cmd, pitch_cmd, yaw_cmd = rate_ctrl.update(
                roll_rate, pitch_rate, yaw_rate, p, q, r)

            # base_throttle fades toward zero as the wing takes over vertical support.
            # In forward flight, clamp to a minimum of 100 cmd so that the vertical
            # rotors always retain differential authority to counteract the pusher
            # reaction torque. The extra vertical thrust at base=100 is only ~3 N
            # (~1.5% of M·g) and is transparent to the altitude feedback loop.
            base_throttle = hover_cmd_frac * (W_HOVER + thrust_cmd)
            if fwd_entered:
                base_throttle = max(base_throttle, 100.0)

            # Pusher reaction-torque feedforward: the pusher motor creates a roll
            # moment Tau5 = K[3]*w5^2 that enters LT directly (model line:
            # LT = L1*((F1+F3)-(F2+F4)) + Tau5). Correct it proactively rather
            # than waiting for roll to build up and fighting it with the PID.
            #
            # Required: L1*K[0]*8*Ku0^2 * base * roll_ff = -Tau5
            # → roll_ff = -Tau5 / (L1*K[0]*8*(8.18)^2*base)
            # With base ≥ 100 in forward flight, this is always computable.
            _w5_actual = X[17]   # actual pusher speed from current state
            _Tau5_ff   = 1.8708e-6 * _w5_actual ** 2
            if base_throttle > 1.0:
                _roll_ff = np.clip(
                    -_Tau5_ff / (1.65 * 1.123e-6 * 8.0 * 8.18**2 * base_throttle),
                    -100, 100)
            else:
                _roll_ff = 0.0

            # Blend hover pitch/yaw authority out as surface authority blends in.
            # This prevents a hard control authority gap at FWD entry (which at
            # vx=6 m/s has only 7% surface authority via surf_blend). The hover
            # contribution fades to zero exactly when surfaces are fully active.
            # Hover roll is kept at full authority throughout for pusher anti-torque.
            if fwd_entered:
                _hover_pitch_yaw_blend = max(0.0, 1.0 - surf_blend)
                pitch_cmd *= _hover_pitch_yaw_blend
                yaw_cmd   *= _hover_pitch_yaw_blend

            m1 = np.clip(base_throttle + (roll_cmd + _roll_ff + pitch_cmd + yaw_cmd), 0, 1000)
            m2 = np.clip(base_throttle + (-roll_cmd - _roll_ff + pitch_cmd - yaw_cmd), 0, 1000)
            m3 = np.clip(base_throttle + (roll_cmd + _roll_ff - pitch_cmd - yaw_cmd), 0, 1000)
            m4 = np.clip(base_throttle + (-roll_cmd - _roll_ff - pitch_cmd + yaw_cmd), 0, 1000)

            # ---- PUSHER — only phase-switched actuator ----
            if t <= T_HOVER:
                # Hover: pusher off
                m5 = 0.0

            elif t <= T_TRANS:
                # Transition: one-shot fwd_pid reset + open-loop time ramp.
                # Ramp to 320 cmd (≈20 m/s trim: derived from 650→42 m/s observation,
                # trim speed ∝ m5 → m5(20ms) = 650×(20/42) ≈ 310, using 320 w/ margin).
                if not trans_entered:
                    trans_entered = True
                    vel_ctrl.fwd_pid.reset()
                time_blend = np.clip((t - T_HOVER) / (T_TRANS - T_HOVER), 0.0, 1.0)
                m5 = np.clip(time_blend * 320.0, 0, 320)

            else:
                # Forward flight: one-shot reset of all relevant integrators, then
                # speed-tracking trim feedforward + PI correction.
                # Trim: m5_trim ≈ 15.46 * vx (from 650 cmd → 42 m/s observation,
                # F5 ∝ m5², drag ∝ V², equilibrium m5 ∝ V → 650/42 = 15.47 cmd/(m/s)).
                # Ramped target: speed reference starts at entry speed and ramps to
                # ref_fwd_vel over 30 s, preventing the large initial speed error
                # (6→20 m/s) from driving an overshooting pusher command that lets
                # Tau5 grow beyond combined rotor + surface roll authority.
                # fwd_entered, _fwd_vx_entry, _fwd_t_entry, and all resets are
                # handled at the top of the unified altitude block (above) so that
                # fresh integrals are used on the very first FWD step.
                # No trim feedforward — equilibrium at 20 m/s cruise requires F5≈0 N
                # (gravity drag from 0.600° pitch balances the aero forward force).
                # PID provides all acceleration thrust; speed-based pitch ref provides
                # deceleration via gravity drag. Use full target directly for fast accel.
                throttle = vel_ctrl.update_forward(ref_fwd_vel, vx)
                m5 = np.clip(throttle, 0, 1000)

            # ---- FORWARD SURFACES — activate with dynamic pressure ----
            # surf_blend gates surfaces so they only actuate when airspeed is
            # sufficient to generate meaningful aerodynamic moments.
            surf_blend = np.clip((vx - 5.0) / (ref_fwd_vel - 5.0), 0.0, 1.0)
            aero_blend  = surf_blend   # kept for logging

            if surf_blend > 0.10:
                if not fwd_stack_active:
                    fwd_stack_active = True
                    for _ctl in (att_ctrl_fwd.roll_pid, att_ctrl_fwd.pitch_pid,
                                 att_ctrl_fwd.yaw_pid,  rate_ctrl_fwd.roll_rate_pid,
                                 rate_ctrl_fwd.pitch_rate_pid, rate_ctrl_fwd.yaw_rate_pid):
                        _ctl.reset()
                roll_rate_f, pitch_rate_f, yaw_rate_f = att_ctrl_fwd.update(
                    ref_roll, ref_pitch, ref_yaw, phi, theta, psi)
                roll_cmd_f, pitch_cmd_f, yaw_cmd_f = rate_ctrl_fwd.update(
                    roll_rate_f, pitch_rate_f, yaw_rate_f, p, q, r)
                # Gain scheduling: aero moment ∝ V²; rate controller designed at V=15 m/s.
                # Divide surface commands by (V/15)² to keep response consistent at speed.
                _V_design = 15.0
                _gs = max(0.25, (vx / _V_design) ** 2)
                roll_cmd_f  /= _gs
                pitch_cmd_f /= _gs
                yaw_cmd_f   /= _gs
            else:
                roll_cmd_f = pitch_cmd_f = yaw_cmd_f = 0.0

            servo_le  = np.clip(surf_blend * (pitch_cmd_f + roll_cmd_f), -20, 20)
            servo_re  = np.clip(surf_blend * (pitch_cmd_f - roll_cmd_f), -20, 20)
            servo_rud = np.clip(surf_blend * yaw_cmd_f,                  -20, 20)

        U_vec = np.array([m1, m2, m3, m4, m5, servo_le, servo_re, servo_rud])
        U_hist[i, :] = U_vec

        # ------------------------------------------------------------------
        # Per-step logging
        # ------------------------------------------------------------------
        # Determine phase label
        if t <= T_SPINUP:
            _phase = 'spinup'
        elif t <= T_HOVER:
            _phase = 'hover'
        elif fwd_entered:
            _phase = 'fwd_flight'
        else:
            _phase = 'transition'

        # Derived aerodynamic quantities for logging
        V_log = np.sqrt(u*u + v*v + w*w)
        alpha_log = np.degrees(np.arctan2(w, u)) if V_log > 1e-6 else 0.0
        beta_log  = np.degrees(np.arcsin(np.clip(v / V_log, -1, 1))) if V_log > 1e-6 else 0.0
        aero_blend_log = np.clip((vx - 5.0) / (ref_fwd_vel - 5.0), 0.0, 1.0) if not fwd_entered else 1.0
        time_blend_log = np.clip((t - T_HOVER) / (T_TRANS - T_HOVER), 0.0, 1.0) if t > T_HOVER else 0.0
        alt_err_log    = ref_alt - z
        fwd_err_log    = ref_fwd_vel - vx

        # Accumulate per-phase statistics (every step — cheap)
        if _phase in _phase_stats:
            _phase_stats[_phase]['alt'].append(-z)          # positive = AGL
            _phase_stats[_phase]['vx'].append(vx)
            _phase_stats[_phase]['roll'].append(np.degrees(phi))
            _phase_stats[_phase]['pitch'].append(np.degrees(theta))
            if 'm5' in _phase_stats[_phase]:
                _phase_stats[_phase]['m5'].append(m5)

        # Phase-change event logging (written immediately to log file)
        if _phase != _prev_phase:
            _phase_t_enter[_phase] = t
            with open(log_path, 'a') as lf:
                lf.write(f'  t={t:7.3f}s  ENTER {_phase.upper():<12}'
                         f'  alt={-z:7.2f} m  vx={vx:6.2f} m/s'
                         f'  roll={np.degrees(phi):+6.1f}°  pitch={np.degrees(theta):+6.1f}°\n')
            _prev_phase = _phase

        # Decimated CSV rows (LOG_HZ Hz)
        if i % log_every == 0:
            log_rows.append([
                f'{t:.3f}',          _phase,
                f'{X[6]:.3f}',       f'{X[7]:.3f}',       f'{z:.3f}',          f'{-z:.3f}',
                f'{vx:.4f}',         f'{vz:.4f}',
                f'{u:.4f}',          f'{v:.4f}',           f'{w:.4f}',
                f'{np.degrees(phi):.3f}',  f'{np.degrees(theta):.3f}',  f'{np.degrees(psi):.3f}',
                f'{np.degrees(p):.3f}',    f'{np.degrees(q):.3f}',      f'{np.degrees(r):.3f}',
                f'{alpha_log:.3f}',  f'{beta_log:.3f}',   f'{V_log:.4f}',
                f'{X[13]:.2f}',      f'{X[14]:.2f}',      f'{X[15]:.2f}',      f'{X[16]:.2f}',  f'{X[17]:.2f}',
                f'{X[18]:.3f}',      f'{X[19]:.3f}',      f'{X[20]:.3f}',
                f'{m1:.1f}',         f'{m2:.1f}',          f'{m3:.1f}',         f'{m4:.1f}',     f'{m5:.1f}',
                f'{servo_le:.3f}',   f'{servo_re:.3f}',   f'{servo_rud:.3f}',
                f'{aero_blend_log:.4f}',   f'{time_blend_log:.4f}',
                f'{alt_err_log:.3f}',      f'{fwd_err_log:.4f}',
            ])

        k1 = spearhead_model_quat(X, U_vec, adb, beta_breaks, le_9x6, re_9x6, rudder_9x6)
        k2 = spearhead_model_quat(X + 0.5*dt*k1, U_vec, adb, beta_breaks, le_9x6, re_9x6, rudder_9x6)
        k3 = spearhead_model_quat(X + 0.5*dt*k2, U_vec, adb, beta_breaks, le_9x6, re_9x6, rudder_9x6)
        k4 = spearhead_model_quat(X + dt*k3,     U_vec, adb, beta_breaks, le_9x6, re_9x6, rudder_9x6)
        X = X + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        X[9:13] = normalize_quaternion(X[9:13])

        # Ground clamp (NED: z ≥ 0 = at or below ground)
        if X[8] > 0.0:
            X[8] = 0.0
            if X[2] > 0.0:
                X[2] = 0.0

    # ------------------------------------------------------------------
    # Write CSV and append summary to log
    # ------------------------------------------------------------------
    with open(csv_path, 'w', newline='') as cf:
        writer = csv.writer(cf)
        writer.writerow(_csv_cols)
        writer.writerows(log_rows)

    def _safe_stat(arr, fn):
        return fn(arr) if arr else float('nan')

    with open(log_path, 'a') as lf:
        lf.write('\n[PHASE PERFORMANCE SUMMARY]\n')
        for phase_name, stats in _phase_stats.items():
            if not stats['alt']:
                continue
            alts   = stats['alt']
            vxs    = stats['vx']
            rolls  = stats['roll']
            pitchs = stats['pitch']
            lf.write(f'\n  {phase_name.upper()}\n')
            lf.write(f'    Altitude AGL : mean={np.mean(alts):7.2f} m  '
                     f'min={np.min(alts):7.2f} m  max={np.max(alts):7.2f} m\n')
            lf.write(f'    Fwd speed    : mean={np.mean(vxs):6.2f} m/s  '
                     f'max={np.max(vxs):6.2f} m/s\n')
            lf.write(f'    Roll         : mean={np.mean(np.abs(rolls)):5.1f}°  '
                     f'peak={np.max(np.abs(rolls)):5.1f}°\n')
            lf.write(f'    Pitch        : mean={np.mean(np.abs(pitchs)):5.1f}°  '
                     f'peak={np.max(np.abs(pitchs)):5.1f}°\n')
            if 'm5' in stats and stats['m5']:
                m5s = stats['m5']
                lf.write(f'    Pusher cmd   : mean={np.mean(m5s):6.1f}  '
                         f'min={np.min(m5s):6.1f}  max={np.max(m5s):6.1f}\n')

        # End-state snapshot
        final_phi, final_theta, final_psi = quat_to_euler(normalize_quaternion(X[9:13]))
        final_vx = np.sqrt(
            rotate_body_to_inertial(np.array([X[0], X[1], X[2]]), normalize_quaternion(X[9:13]))[0]**2 +
            rotate_body_to_inertial(np.array([X[0], X[1], X[2]]), normalize_quaternion(X[9:13]))[1]**2
        )
        lf.write('\n[END STATE]\n')
        lf.write(f'  t       = {tf:.1f} s\n')
        lf.write(f'  pos     = ({X[6]:.1f}, {X[7]:.1f}, {X[8]:.1f}) m  (NED x, y, z)\n')
        lf.write(f'  alt AGL = {-X[8]:.2f} m\n')
        lf.write(f'  vx      = {final_vx:.2f} m/s\n')
        lf.write(f'  att     = roll {np.degrees(final_phi):+.1f}°  pitch {np.degrees(final_theta):+.1f}°  yaw {np.degrees(final_psi):+.1f}°\n')
        lf.write(f'  fwd_pid integral = {vel_ctrl.fwd_pid.integral:.3f}\n')
        lf.write(f'  alt_pid integral = {alt_ctrl.pid.integral:.3f}\n')

        lf.write('\n[OUTPUT FILES]\n')
        lf.write(f'  Log : {log_path}\n')
        lf.write(f'  CSV : {csv_path}\n')
        lf.write('=' * 72 + '\n')

    print(f'[LOG] {log_path}')
    print(f'[CSV] {csv_path}')

    # ------------------------------------------------------------------
    # Post-simulation plots
    # ------------------------------------------------------------------
    fig, axs = plt.subplots(4, 1, figsize=(10, 10))

    # Shade phase regions
    phase_regions = [
        (0,        T_SPINUP, '#e0e0e0', 'Spin-up'),
        (T_SPINUP, T_HOVER,  '#cce5ff', 'Hover'),
        (T_HOVER,  T_TRANS,  '#fff3cd', 'Transition'),
        (T_TRANS,  tf,       '#d4edda', 'Fwd flight'),
    ]
    for ax in axs:
        for x0, x1, col, lbl in phase_regions:
            ax.axvspan(x0, x1, alpha=0.25, color=col, label=lbl)
        ax.grid(True, zorder=0)

    axs[0].plot(time, X_hist[:, 8], 'b', lw=1.5, zorder=3)
    axs[0].axhline(ref_alt, color='k', ls='--', lw=1, label=f'ref={ref_alt} m')
    axs[0].set_title('Altitude (NED, positive = down)')
    axs[0].set_ylabel('Z [m]')
    axs[0].legend(loc='upper right', fontsize=7, ncol=3)

    eul_hist = np.array([quat_to_euler(normalize_quaternion(X_hist[i, 9:13])) for i in range(N)])
    axs[1].plot(time, np.degrees(eul_hist[:, 0]), 'r',  label='Roll φ',  lw=1.2, zorder=3)
    axs[1].plot(time, np.degrees(eul_hist[:, 1]), 'g',  label='Pitch θ', lw=1.2, zorder=3)
    axs[1].plot(time, np.degrees(eul_hist[:, 2]), 'b',  label='Yaw ψ',   lw=1.2, zorder=3)
    axs[1].set_title('Attitude (from Quaternion)')
    axs[1].set_ylabel('Angles [deg]')
    axs[1].legend(loc='upper right', fontsize=7)

    axs[2].plot(time, U_hist[:, 0], label='M1', lw=1.2, zorder=3)
    axs[2].plot(time, U_hist[:, 1], label='M2', lw=1.2, zorder=3)
    axs[2].plot(time, U_hist[:, 2], label='M3', lw=1.2, zorder=3)
    axs[2].plot(time, U_hist[:, 3], label='M4', lw=1.2, zorder=3)
    axs[2].plot(time, U_hist[:, 4], 'm--', label='Pusher', lw=1.2, zorder=3)
    axs[2].set_title('Motor Commands')
    axs[2].set_ylabel('Command')
    axs[2].legend(loc='upper right', fontsize=7)

    axs[3].plot(time, U_hist[:, 5], label='δ_le',  lw=1.2, zorder=3)
    axs[3].plot(time, U_hist[:, 6], label='δ_re',  lw=1.2, zorder=3)
    axs[3].plot(time, U_hist[:, 7], label='δ_rud', lw=1.2, zorder=3)
    axs[3].set_title('Control Surface Deflections [deg]')
    axs[3].set_ylabel('Deflection [deg]')
    axs[3].set_xlabel('Time [s]')
    axs[3].legend(loc='upper right', fontsize=7)

    plt.tight_layout()

    # ------------------------------------------------------------------
    # 3D Trajectory (colour-coded by phase)
    # ------------------------------------------------------------------
    x_pos = X_hist[:, 6]
    y_pos = X_hist[:, 7]
    alt   = -X_hist[:, 8]   # altitude above ground (positive up)

    n_spinup = int(T_SPINUP / dt)
    n_hover  = int(T_HOVER  / dt)
    n_trans  = int(T_TRANS  / dt)

    fig3d = plt.figure(figsize=(10, 7))
    ax3d  = fig3d.add_subplot(111, projection='3d')

    ax3d.plot(x_pos[:n_spinup],          y_pos[:n_spinup],          alt[:n_spinup],
              color='gray',   lw=1.5, label=f'Spin-up (0–{T_SPINUP:.0f} s)')
    ax3d.plot(x_pos[n_spinup:n_hover],   y_pos[n_spinup:n_hover],   alt[n_spinup:n_hover],
              color='royalblue', lw=1.5, label=f'Hover ({T_SPINUP:.0f}–{T_HOVER:.0f} s)')
    ax3d.plot(x_pos[n_hover:n_trans],    y_pos[n_hover:n_trans],    alt[n_hover:n_trans],
              color='orange',  lw=1.5, label=f'Transition ({T_HOVER:.0f}–{T_TRANS:.0f} s)')
    ax3d.plot(x_pos[n_trans:],           y_pos[n_trans:],           alt[n_trans:],
              color='forestgreen', lw=1.5, label=f'Fwd flight ({T_TRANS:.0f}–{tf:.0f} s)')

    ax3d.scatter([x_pos[0]],  [y_pos[0]],  [alt[0]],  c='k', s=60, zorder=5, label='Start')
    ax3d.scatter([x_pos[-1]], [y_pos[-1]], [alt[-1]], c='r', s=60, zorder=5, label='End')

    # Reference altitude plane
    ref_alt_m = -ref_alt
    xlim = (min(x_pos.min() - 5, -5), max(x_pos.max() + 5, 5))
    ylim = (min(y_pos.min() - 5, -5), max(y_pos.max() + 5, 5))
    xs = np.array([xlim[0], xlim[1], xlim[1], xlim[0]])
    ys = np.array([ylim[0], ylim[0], ylim[1], ylim[1]])
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    poly = Poly3DCollection([list(zip(xs, ys, np.full(4, ref_alt_m)))],
                            alpha=0.15, facecolor='cyan', edgecolor='teal')
    ax3d.add_collection3d(poly)

    ax3d.set_xlabel('X [m] (North)')
    ax3d.set_ylabel('Y [m] (East)')
    ax3d.set_zlabel('Altitude [m]')
    ax3d.set_title('Spearhead UAV — 3D Trajectory')
    ax3d.legend(fontsize=8)

    plt.show()

if __name__ == '__main__':
    run_spearhead_sim_quat()
