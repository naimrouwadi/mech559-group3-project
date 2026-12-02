"""Powertrain equations from Abdul Saboor Khan's Sprint 3 optimization notebook, cells 2–4."""

import numpy as np
from dataclasses import dataclass


@dataclass(frozen=True)
class Scenario:
    # --- shared inputs from Naim (chassis) and Makram (lifter) ---
    m_frame: float = 21.08494  # kg
    m_lifter: float = 48.19962  # kg
    lift_energy: float = 2006.04  # J per raise+lower (electrical)
    lift_cycle_time: float = 6.335  # s (2 x 3.1674)
    wheelbase: float = 1.05  # m
    track: float = 0.70  # m
    rail_ground_clearance: float = 0.120  # m (c_g,0)
    # --- mass bookkeeping ---
    m_payload: float = 500.0  # kg incl. pallet
    m_other_fixed: float = 40.0  # kg (excludes traction motors)
    m_unsprung: float = 14.0  # kg
    # --- powertrain assumptions (preliminary) ---
    g: float = 9.81
    battery_wh_per_kg: float = 160.0
    motor_nm_per_kg: float = 3.5
    f_roll: float = 0.018
    grade_angle: float = 0.035  # rad
    grade_distance_share: float = 0.10
    gear_efficiency: float = 0.90
    electrical_efficiency: float = 0.88
    acceleration_time: float = 2.0
    omega_max: float = 550.0
    peak_multiplier: float = 2.5
    shift_seconds: float = 28800.0
    leg_distance: float = 200.0
    max_leg_seconds: float = 240.0
    n_legs: int = 120
    depth_of_discharge: float = 0.80
    auxiliary_watts: float = 120.0
    # --- layout / wheel ---
    chassis_long_offset: float = 0.05
    chassis_lateral_offset: float = 0.10
    pallet_length: float = 1.20
    pallet_width: float = 1.00
    pallet_placement_error: float = 0.025
    geometric_margin: float = 0.15
    turning_area_width: float = 2.00
    wheel_rating_slope: float = 45000.0
    wheel_dynamic_factor: float = 1.25
    # --- cost proxies (USD) ---
    battery_usd_per_kwh: float = 139.0
    motor_usd_per_nm: float = 120.0
    gearhead_base_usd: float = 60.0
    gearhead_usd_per_ratio: float = 8.0
    electronics_usd: float = 450.0
    # --- documented sensitivity switches; corrected physics is default ---
    legacy_flat_cos: bool = False
    min_idle_fraction: float = 0.0  # optional scenario only, no official idle reserve
    soh: float = 1.0  # optional scenario only, no official battery-health derating


BASE = Scenario()
VAR_NAMES = ["E_cap", "v_cruise", "G", "r_w", "T_rated"]
VAR_LABELS = [
    "Battery E_cap (kWh)",
    "Cruise v (m/s)",
    "Gear ratio G (-)",
    "Wheel radius r_w (m)",
    "Motor T_rated (N m)",
]
X0 = np.array([3.50, 1.00, 16.0, 0.100, 1.00])
BOUNDS = np.array([[1.0, 14.0], [0.50, 1.50], [4.0, 50.0], [0.080, 0.105], [0.30, 5.00]])
XSCALE = np.array([1.0, 1.0, 10.0, 0.1, 1.0])  # characteristic magnitudes used for scaling (Lec 6)


CONSTRAINT_NAMES = [
    "g1 Battery shift energy",
    "g2 RMS motor torque",
    "g3 Motor angular speed",
    "g4 Transit-leg time",
    "g5 Acceleration peak torque",
    "g6 Wheel / axle clearance",
    "g7 Loaded spin-turn radius",
    "g8 Drive-wheel load rating",
    "g9 Shift busy time",
]
RESIDUAL_UNITS = ["kWh", "N m", "rad/s", "s", "N m", "m", "m", "N", "s"]


def evaluate_powertrain(x, s=BASE):
    """Physics model: responses and requirement residuals, g = demand - limit <= 0."""
    x = np.asarray(x, dtype=float)
    if x.shape != (5,) or not np.all(np.isfinite(x)):
        raise ValueError("Design x must contain five finite numbers")
    E, v, G, rw, T = x
    if min(E, v, G, rw, T) <= 0:
        raise ValueError("All five design variables must be positive")
    if not (0 <= s.grade_distance_share <= 1):
        raise ValueError("Ramp share must be in [0,1]")
    if v * s.acceleration_time > s.leg_distance:
        raise ValueError("Leg too short to reach cruise speed")

    # Eq. (15)-(16): cost and coupled operating mass
    m_batt = 1000.0 * E / s.battery_wh_per_kg
    m_mot = 2.0 * T / s.motor_nm_per_kg
    mass = s.m_frame + s.m_lifter + s.m_payload + m_batt + s.m_other_fixed + m_mot + s.m_unsprung
    cost = (
        s.battery_usd_per_kwh * E
        + 2 * s.motor_usd_per_nm * T
        + 2 * (s.gearhead_base_usd + s.gearhead_usd_per_ratio * G)
        + s.electronics_usd
    )

    # Eq. (17)-(20): resistance, motor torque
    th = s.grade_angle
    F_flat = s.f_roll * mass * s.g * (np.cos(th) if s.legacy_flat_cos else 1.0)
    F_ramp = s.f_roll * mass * s.g * np.cos(th) + mass * s.g * np.sin(th)
    F_acc = mass * v / s.acceleration_time + F_ramp
    k = 2 * G * s.gear_efficiency
    T_flat, T_ramp, T_peak = F_flat * rw / k, F_ramp * rw / k, F_acc * rw / k
    q = s.grade_distance_share
    T_rms = np.sqrt((1 - q) * T_flat**2 + q * T_ramp**2)

    # Eq. (21)-(25): speed, time, shift energy
    omega = G * v / rw
    t_mission = s.leg_distance / v + s.acceleration_time
    t_eq = s.n_legs * s.leg_distance / v
    t_busy = s.n_legs * (t_mission + s.lift_cycle_time)
    t_idle = s.shift_seconds - t_busy
    eta = s.gear_efficiency * s.electrical_efficiency
    P_flat, P_ramp = F_flat * v / eta, F_ramp * v / eta
    E_start_J = mass * v * v / (2 * eta)
    E_flat = P_flat * (1 - q) * t_eq / 3.6e6
    E_ramp = P_ramp * q * t_eq / 3.6e6
    E_aux = s.auxiliary_watts * s.shift_seconds / 3.6e6
    E_lift = s.n_legs * s.lift_energy / 3.6e6
    E_start = s.n_legs * E_start_J / 3.6e6
    E_shift = E_flat + E_ramp + E_aux + E_lift + E_start
    E_usable = s.depth_of_discharge * s.soh * E

    # Eq. (27)-(28): turning envelope and wheel rating
    R_veh = np.hypot(s.wheelbase / 2 + s.chassis_long_offset, s.track / 2 + s.chassis_lateral_offset)
    R_pal = np.hypot(
        s.pallet_length / 2 + s.pallet_placement_error, s.pallet_width / 2 + s.pallet_placement_error
    )
    R_swept = max(R_veh, R_pal) + s.geometric_margin
    wheel_load = s.wheel_dynamic_factor * mass * s.g / 2
    wheel_rating = s.wheel_rating_slope * rw
    busy_limit = s.shift_seconds * (1 - s.min_idle_fraction)

    limits = np.array(
        [
            E_usable,
            T,
            s.omega_max,
            s.max_leg_seconds,
            s.peak_multiplier * T,
            s.rail_ground_clearance - 0.015,
            s.turning_area_width / 2,
            wheel_rating,
            busy_limit,
        ]
    )
    demands = np.array([E_shift, T_rms, omega, t_mission, T_peak, rw, R_swept, wheel_load, t_busy])
    g_raw = demands - limits
    gn = g_raw / limits
    in_bounds = bool(np.all(x >= BOUNDS[:, 0] - 1e-12) and np.all(x <= BOUNDS[:, 1] + 1e-12))
    return dict(
        design=x.copy(),
        mass_total=mass,
        battery_mass=m_batt,
        motor_mass_both=m_mot,
        cost_usd=cost,
        F_flat_N=F_flat,
        F_ramp_N=F_ramp,
        F_accel_N=F_acc,
        T_flat_Nm=T_flat,
        T_ramp_Nm=T_ramp,
        T_rms_Nm=T_rms,
        T_peak_Nm=T_peak,
        omega_motor=omega,
        t_mission_s=t_mission,
        t_busy_s=t_busy,
        t_idle_s=t_idle,
        P_flat_W=P_flat,
        P_ramp_W=P_ramp,
        E_flat_kWh=E_flat,
        E_ramp_kWh=E_ramp,
        E_aux_kWh=E_aux,
        E_lift_kWh=E_lift,
        E_start_kWh=E_start,
        E_start_per_leg_J=E_start_J,
        E_shift_kWh=E_shift,
        E_usable_kWh=E_usable,
        R_swept_m=R_swept,
        wheel_load_N=wheel_load,
        wheel_rating_N=wheel_rating,
        g=g_raw,
        gn=gn,
        limits=limits,
        demands=demands,
        within_bounds=in_bounds,
        feasible=bool(np.all(g_raw <= 1e-9) and in_bounds),
    )
