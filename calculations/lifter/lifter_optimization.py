"""MECH 559 | Makram Kerbage | Lifter optimization (Sprint 3).

Standalone file: contains the analytical scissor-lifter model, fixed inputs,
the 90-case operating catalogue (off-centre payload, braking, turning,
combined braking/turning and a vertical bump), scaled multi-start SLSQP,
the trust-constr comparison, independent verification, constraint activity,
a KKT diagnostic, the gamma (mass-power) sweep, the Latin-hypercube
sensitivity study and rounding to stock sizes.
Only standard third-party Python packages are required; no project-code imports.

    python lifter_optimization.py                       # six-start SLSQP + verification
    python lifter_optimization.py --check-only          # evaluate saved reference, no solve
    python lifter_optimization.py --compare-optimizers  # SLSQP vs trust-constr, six starts each
    python lifter_optimization.py --gamma-sweep         # mass-power trade-off
    python lifter_optimization.py --stock               # round the optimum to stock sizes
    python lifter_optimization.py --interface           # check and re-solve on Naim's Sprint 3, final and stock chassis
    python lifter_optimization.py --sensitivity         # 217 reoptimized LHS scenarios (slow)
    python lifter_optimization.py --all                 # everything above

The Sprint 2 centred model is the "Lift" case with zero payload offset; the
file asserts that it still reproduces all 30 Sprint 2 baseline values.
"""

from copy import deepcopy
from functools import lru_cache
from pathlib import Path
import json
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# === DESIGN VECTOR, BOUNDS AND TOLERANCES ===================================
# x = [L_arm (mm), b_arm (mm), t_arm (mm), theta_min (deg), d (mm), p (mm), w_scr (rad/s)]
VARIABLES = ['L_arm', 'b_arm', 't_arm', 'theta_min', 'd', 'p', 'w_scr']
UNITS = ['mm', 'mm', 'mm', 'deg', 'mm', 'mm', 'rad/s']
DESIGN_KEYS = ['arm_length_m', 'arm_depth_m', 'arm_thickness_m', 'collapsed_angle_deg',
               'screw_diameter_m', 'screw_pitch_m', 'screw_speed_rad_s']
TO_SI = np.array([1e-3, 1e-3, 1e-3, 1.0, 1e-3, 1e-3, 1.0])     # x (report units) -> design dict
LOWER = np.array([500., 40., 6., 2., 20., 2., 0.5])
UPPER = np.array([1000., 100., 30., 15., 50., 10., 20.])
BASELINE_X = np.array([750., 50., 20., 6., 32., 6., 3.])
FEASIBILITY_TOL = 1e-8
ACTIVITY_TOL = 1e-5
N_CONSTRAINTS = 13
CONSTRAINT_NAMES = ['Arm strength', 'Arm buckling', 'Pin shear', 'Screw strength', 'Screw buckling',
                    'Thread bearing', 'Self-locking', 'Lift time', 'Pallet clearance',
                    'Length packaging', 'Support span', 'Pin ligament', 'Roller contact']


# === FIXED INPUTS (Sprint 2 Table 25 plus the Sprint 3 operating inputs) =====
BASELINE_INPUTS = {
    'shared': {'payload_mass_kg': 500.0,
               'gravity_m_s2': 9.81,
               'ground_clearance_m': 0.12,
               'pallet_underside_m': 0.4,
               'entry_gap_m': 0.02,
               'payload_cg_height_m': 1.18,
               'wheel_mass_kg': 14.0,
               'wheel_cg_height_m': 0.075},
    'lifter': {
        # Seven design variables (Sprint 2 baseline).
        'arm_length_m': 0.75, 'arm_depth_m': 0.05, 'arm_thickness_m': 0.02,
        'collapsed_angle_deg': 6.0, 'screw_diameter_m': 0.032, 'screw_pitch_m': 0.006,
        'screw_speed_rad_s': 3.0,
        # Fixed parameters (unchanged from Sprint 2).
        'frames': 2, 'pin_shear_planes': 2, 'engaged_threads': 18,
        'thread_half_angle_deg': 14.5, 'thread_friction': 0.15, 'thread_friction_min': 0.10,
        'bearing_pressure_Pa': 11e6, 'arm_yield_Pa': 390e6, 'screw_yield_Pa': 530e6,
        'pin_yield_Pa': 530e6, 'steel_density_kg_m3': 7850.0, 'steel_modulus_Pa': 207e9,
        'strength_factor': 1.5, 'buckling_factor': 2.0, 'screw_end_constant': 1.2,
        'arm_end_constant': 1.0, 'pin_diameter_m': 0.02, 'min_ligament_m': 0.01,
        'plate_stack_m': 0.02, 'platform_mass_kg': 15.0, 'hardware_mass_kg': 8.0,
        'screw_extra_length_m': 0.15, 'drive_end_allowance_m': 0.15,
        'support_spacing_min_m': 0.6, 'lift_off_height_m': 0.03, 'drive_efficiency': 0.75,
        'power_weight_kg_W': 0.010, 'lift_time_required_s': 4.0,
        # Sprint 3 operating inputs (same values as the chassis catalogue).
        'payload_offset_x_m': 0.10, 'payload_offset_y_m': 0.08,
        'impact_vertical_multiplier': 1.5},
    'assumed_partner_values': {
        # H_av = H_p - c_g0 - h - c_ins = 0.400 - 0.120 - 0.100 - 0.020; L_av = L_wb.
        'chassis': {'height_available_m': 0.16, 'length_available_m': 1.05,
                    'frame_spacing_m': 0.70, 'chassis_top_m': 0.22},
        'powertrain': {'braking_accel_m_s2': 1.5, 'turning_accel_m_s2': 1.0}}}

# Stored regression target only; the optimizer solves for its own design.
REFERENCE_X = np.array([613.3360492197392, 62.79501081923624, 7.560698422388105, 7.231412455698896,
                        20.0, 5.583925538976841, 2.3791453908222664])


# === ANALYTICAL MECHANICS ===================================================
def column_capacity(A, k, length, C, S_y, E):
    """Euler-Johnson column capacity (Nisbett 2024, Secs. 4-11 to 4-13)."""
    slenderness = length / k
    transition = np.sqrt(2 * np.pi**2 * C * E / S_y)
    if slenderness >= transition:
        return A * C * np.pi**2 * E / slenderness**2, 'Euler'
    return A * (S_y - (S_y * slenderness / (2 * np.pi))**2 / (C * E)), 'Johnson'


def torque_factors(p, d_m, mu, alpha):
    """Raising and lowering torque factors, rolling thrust bearing."""
    K_R = (p * np.cos(alpha) + np.pi * mu * d_m) / (np.pi * d_m * np.cos(alpha) - mu * p)
    K_L = (np.pi * mu * d_m - p * np.cos(alpha)) / (np.pi * d_m * np.cos(alpha) + mu * p)
    return K_R, K_L


def frame_forces(P1, P2, H, theta, L):
    """Closed-form forces in one scissor frame with unequal corner loads.

    Arm 1 runs from the fixed lower pin A to the upper roller (load P1, vertical
    only). Arm 2 runs from the screw-driven lower roller B to the upper pin
    (load P2 down and horizontal platform force H). Positive H acts in +x, from
    the pinned end towards the roller end. Arrays broadcast.
    For P1 = P2 = W_f/2 and H = 0 these reduce to the Sprint 2 expressions.
    """
    c, s = np.cos(theta), np.sin(theta)
    cot, tan = c / s, s / c
    F = (P1 + P2) * cot                     # screw force (virtual work; H does no work)
    Ax, Ay = (P1 + P2) * cot - H, P2 - H * tan
    Ex, Ey = H - (P1 + P2) * cot, P1 - P2 + H * tan
    By = P1 + H * tan                       # lower-roller vertical reaction
    pins = np.stack([np.hypot(Ax, Ay), np.hypot(Ex, Ey), np.hypot(H, P2),
                     np.hypot(F, By), np.abs(P1)])
    # Compression in each half-arm, cut at the centre pin (positive = compression).
    comp = np.stack([Ax * c + Ay * s,       # arm 1, lower half
                     P1 * s,                # arm 1, upper half
                     F * c + By * s,        # arm 2, lower half
                     H * c + P2 * s])       # arm 2, upper half
    M1 = np.abs(L * P1 * c / 2)
    M2 = np.abs(L * (P2 * c - H * s) / 2)
    return dict(F=F, R_A=pins[0], R_E=pins[1], R_U=pins[2], R_B=pins[3], R_T=pins[4],
                R_pin=pins.max(axis=0), By=By, comp=comp, M1=M1, M2=M2,
                N1=np.maximum(np.abs(comp[0]), np.abs(comp[1])),
                N2=np.maximum(np.abs(comp[2]), np.abs(comp[3])))


def operating_conditions(lifter, power):
    """Ten labelled conditions, each evaluated at nine payload positions.

    Lifting happens at standstill under the pallet, so it is checked at the
    collapsed angle theta_min (full payload, as in Sprint 2). Braking, turning,
    combined manoeuvres and the bump occur during transport, with the lifter
    raised, so they are checked at theta_max.
    """
    ax, ay, kz = power['braking_accel_m_s2'], power['turning_accel_m_s2'], lifter['impact_vertical_multiplier']
    rows = [('Lift (collapsed)', 'Lifting', 'min', 0., 0., 1.),
            ('Brake +x', 'Braking', 'max', ax, 0., 1.), ('Brake -x', 'Braking', 'max', -ax, 0., 1.),
            ('Turn +y', 'Turning', 'max', 0., ay, 1.), ('Turn -y', 'Turning', 'max', 0., -ay, 1.)]
    for sx in [1, -1]:
        for sy in [1, -1]:
            rows.append((f'Brake {sx:+d}x + turn {sy:+d}y', 'Combined', 'max', sx * ax, sy * ay, 1.))
    rows.append(('Vertical bump', 'Impact', 'max', 0., 0., kz))
    return rows


def case_arrays(lifter, power):
    """Expand the ten conditions over ex in {-,0,+}, ey in {-,0,+}: 90 cases."""
    exm, eym = lifter['payload_offset_x_m'], lifter['payload_offset_y_m']
    rec = []
    for name, family, angle, ax, ay, kz in operating_conditions(lifter, power):
        for ex in [-exm, 0., exm]:
            for ey in [-eym, 0., eym]:
                rec.append((name, family, angle, ax, ay, kz, ex, ey))
    return pd.DataFrame(rec, columns=['Operation', 'Family', 'Angle', 'ax', 'ay', 'Kz', 'ex', 'ey'])


def calculate(shared, lifter, partner, detail=True):
    """Evaluate one lifter design over all 90 operating cases.

    Returns the objective, Sprint 2 outputs, thirteen normalized residuals
    (g <= 0 feasible; g1-g12 as in Sprint 2, g13 new roller contact) and,
    when detail=True, the case and frame tables.
    """
    s, d = shared, lifter
    ch, pw = partner['chassis'], partner['powertrain']
    g, m_p, c_ins = s['gravity_m_s2'], s['payload_mass_kg'], s['entry_gap_m']
    L, b, t = d['arm_length_m'], d['arm_depth_m'], d['arm_thickness_m']
    th_min = np.radians(d['collapsed_angle_deg'])
    dia, p, w_scr = d['screw_diameter_m'], d['screw_pitch_m'], d['screw_speed_rad_s']
    n_f, n_sh, n_t = d['frames'], d['pin_shear_planes'], d['engaged_threads']
    t_pl, d_pin, e_min = d['plate_stack_m'], d['pin_diameter_m'], d['min_ligament_m']
    rho, E = d['steel_density_kg_m3'], d['steel_modulus_Pa']
    n_y, n_b = d['strength_factor'], d['buckling_factor']
    alpha = np.radians(d['thread_half_angle_deg'])
    mu, mu_min, p_b = d['thread_friction'], d['thread_friction_min'], d['bearing_pressure_Pa']
    eta_d, gamma, t_req = d['drive_efficiency'], d['power_weight_kg_W'], d['lift_time_required_s']
    H_av, L_av, B_f, z_top = (ch['height_available_m'], ch['length_available_m'],
                              ch['frame_spacing_m'], ch['chassis_top_m'])
    n_arm = 2 * n_f

    # Model domain (Sprint 2): 0 < theta_min < theta_max < pi/2, d > p > 0, d_pin < b.
    if min(L, b, t, dia, p, w_scr, th_min, d_pin, E, rho, B_f) <= 0 or p >= dia:
        raise ValueError('Lengths, speed and angle must be positive and the pitch smaller than the diameter.')
    if d_pin >= b:
        raise ValueError('The pin must be smaller than the arm depth.')
    if np.pi * (dia - p / 2) * np.cos(alpha) - mu * p <= 0:
        raise ValueError('The raising-torque denominator must be positive.')
    H_up = H_av + c_ins + d['lift_off_height_m']
    sin_max = (H_up - b - t_pl) / L
    if not 0 < sin_max < 1 or np.sin(th_min) >= sin_max:
        raise ValueError('The raised height must exceed the collapsed height and fit the arm length.')

    # Geometry, mass, power and energy (Sprint 2 equations, unchanged).
    th_max = np.arcsin(sin_max)
    H_c = L * np.sin(th_min) + b + t_pl
    dh = H_up - H_c
    stroke = L * (np.cos(th_min) - np.cos(th_max))
    d_m, d_r = dia - p / 2, dia - p
    m_arm = rho * L * b * t
    m_arms = n_arm * m_arm
    m_scr = n_f * rho * np.pi * d_m**2 / 4 * (stroke + d['screw_extra_length_m'])
    m_l = m_arms + m_scr + d['platform_mass_kg'] + d['hardware_mass_kg']
    m_top = d['platform_mass_kg'] + 0.5 * m_arms          # lifted with the payload
    W = (m_p + m_top) * g
    K_R, K_L = torque_factors(p, d_m, mu, alpha)
    T_R_centred = W / n_f / np.tan(th_min) * d_m * K_R / 2
    P_lift = n_f * T_R_centred * w_scr / eta_d             # = sum over frames for any offset
    t_lift = 2 * np.pi * stroke / (p * w_scr)
    E_cyc = W * dh * np.pi * d_m * (K_R + K_L) / (p * eta_d)
    J = m_l + gamma * P_lift

    # 90 cases x 2 frames: corner loads by the two-stage lever rule.
    cases = case_arrays(d, pw)
    th = np.where(cases.Angle.eq('min'), th_min, th_max)
    ax, ay, kz = cases.ax.to_numpy(), cases.ay.to_numpy(), cases.Kz.to_numpy()
    ex, ey = cases.ex.to_numpy(), cases.ey.to_numpy()
    lifting = cases.Family.eq('Lifting').to_numpy()
    S = L * np.cos(th)                                      # upper-end spacing
    z_u = z_top + t_pl / 2 + b / 2 + L * np.sin(th)         # upper-pin height
    lever = s['payload_cg_height_m'] - z_u
    frames = {}
    for side, sy in [('Left', -1), ('Right', 1)]:
        fy = 0.5 + sy * ey / B_f
        corner = {}
        for end, sx in [('rear', -1), ('front', 1)]:
            fx = 0.5 + sx * ex / S
            corner[end] = (m_p * kz * g * fx * fy + m_top * kz * g / 4
                           - sx * ax / S * m_p * lever * fy - sy * ay / B_f * m_p * lever * fx)
        H = -ax * (m_p * fy + m_top / 2)                    # d'Alembert force on the upper pin
        f = frame_forces(corner['front'], corner['rear'], H, th, L)
        f.update(P1=corner['front'], P2=corner['rear'], H=H)
        frames[side] = f

    # Per frame and case: stresses and capacities.
    A_arm = b * t
    Pcr_arm, arm_regime = column_capacity(A_arm, t / np.sqrt(12), L / 2, d['arm_end_constant'],
                                          d['arm_yield_Pa'], E)
    Pcr_scr, scr_regime = column_capacity(np.pi * d_r**2 / 4, d_r / 4, stroke + d['screw_extra_length_m'],
                                          d['screw_end_constant'], d['screw_yield_Pa'], E)
    out = {}
    for side, f in frames.items():
        sig1 = f['N1'] / (t * (b - d_pin)) + 6 * f['M1'] * b / (t * (b**3 - d_pin**3))
        sig2 = f['N2'] / (t * (b - d_pin)) + 6 * f['M2'] * b / (t * (b**3 - d_pin**3))
        Fs = np.abs(f['F'])
        T = np.where(lifting, Fs * d_m * K_R / 2, 0.)      # holding: self-locked, no drive torque
        sig_ax, tau = 4 * Fs / (np.pi * d_r**2), 16 * T / (np.pi * d_r**3)
        out[side] = dict(sigma_arm=np.maximum(sig1, sig2), N_comp=np.clip(f['comp'], 0, None).max(axis=0),
                         R_pin=f['R_pin'], F=Fs, T=T, sigma_scr=np.sqrt(sig_ax**2 + 3 * tau**2),
                         sigma_B=2 * Fs / (np.pi * d_m * n_t * p),
                         contact=np.minimum(f['P1'], f['By']), P1=f['P1'], P2=f['P2'], H=f['H'],
                         M=np.maximum(f['M1'], f['M2']))
    both = {k: np.maximum(out['Left'][k], out['Right'][k]) for k in
            ['sigma_arm', 'N_comp', 'R_pin', 'F', 'T', 'sigma_scr', 'sigma_B', 'M']}
    both['contact'] = np.minimum(out['Left']['contact'], out['Right']['contact'])
    tau_pin = 4 * both['R_pin'] / (n_sh * np.pi * d_pin**2)

    allow_arm, allow_pin, allow_scr = d['arm_yield_Pa'] / n_y, 0.577 * d['pin_yield_Pa'] / n_y, d['screw_yield_Pa'] / n_y
    W_corner = W / 4
    demand = np.array([both['sigma_arm'].max(), n_b * both['N_comp'].max(), tau_pin.max(),
                       both['sigma_scr'].max(), n_b * both['F'].max(), both['sigma_B'].max()])
    capacity = np.array([allow_arm, Pcr_arm, allow_pin, allow_scr, Pcr_scr, p_b])
    residuals = np.r_[demand / capacity - 1,
                      p * np.cos(alpha) / (np.pi * mu_min * d_m) - 1,
                      t_lift / t_req - 1,
                      H_c / H_av - 1,
                      (L * np.cos(th_min) + d['drive_end_allowance_m']) / L_av - 1,
                      (d['support_spacing_min_m']**2 + (H_up - b - t_pl)**2) / L**2 - 1,
                      (d_pin + 2 * e_min) / b - 1,
                      -both['contact'].min() / W_corner]
    T_peak = both['T'][lifting].max()
    metrics = dict(objective_kg=float(J), lifter_mass_kg=float(m_l), arm_mass_kg=float(m_arms),
                   screw_mass_kg=float(m_scr), peak_power_W=float(P_lift), cycle_energy_J=float(E_cyc),
                   lift_time_s=float(t_lift), cycle_time_s=float(2 * t_lift),
                   collapsed_height_mm=float(H_c * 1e3), raised_height_mm=float(H_up * 1e3),
                   theta_max_deg=float(np.degrees(th_max)), stroke_mm=float(stroke * 1e3),
                   max_arm_stress_MPa=float(demand[0] / 1e6), max_pin_shear_MPa=float(demand[2] / 1e6),
                   max_screw_force_N=float(both['F'].max()), max_screw_stress_MPa=float(demand[3] / 1e6),
                   max_bearing_MPa=float(demand[5] / 1e6), min_contact_N=float(both['contact'].min()),
                   peak_torque_per_screw_Nm=float(T_peak),
                   peak_power_per_screw_W=float(T_peak * w_scr / eta_d),
                   centred_torque_per_screw_Nm=float(T_R_centred), K_R=float(K_R), K_L=float(K_L),
                   screw_efficiency=float(p / (np.pi * d_m * K_R)),
                   max_utilization=float((residuals[:12] + 1).max()),
                   requirements_passed=int((residuals <= FEASIBILITY_TOL).sum()),
                   requirements_total=N_CONSTRAINTS, operating_cases=len(cases), frame_evaluations=2 * len(cases))
    outputs = dict(structural_mass_kg=float(m_l), lowered_height_m=float(H_c), raised_height_m=float(H_up),
                   arm_length_m=L, arm_depth_m=b, plate_thickness_m=t_pl, peak_lift_power_W=float(P_lift),
                   cycle_energy_J=float(E_cyc), cycle_time_s=float(2 * t_lift),
                   raised_support_span_m=float(L * np.cos(th_max)))
    result = dict(objective=float(J), residuals=residuals, metrics=metrics, outputs=outputs)
    if not detail:
        return result

    # ---- tables (only built when requested; the optimizer skips them) ----
    cases = cases.assign(Case=np.arange(1, len(cases) + 1), **{
        'theta [deg]': np.degrees(th), 'ex [mm]': ex * 1e3, 'ey [mm]': ey * 1e3,
        'Arm stress [MPa]': both['sigma_arm'] / 1e6, 'Arm compression [kN]': both['N_comp'] / 1e3,
        'Arm moment [N m]': both['M'], 'Pin force [kN]': both['R_pin'] / 1e3,
        'Pin shear [MPa]': tau_pin / 1e6, 'Screw force [kN]': both['F'] / 1e3,
        'Screw torque [N m]': both['T'], 'Screw stress [MPa]': both['sigma_scr'] / 1e6,
        'Thread bearing [MPa]': both['sigma_B'] / 1e6, 'Min roller contact [N]': both['contact']})
    cases = cases.drop(columns=['Angle', 'ex', 'ey'])
    cols = ['Case'] + [c for c in cases.columns if c != 'Case']
    cases = cases[cols]
    frame_rows = []
    for side, o in out.items():
        frame_rows.append(pd.DataFrame({
            'Case': np.arange(1, len(th) + 1), 'Frame': side, 'P_front [N]': o['P1'], 'P_rear [N]': o['P2'],
            'H [N]': o['H'], 'Screw force [N]': o['F'], 'Pin force [N]': o['R_pin'],
            'Arm compression [N]': o['N_comp'], 'Arm moment [N m]': o['M'],
            'Arm stress [MPa]': o['sigma_arm'] / 1e6, 'Screw torque [N m]': o['T'],
            'Roller contact [N]': o['contact']}))
    frame_table = pd.concat(frame_rows).sort_values(['Case', 'Frame']).reset_index(drop=True)
    gov_cols = ['Arm stress [MPa]', 'Arm compression [kN]', 'Pin shear [MPa]', 'Screw stress [MPa]',
                'Screw force [kN]', 'Thread bearing [MPa]']
    governing = [cases.loc[cases[c].idxmax(), 'Operation'] + f" (case {int(cases.loc[cases[c].idxmax(), 'Case'])})"
                 for c in gov_cols]
    governing += ['all cases'] * 6 + [cases.loc[cases['Min roller contact [N]'].idxmin(), 'Operation']
                                     + f" (case {int(cases.loc[cases['Min roller contact [N]'].idxmin(), 'Case'])})"]
    calc = [demand[0] / 1e6, demand[1] / 1e3, demand[2] / 1e6, demand[3] / 1e6, demand[4] / 1e3, demand[5] / 1e6,
            p * np.cos(alpha) * 1e3, t_lift, H_c * 1e3, (L * np.cos(th_min) + d['drive_end_allowance_m']) * 1e3,
            L * np.cos(th_max) * 1e3, b * 1e3, both['contact'].min()]
    limit = [allow_arm / 1e6, Pcr_arm / 1e3, allow_pin / 1e6, allow_scr / 1e6, Pcr_scr / 1e3, p_b / 1e6,
             np.pi * mu_min * d_m * 1e3, t_req, H_av * 1e3, L_av * 1e3, d['support_spacing_min_m'] * 1e3,
             (d_pin + 2 * e_min) * 1e3, 0.]
    sense = ['<='] * 10 + ['>='] * 3
    units = ['MPa', 'kN', 'MPa', 'MPa', 'kN', 'MPa', 'mm', 's', 'mm', 'mm', 'mm', 'mm', 'N']
    req = pd.DataFrame({'Constraint': [f'g{i}' for i in range(1, 14)], 'Check': CONSTRAINT_NAMES,
                        'Calculated': calc, 'Required': sense, 'Limit': limit, 'Unit': units,
                        'Normalized residual': residuals, 'Governing case': governing})
    req['Result'] = np.where(residuals <= FEASIBILITY_TOL, 'Pass', 'Fail')
    families = cases.groupby('Family', sort=False)[['Arm stress [MPa]', 'Arm compression [kN]', 'Pin shear [MPa]',
                                                   'Screw stress [MPa]', 'Screw force [kN]',
                                                   'Thread bearing [MPa]', 'Min roller contact [N]']]
    envelope = families.agg({'Arm stress [MPa]': 'max', 'Arm compression [kN]': 'max', 'Pin shear [MPa]': 'max',
                             'Screw stress [MPa]': 'max', 'Screw force [kN]': 'max',
                             'Thread bearing [MPa]': 'max', 'Min roller contact [N]': 'min'})
    envelope.insert(0, 'Cases', cases.groupby('Family', sort=False).size())
    caps = {'Arm stress [MPa]': allow_arm / 1e6, 'Arm compression [kN]': Pcr_arm / n_b / 1e3,
            'Pin shear [MPa]': allow_pin / 1e6, 'Screw stress [MPa]': allow_scr / 1e6,
            'Screw force [kN]': Pcr_scr / n_b / 1e3, 'Thread bearing [MPa]': p_b / 1e6}
    utilization = pd.DataFrame({k: envelope[k] / v for k, v in caps.items()})
    result['tables'] = dict(requirements=req, cases=cases, frames=frame_table, envelope=envelope.reset_index(),
                            family_utilization=utilization.reset_index(),
                            operating_conditions=pd.DataFrame(operating_conditions(d, pw),
                                columns=['Operation', 'Family', 'Angle', 'ax', 'ay', 'Vertical multiplier'])
                            .assign(payload_positions=9))
    result['internals'] = dict(W=W, W_f=W / n_f, theta_min=th_min, theta_max=th_max, s=stroke, dh=dh,
                               d_m=d_m, d_r=d_r, K_R=K_R, K_L=K_L, m_arms=m_arms, m_scr=m_scr, m_top=m_top,
                               Pcr_arm=Pcr_arm, Pcr_scr=Pcr_scr, arm_regime=arm_regime, scr_regime=scr_regime,
                               lifting=lifting, theta=th, S=S, lever=lever, frames=frames, out=out, cases=cases,
                               allow=dict(arm=allow_arm, pin=allow_pin, scr=allow_scr), H_up=H_up)
    return result


# === CONFIGURATION HELPERS ==================================================
def config_for(x=None, inputs=None):
    config = deepcopy(BASELINE_INPUTS if inputs is None else inputs)
    if x is not None:
        x = np.asarray(x, dtype=float)
        if x.shape != (7,) or not np.isfinite(x).all():
            raise ValueError('Use seven finite values [L, b, t (mm), theta (deg), d, p (mm), w (rad/s)].')
        config['lifter'].update(zip(DESIGN_KEYS, x * TO_SI))
    return config


def evaluate(x=None, inputs=None, detail=True):
    c = config_for(x, inputs)
    return calculate(c['shared'], c['lifter'], c['assumed_partner_values'], detail)


# === SPRINT 2 REGRESSION: CENTRED LIFT CASE =================================
# Baseline values printed in Sprint 2 (text after Table 26, and Tables 27/30).
PROPOSAL_VALUES = {
    'd_m': ('Mean diameter d_m', 29.0, 'mm'), 'd_r': ('Root diameter d_r', 26.0, 'mm'),
    'theta_max': ('Raised angle theta_max', 10.758, 'deg'), 'H_c': ('Collapsed height H_c', 0.148396, 'm'),
    'H_up': ('Raised height H_up', 0.21, 'm'), 's': ('Nut stroke s', 9.07394, 'mm'),
    'm_arms': ('Arm mass (4 arms)', 23.550, 'kg'), 'm_scr': ('Screw mass (2 screws)', 1.64962, 'kg'),
    'm_l': ('Lifter mass m_l', 48.19962, 'kg'), 'W_f': ('Weight per frame W_f', 2.5838, 'kN'),
    'F_scr': ('Screw force F_scr', 24.5835, 'kN'), 'N_arm': ('Arm axial force N_arm', 24.5839, 'kN'),
    'R_pin': ('Pin force R_pin', 24.6174, 'kN'), 'M_arm': ('Arm moment M_arm', 481.81, 'N m'),
    'K_R': ('Raising factor K_R', 0.22307, '-'), 'K_L': ('Lowering factor K_L', 0.08818, '-'),
    'T_R': ('Raising torque T_R', 79.52, 'N m'), 'P_lift': ('Peak lift power P_lift', 0.63612, 'kW'),
    't_lift': ('Lift time t_lift', 3.16740, 's'), 'E_cyc': ('Cycle energy E_cyc', 2.00604, 'kJ'),
    'J': ('Objective J_lift', 54.56084, 'kg'), 'R_allow': ('Allowable pin force R_allow', 128.10, 'kN'),
    'theta_pin': ('Pin-shear angle theta_pin', 1.156, 'deg'),
    'surface_speed': ('Screw surface speed', 2.61, 'm/min'),
    'sigma_arm': ('Arm stress', 102.744, 'MPa'), 'Pcr_arm': ('Arm capacity', 311.480, 'kN'),
    'tau_pin': ('Pin shear', 39.180, 'MPa'), 'sigma_scr': ('Screw equivalent stress', 61.128, 'MPa'),
    'Pcr_scr': ('Screw capacity', 272.284, 'kN'), 'sigma_B': ('Thread bearing', 4.997, 'MPa')}


def sprint2_regression(inputs=None):
    """Recover the Sprint 2 centred values from the Sprint 3 model (case 5: Lift, ex = ey = 0)."""
    config = config_for(BASELINE_X, inputs)
    r = calculate(config['shared'], config['lifter'], config['assumed_partner_values'])
    i, m, d = r['internals'], r['metrics'], config['lifter']
    k = 4                                              # case 5, zero offset, collapsed
    assert i['cases'].loc[k, 'Operation'] == 'Lift (collapsed)' and i['cases'].loc[k, 'ex [mm]'] == 0
    f, o = i['frames']['Left'], i['out']['Left']
    R_allow = d['pin_shear_planes'] * np.pi * d['pin_diameter_m']**2 * i['allow']['pin'] / 4
    calc = dict(d_m=i['d_m'] * 1e3, d_r=i['d_r'] * 1e3, theta_max=np.degrees(i['theta_max']),
                H_c=m['collapsed_height_mm'] / 1e3, H_up=i['H_up'], s=i['s'] * 1e3, m_arms=i['m_arms'],
                m_scr=i['m_scr'], m_l=m['lifter_mass_kg'], W_f=i['W_f'] / 1e3, F_scr=o['F'][k] / 1e3,
                N_arm=f['comp'][0][k] / 1e3, R_pin=f['R_A'][k] / 1e3, M_arm=f['M1'][k], K_R=i['K_R'],
                K_L=i['K_L'], T_R=o['T'][k], P_lift=m['peak_power_W'] / 1e3, t_lift=m['lift_time_s'],
                E_cyc=m['cycle_energy_J'] / 1e3, J=m['objective_kg'], R_allow=R_allow / 1e3,
                theta_pin=np.degrees(np.arctan(1 / np.sqrt((R_allow / i['W_f'])**2 - 0.25))),
                surface_speed=d['screw_speed_rad_s'] * i['d_m'] / 2 * 60,
                sigma_arm=o['sigma_arm'][k] / 1e6, Pcr_arm=i['Pcr_arm'] / 1e3,
                tau_pin=4 * o['R_pin'][k] / (d['pin_shear_planes'] * np.pi * d['pin_diameter_m']**2) / 1e6,
                sigma_scr=o['sigma_scr'][k] / 1e6, Pcr_scr=i['Pcr_scr'] / 1e3, sigma_B=o['sigma_B'][k] / 1e6)
    rows = [[lab, val, calc[key], unit, abs(calc[key] - val) / abs(val)]
            for key, (lab, val, unit) in PROPOSAL_VALUES.items()]
    table = pd.DataFrame(rows, columns=['Quantity', 'Sprint 2 printed', 'Sprint 3 model', 'Unit', 'Relative difference'])
    table['Result'] = np.where(table['Relative difference'] < 2e-3, 'Pass', 'Fail')
    return table


# === INDEPENDENT VERIFICATION ===============================================
def frame_free_body(P1, P2, H, theta, L):
    """Solve one frame as two rigid arms with a 6x6 linear system (no closed forms).

    Unknowns: A_x, A_y (fixed lower pin), E_x, E_y (centre-pin force on arm 1),
    B_y (lower roller), F (horizontal screw force on arm 2).
    """
    c, s = np.cos(theta), np.sin(theta)
    Ex_, Ey_ = L * c / 2, L * s / 2
    M = np.array([[1, 0, 1, 0, 0, 0],
                  [0, 1, 0, 1, 0, 0],
                  [0, 0, -Ey_, Ex_, 0, 0],
                  [0, 0, -1, 0, 0, 1],
                  [0, 0, 0, -1, 1, 0],
                  [0, 0, Ey_, Ex_, 0, 0]], dtype=float)
    rhs = np.array([0, P1, P1 * L * c, -H, P2, -P2 * L * c + H * L * s])
    Ax, Ay, Ex, Ey, By, F = np.linalg.solve(M, rhs)
    # Cut each arm at the centre pin and take the force on the lower piece.
    n1 = np.array([c, s]); n2 = np.array([-c, s])
    comp = [np.dot([Ax, Ay], n1), P1 * s, np.dot([F, By], n2), np.dot([H, -P2], -n2)]
    M1 = abs((-L / 2 * c) * Ay - (-L / 2 * s) * Ax)          # moment of A about the centre
    M2 = abs((L / 2 * c) * By - (-L / 2 * s) * F)            # moment of B-forces about the centre
    pins = [np.hypot(Ax, Ay), np.hypot(Ex, Ey), np.hypot(H, P2), np.hypot(F, By), abs(P1)]
    # Global frame equilibrium as a separate check.
    fx_err = abs(Ax + F + H)
    fy_err = abs(Ay + By - P1 - P2)
    m_err = abs(By * L * c - P1 * L * c - H * L * s)          # moments about A
    return dict(F=abs(F), comp=np.array(comp), M1=M1, M2=M2, M=max(M1, M2), R_pin=max(pins), By=By,
                equilibrium=max(fx_err, fy_err, m_err))


def rebuild_corners(config, case, theta):
    """Two-stage lever rule written independently: first between frames, then along each frame."""
    s, d = config['shared'], config['lifter']
    ch = config['assumed_partner_values']['chassis']
    g, m_p, B = s['gravity_m_s2'], s['payload_mass_kg'], ch['frame_spacing_m']
    L, b, t = d['arm_length_m'], d['arm_depth_m'], d['arm_thickness_m']
    m_top = d['platform_mass_kg'] + 0.5 * 2 * d['frames'] * d['steel_density_kg_m3'] * L * b * t
    h = s['payload_cg_height_m'] - (ch['chassis_top_m'] + d['plate_stack_m'] / 2 + b / 2 + L * np.sin(theta))
    S = L * np.cos(theta)
    ex, ey, ax, ay, kz = case['ex [mm]'] / 1e3, case['ey [mm]'] / 1e3, case['ax'], case['ay'], case['Kz']
    result = {}
    for side, yy in [('Left', -B / 2), ('Right', B / 2)]:
        other = -yy
        # Stage 1: moments about the other frame line give this frame's payload share.
        share = m_p * (kz * g * (ey - other) - ay * h) / (yy - other)
        mass_share = m_p * (ey - other) / (yy - other)
        # Stage 2: moments about the rear upper end.
        front = (share * (S / 2 + ex) - ax * mass_share * h) / S + m_top * kz * g / 4
        rear = share + m_top * kz * g / 2 - front
        H = -ax * (mass_share + m_top / 2)
        result[side] = (front, rear, H)
    return result


def build_evidence(x=None, inputs=None):
    """Recheck all 90 cases x 2 frames with the free-body solve, virtual work and platform balance."""
    config = config_for(x, inputs)
    r = calculate(config['shared'], config['lifter'], config['assumed_partner_values'])
    i, d = r['internals'], config['lifter']
    L, t, b, d_pin = d['arm_length_m'], d['arm_thickness_m'], d['arm_depth_m'], d['pin_diameter_m']
    g = config['shared']['gravity_m_s2']
    rows, worst = [], dict(corner=0., force=0., comp=0., moment=0., pin=0., stress=0., virtual=0., balance=0., frame_eq=0.)
    for k, case in i['cases'].iterrows():
        th = i['theta'][k]
        corners = rebuild_corners(config, case, th)
        total = sum(c[0] + c[1] for c in corners.values())
        expected = case['Kz'] * g * (config['shared']['payload_mass_kg'] + i['m_top'])
        worst['balance'] = max(worst['balance'], abs(total - expected) / expected)
        for side in ['Left', 'Right']:
            P1, P2, H = corners[side]
            f, o = i['frames'][side], i['out'][side]
            worst['corner'] = max(worst['corner'], abs(P1 - f['P1'][k]) / expected, abs(P2 - f['P2'][k]) / expected,
                                  abs(H - f['H'][k]) / expected)
            fb = frame_free_body(P1, P2, H, th, L)
            ref = max(abs(P1) + abs(P2) + abs(H), 1.)
            worst['frame_eq'] = max(worst['frame_eq'], fb['equilibrium'] / ref)
            worst['force'] = max(worst['force'], abs(fb['F'] - o['F'][k]) / max(o['F'][k], 1.))
            worst['comp'] = max(worst['comp'], np.max(np.abs(fb['comp'] - f['comp'][:, k])) / max(o['N_comp'][k], 1.))
            worst['moment'] = max(worst['moment'], abs(fb['M'] - o['M'][k]) / max(o['M'][k], 1.))
            worst['pin'] = max(worst['pin'], abs(fb['R_pin'] - o['R_pin'][k]) / o['R_pin'][k])
            # Net-section arm stress from the free-body forces, arm by arm.
            sig = max(max(abs(fb['comp'][2 * a]), abs(fb['comp'][2 * a + 1])) / (t * (b - d_pin))
                      + 6 * fb[f'M{a + 1}'] * b / (t * (b**3 - d_pin**3)) for a in range(2))
            worst['stress'] = max(worst['stress'], abs(sig - o['sigma_arm'][k]) / o['sigma_arm'][k])
            # Virtual work: screw work equals the work of the corner loads for a small angle change.
            dth = 1e-6
            ds = L * (np.cos(th - dth) - np.cos(th + dth))
            dhh = L * (np.sin(th + dth) - np.sin(th - dth))
            worst['virtual'] = max(worst['virtual'], abs(fb['F'] * ds - (P1 + P2) * dhh) / max((P1 + P2) * dhh, 1e-9))
            rows.append([int(case['Case']), case['Operation'], side, P1, P2, H, fb['F'], o['F'][k], fb['M'], o['M'][k],
                         fb['R_pin'], o['R_pin'][k]])
    table = pd.DataFrame(rows, columns=['Case', 'Operation', 'Frame', 'P_front [N]', 'P_rear [N]', 'H [N]',
                                        'F free-body [N]', 'F model [N]', 'M free-body [N m]', 'M model [N m]',
                                        'Pin free-body [N]', 'Pin model [N]'])
    tol = dict(corner=1e-12, force=1e-9, comp=1e-9, moment=1e-9, pin=1e-9, virtual=1e-6, balance=1e-12, frame_eq=1e-9)
    passed = all(worst[k] <= v for k, v in tol.items()) and worst['stress'] <= 1e-9
    summary = dict(operating_cases=len(i['cases']), frame_checks=len(rows), all_checks_passed=bool(passed),
                   **{f'max_relative_{k}_difference': float(v) for k, v in worst.items()},
                   method='Independent two-stage lever rule, 6x6 rigid-arm free-body solve, global frame '
                          'equilibrium, virtual work and platform force balance.')
    if not passed:
        raise AssertionError(json.dumps(summary, indent=2))
    return r, table, summary


def other_checks(x=None):
    """Self-locking/K_L agreement and Euler-Johnson continuity at the design."""
    config = config_for(x)
    d = config['lifter']
    r = calculate(config['shared'], d, config['assumed_partner_values'])
    alpha = np.radians(d['thread_half_angle_deg'])
    p, d_m = d['screw_pitch_m'], r['internals']['d_m']
    for mu in [0.05, 0.08, 0.10, 0.15, 0.20]:
        assert (p * np.cos(alpha) < np.pi * mu * d_m) == (torque_factors(p, d_m, mu, alpha)[1] > 0)
    E, Sy = d['steel_modulus_Pa'], d['arm_yield_Pa']
    trans = np.sqrt(2 * np.pi**2 * E / Sy)
    euler, johnson = 1e-3 * np.pi**2 * E / trans**2, 1e-3 * (Sy - (Sy * trans / (2 * np.pi))**2 / E)
    assert abs(euler - johnson) / euler < 1e-12
    return True


# === SCALED OPTIMIZATION ====================================================
SOLVER_OPTIONS = {'ftol': 1e-12, 'eps': 1e-7, 'maxiter': 300, 'disp': False}
STARTS = [
    ('S1', [750., 50., 20., 6.0, 32., 6., 3.0]),     # Sprint 2 baseline
    ('S2', [650., 45., 15., 7.0, 28., 5., 4.0]),
    ('S3', [900., 70., 25., 4.0, 40., 8., 2.0]),
    ('S4', [600., 40., 10., 8.0, 24., 4., 6.0]),
    ('S5', [800., 60., 12., 5.0, 36., 7., 10.0]),
    ('S6', [700., 80., 28., 3.0, 45., 3., 1.0]),
]
J_SCALE = 54.56084                                     # Sprint 2 baseline objective [kg]


def make_problem(inputs=None, lower=None, upper=None, gamma=None, power_cap=None):
    """Scaled objective and constraints on z in [0,1]^7, with a cached model call.

    The objective is divided by its value at the Sprint 2 baseline under the same
    inputs. power_cap (W) adds P_lift/cap - 1 <= 0 for the epsilon-constraint front.
    Trial points outside the model domain (theta_min >= theta_max) return the
    computable mass and a clearance violation, so the line search backtracks.
    """
    lo = LOWER.copy() if lower is None else np.asarray(lower, float)
    hi = UPPER.copy() if upper is None else np.asarray(upper, float)
    fixed = deepcopy(BASELINE_INPUTS if inputs is None else inputs)
    if gamma is not None:
        fixed['lifter']['power_weight_kg_W'] = float(gamma)
    counter = {'calls': 0}
    n_g = N_CONSTRAINTS + (power_cap is not None)

    @lru_cache(maxsize=512)
    def response(key):
        counter['calls'] += 1
        x = lo + np.asarray(key) * (hi - lo)
        c = config_for(x, fixed)
        try:
            r = calculate(c['shared'], c['lifter'], c['assumed_partner_values'], detail=False)
            extra = [r['metrics']['peak_power_W'] / power_cap - 1] if power_cap is not None else []
            return np.r_[r['objective'], r['residuals'], extra]
        except ValueError:
            d = c['lifter']
            H_c = d['arm_length_m'] * np.sin(np.radians(d['collapsed_angle_deg'])) + d['arm_depth_m'] + d['plate_stack_m']
            mass = 4 * d['steel_density_kg_m3'] * d['arm_length_m'] * d['arm_depth_m'] * d['arm_thickness_m'] + 23.
            g = np.full(n_g, 1.0)
            g[8] = max(1.0, H_c / c['assumed_partner_values']['chassis']['height_available_m'] - 1)
            return np.r_[mass + fixed['lifter']['power_weight_kg_W'] * 1e3, g]

    def violation(z, data):
        values = np.r_[data[1:], -z, z - 1.]
        return max(0., float(values.max())) if np.isfinite(values).all() else float('inf')

    try:
        scale = float(calculate(*(lambda c: (c['shared'], c['lifter'], c['assumed_partner_values']))(
            config_for(BASELINE_X, fixed)), detail=False)['objective'])
    except ValueError:
        scale = J_SCALE
    return SimpleProblem(lo, hi, fixed, response, violation, counter, scale, n_g)


class SimpleProblem:
    def __init__(self, lo, hi, fixed, response, violation, counter, scale, n_g):
        self.lo, self.hi, self.fixed, self.response, self.violation, self.counter = lo, hi, fixed, response, violation, counter
        self.scale, self.n_g = scale, n_g

    def x(self, z):
        return self.lo + np.asarray(z) * (self.hi - self.lo)

    def z(self, x):
        return (np.asarray(x, float) - self.lo) / (self.hi - self.lo)

    def obj(self, z):
        return self.response(tuple(z))[0] / self.scale

    def con(self, z):
        return -self.response(tuple(z))[1:]

    def gradients(self, key, step=1e-7):
        z = np.array(key); base = self.response(key); Jm = np.empty((1 + self.n_g, 7))
        for j in range(7):
            h = step if z[j] + step <= 1. else -step
            zz = z.copy(); zz[j] += h
            Jm[:, j] = (self.response(tuple(zz)) - base) / h
        return Jm


def run_method(method, run, x0, inputs=None, lower=None, upper=None, gamma=None, verbose=False, power_cap=None):
    """One start of one method. The returned vector is re-evaluated, never rounded or polished."""
    from scipy.optimize import minimize, Bounds, NonlinearConstraint, BFGS
    prob = make_problem(inputs, lower, upper, gamma, power_cap)
    x0 = np.asarray(x0, float)
    if x0.shape != (7,) or np.any(x0 < prob.lo) or np.any(x0 > prob.hi):
        raise ValueError(f'{run}: start must have seven values within the bounds.')
    history = []

    def record(z, state=None):
        data = prob.response(tuple(z))
        history.append({'method': method, 'run': run, 'record': len(history), 'model_evaluations': prob.counter['calls'],
                        'objective_kg': float(data[0]), 'max_violation': prob.violation(np.asarray(z), data),
                        **dict(zip(VARIABLES, prob.x(z)))})
        return False

    z0 = prob.z(x0)
    record(z0)
    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as notices:
        warnings.simplefilter('always')
        if method == 'SLSQP':
            sol = minimize(prob.obj, z0, method='SLSQP', bounds=[(0., 1.)] * 7,
                           constraints=[{'type': 'ineq', 'fun': prob.con}], options=SOLVER_OPTIONS,
                           callback=record)
        elif method == 'trust-constr':
            nonlinear = NonlinearConstraint(prob.con, 0., np.inf,
                                            jac=lambda z: -prob.gradients(tuple(z))[1:], hess=BFGS())
            sol = minimize(prob.obj, z0, method='trust-constr',
                           jac=lambda z: prob.gradients(tuple(z))[0] / prob.scale, hess=BFGS(),
                           bounds=Bounds(np.zeros(7), np.ones(7)), constraints=[nonlinear],
                           callback=record, options=TRUST_OPTIONS)
        else:
            raise ValueError('Choose SLSQP or trust-constr.')
    record(sol.x)
    elapsed = time.perf_counter() - t0
    data = prob.response(tuple(sol.x))
    v = prob.violation(sol.x, data)
    x = prob.x(sol.x)
    row = {'method': method, 'run': run, 'success': bool(sol.success), 'feasible': bool(v <= FEASIBILITY_TOL),
           'accepted': bool(sol.success and v <= FEASIBILITY_TOL), 'objective_kg': float(data[0]),
           'iterations': int(getattr(sol, 'nit', -1)), 'model_evaluations': int(prob.counter['calls']),
           'max_violation': v, 'elapsed_seconds': elapsed, **dict(zip(VARIABLES, x)),
           'message': str(sol.message), 'warnings': sorted({str(w.message) for w in notices})}
    if verbose:
        print(f"{method} {run}: J = {row['objective_kg']:.9f} kg | {row['model_evaluations']} model calls | "
              f"violation {v:.2e} | accepted={row['accepted']}", flush=True)
    return x, row, pd.DataFrame(history)


TRUST_OPTIONS = {'gtol': 1e-9, 'xtol': 1e-10, 'barrier_tol': 1e-9, 'maxiter': 2000,
                 'initial_tr_radius': 0.2, 'verbose': 0}


def solve_optimization(starts=None, inputs=None, lower=None, upper=None, gamma=None, verbose=True,
                       require_all=True, method='SLSQP', power_cap=None):
    """Fresh scaled solves from each start; returns the best accepted design."""
    rows, designs, histories = [], {}, []
    for run, x0 in (STARTS if starts is None else starts):
        x, row, hist = run_method(method, run, x0, inputs, lower, upper, gamma, verbose, power_cap)
        rows.append(row); designs[run] = x; histories.append(hist)
    runs = pd.DataFrame(rows)
    accepted = runs.loc[runs.accepted]
    if accepted.empty or (require_all and not runs.accepted.all()):
        raise RuntimeError('Optimization acceptance failed:\n' + runs.drop(columns='warnings').to_string(index=False))
    best = accepted.loc[accepted.objective_kg.idxmin(), 'run']
    return designs[best], runs, pd.concat(histories, ignore_index=True)


def constraint_activity(x, inputs=None, lower=None, upper=None):
    lo = LOWER if lower is None else np.asarray(lower, float)
    hi = UPPER if upper is None else np.asarray(upper, float)
    r = evaluate(x, inputs, detail=False)
    z = (np.asarray(x) - lo) / (hi - lo)
    values = np.r_[r['residuals'], -z, z - 1.]
    feasible = values.max() <= FEASIBILITY_TOL
    labels = [f'g{i}' for i in range(1, 14)] + [f'{v} lower' for v in VARIABLES] + [f'{v} upper' for v in VARIABLES]
    names = CONSTRAINT_NAMES + [f'{v} lower bound' for v in VARIABLES] + [f'{v} upper bound' for v in VARIABLES]
    status = ['Violated' if v > FEASIBILITY_TOL else 'Active' if feasible and abs(v) <= ACTIVITY_TOL else 'Inactive'
              for v in values]
    return pd.DataFrame({'Constraint': labels, 'Requirement': names, 'Normalized residual': values, 'Status': status})


def kkt_diagnostic(x, inputs=None, step=1e-5):
    """Scaled first-order KKT check: -grad f = sum(lambda_i grad g_i), lambda >= 0 (NNLS)."""
    from scipy.optimize import nnls
    prob = make_problem(inputs)
    z = prob.z(x)
    act = constraint_activity(x, inputs)
    active = act.loc[act.Status.eq('Active')]
    grads, names = [], []

    def central(fun_index, zz):
        g = np.empty(7)
        for j in range(7):
            hp = min(step, 1 - zz[j]); hm = min(step, zz[j])
            up, dn = zz.copy(), zz.copy(); up[j] += hp; dn[j] -= hm
            g[j] = (prob.response(tuple(up))[fun_index] - prob.response(tuple(dn))[fun_index]) / (hp + hm)
        return g
    grad_f = central(0, z) / prob.scale
    for _, row in active.iterrows():
        c = row.Constraint
        if c.startswith('g'):
            grads.append(central(int(c[1:]), z)); names.append(c)
        else:
            var, side = c.split()
            e = np.zeros(7); e[VARIABLES.index(var)] = -1. if side == 'lower' else 1.
            grads.append(e); names.append(c)
    G = np.array(grads).T if grads else np.zeros((7, 0))
    rank = int(np.linalg.matrix_rank(G, tol=1e-8)) if grads else 0
    lam, _ = nnls(G, -grad_f) if grads else (np.zeros(0), 0.)
    stationarity = grad_f + G @ lam
    return pd.DataFrame({'Active requirement': names, 'Scaled multiplier': lam}), dict(
        active_count=len(names), gradient_rank=rank, stationarity_inf_norm=float(np.abs(stationarity).max()),
        objective_gradient_inf_norm=float(np.abs(grad_f).max()), step=step)


def local_monotonicity(x, inputs=None):
    """Forward/backward/central signs at four relative steps; mixed means step/direction dependent."""
    base = evaluate(x, inputs, detail=False)
    f0 = np.r_[base['objective'], base['residuals']]
    observed = [[] for _ in VARIABLES]
    for j in range(7):
        for step in [1e-2, 1e-3, 1e-4, 1e-5]:
            up, dn = np.array(x, float), np.array(x, float)
            up[j] *= 1 + step; dn[j] *= 1 - step
            try:
                fu = evaluate(up, inputs, detail=False); fd = evaluate(dn, inputs, detail=False)
            except ValueError:
                observed[j].append(None); continue
            fwd = (np.r_[fu['objective'], fu['residuals']] - f0) / step
            bwd = (f0 - np.r_[fd['objective'], fd['residuals']]) / step
            for v in [fwd, bwd, (fwd + bwd) / 2]:
                observed[j].append(np.where(np.abs(v) < 1e-10, 0, np.sign(v)).astype(int))
    rows = []
    for i, label in enumerate(['J'] + [f'g{k}' for k in range(1, 14)]):
        signs = []
        for obs in observed:
            vals = {o[i] for o in obs if o is not None}
            signs.append({1: '+', -1: '-', 0: '0'}[vals.pop()] if len(vals) == 1 else 'mixed')
        rows.append([label, *signs])
    return pd.DataFrame(rows, columns=['Response', *VARIABLES])


def comparison_table(x_new, x_old=None, inputs=None, labels=('Sprint 2 baseline (90 cases)', 'Sprint 3 optimum')):
    old = evaluate(BASELINE_X if x_old is None else x_old, inputs)
    new = evaluate(x_new, inputs)
    keys = [('objective_kg', 'Objective J [kg]'), ('lifter_mass_kg', 'Lifter mass m_l [kg]'),
            ('arm_mass_kg', 'Arm mass (4 arms) [kg]'), ('screw_mass_kg', 'Screw mass (2 screws) [kg]'),
            ('peak_power_W', 'Peak lift power [W]'), ('cycle_energy_J', 'Cycle energy [J]'),
            ('lift_time_s', 'Lift time [s]'), ('collapsed_height_mm', 'Collapsed height [mm]'),
            ('theta_max_deg', 'Raised angle [deg]'), ('stroke_mm', 'Nut stroke [mm]'),
            ('max_arm_stress_MPa', 'Arm stress, all cases [MPa]'),
            ('max_screw_force_N', 'Screw force, all cases [N]'),
            ('max_bearing_MPa', 'Thread bearing, all cases [MPa]'),
            ('peak_torque_per_screw_Nm', 'Peak torque per screw [N m]'),
            ('screw_efficiency', 'Screw raising efficiency [-]'), ('min_contact_N', 'Minimum roller contact [N]')]
    return pd.DataFrame([[lab, old['metrics'][k], new['metrics'][k]] for k, lab in keys],
                        columns=['Quantity', *labels])


# === TWO-OPTIMIZER COMPARISON ===============================================
def compare_optimizers(output_dir=None, starts=None, verbose=True):
    rows, hist = [], []
    for method in ['SLSQP', 'trust-constr']:
        for run, x0 in (STARTS if starts is None else starts):
            x, row, h = run_method(method, run, x0, verbose=verbose)
            act = constraint_activity(x)
            row['active_constraints'] = ', '.join(act.loc[act.Status.eq('Active'), 'Constraint'])
            if row['accepted']:
                build_evidence(x)                       # raises if any check fails
            rows.append(row); hist.append(h)
    runs = pd.DataFrame(rows); history = pd.concat(hist, ignore_index=True)
    summary = optimizer_summary(runs)
    if output_dir is not None:
        out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
        runs.to_csv(out / 'optimizer_runs.csv', index=False)
        history.to_csv(out / 'optimizer_history.csv', index=False)
        summary.to_csv(out / 'optimizer_summary.csv', index=False)
        fig = plot_optimizer_comparison(history); fig.savefig(out / 'optimizer_comparison.png', dpi=240, bbox_inches='tight'); plt.close(fig)
    return runs, history, summary


def optimizer_summary(runs):
    acc = runs.loc[runs.accepted]
    ref = acc.loc[acc.method.eq('SLSQP'), 'objective_kg'].min()
    rec = []
    for method, group in runs.groupby('method', sort=False):
        valid = group.loc[group.accepted]
        r = {'method': method, 'accepted_runs': len(valid), 'total_runs': len(group),
             'median_model_evaluations': float(group.model_evaluations.median()),
             'min_model_evaluations': int(group.model_evaluations.min()),
             'max_model_evaluations': int(group.model_evaluations.max()),
             'worst_returned_violation': float(group.max_violation.max())}
        if len(valid):
            best = valid.loc[valid.objective_kg.idxmin()]
            r.update(best_run=best.run, best_objective_kg=float(best.objective_kg),
                     largest_accepted_objective_kg=float(valid.objective_kg.max()),
                     difference_from_slsqp_g=float((best.objective_kg - ref) * 1e3),
                     **{v: float(best[v]) for v in VARIABLES})
        rec.append(r)
    return pd.DataFrame(rec)


# === GAMMA SWEEP: MASS VERSUS PEAK POWER ====================================
GAMMAS = [0.001, 0.003, 0.01, 0.03, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 5.0]


def gamma_sweep(gammas=None, x_start=None, verbose=True):
    """Re-solve min m_l + gamma P_lift for each gamma (supported points of the mass-power front)."""
    rows = []
    for gm in (GAMMAS if gammas is None else gammas):
        cfg = deepcopy(BASELINE_INPUTS); cfg['lifter']['power_weight_kg_W'] = gm
        starts = [('reference', x_start if x_start is not None else BASELINE_X), ('S1', BASELINE_X)]
        x, runs, _ = solve_optimization(starts, inputs=cfg, verbose=False, require_all=False)
        r = evaluate(x, cfg)
        act = constraint_activity(x, cfg)
        rows.append({'gamma_kg_per_W': gm, **dict(zip(VARIABLES, x)), 'objective_kg': r['metrics']['objective_kg'],
                     'lifter_mass_kg': r['metrics']['lifter_mass_kg'], 'peak_power_W': r['metrics']['peak_power_W'],
                     'cycle_energy_J': r['metrics']['cycle_energy_J'], 'lift_time_s': r['metrics']['lift_time_s'],
                     'screw_efficiency': r['metrics']['screw_efficiency'],
                     'accepted_starts': int(runs.accepted.sum()),
                     'max_violation': float(runs.loc[runs.accepted, 'max_violation'].min()),
                     'active_constraints': ', '.join(act.loc[act.Status.eq('Active'), 'Constraint'])})
        if verbose:
            print(f"gamma {gm:g}: m_l {rows[-1]['lifter_mass_kg']:.3f} kg, P {rows[-1]['peak_power_W']:.1f} W", flush=True)
    return pd.DataFrame(rows)


def pareto_front(n_points=9, x_start=None, verbose=True):
    """Epsilon-constraint front: minimize m_l subject to P_lift <= cap, caps between the two extremes.

    A tiny power weight (1e-6 kg/W) keeps the screw speed at the lift-time limit.
    The low-power end is found by minimizing P_lift with a negligible mass tie-break.
    """
    x_start = REFERENCE_X if x_start is None else x_start
    starts = [('reference', x_start), ('S1', BASELINE_X)]
    x_hi, _, _ = solve_optimization(starts, gamma=1e-6, verbose=False, require_all=False)
    x_lo, _, _ = solve_optimization(starts, gamma=1e3, verbose=False, require_all=False)
    p_hi = evaluate(x_hi, detail=False)['metrics']['peak_power_W']
    p_lo = evaluate(x_lo, detail=False)['metrics']['peak_power_W']
    rows = []
    for k, cap in enumerate(np.linspace(p_lo, p_hi, n_points)):
        cap = max(cap, p_lo * (1 + 1e-9))
        x, runs, _ = solve_optimization(starts + [('low-power end', x_lo)], gamma=1e-6, power_cap=cap,
                                        verbose=False, require_all=False)
        r = evaluate(x, detail=False)
        act = constraint_activity(x)
        rows.append({'power_cap_W': cap, **dict(zip(VARIABLES, x)), 'lifter_mass_kg': r['metrics']['lifter_mass_kg'],
                     'peak_power_W': r['metrics']['peak_power_W'], 'cycle_energy_J': r['metrics']['cycle_energy_J'],
                     'accepted_starts': int(runs.accepted.sum()),
                     'active_constraints': ', '.join(act.loc[act.Status.eq('Active'), 'Constraint'])})
        if verbose:
            print(f"cap {cap:.1f} W: m_l {rows[-1]['lifter_mass_kg']:.3f} kg", flush=True)
    return pd.DataFrame(rows)


# === SENSITIVITY STUDY (LATIN HYPERCUBE) ====================================
PLOT_LABELS = {'payload_kg': 'Payload mass $m_p$ [kg]', 'height_available_mm': 'Height available $H_{av}$ [mm]',
               'friction_min': 'Minimum thread friction $\\mu_{min}$ [-]',
               'bearing_MPa': 'Allowable bearing pressure $p_b$ [MPa]'}
STUDY_PARAMETERS = [('payload_kg', 'Payload mass [kg]', 450., 550., 500.),
                    ('height_available_mm', 'Height available H_av [mm]', 150., 170., 160.),
                    ('friction_min', 'Minimum thread friction mu_min [-]', 0.08, 0.12, 0.10),
                    ('bearing_MPa', 'Allowable bearing pressure p_b [MPa]', 9., 13., 11.)]


def make_plan(n_lhs=200, seed=559):
    from scipy.stats import qmc
    from itertools import product
    sample = qmc.LatinHypercube(d=4, scramble=True, seed=seed).random(n_lhs)
    lo = np.array([p[2] for p in STUDY_PARAMETERS]); hi = np.array([p[3] for p in STUDY_PARAMETERS])
    rows = [dict(scenario=f'L{i + 1:03d}', kind='lhs', **dict(zip([p[0] for p in STUDY_PARAMETERS], lo + u * (hi - lo))))
            for i, u in enumerate(sample)]
    for k, combo in enumerate(product([0, 1], repeat=4)):
        rows.append(dict(scenario=f'C{k + 1:02d}', kind='corner',
                         **{p[0]: (p[2], p[3])[c] for p, c in zip(STUDY_PARAMETERS, combo)}))
    rows.append(dict(scenario='R000', kind='reference', **{p[0]: p[4] for p in STUDY_PARAMETERS}))
    return pd.DataFrame(rows)


def scenario_inputs(row):
    cfg = deepcopy(BASELINE_INPUTS)
    cfg['shared']['payload_mass_kg'] = float(row['payload_kg'])
    cfg['assumed_partner_values']['chassis']['height_available_m'] = float(row['height_available_mm']) / 1e3
    cfg['lifter']['thread_friction_min'] = float(row['friction_min'])
    cfg['lifter']['bearing_pressure_Pa'] = float(row['bearing_MPa']) * 1e6
    return cfg


def run_parameter_study(plan, x_ref, output_dir=None, verbose=True):
    """Reoptimize every scenario from the reference optimum and the Sprint 2 baseline; keep the best accepted."""
    rows = []
    for k, row in enumerate(plan.to_dict(orient='records')):
        cfg = scenario_inputs(row)
        try:
            x, runs, _ = solve_optimization([('reference', x_ref), ('baseline', BASELINE_X)], inputs=cfg,
                                            verbose=False, require_all=False)
            r = evaluate(x, cfg, detail=False)
            act = constraint_activity(x, cfg)
            rows.append({**row, 'accepted': True, **dict(zip(VARIABLES, x)), **r['metrics'],
                         'accepted_starts': int(runs.accepted.sum()),
                         'max_normalized_violation': float(runs.loc[runs.accepted, 'max_violation'].min()),
                         'solver_attempts': len(runs),
                         'active_constraints': ', '.join(act.loc[act.Status.eq('Active'), 'Constraint'])})
        except RuntimeError:
            rows.append({**row, 'accepted': False, 'solver_attempts': 2})
        if verbose and (k + 1) % 20 == 0:
            print(f'{k + 1}/{len(plan)} scenarios', flush=True)
    table = pd.DataFrame(rows)
    if output_dir is not None:
        out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
        plan.to_csv(out / 'sample_plan.csv', index=False)
        table.to_csv(out / 'scenario_results.csv', index=False)
    return table


def study_statistics(table):
    """Spearman association (LHS) and matched low-high endpoint effects (corners)."""
    from scipy.stats import spearmanr
    lhs = table.loc[table.kind.eq('lhs') & table.accepted]
    corners = table.loc[table.kind.eq('corner') & table.accepted]
    rows = []
    for key, label, lo, hi, _ in STUDY_PARAMETERS:
        others = [p[0] for p in STUDY_PARAMETERS if p[0] != key]
        low = corners.loc[np.isclose(corners[key], lo)].set_index(others)
        high = corners.loc[np.isclose(corners[key], hi)].set_index(others)
        pair = high.join(low, lsuffix='_hi', rsuffix='_lo', how='inner')
        dJ = pair['objective_kg_hi'] - pair['objective_kg_lo']
        dm = pair['lifter_mass_kg_hi'] - pair['lifter_mass_kg_lo']
        dP = pair['peak_power_W_hi'] - pair['peak_power_W_lo']
        rows.append({'Input': label, 'Spearman rho (J)': spearmanr(lhs[key], lhs.objective_kg).statistic,
                     'Spearman rho (m_l)': spearmanr(lhs[key], lhs.lifter_mass_kg).statistic,
                     'Spearman rho (P)': spearmanr(lhs[key], lhs.peak_power_W).statistic,
                     'Pairs': len(pair), 'Mean dJ [kg]': dJ.mean(), 'dJ min [kg]': dJ.min(), 'dJ max [kg]': dJ.max(),
                     'Mean dm_l [kg]': dm.mean(), 'Mean dP [W]': dP.mean()})
    return pd.DataFrame(rows)


# === STOCK ROUNDING =========================================================
FLAT_WIDTHS_MM = [40., 45., 50., 60., 70., 80., 90., 100.]
FLAT_THICKNESS_MM = [6., 8., 10., 12., 15., 20., 25., 30.]
# Preferred Acme pitches (Nisbett 2024, Table 8-3), single start, within 20-50 mm.
ACME_SIZES = [('7/8-6', 22.225, 25.4 / 6), ('1-5', 25.4, 25.4 / 5), ('1 1/4-5', 31.75, 25.4 / 5),
              ('1 1/2-4', 38.1, 25.4 / 4), ('1 3/4-4', 44.45, 25.4 / 4)]


def round_to_stock(x_opt, inputs=None, verbose=True):
    """Fix b, t and the screw to neighbouring stock sizes, re-solve L, theta_min, w_scr, then round those.

    L is rounded to 1 mm, theta_min down to 0.01 deg and w_scr up to 0.01 rad/s; the
    rounded design is evaluated directly and accepted only if all thirteen checks pass.
    """
    from scipy.optimize import minimize
    def neighbours(value, options):
        below = [o for o in options if o <= value + 1e-9]; above = [o for o in options if o >= value - 1e-9]
        return sorted({*(below[-1:]), *(above[:2])})
    screws = sorted(ACME_SIZES, key=lambda s: abs(s[1] - x_opt[4]))[:3]
    rows = []
    for b in neighbours(x_opt[1], FLAT_WIDTHS_MM):
        for t in neighbours(x_opt[2], FLAT_THICKNESS_MM):
            for name, dd, pp in screws:
                lo = LOWER.copy(); hi = UPPER.copy()
                fixed_idx = [1, 2, 4, 5]; vals = [b, t, dd, pp]
                free = [0, 3, 6]

                def full(y):
                    x = np.array(x_opt, float); x[free] = y; x[fixed_idx] = vals; return x

                def f(y):
                    try:
                        return evaluate(full(y), inputs, detail=False)['objective'] / J_SCALE
                    except ValueError:
                        return 10.

                def c(y):
                    try:
                        return -evaluate(full(y), inputs, detail=False)['residuals']
                    except ValueError:
                        return -np.ones(N_CONSTRAINTS)
                y0 = np.array(x_opt)[free]
                sol = minimize(f, y0, method='SLSQP', bounds=[(lo[i], hi[i]) for i in free],
                               constraints=[{'type': 'ineq', 'fun': c}],
                               options={'ftol': 1e-12, 'maxiter': 300, 'eps': 1e-6})
                y = sol.x.copy()
                y[0] = np.round(y[0]); y[1] = np.floor(y[1] * 100) / 100; y[2] = np.ceil(y[2] * 100) / 100
                x = full(y)
                try:
                    r = evaluate(x, inputs, detail=False)
                    ok = bool((r['residuals'] <= FEASIBILITY_TOL).all())
                    rows.append({'b_arm': b, 't_arm': t, 'screw': name, 'd': dd, 'p': pp, 'L_arm': y[0],
                                 'theta_min': y[1], 'w_scr': y[2], 'feasible': ok,
                                 'objective_kg': r['objective'], 'lifter_mass_kg': r['metrics']['lifter_mass_kg'],
                                 'peak_power_W': r['metrics']['peak_power_W'],
                                 'max_residual': float(r['residuals'].max())})
                except ValueError:
                    rows.append({'b_arm': b, 't_arm': t, 'screw': name, 'feasible': False})
    table = pd.DataFrame(rows)
    ok = table.loc[table.feasible]
    if ok.empty:
        raise RuntimeError('No neighbouring stock combination is feasible.')
    best = ok.loc[ok.objective_kg.idxmin()]
    x_stock = np.array([best.L_arm, best.b_arm, best.t_arm, best.theta_min, best.d, best.p, best.w_scr])
    if verbose:
        print('Stock design:', best.to_dict())
    return x_stock, best, table.sort_values('objective_kg')


# === FIGURES ================================================================
FAMILY_COLORS = {'Lifting': '#245B87', 'Braking': '#D58224', 'Turning': '#16877D',
                 'Combined': '#7B4AB0', 'Impact': '#C34F5A'}


def plot_family_utilization(result):
    util = result['tables']['family_utilization'].set_index('Family')
    labels = ['g1 arm\nstrength', 'g2 arm\nbuckling', 'g3 pin\nshear', 'g4 screw\nstrength',
              'g5 screw\nbuckling', 'g6 thread\nbearing']
    fig, ax = plt.subplots(figsize=(9.5, 3.6), layout='constrained')
    n = len(util)
    width = 0.8 / n
    for k, (fam, row) in enumerate(util.iterrows()):
        ax.bar(np.arange(6) + (k - (n - 1) / 2) * width, row.values, width, label=fam, color=FAMILY_COLORS[fam])
    ax.axhline(1.0, color='#555555', ls='--', lw=1, label='Allowable')
    ax.set_xticks(np.arange(6), labels, fontsize=8.5)
    ax.set_ylabel('Utilization (demand / allowable)')
    ax.set_ylim(0, 1.15)
    ax.legend(ncol=6, fontsize=8, loc='upper center', bbox_to_anchor=(0.5, 1.13), frameon=False)
    ax.grid(axis='y', alpha=.2)
    return fig


def plot_convergence(history):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), layout='constrained')
    for run, grp in history.groupby('run', sort=False):
        axes[0].plot(grp.record, grp.objective_kg, marker='.', label=run)
        axes[1].semilogy(grp.record, np.maximum(grp.max_violation, 1e-12), marker='.', label=run)
    axes[1].axhline(FEASIBILITY_TOL, color='black', ls='--', lw=1, label='Acceptance limit')
    axes[0].set_ylabel('Objective $J_{lift}$ [kg]'); axes[1].set_ylabel('Maximum normalized violation')
    for a, title in zip(axes, ['Objective history', 'Constraint feasibility']):
        a.set_xlabel('Recorded SLSQP iteration'); a.set_title(title); a.grid(alpha=.2); a.legend(fontsize=7.5, ncol=2)
    return fig


def plot_optimizer_comparison(history, run='S1'):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), layout='constrained')
    for method, color in [('SLSQP', '#245B87'), ('trust-constr', '#16877D')]:
        h = history.loc[history.method.eq(method) & history.run.eq(run)]
        if h.empty:
            continue
        axes[0].plot(h.model_evaluations, h.objective_kg, label=method, color=color)
        axes[1].semilogy(h.model_evaluations, np.maximum(h.max_violation, 1e-12), label=method, color=color)
    axes[1].axhline(FEASIBILITY_TOL, color='#555555', ls='--', label='Acceptance limit')
    for a in axes:
        a.set_xlabel(f'Full model evaluations ({run} start)'); a.grid(alpha=.18); a.legend(fontsize=8)
        a.set_xscale('log')
    axes[0].set_ylabel('Objective $J_{lift}$ [kg]'); axes[1].set_ylabel('Maximum normalized violation')
    return fig


def plot_gamma_sweep(sweep, front=None):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), layout='constrained')
    if front is not None:
        axes[0].plot(front.peak_power_W, front.lifter_mass_kg, color='#999999', lw=1.5, marker='.',
                     label='$\\epsilon$-constraint front', zorder=2)
    axes[0].scatter(sweep.peak_power_W, sweep.lifter_mass_kg, color='#245B87', s=55, zorder=3,
                    label='$\\gamma$-sweep optimum')
    groups = sweep.groupby([sweep.lifter_mass_kg.round(3), sweep.peak_power_W.round(2)], sort=False)
    for (_, _), grp in groups:
        g0, g1 = grp.gamma_kg_per_W.min(), grp.gamma_kg_per_W.max()
        lab = f'$\\gamma$={g0:g}' if g0 == g1 else f'$\\gamma$={g0:g}-{g1:g}'
        axes[0].annotate(lab, (grp.peak_power_W.iloc[0], grp.lifter_mass_kg.iloc[0]), textcoords='offset points',
                         xytext=(-8, 6), ha='right', fontsize=7.5)
    axes[0].set_xlabel('Peak lift power $P_{lift}$ [W]'); axes[0].set_ylabel('Lifter mass $m_l$ [kg]')
    axes[0].grid(alpha=.2); axes[0].legend(fontsize=8, loc='upper right'); axes[0].margins(x=0.1, y=0.1)
    axes[1].semilogx(sweep.gamma_kg_per_W, sweep.lifter_mass_kg, marker='o', color='#245B87', label='$m_l$ [kg]')
    ax2 = axes[1].twinx()
    ax2.semilogx(sweep.gamma_kg_per_W, sweep.peak_power_W, marker='s', color='#D58224', label='$P_{lift}$ [W]')
    axes[1].set_xlabel('Power weight $\\gamma$ [kg/W]'); axes[1].set_ylabel('Lifter mass $m_l$ [kg]', color='#245B87')
    ax2.set_ylabel('Peak lift power $P_{lift}$ [W]', color='#D58224'); axes[1].grid(alpha=.2)
    axes[1].axvline(0.010, color='#555555', ls='--', lw=1)
    axes[1].text(0.0108, axes[1].get_ylim()[0] + 0.55 * np.ptp(axes[1].get_ylim()), 'baseline\n$\\gamma$ = 0.01', fontsize=8)
    return fig


def plot_study(table, x_ref_objective):
    from matplotlib.colors import Normalize
    from matplotlib.lines import Line2D
    lhs = table.loc[table.kind.eq('lhs') & table.accepted]
    cor = table.loc[table.kind.eq('corner') & table.accepted]
    ref = table.loc[table.kind.eq('reference') & table.accepted]
    norm = Normalize(table.theta_min.min(), table.theta_min.max())
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.3), layout='constrained', sharey=True)
    for a, (key, label, *_rest) in zip(axes.flat, STUDY_PARAMETERS):
        dots = a.scatter(lhs[key], lhs.objective_kg, c=lhs.theta_min, cmap='viridis', norm=norm, s=18)
        a.scatter(cor[key], cor.objective_kg, s=50, facecolors='none', edgecolors='#E69F00', linewidths=1.2)
        a.scatter(ref[key], ref.objective_kg, marker='*', s=110, color='#24364A', zorder=5)
        a.set_xlabel(PLOT_LABELS[key]); a.set_ylabel('Reoptimized $J_{lift}$ [kg]'); a.grid(alpha=.2)
    fig.colorbar(dots, ax=axes, label='Optimized $\\theta_{min}$ [deg]', shrink=.85, pad=.025)
    fig.legend(handles=[Line2D([], [], marker='o', ls='', color='#16877D', label='200 LHS cases (colour = $\\theta_{min}$)'),
                        Line2D([], [], marker='o', ls='', color='#E69F00', markerfacecolor='none', label='16 endpoint cases'),
                        Line2D([], [], marker='*', ls='', color='#24364A', label='Reference')],
               loc='outside upper center', ncol=3, frameon=False, fontsize=10)
    return fig


def plot_endpoint_effects(stats):
    fig, ax = plt.subplots(figsize=(7.5, 3.0), layout='constrained')
    vals = stats['Mean dJ [kg]'].to_numpy()
    colors = ['#E69F00' if v > 0 else '#16877D' for v in vals]
    labels = [PLOT_LABELS[p[0]].split(' [')[0] for p in STUDY_PARAMETERS]
    ax.barh(labels, vals, color=colors)
    span = max(abs(vals))
    for i, v in enumerate(vals):
        ax.text(v + (0.03 if v >= 0 else -0.03) * span, i, f'{v:+.3f} kg', va='center',
                ha='left' if v >= 0 else 'right', fontsize=9)
    ax.axvline(0, color='#555555', lw=.8)
    ax.set_xlabel('Mean change in reoptimized $J_{lift}$, low to high endpoint [kg]')
    ax.set_xlim(min(0, vals.min()) - 0.45 * span, max(0, vals.max()) + 0.35 * span)
    ax.grid(axis='x', alpha=.2)
    return fig


# === FILE OUTPUT AND COMMAND LINE ===========================================
def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False, default=float) + '\n', encoding='utf-8')


def save_solution(x, runs, history, directory):
    out = Path(directory); out.mkdir(parents=True, exist_ok=True)
    r = evaluate(x)
    for name, table in r['tables'].items():
        table.to_csv(out / f'{name}.csv', index=False)
    runs.to_csv(out / 'multistart_runs.csv', index=False)
    history.to_csv(out / 'iteration_history.csv', index=False)
    constraint_activity(x).to_csv(out / 'constraint_activity.csv', index=False)
    comparison_table(x).to_csv(out / 'baseline_comparison.csv', index=False)
    write_json(out / 'solution_summary.json', {'algorithm': 'SLSQP', 'solver_options': SOLVER_OPTIONS,
               'solution': dict(zip(VARIABLES, map(float, x))), 'metrics': r['metrics'],
               'accepted_starts': int(runs.accepted.sum()), 'max_normalized_violation': float(runs.max_violation.max())})
    for name, fig in [('convergence', plot_convergence(history)), ('family_utilization', plot_family_utilization(r))]:
        fig.savefig(out / f'{name}.png', dpi=240, bbox_inches='tight'); plt.close(fig)


def main():
    import argparse
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', type=Path, default=here / 'results/optimization_script')
    parser.add_argument('--starts', type=int, default=6, choices=range(1, 7))
    for flag in ['check-only', 'compare-optimizers', 'gamma-sweep', 'stock', 'interface', 'sensitivity', 'all']:
        parser.add_argument('--' + flag, action='store_true')
    a = parser.parse_args()
    out = a.output
    print('Sprint 2 regression:', int(sprint2_regression().Result.eq('Pass').sum()), '/ 30 values reproduced')
    if a.check_only:
        x = REFERENCE_X.copy()
        r, _, summary = build_evidence(x)
        print(r['tables']['requirements'].to_string(index=False))
        print('Independent verification:', summary['all_checks_passed'])
        return
    x, runs, history = solve_optimization(STARTS[:a.starts])
    save_solution(x, runs, history, out / 'solution')
    _, evidence, summary = build_evidence(x)
    evidence.to_csv(out / 'solution' / 'verification_frames.csv', index=False)
    write_json(out / 'solution' / 'independent_verification.json', summary)
    print('\nOptimum', dict(zip(VARIABLES, np.round(x, 6))))
    print(comparison_table(x).to_string(index=False))
    print(constraint_activity(x).to_string(index=False))
    print('Independent verification:', summary['all_checks_passed'])
    if a.compare_optimizers or a.all:
        _, _, s = compare_optimizers(out / 'optimizer_comparison', STARTS[:a.starts])
        print(s.to_string(index=False))
    if a.gamma_sweep or a.all:
        sw = gamma_sweep(x_start=x); sw.to_csv(out / 'gamma_sweep.csv', index=False)
        fr = pareto_front(x_start=x); fr.to_csv(out / 'pareto_front.csv', index=False)
        fig = plot_gamma_sweep(sw, fr); fig.savefig(out / 'gamma_sweep.png', dpi=240, bbox_inches='tight'); plt.close(fig)
    if a.stock or a.all:
        xs, best, table = round_to_stock(x); table.to_csv(out / 'stock_candidates.csv', index=False)
        build_evidence(xs)
        comparison_table(xs, x, labels=('Continuous optimum', 'Stock design')).to_csv(out / 'stock_vs_continuous.csv', index=False)
    if a.interface or a.all:
        for tag, (label, make_inputs) in CHASSIS_INTERFACES.items():
            cfg = make_inputs()
            g = np.asarray(evaluate(x, cfg, detail=False)['residuals'])
            worst = CONSTRAINT_NAMES[int(np.argmax(g))]
            print(f'\n{label}: reference optimum max residual {g.max():+.4f} ({worst}); '
                  f'{"feasible" if g.max() <= FEASIBILITY_TOL else "INFEASIBLE"}')
            xi, ri, _ = solve_optimization([('ref', x), ('S1', BASELINE_X)], inputs=cfg, require_all=False, verbose=False)
            comparison_table(xi, x, cfg, labels=('Reference optimum on this chassis', 'Re-optimized for this chassis')).to_csv(
                out / f'interface_{tag}.csv', index=False)
            print('Re-optimized:', dict(zip(VARIABLES, np.round(xi, 4))))
    if a.sensitivity or a.all:
        plan = make_plan()
        table = run_parameter_study(plan, x, out / 'sensitivity')
        stats = study_statistics(table); stats.to_csv(out / 'sensitivity' / 'statistics.csv', index=False)
        for name, fig in [('lhs_scatter', plot_study(table, None)), ('endpoint_effects', plot_endpoint_effects(stats))]:
            fig.savefig(out / 'sensitivity' / f'{name}.png', dpi=240, bbox_inches='tight'); plt.close(fig)
        print(f'Accepted scenarios: {int(table.accepted.sum())}/{len(table)}')
    print('\nSaved to', out.resolve())


def NAIM_SPRINT3_INPUTS():
    """Chassis Sprint 3 candidate: L = 900 mm, B = 429.639 mm, chassis top kept at 220 mm."""
    cfg = deepcopy(BASELINE_INPUTS)
    cfg['assumed_partner_values']['chassis'].update(length_available_m=0.900, frame_spacing_m=0.429639)
    return cfg


def NAIM_FINAL_INPUTS():
    """Chassis final individual report / README: L = 900 mm, B = 736.745 mm (preload and zero-preload states)."""
    cfg = deepcopy(BASELINE_INPUTS)
    cfg['assumed_partner_values']['chassis'].update(length_available_m=0.900, frame_spacing_m=0.736745)
    return cfg


def NAIM_STOCK_INPUTS():
    """Chassis stock-tube design for fabrication: L = 950.240 mm, B = 688.402 mm."""
    cfg = deepcopy(BASELINE_INPUTS)
    cfg['assumed_partner_values']['chassis'].update(length_available_m=0.950240, frame_spacing_m=0.688402)
    return cfg


# Chassis versions checked by --interface. The Sprint 3 track (429.6 mm) is kept for the
# record only; the current chassis is NAIM_FINAL (README and final individual report).
CHASSIS_INTERFACES = {
    'naim_sprint3': ('Chassis Sprint 3 (B = 429.6 mm, superseded)', NAIM_SPRINT3_INPUTS),
    'naim_final': ('Chassis final (B = 736.7 mm, L = 900 mm)', NAIM_FINAL_INPUTS),
    'naim_stock': ('Chassis stock tube (B = 688.4 mm, L = 950 mm)', NAIM_STOCK_INPUTS),
}


if __name__ == '__main__':
    main()
