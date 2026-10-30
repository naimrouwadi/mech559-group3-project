"""Standalone scissor-lifter calculation (Proposal Section 2.3, Eqs. 34-42).

Two single-stage scissor frames, one above each chassis rail. Each frame has
two crossed rectangular steel arms joined by a centre pin; one lower end is
pinned, the other rides on a roller pushed by a single-start Acme lead screw.
Centred payload, quasi-static lifting. All loads peak at the collapsed angle
theta_min, so every strength check is made there.
The saved design inputs below belong only to this calculation.
"""
from copy import deepcopy

import numpy as np
import pandas as pd


def column_capacity(A, k, length, C, S_y, E):
    """Euler-Johnson column capacity (Shigley Secs. 4-11 to 4-13), Eq. 39."""
    slenderness = length / k
    transition = np.sqrt(2 * np.pi**2 * C * E / S_y)
    if slenderness >= transition:
        return A * C * np.pi**2 * E / slenderness**2, 'Euler'
    return A * (S_y - (S_y * slenderness / (2 * np.pi))**2 / (C * E)), 'Johnson'


def scissor_loads(W_f, theta, L_arm):
    """Per-frame centred-load statics, Eq. 36 (Spackman, 1989)."""
    cot = 1 / np.tan(theta)
    F_scr = W_f * cot
    R_pin = W_f * np.sqrt(cot**2 + 0.25)
    N_arm = W_f * (1 + np.cos(theta)**2) / (2 * np.sin(theta))
    M_arm = W_f * L_arm * np.cos(theta) / 4
    return F_scr, R_pin, N_arm, M_arm


def torque_factors(p, d_m, mu, alpha):
    """Raising and lowering torque factors, rolling thrust bearing (Eq. 35)."""
    K_R = (p * np.cos(alpha) + np.pi * mu * d_m) / (np.pi * d_m * np.cos(alpha) - mu * p)
    K_L = (np.pi * mu * d_m - p * np.cos(alpha)) / (np.pi * d_m * np.cos(alpha) + mu * p)
    return K_R, K_L


def calculate(shared, design, interfaces):
    """Recalculate the lifter outputs and its twelve requirements from fresh inputs."""
    m_p = shared['payload_mass_kg']
    g = shared['gravity_m_s2']
    c_ins = shared['entry_gap_m']

    L = design['arm_length_m']
    b = design['arm_depth_m']
    t = design['arm_thickness_m']
    th_min = np.radians(design['collapsed_angle_deg'])
    d = design['screw_diameter_m']
    p = design['screw_pitch_m']
    w_scr = design['screw_speed_rad_s']

    n_f = design['frames']
    n_sh = design['pin_shear_planes']
    n_t = design['engaged_threads']
    dz_p = design['lift_off_height_m']
    t_pl = design['plate_stack_m']
    l_sup = design['support_spacing_min_m']
    e_L = design['drive_end_allowance_m']
    e_scr = design['screw_extra_length_m']
    d_pin = design['pin_diameter_m']
    e_min = design['min_ligament_m']
    m_pl = design['platform_mass_kg']
    m_hw = design['hardware_mass_kg']
    rho = design['steel_density_kg_m3']
    E = design['steel_modulus_Pa']
    Sy_arm = design['arm_yield_Pa']
    Sy_scr = design['screw_yield_Pa']
    Sy_pin = design['pin_yield_Pa']
    n_y = design['strength_factor']
    n_b = design['buckling_factor']
    alpha = np.radians(design['thread_half_angle_deg'])
    mu = design['thread_friction']
    mu_min = design['thread_friction_min']
    p_b = design['bearing_pressure_Pa']
    C_scr = design['screw_end_constant']
    eta_d = design['drive_efficiency']
    gamma = design['power_weight_kg_W']
    t_req = design['lift_time_required_s']

    C_arm = design['arm_end_constant']
    H_av = interfaces['chassis']['height_available_m']
    L_av = interfaces['chassis']['length_available_m']

    n_arm = 2 * n_f
    # Model domain stated with Table 22: 0 < theta_min < theta_max < pi/2, d > p > 0,
    # pi d_m cos(alpha) - mu p > 0. A trial design outside it is rejected.
    if min(L, b, t, d, p, w_scr, th_min, d_pin, E, rho) <= 0 or p >= d:
        raise ValueError('Lengths, speed and angle must be positive and the pitch smaller than the diameter.')
    if d_pin >= b:
        raise ValueError('The pin must be smaller than the arm depth.')
    if np.pi * (d - p / 2) * np.cos(alpha) - mu * p <= 0:
        raise ValueError('The raising-torque denominator pi d_m cos(alpha) - mu p must be positive.')

    # Geometry and mass, Eq. 34.
    H_up = H_av + c_ins + dz_p
    sin_max = (H_up - b - t_pl) / L
    if not 0 < sin_max < 1 or np.sin(th_min) >= sin_max:
        raise ValueError('The raised height must exceed the collapsed height and fit the arm length.')
    th_max = np.arcsin(sin_max)
    H_c = L * np.sin(th_min) + b + t_pl
    dh = H_up - H_c
    s = L * (np.cos(th_min) - np.cos(th_max))
    d_m, d_r = d - p / 2, d - p
    m_arm = rho * L * b * t
    m_scr = n_f * rho * np.pi * d_m**2 / 4 * (s + e_scr)
    m_l = n_arm * m_arm + m_scr + m_pl + m_hw

    # Loads at theta_min, Eq. 36.
    W = (m_p + m_pl + 0.5 * n_arm * m_arm) * g
    W_f = W / n_f
    F_scr, R_pin, N_arm, M_arm = scissor_loads(W_f, th_min, L)

    # Screw torque, power and energy, Eqs. 35 and 40.
    K_R, K_L = torque_factors(p, d_m, mu, alpha)
    T_R = F_scr * d_m * K_R / 2
    P_lift = n_f * T_R * w_scr / eta_d
    t_lift = 2 * np.pi * s / (p * w_scr)
    E_cyc = W * dh * np.pi * d_m * (K_R + K_L) / (p * eta_d)
    eta_scr = F_scr * p / (2 * np.pi * T_R)  # raising efficiency
    J = m_l + gamma * P_lift

    # Stresses and capacities, Eqs. 37-39.
    sigma_arm = N_arm / (t * (b - d_pin)) + 6 * M_arm * b / (t * (b**3 - d_pin**3))
    Pcr_arm, arm_regime = column_capacity(b * t, t / np.sqrt(12), L / 2, C_arm, Sy_arm, E)
    tau_pin = 4 * R_pin / (n_sh * np.pi * d_pin**2)
    sigma_ax = 4 * F_scr / (np.pi * d_r**2)
    tau_scr = 16 * T_R / (np.pi * d_r**3)
    sigma_scr = np.sqrt(sigma_ax**2 + 3 * tau_scr**2)
    Pcr_scr, scr_regime = column_capacity(np.pi * d_r**2 / 4, d_r / 4, s + e_scr, C_scr, Sy_scr, E)
    sigma_B = 2 * F_scr / (np.pi * d_m * n_t * p)

    # Twelve requirements, Eq. 42: [name, calculated, sense, limit, unit].
    rows = [
        ['Arm strength', sigma_arm / 1e6, '<=', Sy_arm / n_y / 1e6, 'MPa'],
        ['Arm buckling (n_b N_arm vs P_cr)', n_b * N_arm / 1e3, '<=', Pcr_arm / 1e3, 'kN'],
        ['Pin shear', tau_pin / 1e6, '<=', 0.577 * Sy_pin / n_y / 1e6, 'MPa'],
        ['Screw von Mises', sigma_scr / 1e6, '<=', Sy_scr / n_y / 1e6, 'MPa'],
        ['Screw buckling (n_b F_scr vs P_cr)', n_b * F_scr / 1e3, '<=', Pcr_scr / 1e3, 'kN'],
        ['Thread bearing', sigma_B / 1e6, '<=', p_b / 1e6, 'MPa'],
        ['Self-locking (p cos a vs pi mu_min d_m)', p * np.cos(alpha) * 1e3, '<=',
         np.pi * mu_min * d_m * 1e3, 'mm'],
        ['Lift time', t_lift, '<=', t_req, 's'],
        ['Collapsed height vs space', H_c * 1e3, '<=', H_av * 1e3, 'mm'],
        ['Collapsed length vs wheelbase', (L * np.cos(th_min) + e_L) * 1e3, '<=', L_av * 1e3, 'mm'],
        ['Raised support span', L * np.cos(th_max) * 1e3, '>=', l_sup * 1e3, 'mm'],
        ['Pin ligament (arm depth)', b * 1e3, '>=', (d_pin + 2 * e_min) * 1e3, 'mm'],
    ]
    checks = pd.DataFrame(rows, columns=['Check', 'Calculated', 'Required', 'Limit', 'Unit'])
    le = checks['Required'] == '<='
    checks['Utilization'] = np.where(le, checks['Calculated'] / checks['Limit'],
                                     checks['Limit'] / checks['Calculated'])
    passed = np.where(le, checks['Calculated'] <= checks['Limit'], checks['Calculated'] >= checks['Limit'])
    checks['Result'] = np.where(passed, 'Pass', 'Fail')
    # Residuals g_i of Eq. 42 in the same units as Table 24 (g <= 0 is feasible).
    checks.insert(5, 'Residual g', [
        sigma_arm / 1e6 - Sy_arm / n_y / 1e6, (n_b * N_arm - Pcr_arm) / 1e3,
        (tau_pin - 0.577 * Sy_pin / n_y) / 1e6, (sigma_scr - Sy_scr / n_y) / 1e6,
        (n_b * F_scr - Pcr_scr) / 1e3, (sigma_B - p_b) / 1e6,
        (p * np.cos(alpha) - np.pi * mu_min * d_m) * 1e3, t_lift - t_req, (H_c - H_av) * 1e3,
        (L * np.cos(th_min) + e_L - L_av) * 1e3, l_sup**2 + (H_up - b - t_pl)**2 - L**2,
        (d_pin + 2 * e_min - b) * 1e3])
    checks.insert(6, 'Residual unit', ['MPa', 'kN', 'MPa', 'MPa', 'kN', 'MPa', 'mm', 's', 'mm', 'mm',
                                       'm2', 'mm'])

    # Negative-null-form residuals, each normalized by its allowable (g <= 0 feasible).
    residuals = np.array([
        sigma_arm / (Sy_arm / n_y) - 1, n_b * N_arm / Pcr_arm - 1,
        tau_pin / (0.577 * Sy_pin / n_y) - 1, sigma_scr / (Sy_scr / n_y) - 1,
        n_b * F_scr / Pcr_scr - 1, sigma_B / p_b - 1,
        p * np.cos(alpha) / (np.pi * mu_min * d_m) - 1, t_lift / t_req - 1,
        H_c / H_av - 1, (L * np.cos(th_min) + e_L) / L_av - 1,
        (l_sup**2 + (H_up - b - t_pl)**2) / L**2 - 1, (d_pin + 2 * e_min) / b - 1])

    loads = pd.DataFrame([
        ['Lifted weight W', W, 'N'], ['Weight per frame W_f', W_f, 'N'],
        ['Screw force F_scr', F_scr, 'N'], ['Arm axial force N_arm', N_arm, 'N'],
        ['Arm moment M_arm', M_arm, 'N m'], ['Lower pin force R_pin', R_pin, 'N'],
        ['Raising torque factor K_R', K_R, '-'], ['Lowering torque factor K_L', K_L, '-'],
        ['Raising torque per screw T_R', T_R, 'N m'], ['Screw raising efficiency', eta_scr, '-'],
        ['Arm column regime', arm_regime, ''], ['Screw column regime', scr_regime, '']],
        columns=['Quantity', 'Value', 'Unit'])
    geometry = pd.DataFrame([
        ['Height available H_av', H_av * 1e3, 'mm'], ['Required raised height H_up', H_up * 1e3, 'mm'],
        ['Collapsed height H_c', H_c * 1e3, 'mm'], ['Platform rise dh', dh * 1e3, 'mm'],
        ['Collapsed angle', np.degrees(th_min), 'deg'], ['Raised angle', np.degrees(th_max), 'deg'],
        ['Nut stroke s', s * 1e3, 'mm'], ['Mean / root diameter', f'{d_m*1e3:.2f} / {d_r*1e3:.2f}', 'mm'],
        ['Raised lower-pin span L cos(theta_max)', L * np.cos(th_max) * 1e3, 'mm']],
        columns=['Quantity', 'Value', 'Unit'])
    masses = pd.DataFrame([
        ['Arms (x%d)' % n_arm, n_arm * m_arm], ['Lead screws (x%d)' % n_f, m_scr],
        ['Platform and base plates', m_pl], ['Pins, rollers, nuts, bearings', m_hw],
        ['Lifter mass m_l', m_l]], columns=['Part', 'Mass [kg]'])

    # Derived quantities quoted after Table 23 (informative, not extra free inputs).
    R_allow = n_sh * np.pi * d_pin**2 * (0.577 * Sy_pin / n_y) / 4
    th_pin = np.arctan(1 / np.sqrt((R_allow / W_f)**2 - 0.25))
    derived = pd.DataFrame([
        ['Allowable pin force R_allow', R_allow / 1e3, 'kN'],
        ['Smallest angle allowed by pin shear theta_pin', np.degrees(th_pin), 'deg'],
        ['Screw surface speed w_scr d_m / 2', w_scr * d_m / 2 * 60, 'm/min'],
        ['Nut length n_t p (allowance e_scr)', f'{n_t * p * 1e3:.0f} ({e_scr * 1e3:.0f})', 'mm'],
        ['Raise-lower time t_cyc = 2 t_lift', 2 * t_lift, 's']], columns=['Quantity', 'Value', 'Unit'])

    # Table 23 bounds on the seven design variables.
    bound_rows = []
    for key, short in zip(DESIGN_VARIABLES, SHORT_NAMES):
        lo, hi = DESIGN_BOUNDS[key]
        bound_rows.append([short, lo, design[key], hi, 'Pass' if lo <= design[key] <= hi else 'Fail'])
    bounds = pd.DataFrame(bound_rows, columns=['Variable', 'Lower', 'Value', 'Upper', 'Result'])

    metrics = {'objective_kg': float(J), 'lifter_mass_kg': float(m_l), 'peak_power_W': float(P_lift),
               'cycle_energy_J': float(E_cyc), 'lift_time_s': float(t_lift),
               'screw_force_N': float(F_scr), 'max_utilization': float(checks['Utilization'].max()),
               'requirements_passed': int(passed.sum()), 'requirements_total': len(passed),
               'bounds_passed': int((bounds['Result'] == 'Pass').sum())}
    outputs = {'structural_mass_kg': float(m_l), 'lowered_height_m': float(H_c),
               'raised_height_m': float(H_up), 'arm_length_m': L, 'arm_depth_m': b,
               'plate_thickness_m': t_pl, 'peak_lift_power_W': float(P_lift),
               'cycle_energy_J': float(E_cyc), 'cycle_time_s': float(2 * t_lift)}
    return {'outputs': outputs, 'metrics': metrics, 'residuals': residuals,
            'tables': {'requirements': checks, 'loads': loads, 'geometry': geometry, 'masses': masses,
                       'derived': derived, 'bounds': bounds},
            'internals': {'W': W, 'W_f': W_f, 'theta_min': th_min, 'theta_max': th_max, 's': s,
                          'dh': dh, 'd_m': d_m, 'd_r': d_r, 'K_R': K_R, 'K_L': K_L,
                          'F_scr': F_scr, 'R_pin': R_pin, 'N_arm': N_arm, 'M_arm': M_arm,
                          'T_R': T_R, 'm_arms': n_arm * m_arm, 'm_scr': m_scr, 'R_allow': R_allow,
                          'theta_pin': th_pin, 'surface_speed_m_min': w_scr * d_m / 2 * 60,
                          'sigma_arm': sigma_arm, 'Pcr_arm': Pcr_arm, 'tau_pin': tau_pin,
                          'sigma_scr': sigma_scr, 'Pcr_scr': Pcr_scr, 'sigma_B': sigma_B}}


# Saved lifter inputs (Proposal Tables 22 and 23). Independent of any other uploaded files.
# The shared block matches the chassis file.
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
        # Seven design variables, x = [L_arm, b_arm, t_arm, theta_min, d, p, w_scr]; Table 23 baseline.
        'arm_length_m': 0.75,
        'arm_depth_m': 0.05,
        'arm_thickness_m': 0.02,
        'collapsed_angle_deg': 6.0,
        'screw_diameter_m': 0.032,
        'screw_pitch_m': 0.006,
        'screw_speed_rad_s': 3.0,
        # Fixed parameters, Table 22.
        'frames': 2,                    # n_f (n_arm = 2 n_f = 4)
        'pin_shear_planes': 2,          # n_sh
        'engaged_threads': 18,          # n_t
        'thread_half_angle_deg': 14.5,  # Acme
        'thread_friction': 0.15,        # mu, assumed nominal
        'thread_friction_min': 0.10,    # mu_min, assumed minimum
        'bearing_pressure_Pa': 11e6,    # p_b, steel/bronze, low-speed baseline
        'arm_yield_Pa': 390e6,          # S_y,arm, cold-drawn steel baseline
        'screw_yield_Pa': 530e6,        # S_y,scr
        'pin_yield_Pa': 530e6,          # S_y,pin
        'steel_density_kg_m3': 7850.0,
        'steel_modulus_Pa': 207e9,
        'strength_factor': 1.5,         # n_y
        'buckling_factor': 2.0,         # n_b
        'screw_end_constant': 1.2,      # C_scr, fixed-pinned
        'arm_end_constant': 1.0,        # C_arm, pinned half-column of length L_arm/2
        'pin_diameter_m': 0.02,
        'min_ligament_m': 0.01,
        'plate_stack_m': 0.02,          # t_pl
        'platform_mass_kg': 15.0,       # m_pl, preliminary estimate
        'hardware_mass_kg': 8.0,        # m_hw, preliminary estimate
        'screw_extra_length_m': 0.15,   # e_scr
        'drive_end_allowance_m': 0.15,  # e_L
        'support_spacing_min_m': 0.6,   # l_sup, project geometry requirement
        'lift_off_height_m': 0.03,      # Delta z_p
        'drive_efficiency': 0.75,       # eta_d, assumed
        'power_weight_kg_W': 0.010,     # gamma, assumed inverse specific power
        'lift_time_required_s': 4.0},   # t_req,lift
    'assumed_partner_values': {
        # Shared packaging inputs, Table 22: H_av = H_p - c_g0 - h - c_ins = 0.400 - 0.120 - 0.100 - 0.020.
        'chassis': {'height_available_m': 0.16,
                    'length_available_m': 1.05}}}

DESIGN_VARIABLES = ['arm_length_m', 'arm_depth_m', 'arm_thickness_m', 'collapsed_angle_deg',
                    'screw_diameter_m', 'screw_pitch_m', 'screw_speed_rad_s']
SHORT_NAMES = ['L_arm', 'b_arm', 't_arm', 'theta_min', 'd', 'p', 'w_scr']

# Table 23 bounds.
DESIGN_BOUNDS = {'arm_length_m': (0.50, 1.00), 'arm_depth_m': (0.040, 0.100),
                 'arm_thickness_m': (0.006, 0.030), 'collapsed_angle_deg': (2.0, 15.0),
                 'screw_diameter_m': (0.020, 0.050), 'screw_pitch_m': (0.002, 0.010),
                 'screw_speed_rad_s': (0.5, 20.0)}


"""Independent checks, local monotonicity and sensitivity; no FEA."""


def frame_free_body(W_f, theta, L):
    """Solve one scissor frame as two rigid arms with a 6x6 linear system.

    Arm 1 runs from the fixed lower pin A to the upper roller; arm 2 runs from the
    lower roller B to the upper pin. The platform puts W_f/2 on each upper end.
    Unknowns: A_x, A_y (lower pin), E_x, E_y (centre-pin force on arm 1),
    B_y (roller), F (horizontal screw force on arm 2). Arm 2 feels -E at the centre pin.
    """
    c, s = np.cos(theta), np.sin(theta)
    P = W_f / 2
    Ex_, Ey_ = L * c / 2, L * s / 2            # centre pin position
    # Rows: arm 1 Fx, Fy, moment about A; arm 2 Fx, Fy, moment about B.
    M = np.array([
        [1, 0, 1, 0, 0, 0],
        [0, 1, 0, 1, 0, 0],
        [0, 0, -Ey_, Ex_, 0, 0],
        [0, 0, -1, 0, 0, 1],
        [0, 0, 0, -1, 1, 0],
        [0, 0, Ey_, Ex_, 0, 0]], dtype=float)
    rhs = np.array([0, P, P * L * c, 0, P, -P * L * c])
    Ax, Ay, Ex, Ey, By, F = np.linalg.solve(M, rhs)
    # Lower half of arm 1, cut at the centre pin: force from A acts at r = -(L/2)(c, s).
    N1 = abs(np.dot([Ax, Ay], [c, s]))
    M1 = abs((-L / 2 * c) * Ay - (-L / 2 * s) * Ax)
    # Lower half of arm 2 (axis from B to the upper pin): force (F, B_y) acts at r = (L/2)(c, -s).
    N2 = abs(np.dot([F, By], [-c, s]))
    M2 = abs((L / 2 * c) * By - (-L / 2 * s) * F)
    return {'F_scr': abs(F), 'R_pin': np.hypot(Ax, Ay),
            'N_arm': max(N1, N2), 'M_arm': max(M1, M2)}


def simple_checks(config, result):
    design = config['lifter']
    i = result['internals']
    rows = []

    # 1. Eq. 36 against an independent free-body solve of one frame.
    fbd = frame_free_body(i['W_f'], i['theta_min'], design['arm_length_m'])
    for key, label, unit in [('F_scr', 'Screw force', 'N'), ('R_pin', 'Lower pin force', 'N'),
                             ('N_arm', 'Arm axial force', 'N'), ('M_arm', 'Arm moment', 'N m')]:
        np.testing.assert_allclose(fbd[key], i[key], rtol=1e-9)
        rows.append([label, i[key], fbd[key], unit])
    statics = pd.DataFrame(rows, columns=['Quantity', 'Eq. 36 formula', 'Free-body solve', 'Unit'])

    # 2. Virtual work: n_f F_scr ds = W dh for a small change in angle.
    L, n_f, th = design['arm_length_m'], design['frames'], i['theta_min']
    dth = 1e-6
    ds = L * (np.cos(th - dth) - np.cos(th + dth))
    dhh = L * (np.sin(th + dth) - np.sin(th - dth))
    vw_error = abs(n_f * i['F_scr'] * ds - i['W'] * dhh) / (i['W'] * dhh)
    assert vw_error < 1e-8

    # 3. Cycle energy: closed form against numerical integration over the stroke.
    th_grid = np.linspace(i['theta_min'], i['theta_max'], 20001)
    F_grid = n_f * (i['W_f'] / np.tan(th_grid))
    s_grid = L * np.cos(th_grid)
    work = np.trapezoid(F_grid, -s_grid)  # nut travel decreases s
    p = design['screw_pitch_m']
    E_num = work * np.pi * i['d_m'] * (i['K_R'] + i['K_L']) / (p * design['drive_efficiency'])
    E_err = abs(E_num - result['metrics']['cycle_energy_J']) / result['metrics']['cycle_energy_J']
    assert E_err < 1e-6

    # 4. Self-locking: K_L > 0 exactly when p cos(alpha) < pi mu d_m.
    alpha = np.radians(design['thread_half_angle_deg'])
    for mu_test in [0.05, 0.08, 0.10, 0.15, 0.2]:
        from_inequality = p * np.cos(alpha) < np.pi * mu_test * i['d_m']
        from_factor = torque_factors(p, i['d_m'], mu_test, alpha)[1] > 0
        assert from_inequality == from_factor

    # 5. Euler and Johnson capacities meet at the transition slenderness.
    E, Sy = design['steel_modulus_Pa'], design['arm_yield_Pa']
    k, A = 0.01, 1e-3
    trans = np.sqrt(2 * np.pi**2 * E / Sy)
    euler = A * np.pi**2 * E / trans**2
    johnson = A * (Sy - (Sy * trans / (2 * np.pi))**2 / E)
    np.testing.assert_allclose(euler, johnson, rtol=1e-12)

    other = pd.DataFrame([
        ['Virtual work n_f F ds = W dh', vw_error, 1e-8],
        ['Cycle energy, formula vs integration', E_err, 1e-6],
        ['Self-locking: inequality matches K_L > 0', 0.0, 0.0],
        ['Euler = Johnson at transition slenderness', abs(euler - johnson) / euler, 1e-12]],
        columns=['Check', 'Relative error', 'Tolerance'])
    other['Result'] = 'Pass'

    # 6. Reproduce the baseline numbers printed under Table 23 and in Table 24 of the proposal.
    m = result['metrics']
    calc = {**{k: i[k] for k in ['W_f', 'F_scr', 'N_arm', 'R_pin', 'M_arm', 'K_R', 'K_L', 'T_R',
                                 'm_arms', 'm_scr', 'R_allow', 'surface_speed_m_min',
                                 'sigma_arm', 'Pcr_arm', 'tau_pin', 'sigma_scr', 'Pcr_scr', 'sigma_B']},
            'd_m': i['d_m'], 'd_r': i['d_r'], 'theta_max': np.degrees(i['theta_max']),
            'theta_pin': np.degrees(i['theta_pin']), 's': i['s'],
            'H_c': result['outputs']['lowered_height_m'], 'H_up': result['outputs']['raised_height_m'],
            'm_l': m['lifter_mass_kg'], 'P_lift': m['peak_power_W'], 't_lift': m['lift_time_s'],
            'E_cyc': m['cycle_energy_J'], 'J': m['objective_kg']}
    rows = []
    for key, (label, printed, unit, scale) in PROPOSAL_VALUES.items():
        value = calc[key] * scale
        rows.append([label, printed, value, unit, abs(value - printed) / abs(printed)])
    proposal = pd.DataFrame(rows, columns=['Quantity', 'Proposal', 'This file', 'Unit', 'Relative difference'])
    proposal['Result'] = np.where(proposal['Relative difference'] < 2e-3, 'Pass', 'Fail')
    return {'statics': statics, 'other': other, 'proposal': proposal}


# Baseline values printed in the proposal (text after Table 23, and Table 24): label, value, unit, scale.
PROPOSAL_VALUES = {
    'd_m': ('Mean diameter d_m', 29.0, 'mm', 1e3), 'd_r': ('Root diameter d_r', 26.0, 'mm', 1e3),
    'theta_max': ('Raised angle theta_max', 10.758, 'deg', 1.0),
    'H_c': ('Collapsed height H_c', 0.148396, 'm', 1.0), 'H_up': ('Raised height H_up', 0.21, 'm', 1.0),
    's': ('Nut stroke s', 9.07394, 'mm', 1e3),
    'm_arms': ('Arm mass (4 arms)', 23.550, 'kg', 1.0), 'm_scr': ('Screw mass (2 screws)', 1.64962, 'kg', 1.0),
    'm_l': ('Lifter mass m_l', 48.19962, 'kg', 1.0),
    'W_f': ('Weight per frame W_f', 2.5838, 'kN', 1e-3), 'F_scr': ('Screw force F_scr', 24.5835, 'kN', 1e-3),
    'N_arm': ('Arm axial force N_arm', 24.5839, 'kN', 1e-3), 'R_pin': ('Pin force R_pin', 24.6174, 'kN', 1e-3),
    'M_arm': ('Arm moment M_arm', 481.81, 'N m', 1.0),
    'K_R': ('Raising factor K_R', 0.22307, '-', 1.0), 'K_L': ('Lowering factor K_L', 0.08818, '-', 1.0),
    'T_R': ('Raising torque T_R', 79.52, 'N m', 1.0), 'P_lift': ('Peak lift power P_lift', 0.63612, 'kW', 1e-3),
    't_lift': ('Lift time t_lift', 3.16740, 's', 1.0), 'E_cyc': ('Cycle energy E_cyc', 2.00604, 'kJ', 1e-3),
    'J': ('Objective J_lift', 54.56084, 'kg', 1.0),
    'R_allow': ('Allowable pin force R_allow', 128.10, 'kN', 1e-3),
    'theta_pin': ('Pin-shear angle theta_pin', 1.156, 'deg', 1.0),
    'surface_speed_m_min': ('Screw surface speed', 2.61, 'm/min', 1.0),
    'sigma_arm': ('Arm stress (Table 24)', 102.744, 'MPa', 1e-6),
    'Pcr_arm': ('Arm capacity (Table 24)', 311.480, 'kN', 1e-3),
    'tau_pin': ('Pin shear (Table 24)', 39.180, 'MPa', 1e-6),
    'sigma_scr': ('Screw equivalent stress (Table 24)', 61.128, 'MPa', 1e-6),
    'Pcr_scr': ('Screw capacity (Table 24)', 272.284, 'kN', 1e-3),
    'sigma_B': ('Thread bearing (Table 24)', 4.997, 'MPa', 1e-6),
}


def local_monotonicity(config, interfaces):
    """Vary the seven lifter design variables only; hold everything else fixed.

    Report +, - or blank only when forward/backward/central signs agree at all
    four step sizes, as in the chassis file.
    """
    base_run = calculate(config['shared'], config['lifter'], interfaces)
    base = np.concatenate([[base_run['metrics']['objective_kg']], base_run['residuals']])

    def signs(v):
        return np.where(abs(v) < 1e-10, 0, np.sign(v)).astype(int)
    reference = None
    try:
        for step in [1e-2, 1e-3, 1e-4, 1e-5]:
            forward, backward = [], []
            for name in DESIGN_VARIABLES:
                plus, minus = deepcopy(config['lifter']), deepcopy(config['lifter'])
                plus[name] *= 1 + step
                minus[name] *= 1 - step
                rp = calculate(config['shared'], plus, interfaces)
                rm = calculate(config['shared'], minus, interfaces)
                f = np.concatenate([[rp['metrics']['objective_kg']], rp['residuals']])
                b = np.concatenate([[rm['metrics']['objective_kg']], rm['residuals']])
                forward.append((f - base) / step)
                backward.append((base - b) / step)
            f, b = np.array(forward).T, np.array(backward).T
            central = signs((f + b) / 2)
            if reference is None:
                reference = central
            if not all(np.array_equal(s, reference) for s in [central, signs(f), signs(b)]):
                return None, 'Signs change with perturbation direction or size; no single table is claimed.'
    except (ValueError, AssertionError) as exc:
        return None, f'Perturbations leave the model domain: {exc}'
    table = pd.DataFrame(np.where(reference > 0, '+', np.where(reference < 0, '-', '')),
                         index=['J'] + [f'g{i}' for i in range(1, 13)], columns=SHORT_NAMES)
    table.index.name = 'Response'
    return table, 'Verified at relative steps 0.01, 0.001, 0.0001 and 0.00001.'


# Inputs that are uncertain or set by other people, used in the sensitivity study.
SENSITIVITY_PARAMETERS = [
    ('shared', 'payload_mass_kg', 'Payload mass'),
    ('lifter', 'thread_friction', 'Thread friction mu'),
    ('lifter', 'thread_friction_min', 'Minimum friction mu_min'),
    ('lifter', 'drive_efficiency', 'Drive efficiency eta_d'),
    ('lifter', 'arm_yield_Pa', 'Arm yield strength'),
    ('lifter', 'bearing_pressure_Pa', 'Allowable bearing pressure'),
    ('lifter', 'lift_off_height_m', 'Pallet lift-off height'),
    ('lifter', 'platform_mass_kg', 'Platform mass'),
    ('lifter', 'hardware_mass_kg', 'Hardware mass'),
    ('lifter', 'power_weight_kg_W', 'Power weight gamma'),
    ('chassis', 'height_available_m', 'Height available H_av'),
    ('chassis', 'length_available_m', 'Length available L_av'),
]


def _run_with(config, interfaces, group, key, factor):
    cfg, itf = deepcopy(config), deepcopy(interfaces)
    if group == 'chassis':
        itf['chassis'][key] *= factor
    else:
        cfg[group][key] *= factor
    return calculate(cfg['shared'], cfg['lifter'], itf)


def sensitivity(config, interfaces, step=1e-4, swing=0.10):
    """Normalized sensitivities and a +/-10 % one-at-a-time sweep.

    Elasticity = (dy/y)/(dx/x), by central differences: a value of 2 means a 1 %
    change in the input moves the output by about 2 %. Constraint utilizations
    (demand/allowable) are used so every output is positive.
    """
    base = calculate(config['shared'], config['lifter'], interfaces)
    util_names = list(base['tables']['requirements']['Check'])

    def outputs(r):
        m = r['metrics']
        return np.concatenate([[m['objective_kg'], m['lifter_mass_kg'], m['peak_power_W'], m['cycle_energy_J']],
                               r['tables']['requirements']['Utilization'].to_numpy()])
    names = ['J', 'm_l', 'P_lift', 'E_cyc'] + [f'g{i}' for i in range(1, 13)]
    y0 = outputs(base)

    inputs = [('lifter', k, s) for k, s in zip(DESIGN_VARIABLES, SHORT_NAMES)] + SENSITIVITY_PARAMETERS
    rows = []
    for group, key, label in inputs:
        up = outputs(_run_with(config, interfaces, group, key, 1 + step))
        dn = outputs(_run_with(config, interfaces, group, key, 1 - step))
        rows.append((up - dn) / (2 * step) / y0)

    # Pitch again, but with screw speed reset so the lift time stays at its saved value
    # (w_scr * p held constant). This is the coupled direction behind Table 4 of the proposal.
    def pitch_on_lift_time(factor):
        cfg = deepcopy(config)
        cfg['lifter']['screw_pitch_m'] *= factor
        cfg['lifter']['screw_speed_rad_s'] /= factor
        return outputs(calculate(cfg['shared'], cfg['lifter'], interfaces))
    rows.append((pitch_on_lift_time(1 + step) - pitch_on_lift_time(1 - step)) / (2 * step) / y0)
    labels = [lab for _, _, lab in inputs] + ['p, w_scr reset to keep lift time']
    elasticity = pd.DataFrame(rows, index=labels, columns=names)
    elasticity.index.name = 'Input'

    # +/-10 % sweep on the uncertain parameters: objective and the most loaded check.
    sweep = []
    base_util = base['tables']['requirements']['Utilization'].to_numpy()
    for group, key, label in SENSITIVITY_PARAMETERS:
        row = [label]
        worst_new = []
        for factor in [1 - swing, 1 + swing]:
            try:
                r = _run_with(config, interfaces, group, key, factor)
                row.append(r['metrics']['objective_kg'])
                util = r['tables']['requirements']['Utilization'].to_numpy()
                row.append(util.max())
                worst_new.append(util_names[int(util.argmax())])
            except ValueError:
                row += [np.nan, np.nan]
                worst_new.append('outside model')
        row.append(max(abs(row[1] - y0[0]), abs(row[3] - y0[0])))
        row.append(' / '.join(dict.fromkeys(worst_new)))
        sweep.append(row)
    tornado = pd.DataFrame(sweep, columns=['Input', 'J at -10% [kg]', 'Max util. at -10%',
                                           'J at +10% [kg]', 'Max util. at +10%',
                                           'Largest J change [kg]', 'Most loaded check'])
    tornado = tornado.sort_values('Largest J change [kg]', ascending=False).reset_index(drop=True)

    # How far each uncertain input can move before some check fails (bisection on factor).
    margins = []
    for group, key, label in SENSITIVITY_PARAMETERS:
        source = interfaces['chassis'] if group == 'chassis' else config[group]
        value = source[key]
        scale, unit = ((1e3, 'mm') if key.endswith('_m') else (1e-6, 'MPa') if key.endswith('_Pa')
                       else (1.0, 'kg') if key.endswith('_kg') else (1.0, ''))
        for direction in [+1, -1]:
            reach = 3.0 if direction > 0 else 0.95   # search up to +300 % or -95 %
            lo, hi = 1.0, 1.0 + direction * reach
            def ok(fac):
                try:
                    r = _run_with(config, interfaces, group, key, fac)
                    return bool((r['tables']['requirements']['Result'] == 'Pass').all())
                except ValueError:
                    return False
            if ok(hi):
                margins.append([label, '+' if direction > 0 else '-', f'> {reach * 100:.0f} %', '', ''])
                continue
            for _ in range(60):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if ok(mid) else (lo, mid)
            try:
                r = _run_with(config, interfaces, group, key, hi)
                failing = ', '.join(r['tables']['requirements'].loc[
                    r['tables']['requirements']['Result'] == 'Fail', 'Check'])
            except ValueError as exc:
                failing = 'model domain: ' + str(exc).split('.')[0]
            absolute = f'{abs(lo - 1) * value * scale:.4g} {unit}'.strip()
            margins.append([label, '+' if direction > 0 else '-', f'{abs(lo - 1) * 100:.1f} %',
                            absolute, failing])
    margin_table = pd.DataFrame(margins, columns=['Input', 'Direction', 'Change before first failure',
                                                  'Same, absolute', 'First check to fail'])
    return {'elasticity': elasticity, 'tornado': tornado, 'margins': margin_table}


def calculate_saved_design():
    """Calculate this file's saved design using its fixed input assumptions."""
    config = deepcopy(BASELINE_INPUTS)
    interfaces = config['assumed_partner_values']
    result = calculate(config['shared'], config['lifter'], interfaces)
    checks = simple_checks(config, result)
    trends, note = local_monotonicity(config, interfaces)
    sens = sensitivity(config, interfaces)
    return result, checks, trends, note, sens


def report_saved_design():
    """Return a text report; running this file prints it without editing other files."""
    from datetime import datetime, timezone
    import json

    result, checks, trends, note, sens = calculate_saved_design()
    m = result['metrics']
    lines = ['MECH559 GROUP 3 - LIFTER RESULTS', '',
             'Generated: ' + datetime.now(timezone.utc).isoformat(), '',
             'Standalone scissor-lifter calculation using the saved input assumptions.',
             'Inputs are Proposal Tables 22 and 23; H_av and L_av are fixed chassis assumptions.',
             'This report contains no calculations from uploaded partner files.', '',
             f"Objective J = m_l + gamma P:  {m['objective_kg']:.6f} kg",
             f"Lifter mass m_l:              {m['lifter_mass_kg']:.6f} kg",
             f"Peak lift power:              {m['peak_power_W']:.3f} W",
             f"Energy per raise-lower cycle: {m['cycle_energy_J']:.3f} J",
             f"Lift time:                    {m['lift_time_s']:.3f} s",
             f"Screw force per frame:        {m['screw_force_N']:.3f} N",
             f"Highest utilization:          {m['max_utilization']:.3f}",
             f"Lifter requirements:          {m['requirements_passed']}/{m['requirements_total']} pass",
             f"Variable bounds (Table 23):   {m['bounds_passed']}/7 pass", '',
             'Calculation checks: passed (free-body statics, virtual work, energy integral,',
             'self-locking test and Euler-Johnson continuity).',
             f"Proposal baseline values reproduced: {(checks['proposal']['Result'] == 'Pass').sum()}"
             f"/{len(checks['proposal'])} within 0.2 %.",
             'Scope: centred payload, quasi-static lifting, all loads at theta_min.',
             'These are design checks, not optimization results.']

    def table(title, frame, index=False):
        lines.extend(['', title, '-' * len(title),
                      frame.to_string(index=index, float_format=lambda v: f'{v:.6g}')])

    t = result['tables']
    req = t['requirements'].copy()
    req.insert(0, 'g', [f'g{i}' for i in range(1, len(req) + 1)])
    table('Lifter requirements, Eq. 42 (residual units as in Table 24; utilization = demand / allowable)', req)
    table('Design variables against Table 23 bounds', t['bounds'])
    table('Geometry', t['geometry'])
    table('Loads at the collapsed angle', t['loads'])
    table('Mass breakdown', t['masses'])
    table('Derived quantities', t['derived'])

    naim = {'structural_mass_kg': 48.19962249245495, 'lowered_height_m': 0.1483963474507401,
            'raised_height_m': 0.21, 'arm_length_m': 0.75, 'arm_depth_m': 0.05, 'plate_thickness_m': 0.02}
    out = result['outputs']
    table('Values for the chassis file vs. its current assumptions', pd.DataFrame(
        [[k, out[k], naim[k]] for k in naim], columns=['Interface value', 'This file', 'Chassis assumes']))
    table('Values for the powertrain file', pd.DataFrame(
        [['structural_mass_kg', out['structural_mass_kg'], 'kg'],
         ['peak_lift_power_W', out['peak_lift_power_W'], 'W'],
         ['cycle_energy_J', out['cycle_energy_J'], 'J'],
         ['cycle_time_s', out['cycle_time_s'], 's']], columns=['Interface value', 'This file', 'Unit']))

    lines += ['', 'Local monotonicity', '------------------', note,
              '+ = increases, - = decreases, blank = unchanged.',
              'Signs describe J and the normalized g residuals (g <= 0 is feasible).',
              'Only the seven lifter variables vary. Signs are local.']
    if trends is not None:
        lines.append(trends.to_string())

    lines += ['', 'Sensitivity analysis', '--------------------',
              'Elasticity = % change in output per 1 % change in input (central differences).',
              'Outputs: J, m_l, peak power, cycle energy, and the utilization of each check g1-g12.']
    lines.append(sens['elasticity'].to_string(float_format=lambda v: f'{v:7.3f}'))
    table('One-at-a-time +/-10 % sweep on uncertain inputs (sorted by effect on J)', sens['tornado'])
    table('How far each uncertain input can move before a check fails', sens['margins'])

    table('Baseline values printed in the proposal vs. this file', checks['proposal'])
    table('Eq. 36 against a free-body solve of one frame', checks['statics'])
    table('Other calculation checks', checks['other'])
    lines += ['', 'Saved input assumptions', json.dumps(BASELINE_INPUTS, indent=2)]
    return '\n'.join(line.rstrip() for line in '\n'.join(lines).splitlines()) + '\n'


if __name__ == "__main__":
    print(report_saved_design(), end="")
