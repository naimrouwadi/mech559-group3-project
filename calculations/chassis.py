"""Naim's six-member analytical chassis model.

The arithmetic is carried over from the verified Sprint 2 notebook. Inputs are
supplied by the coordinator, so no shared baseline values are hidden here.
Four corner supports, vertical loads, no welding or wheel-spring analysis.
"""
import numpy as np
import pandas as pd
from numpy.polynomial import Polynomial

def beam(span, loads, q_weight, E, I):
    """Simply supported beam: return peak moment, shear, sag, reactions and balance errors.
Loads are (position_m, force_N); uniform load is q_weight_N_m.
Uses equilibrium and twice-integrated bending equations, with no mesh."""
    q = abs(q_weight)
    RA = q * span / 2 + sum((P * (span - a) / span for a, P in loads))
    RB = q * span + sum((P for a, P in loads)) - RA
    C1 = -(RA * span ** 3 / 6 - q * span ** 4 / 24 - sum((P * (span - a) ** 3 / 6 for a, P in loads))) / span
    breaks = sorted(set([0.0, span] + [a for a, P in loads if 0 < a < span]))
    x = Polynomial([0.0, 1.0])
    M_max, V_max, delta_max = (0.0, 0.0, 0.0)
    for left, right in zip(breaks[:-1], breaks[1:]):
        active = [(a, P) for a, P in loads if a <= left]
        M = RA * x - q * x ** 2 / 2
        v = RA * x ** 3 / 6 - q * x ** 4 / 24 + C1 * x
        for a, P in active:
            M -= P * (x - a)
            v -= P * (x - a) ** 3 / 6
        v /= E * I
        m_points, v_points = ([left, right], [left, right])
        for root in M.deriv().roots():
            if abs(root.imag) < 1e-09 and left < root.real < right:
                m_points.append(root.real)
        for root in v.deriv().roots():
            if abs(root.imag) < 1e-09 and left < root.real < right:
                v_points.append(root.real)
        M_max = max(M_max, np.max(abs(M(m_points))))
        V_max = max(V_max, np.max(abs(M.deriv()([left, right]))))
        delta_max = max(delta_max, np.max(abs(v(v_points))))
    force_error = abs(RA + RB - q * span - sum((P for a, P in loads)))
    moment_error = abs(RB * span - q * span ** 2 / 2 - sum((P * a for a, P in loads)))
    return (M_max, V_max, delta_max, RA, RB, force_error, moment_error)


def calculate(shared, design, interfaces):
    """Recalculate all 54 member cases and twelve requirements from fresh inputs."""
    m_p = shared['payload_mass_kg']
    g = shared['gravity_m_s2']
    c_g0 = shared['ground_clearance_m']
    H_p = shared['pallet_underside_m']
    c_ins = shared['entry_gap_m']
    z_p = shared['payload_cg_height_m']
    m_u = shared['wheel_mass_kg']
    z_u = shared['wheel_cg_height_m']
    w = design['tube_width_m']
    h = design['tube_height_m']
    t = design['wall_thickness_m']
    L = design['wheelbase_m']
    B = design['track_width_m']
    rho = design['density_kg_m3']
    E = design['young_modulus_Pa']
    S_y = design['effective_yield_Pa']
    n_y = design['strength_factor']
    m_a = design['bracket_mass_kg']
    ex_max = design['payload_offset_x_m']
    ey_max = design['payload_offset_y_m']
    delta_limit = design['deflection_limit_m']
    clearance_min = design['minimum_ground_gap_m']
    inside_min = design['minimum_inside_m']
    A_support = design['corner_mount_area_m2']
    z_b = design['battery_cg_height_m']
    z_o = design['equipment_cg_height_m']
    n_stability = design['stability_factor']
    price_per_kg = design['tube_price_USD_kg']
    material_use = design['material_use_fraction']
    cost_limit = design['cost_limit_USD']
    m_b = interfaces['powertrain']['battery_mass_kg']
    m_o = interfaces['powertrain']['equipment_mass_kg']
    a_brake = interfaces['powertrain']['braking_accel_m_s2']
    a_turn = interfaces['powertrain']['turning_accel_m_s2']
    m_l = interfaces['lifter']['structural_mass_kg']
    H_c = interfaces['lifter']['lowered_height_m']
    H_up = interfaces['lifter']['raised_height_m']
    L_arm = interfaces['lifter']['arm_length_m']
    b_arm = interfaces['lifter']['arm_depth_m']
    t_pl = interfaces['lifter']['plate_thickness_m']

    n_c = 4  # Fixed topology: two rails, four crossbars.
    if min(w, h, t, L, B, E, rho, A_support) <= 0 or 2*t >= min(w,h):
        raise ValueError('Tube dimensions, material values and support area must be positive; 2t < min(w,h).')
    if not 0 < material_use <= 1 or min(n_y,n_stability) < 1:
        raise ValueError('Material-use fraction must lie in (0,1]; safety factors must be at least one.')
    rise = H_up-b_arm-t_pl
    if not 0 < rise < L_arm or H_c > H_up:
        raise ValueError('Invalid lifter height or mounting geometry.')
    span = np.sqrt(L_arm**2-rise**2)
    if span > L or ex_max > span/2 or ey_max > B/2:
        raise ValueError('The lifter mounts and payload offsets must fit the chassis support rectangle.')
    A = w * h - (w - 2 * t) * (h - 2 * t)

    I = (w * h ** 3 - (w - 2 * t) * (h - 2 * t) ** 3) / 12

    Q = (w * h ** 2 - (w - 2 * t) * (h - 2 * t) ** 2) / 8

    L_total = 2 * L + n_c * B

    m_f = rho * A * L_total + m_a

    F_total = (m_p + m_b + m_l + m_o + m_f) * g

    q_weight = rho * A * g

    sigma_allow = S_y / n_y

    mount_span = np.sqrt(L_arm ** 2 - (H_up - b_arm - t_pl) ** 2)

    mount_x = [(L - mount_span) / 2, (L + mount_span) / 2]

    crossbar_x = [0.0, L / 3, 2 * L / 3, L]

    member_names = ['Left rail', 'Right rail', 'Rear crossbar', 'Middle crossbar 1', 'Middle crossbar 2', 'Front crossbar']

    def lifter_loads(ex, ey):
        if abs(ex) > mount_span / 2 or abs(ey) > B / 2:
            raise ValueError('The payload CG must be inside the assumed lifter support rectangle.')
        loads = []
        for i, x in zip([-1, 1], mount_x):
            for j, y in [(-1, -B / 2), (1, B / 2)]:
                force = m_p * g * (0.5 + i * ex / mount_span) * (0.5 + j * ey / B) + m_l * g / 4
                loads.append((x, y, force))
        return loads

    positions = [(ex, ey) for ex in [-ex_max, 0.0, ex_max] for ey in [-ey_max, 0.0, ey_max]]

    case_loads = []

    for case, (ex, ey) in enumerate(positions, start=1):
        forces = [P for x, y, P in lifter_loads(ex, ey)]
        case_loads.append([case, ex * 1000, ey * 1000] + forces)

    def stress_columns(table):
        table = table.copy()
        table['Bending'] = table['M'] * h / (2 * I)
        table['Shear'] = table['V'] * Q / (I * 2 * t)
        table['Stress bound'] = np.sqrt(table['Bending'] ** 2 + 3 * table['Shear'] ** 2)
        return table

    def simple_beam(span, loads):
        return beam(span, loads, q_weight, E, I)

    def individual_members(ex, ey):
        rows, bar_reactions = ([], [])
        for number, name in enumerate(member_names[2:]):
            loads = [(B / 2, (m_b + m_o) * g / 2)] if number in [1, 2] else []
            result = simple_beam(B, loads)
            rows.append([name] + list(result))
            bar_reactions.append(result[3:5])
        for side, y, name in [(0, -B / 2, 'Left rail'), (1, B / 2, 'Right rail')]:
            loads = [(x, P) for x, load_y, P in lifter_loads(ex, ey) if load_y == y]
            loads += [(x, r[side]) for x, r in zip(crossbar_x, bar_reactions)]
            loads += [(0.0, m_a * g / 4), (L, m_a * g / 4)]
            result = simple_beam(L, loads)
            rows.append([name] + list(result))
        table = pd.DataFrame(rows, columns=['Member', 'M', 'V', 'Deflection', 'RA', 'RB', 'Force error', 'Moment error'])
        return stress_columns(table.set_index('Member').reindex(member_names))

    all_results, case_rows = ([], [])

    for case, (ex, ey) in enumerate(positions, start=1):
        result = individual_members(ex, ey)
        rails, bars = (result.loc[member_names[:2]], result.loc[member_names[2:]])
        corner_forces = rails[['RA', 'RB']].to_numpy()
        delta_bound = rails['Deflection'].max() + bars['Deflection'].max()
        all_results.append(result.assign(Case=case).reset_index())
        case_rows.append([case, ex * 1000, ey * 1000, result['Stress bound'].max() / 1000000.0, delta_bound * 1000, corner_forces.min(), corner_forces.max()])

    all_results = pd.concat(all_results, ignore_index=True)

    cases = pd.DataFrame(case_rows, columns=['Case', 'ex [mm]', 'ey [mm]', 'Stress bound [MPa]', 'Deflection bound [mm]', 'Smallest support [N]', 'Largest support [N]']).set_index('Case')

    worst = all_results.groupby('Member').max(numeric_only=True).reindex(member_names)

    member_summary = pd.DataFrame({'M [N m]': worst['M'], 'V [N]': worst['V'], 'Bending [MPa]': worst['Bending'] / 1000000.0, 'Shear [MPa]': worst['Shear'] / 1000000.0, 'Stress bound [MPa]': worst['Stress bound'] / 1000000.0, 'Deflection relative to ends [mm]': worst['Deflection'] * 1000})

    stress_cases = all_results.pivot(index='Case', columns='Member', values='Stress bound')

    stress_cases = stress_cases[member_names] / 1000000.0

    stress_cases.columns = ['Left rail', 'Right rail', 'Rear', 'Middle 1', 'Middle 2', 'Front']

    stress_max = all_results['Stress bound'].max()

    delta_max = cases['Deflection bound [mm]'].max() / 1000

    support_max = cases['Largest support [N]'].max()

    support_min = cases['Smallest support [N]'].min()

    m_total = m_f + m_p + m_b + m_l + m_o + m_u

    z_f, z_l = (c_g0 + h / 2, c_g0 + h + H_up / 2)

    z_cg = (m_f * z_f + m_p * z_p + m_b * z_b + m_l * z_l + m_o * z_o + m_u * z_u) / m_total

    x_cg, y_cg = (m_p * ex_max / m_total, m_p * ey_max / m_total)

    cost = price_per_kg * rho * A * L_total / material_use

    checks = pd.DataFrame([['Tube stress, all six members', stress_max / 1000000.0, '<=', sigma_allow / 1000000.0, 'MPa'], ['Vertical deflection upper estimate', delta_max * 1000, '<=', delta_limit * 1000, 'mm'], ['Ground gap under load', (c_g0 - delta_max) * 1000, '>=', clearance_min * 1000, 'mm'], ['Braking stability', n_stability * a_brake * z_cg, '<=', g * (L / 2 - x_cg), 'm²/s²'], ['Turning stability', n_stability * a_turn * z_cg, '<=', g * (B / 2 - y_cg), 'm²/s²'], ['Height needed below pallet', (c_g0 + h + H_c + c_ins) * 1000, '<=', H_p * 1000, 'mm'], ['Tube material cost', cost, '<=', cost_limit, 'USD'], ['Sideways payload offset', ey_max * 1000, '<=', B * 500, 'mm'], ['Lengthwise payload offset', ex_max * 1000, '<=', L * 500, 'mm'], ['Inside tube width', (w - 2 * t) * 1000, '>=', inside_min * 1000, 'mm'], ['Inside tube height', (h - 2 * t) * 1000, '>=', inside_min * 1000, 'mm'], ['Corner mount compression', support_max / A_support / 1000000.0, '<=', sigma_allow / 1000000.0, 'MPa']], columns=['Check', 'Calculated', 'Required', 'Limit', 'Unit'])

    passed = np.where(checks['Required'] == '<=', checks['Calculated'] <= checks['Limit'], checks['Calculated'] >= checks['Limit'])

    checks['Result'] = np.where(passed, 'Pass', 'Fail')

    weight_error, mx_error, my_error = (0.0, 0.0, 0.0)

    for case, (ex, ey) in enumerate(positions, start=1):
        result = all_results[all_results['Case'] == case].set_index('Member')
        rail_reactions = result.loc[member_names[:2], ['RA', 'RB']]
        left, right = (rail_reactions.loc['Left rail'], rail_reactions.loc['Right rail'])
        total = rail_reactions.to_numpy().sum()
        weight_error = max(weight_error, abs(total - F_total))
        mx_error = max(mx_error, abs((right.sum() - left.sum()) * B / 2 - m_p * g * ey))
        my_error = max(my_error, abs((left['RB'] + right['RB']) * L - F_total * L / 2 - m_p * g * ex))

    centred = all_results[all_results['Case'] == 5].set_index('Member')

    symmetry_error = np.ptp(centred.loc[member_names[:2], ['RA', 'RB']].to_numpy())

    verification = pd.DataFrame([['Member force balance', all_results['Force error'].max(), 1e-07, 'N'], ['Member moment balance', all_results['Moment error'].max(), 1e-07, 'N m'], ['Total supported weight', weight_error, 1e-07, 'N'], ['Left/right moment balance', mx_error, 1e-07, 'N m'], ['Front/back moment balance', my_error, 1e-07, 'N m'], ['Centred reaction symmetry', symmetry_error, 1e-07, 'N']], columns=['Verification', 'Error', 'Tolerance', 'Unit'])

    verification['Result'] = np.where(verification['Error'] <= verification['Tolerance'], 'Pass', 'Fail')

    assert (verification['Result'] == 'Pass').all()

    assert cases['Smallest support [N]'].min() > 0

    assert np.isfinite(all_results.select_dtypes(include='number').to_numpy()).all()

    properties = pd.DataFrame([
        ['Tube area', A, 'm2'], ['Second moment of area', I, 'm4'],
        ['First moment of area', Q, 'm3'], ['Tube weight', q_weight, 'N/m'],
        ['Supported weight', F_total, 'N'], ['Allowable stress', sigma_allow, 'Pa'],
        ['Lifter mount spacing', mount_span, 'm']], columns=['Quantity','Value','Unit'])
    metrics = {'frame_mass_kg':float(m_f), 'vehicle_mass_kg':float(m_total),
               'max_stress_MPa':float(stress_max/1e6), 'combined_sag_mm':float(delta_max*1000),
               'min_corner_reaction_N':float(support_min), 'max_corner_reaction_N':float(support_max),
               'tube_cost_USD':float(cost), 'requirements_passed':int(passed.sum()),
               'requirements_total':len(passed), 'member_cases':len(all_results)}
    outputs = {'frame_mass_kg':float(m_f),'vehicle_mass_kg':float(m_total),'cg_height_m':float(z_cg),
               'wheelbase_m':L,'track_width_m':B,'tube_height_m':h,'ground_clearance_m':c_g0,
               'max_deflection_m':float(delta_max)}
    return {'outputs':outputs,'metrics':metrics,
            'tables':{'requirements':checks,'members':all_results,'cases':cases.reset_index(),
                      'member_summary':member_summary.reset_index(),'equilibrium':verification,'properties':properties},
            'section':{'A':A,'I':I,'Q':Q,'q':q_weight,'sigma_allow':sigma_allow},
            'residuals':np.array([m_f,stress_max-sigma_allow,delta_max-delta_limit,
                delta_max+clearance_min-c_g0,
                n_stability*a_brake*z_cg-g*(L/2-x_cg),n_stability*a_turn*z_cg-g*(B/2-y_cg),
                c_g0+h+H_c+c_ins-H_p,cost-cost_limit,2*ey_max-B,2*ex_max-L,
                2*t+inside_min-w,2*t+inside_min-h,support_max/A_support-sigma_allow])}
