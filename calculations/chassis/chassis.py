"""Standalone six-member analytical chassis calculation.

The arithmetic is carried over from the verified Sprint 2 notebook.
The saved design inputs below belong only to this calculation.
Four corner supports, vertical loads, no welding or wheel-spring analysis.
Lifter loads act at the raised lower pin/roller positions, centered on the chassis.
Sprint 2 baseline: 16 October 2026. Mounting positions are confirmed.
Wheelbase and track are support-centre spans, not manufacturing cut lengths.
The 20 mm caster tubes use the chassis section and are included in the mount allowance.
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
    H_support = design['caster_tube_height_m']
    A_support = w*h-(w-2*t)*(h-2*t)  # Same tube as chassis.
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
    if not np.isfinite([H_support, c_g0]).all() or not 0 < H_support < c_g0:
        raise ValueError('Caster tube height must be positive and smaller than the unloaded ground gap.')
    if not 0 < material_use <= 1 or min(n_y,n_stability) < 1:
        raise ValueError('Material-use fraction must lie in (0,1]; safety factors must be at least one.')
    rise = H_up-b_arm-t_pl
    if not 0 < rise < L_arm or H_c > H_up:
        raise ValueError('Invalid lifter height or raised load-point geometry.')
    raised_load_span = np.sqrt(L_arm**2-rise**2)
    if raised_load_span > L or ex_max > raised_load_span/2 or ey_max > B/2:
        raise ValueError('The raised lifter load points and payload offsets must fit the chassis support rectangle.')
    A = w * h - (w - 2 * t) * (h - 2 * t)

    I = (w * h ** 3 - (w - 2 * t) * (h - 2 * t) ** 3) / 12

    Q = (w * h ** 2 - (w - 2 * t) * (h - 2 * t) ** 2) / 8

    L_total = 2 * L + n_c * B

    m_f = rho * A * L_total + m_a

    F_total = (m_p + m_b + m_l + m_o + m_f) * g

    q_weight = rho * A * g

    sigma_allow = S_y / n_y

    # Center the lower pin/roller span in the raised configuration.
    # The team has confirmed these vertical load positions.
    # The two scissor frames are aligned with the rails at y = +/- B/2.
    raised_load_x = [(L - raised_load_span) / 2, (L + raised_load_span) / 2]

    crossbar_x = [0.0, L / 3, 2 * L / 3, L]
    equipment_load_per_bar = (m_b + m_o) * g / 2

    member_names = ['Left rail', 'Right rail', 'Rear crossbar', 'Middle crossbar 1', 'Middle crossbar 2', 'Front crossbar']

    def lifter_loads(ex, ey):
        if abs(ex) > raised_load_span / 2 or abs(ey) > B / 2:
            raise ValueError('The payload CG must be inside the confirmed lifter support rectangle.')
        loads = []
        for i, x in zip([-1, 1], raised_load_x):
            for j, y in [(-1, -B / 2), (1, B / 2)]:
                # Bilinear vertical load sharing; lifter self-weight is shared equally.
                force = m_p * g * (0.5 + i * ex / raised_load_span) * (0.5 + j * ey / B) + m_l * g / 4
                loads.append((x, y, force))
        return loads

    positions = [(ex, ey) for ex in [-ex_max, 0.0, ex_max] for ey in [-ey_max, 0.0, ey_max]]

    case_loads = []

    for case, (ex, ey) in enumerate(positions, start=1):
        forces = [P for x, y, P in lifter_loads(ex, ey)]
        case_loads.append([case, ex * 1000, ey * 1000] + forces)

    load_names = ['Rear left', 'Rear right', 'Front left', 'Front right']
    load_rows = [[name + ' lifter', x * 1000, y * 1000, P]
                 for name, (x, y, P) in zip(load_names, lifter_loads(0.0, 0.0))]
    load_rows += [[f'Middle crossbar {i} equipment', x * 1000, 0.0, equipment_load_per_bar]
                  for i, x in enumerate(crossbar_x[1:3], start=1)]
    load_positions = pd.DataFrame(load_rows, columns=['Load', 'x from rear [mm]',
                                                     'y from centre [mm]', 'Downward force [N]'])
    lifter_case_loads = pd.DataFrame(case_loads, columns=['Case', 'ex [mm]', 'ey [mm]']
                                   + [name + ' [N]' for name in load_names])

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
            loads = [(B / 2, equipment_load_per_bar)] if number in [1, 2] else []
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
        delta_bound = (rails['Deflection'].max() + bars['Deflection'].max()
                       + corner_forces.max()*H_support/(E*A_support))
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

    checks = pd.DataFrame([['Tube stress, all six members', stress_max / 1000000.0, '<=', sigma_allow / 1000000.0, 'MPa'], ['Vertical deflection upper estimate', delta_max * 1000, '<=', delta_limit * 1000, 'mm'], ['Ground gap under load', (c_g0 - delta_max) * 1000, '>=', clearance_min * 1000, 'mm'], ['Braking stability', n_stability * a_brake * z_cg, '<=', g * (L / 2 - x_cg), 'm²/s²'], ['Turning stability', n_stability * a_turn * z_cg, '<=', g * (B / 2 - y_cg), 'm²/s²'], ['Height needed below pallet', (c_g0 + h + H_c + c_ins) * 1000, '<=', H_p * 1000, 'mm'], ['Tube material cost', cost, '<=', cost_limit, 'USD'], ['Sideways payload offset', ey_max * 1000, '<=', B * 500, 'mm'], ['Lengthwise payload offset', ex_max * 1000, '<=', L * 500, 'mm'], ['Inside tube width', (w - 2 * t) * 1000, '>=', inside_min * 1000, 'mm'], ['Inside tube height', (h - 2 * t) * 1000, '>=', inside_min * 1000, 'mm'], ['Caster tube compression', support_max / A_support / 1000000.0, '<=', sigma_allow / 1000000.0, 'MPa']], columns=['Check', 'Calculated', 'Required', 'Limit', 'Unit'])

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

    support_rows = []
    for end, x, reaction in [('Rear', 0.0, 'RA'), ('Front', L, 'RB')]:
        for side, y in [('Left', -B / 2), ('Right', B / 2)]:
            support_rows.append([end + ' ' + side.lower(), x * 1000, y * 1000,
                                 centred.loc[side + ' rail', reaction]])
    support_positions = pd.DataFrame(support_rows, columns=['Support', 'x from rear [mm]',
                                                           'y from centre [mm]', 'Upward reaction [N]'])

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
        ['Raised lifter load-point spacing', raised_load_span, 'm'],
        ['Raised pin-to-pin vertical rise', rise, 'm'],
        ['Confirmed transverse load-point spacing', B, 'm']], columns=['Quantity','Value','Unit'])
    metrics = {'frame_mass_kg':float(m_f), 'vehicle_mass_kg':float(m_total),
               'max_stress_MPa':float(stress_max/1e6), 'combined_sag_mm':float(delta_max*1000),
               'min_corner_reaction_N':float(support_min), 'max_corner_reaction_N':float(support_max),
               'caster_stress_MPa':float(support_max/A_support/1e6),
               'caster_shortening_mm':float(support_max*H_support/(E*A_support)*1000),
               'tube_cost_USD':float(cost), 'requirements_passed':int(passed.sum()),
               'requirements_total':len(passed), 'member_cases':len(all_results)}
    outputs = {'frame_mass_kg':float(m_f),'vehicle_mass_kg':float(m_total),'cg_height_m':float(z_cg),
               'wheelbase_m':L,'track_width_m':B,'tube_height_m':h,'ground_clearance_m':c_g0,
               'max_deflection_m':float(delta_max)}
    return {'outputs':outputs,'metrics':metrics,
            'tables':{'requirements':checks,'members':all_results,'cases':cases.reset_index(),
                      'member_summary':member_summary.reset_index(),'equilibrium':verification,'properties':properties,
                      'load_positions':load_positions,'lifter_case_loads':lifter_case_loads,
                      'support_positions':support_positions},
            'load_geometry':{'raised_rise_m':float(rise),'raised_span_m':float(raised_load_span),
                             'rear_x_m':float(raised_load_x[0]),'front_x_m':float(raised_load_x[1]),
                             'transverse_span_m':float(B)},
            'section':{'A':A,'I':I,'Q':Q,'q':q_weight,'sigma_allow':sigma_allow},
            'residuals':np.array([m_f,stress_max-sigma_allow,delta_max-delta_limit,
                delta_max+clearance_min-c_g0,
                n_stability*a_brake*z_cg-g*(L/2-x_cg),n_stability*a_turn*z_cg-g*(B/2-y_cg),
                c_g0+h+H_c+c_ins-H_p,cost-cost_limit,2*ey_max-B,2*ex_max-L,
                2*t+inside_min-w,2*t+inside_min-h,support_max/A_support-sigma_allow])}

# Saved chassis inputs. These are independent of any other uploaded files.
BASELINE_INPUTS = {'shared': {'payload_mass_kg': 500.0,
            'gravity_m_s2': 9.81,
            'ground_clearance_m': 0.12,
            'pallet_underside_m': 0.4,
            'entry_gap_m': 0.02,
            'payload_cg_height_m': 1.18,
            'wheel_mass_kg': 14.0,
            'wheel_cg_height_m': 0.075},
 'chassis': {'tube_width_m': 0.05,
             'tube_height_m': 0.1,
             'wall_thickness_m': 0.004,
             'wheelbase_m': 1.05,
             'track_width_m': 0.7,
             'density_kg_m3': 2710.0,
             'young_modulus_Pa': 69000000000.0,
             'effective_yield_Pa': 100000000.0,
             'strength_factor': 1.5,
             'bracket_mass_kg': 6.0,
             'payload_offset_x_m': 0.1,
             'payload_offset_y_m': 0.08,
             'deflection_limit_m': 0.002,
             'minimum_ground_gap_m': 0.03,
             'minimum_inside_m': 0.01,
             'caster_tube_height_m': 0.020,
             'battery_cg_height_m': 0.17,
             'equipment_cg_height_m': 0.23,
             'stability_factor': 1.5,
             'tube_price_USD_kg': 8.0,
             'material_use_fraction': 0.85,
             'cost_limit_USD': 3000.0},
 'assumed_partner_values': {'powertrain': {'battery_mass_kg': 21.875,
                                           'equipment_mass_kg': 40.57142857142857,
                                           'braking_accel_m_s2': 1.5,
                                           'turning_accel_m_s2': 1.0},
                            'lifter': {'structural_mass_kg': 48.19962249245495,
                                       'lowered_height_m': 0.1483963474507401,
                                       'raised_height_m': 0.21,
                                       'arm_length_m': 0.75,
                                       'arm_depth_m': 0.05,
                                       'plate_thickness_m': 0.02}}}

"""Independent simple formulas and local trend checks; no FEA."""
from copy import deepcopy
import numpy as np
import pandas as pd


def simple_checks(config, system):
    result=system['chassis']
    design=config['chassis']
    section=result['section']
    E,I=design['young_modulus_Pa'],section['I']
    L,P,q=1.05,1000.,100.
    rows=[]
    for name,point,uniform in [('Central point load',P,0.),('Uniform load',0.,q),('Point plus uniform load',P,q)]:
        exact=np.array([point*L/4+uniform*L**2/8,(point+uniform*L)/2,
                        point*L**3/(48*E*I)+5*uniform*L**4/(384*E*I),
                        (point+uniform*L)/2,(point+uniform*L)/2])
        actual=np.array(beam(L,[(L/2,point)] if point else [],uniform,E,I)[:5])
        np.testing.assert_allclose(actual,exact,rtol=1e-10,atol=1e-12)
        rows.append([name,exact[0],actual[0],exact[2]*1000,actual[2]*1000])
    np.testing.assert_allclose(beam(L,[],0,E,I)[:5],0,atol=1e-14)
    np.testing.assert_allclose(beam(L,[(0,P)],0,E,I)[:5],[0,0,0,P,0],atol=1e-12)
    benchmarks=pd.DataFrame(rows,columns=['Case','Formula moment [N m]','Code moment [N m]',
                                         'Formula sag [mm]','Code sag [mm]'])
    B=design['track_width_m']
    pwr=system['interfaces']['powertrain']
    load=(pwr['battery_mass_kg']+pwr['equipment_mass_kg'])*config['shared']['gravity_m_s2']/2
    q=section['q']
    reaction=(load+q*B)/2
    moment=load*B/4+q*B**2/8
    sag=load*B**3/(48*E*I)+5*q*B**4/(384*E*I)
    stress=np.hypot(moment*design['tube_height_m']/(2*I),
                    np.sqrt(3)*reaction*section['Q']/(2*design['wall_thickness_m']*I))
    reference=np.array([moment,reaction,sag,reaction,reaction,stress])
    members=result['tables']['members']
    bars=members.loc[members.Member.isin(['Middle crossbar 1','Middle crossbar 2']),
                     ['M','V','Deflection','RA','RB','Stress bound']]
    np.testing.assert_allclose(bars.to_numpy(),np.tile(reference,(len(bars),1)),rtol=1e-10,atol=1e-12)
    scale=np.array([1,1,1000,1,1,1e-6])
    hand=pd.DataFrame({'Quantity':['Peak moment','Peak shear','Maximum sag','Left reaction','Right reaction','Combined stress bound'],
                       'Direct formula':reference*scale,'Python':bars.iloc[0].to_numpy()*scale,
                       'Unit':['N m','N','mm','N','N','MPa']})
    assert (result['tables']['equilibrium']['Result']=='Pass').all()
    left=members.loc[(members.Case==1)&(members.Member=='Left rail'),['M','V','Deflection','RA','RB']]
    right=members.loc[(members.Case==3)&(members.Member=='Right rail'),['M','V','Deflection','RA','RB']]
    np.testing.assert_allclose(left.to_numpy(),right.to_numpy(),rtol=1e-10,atol=1e-9)
    changes=[]
    for owner,key in [('powertrain','battery_mass_kg'),('lifter','structural_mass_kg'),('powertrain','equipment_mass_kg')]:
        interface=deepcopy(system['interfaces'])
        interface[owner][key]+=1.
        changed=calculate(config['shared'],design,interface)
        delta=changed['metrics']['vehicle_mass_kg']-result['metrics']['vehicle_mass_kg']
        np.testing.assert_allclose(delta,1.,rtol=1e-11)
        stress_change=changed['metrics']['max_stress_MPa']-result['metrics']['max_stress_MPa']
        sag_change=changed['metrics']['combined_sag_mm']-result['metrics']['combined_sag_mm']
        assert stress_change>0 and sag_change>0
        changes.append([key,1.,delta,stress_change,sag_change])
    response=pd.DataFrame(changes,columns=['Input','Added mass [kg]','Vehicle mass change [kg]',
                                          'Stress change [MPa]','Sag change [mm]'])
    return {'beam_benchmarks':benchmarks,'crossbar_hand_check':hand,'interface_response':response}


def local_monotonicity(config, interfaces):
    """Vary chassis dimensions only; hold the partner outputs and all other inputs fixed.

    Report +, - or blank only when forward/backward/central signs agree at all
    four step sizes. An invalid perturbation or inconsistent sign is reported
    as unavailable, rather than being mislabeled as a blank (zero dependence).
    """
    names=['tube_width_m','tube_height_m','wall_thickness_m','wheelbase_m','track_width_m']
    base=calculate(config['shared'],config['chassis'],interfaces)['residuals']
    scale=np.array([21.,100e6,.002,.12,10.,10.,.4,3000.,.7,1.,.05,.1,100e6])
    def signs(v):
        return np.where(abs(v)<1e-8,0,np.sign(v)).astype(int)
    reference=None
    try:
        for step in [1e-2,1e-3,1e-4,1e-5]:
            forward,backward=[],[]
            for name in names:
                plus,minus=deepcopy(config['chassis']),deepcopy(config['chassis'])
                plus[name]*=1+step
                minus[name]*=1-step
                f=calculate(config['shared'],plus,interfaces)['residuals']
                b=calculate(config['shared'],minus,interfaces)['residuals']
                forward.append((f-base)/(step*scale))
                backward.append((base-b)/(step*scale))
            f,b=np.array(forward).T,np.array(backward).T
            central=signs((f+b)/2)
            if reference is None:
                reference=central
            if not all(np.array_equal(s,reference) for s in [central,signs(f),signs(b)]):
                return None,'Signs change with perturbation direction or size at this design; no single local-sign table is claimed.'
    except (ValueError,AssertionError) as exc:
        return None,f'Perturbations leave the model domain: {exc}'
    table=pd.DataFrame(np.where(reference>0,'+',np.where(reference<0,'-','')),
                       index=['Mass']+[f'g{i}' for i in range(1,13)],columns=['w','h','t','L','B'])
    table.index.name='Response'
    return table,'Verified at relative steps 0.01, 0.001, 0.0001 and 0.00001, with partner outputs fixed.'

def calculate_saved_design():
    """Calculate this file's saved design using its fixed input assumptions."""
    config = deepcopy(BASELINE_INPUTS)
    interfaces = config['assumed_partner_values']
    result = calculate(config['shared'], config['chassis'], interfaces)
    checks = simple_checks(config, {'chassis': result, 'interfaces': interfaces})
    trends, note = local_monotonicity(config, interfaces)
    return result, checks, trends, note


def report_saved_design(detailed_tables=None):
    """Return a text report; running this file prints it without editing other files."""
    from datetime import datetime, timezone
    import json

    result, checks, trends, note = calculate_saved_design()
    metrics = result['metrics']
    lines = ['MECH559 GROUP 3 - CHASSIS RESULTS', '',
             'Generated: ' + datetime.now(timezone.utc).isoformat(), '',
             'Standalone chassis calculation using the saved input assumptions.',
             'Powertrain and lifter masses and dimensions are fixed assumptions.',
             'This report contains no calculations from uploaded partner files.', '',
             f"Chassis mass:             {metrics['frame_mass_kg']:.6f} kg",
             f"Total vehicle mass:       {metrics['vehicle_mass_kg']:.6f} kg",
             f"Maximum stress bound:     {metrics['max_stress_MPa']:.6f} MPa",
             f"Combined deflection:      {metrics['combined_sag_mm']:.6f} mm",
             f"Caster tube compression:  {metrics['caster_stress_MPa']:.6f} MPa",
             f"Caster tube shortening:   {metrics['caster_shortening_mm']:.8f} mm",
             f"Tube material cost:       {metrics['tube_cost_USD']:.2f} USD",
             f"Chassis requirements:     {metrics['requirements_passed']}/{metrics['requirements_total']} pass", '',
             'Calculation checks: passed (beam formulas, hand calculation, balance and input changes).',
             'Scope: simple beams, vertical loads and four corner supports.',
             'These are design checks, not optimization results.',
             'Mass uses support-centre beam lengths, not a fabrication cut list or SolidWorks mass properties.',
             'Sprint 2 baseline: 16 October 2026; mounting positions confirmed.',
             'First SolidWorks chassis prototype completed; see the notebook figure.']

    def table(title, frame, index=False):
        lines.extend(['', title, '-' * len(title), frame.to_string(index=index, float_format=lambda v: f'{v:.10g}')])

    tables = result['tables']
    geometry = result['load_geometry']
    lifter = BASELINE_INPUTS['assumed_partner_values']['lifter']
    d = BASELINE_INPUTS['chassis']
    shared = BASELINE_INPUTS['shared']
    partner = BASELINE_INPUTS['assumed_partner_values']['powertrain']
    table('Assumptions used for every verification', pd.DataFrame([
        ['Support-centre geometry', '1050 mm rail span; 700 mm crossbar span; four crossbars'],
        ['Tube section', '50 x 100 x 4 mm; 100 mm vertical; sharp-corner hollow section'],
        ['Material', 'E = 69 GPa; density = 2710 kg/m3; assumed effective yield = 100 MPa'],
        ['Strength limit', '100/1.5 = 66.6667 MPa'],
        ['Support model', 'Simply supported members; four level caster contacts; no drive-wheel vertical support'],
        ['Payload positions', 'Nine combinations: ex = -100, 0, +100 mm; ey = -80, 0, +80 mm'],
        ['Load path', 'Payload/lifter at four confirmed rail mounts; battery/equipment on middle crossbars'],
        ['Caster tubes', 'Same 1136 mm2 hollow area; 20 mm axial height; centred normal force'],
        ['Caster packaging', 'Assumed 100 mm total assembly height + 20 mm tube = 120 mm unloaded gap'],
        ['Mass accounting', '6 kg mounts include 0.2463 kg of caster tubes; 14 kg unsprung mass excluded from rail loads'],
        ['Scope', 'Static vertical member loads; linear elasticity; tipping checks for braking/turning'],
        ['Omitted effects', 'Joint moment transfer, torsion, shear deformation, local wall effects, impact and fatigue'],
    ], columns=['Item', 'Assumption']))
    table('Shared mass accounting', pd.DataFrame([
        ['Payload including pallet', shared['payload_mass_kg']],
        ['Chassis including mounting allowance', metrics['frame_mass_kg']],
        ['Structural lifter', lifter['structural_mass_kg']],
        ['Battery', partner['battery_mass_kg']],
        ['Equipment including traction motors', partner['equipment_mass_kg']],
        ['Unsprung wheels/casters', shared['wheel_mass_kg']],
        ['Total vehicle', metrics['vehicle_mass_kg']],
    ], columns=['Mass', 'kg']))
    lines += ['', 'Raised lifting configuration', '----------------------------',
              'Coordinates: x from the rear support line; y from the chassis centreline.',
              'The raised lower pin/roller footprint is centered lengthwise on the chassis.',
              f"Pin-to-pin rise = ({lifter['raised_height_m']*1000:.3f} - "
              f"{lifter['arm_depth_m']*1000:.3f} - {lifter['plate_thickness_m']*1000:.3f}) "
              f"= {geometry['raised_rise_m']*1000:.3f} mm.",
              f"Lower span = sqrt({lifter['arm_length_m']*1000:.3f}^2 - "
              f"{geometry['raised_rise_m']*1000:.3f}^2) = {geometry['raised_span_m']*1000:.6f} mm.",
              f"x = (L +/- span)/2: {geometry['rear_x_m']*1000:.6f}, "
              f"{geometry['front_x_m']*1000:.6f} mm; y = +/- {geometry['transverse_span_m']*500:.3f} mm.",
              'The team has confirmed the lifter load positions and their rail alignment.',
              'Centered payload: each lifter load = (payload mass + lifter mass)*g/4.',
              'Battery and equipment weight is split equally between the two middle crossbar centers.',
              'Tube self-weight and bracket weight are added separately by the member calculations.']
    table('Centered payload: applied point loads', tables['load_positions'])
    table('Centered payload: four corner supports', tables['support_positions'])
    lines += ['', 'The following nine cases retain the raised geometry and vary only the payload CG.',
              'Bilinear load sharing preserves vertical force and both horizontal-axis moments;',
              'lifter self-weight remains equally shared. Horizontal scissor forces and local base transfer are excluded.']
    table('Lifter vertical loads for all nine payload positions', tables['lifter_case_loads'])
    requirements = tables['requirements'].copy()
    requirements.insert(0, 'g', [f'g{i}' for i in range(1, len(requirements) + 1)])
    table('Chassis requirements', requirements)
    lines += ['', 'Local monotonicity', '------------------', note,
              '+ = increases, - = decreases, blank = unchanged.',
              'w = tube width, h = tube height, t = wall thickness, L = wheelbase, B = track.',
              'Signs describe Mass and signed g residuals (g <= 0 is feasible).',
              'Only chassis dimensions vary; assumed partner values stay fixed. Signs are local.']
    if trends is not None:
        lines.append(trends.to_string())
    table('Crossbar hand calculation', checks['crossbar_hand_check'])
    table('Beam formula checks', checks['beam_benchmarks'])
    table('Response to added assumed mass', checks['interface_response'])
    table('Force and moment balance', tables['equilibrium'])
    table('Tube and raised-load geometry properties', tables['properties'])
    table('Nine payload positions', tables['cases'])
    table('Worst values for each member', tables['member_summary'])
    if detailed_tables is not None:
        for title, frame in detailed_tables.items():
            table(title, frame)
        lines += ['', 'Interpretation: the rails govern frame stress and most displacement.',
                  'A 1% increase in tube height changes mass by +0.504% and total sag by -2.446%.',
                  'A 1% increase in wheelbase changes stress by +2.359% and total sag by +4.635%.',
                  'Battery/equipment changes also bend the middle bars; lifter mass enters at the rail mounts.',
                  'These are local responses with the other inputs held fixed.',
                  'Next sprint: compare SLSQP, trust-constr and COBYLA, verify candidate designs and compare before/after constraint activity.',
                  'Begin coordinated optimization with the powertrain and lifter using consistent shared inputs.',
                  'Hardware masses, material properties and load-sharing assumptions still require physical validation.']
    lines += ['', 'Detailed member table units: M in N m; V, RA, RB in N; deflection in m;',
              'bending, shear and stress bound in Pa; balance errors in N and N m.']
    table('All 54 member calculations', tables['members'])
    lines += ['', 'Saved input assumptions', json.dumps(BASELINE_INPUTS, indent=2)]
    return '\n'.join(line.rstrip() for line in '\n'.join(lines).splitlines()) + '\n'


if __name__ == "__main__":
    from verify_details import build_evidence, verification_groups
    verified, evidence = build_evidence()
    detail = verification_groups(verified, evidence)
    detail['One-percent increases in chassis dimensions'] = evidence['one_percent_sensitivity']
    detail['Sensitivity to adding 1 kg to shared mass inputs'] = evidence['added_mass_sensitivity']
    print(report_saved_design(detail), end="")
