"""Chassis: optimization analysis of the final model.

    python optimization_analysis.py sweeps      # reserve and drive-preload sensitivity
    python optimization_analysis.py solvers     # SLSQP vs trust-constr, six starts
    python optimization_analysis.py kkt         # monotonicity, reduced problem, multipliers
    python optimization_analysis.py discrete    # stock-section enumeration

Every stage writes JSON/CSV under results/. Nothing here changes the model.
"""
from copy import deepcopy
from pathlib import Path
import json
import sys
import warnings

import numpy as np
import pandas as pd

import chassis as m

warnings.filterwarnings('ignore')
OUT = Path(__file__).resolve().parent / 'results'
OUT.mkdir(parents=True, exist_ok=True)
TWO = [m.STARTS[0], m.STARTS[2]]


def save(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2, default=float), encoding='utf-8')


def solve(inputs=None, lower=None, upper=None, starts=TWO):
    """Best accepted re-optimization, or None when no start is accepted."""
    lower = np.array(m.LOWER_MM if lower is None else lower, float)
    upper = np.array(m.UPPER_MM if upper is None else upper, float)
    starts = [(n, np.clip(x, lower, upper)) for n, x in starts]
    try:
        x, runs, _ = m.solve_optimization(starts=starts, inputs=inputs, lower_mm=lower, upper_mm=upper,
                                          verbose=False, require_all=False)
    except RuntimeError:
        return None
    best = runs.loc[runs.accepted].sort_values('mass_kg').iloc[0]
    x = best[m.VARIABLES].to_numpy(float)
    act = m.constraint_activity(x, inputs, lower_mm=lower, upper_mm=upper)
    metrics = m.evaluate_settings(x, inputs)['metrics']
    return dict(x=x.tolist(), mass_kg=float(best.mass_kg), accepted=int(runs.accepted.sum()), starts=len(runs),
                active=act.loc[act.Status.eq('Active'), 'Constraint'].tolist(),
                stress_MPa=metrics['max_stress_MPa'], sag_mm=metrics['combined_sag_mm'],
                preload_N=metrics['drive_preload_N'], min_wheel_N=metrics['min_wheel_normal_N'])


def with_inputs(**chassis):
    inputs = deepcopy(m.BASELINE_INPUTS)
    inputs['chassis'].update(chassis)
    return inputs


def reference():
    x, runs, _ = m.solve_optimization(verbose=False)
    return x, runs


# ----------------------------------------------------------------------------
def stage_sweeps():
    rows = []
    for reserve in [0., 50., 100., 150., 200., 300., 400., 500.]:
        r = solve(with_inputs(minimum_caster_load_N=reserve))
        rows.append(dict(study='reserve', reserve_N=reserve, friction=0., **(r or {'mass_kg': None})))
        print('reserve', reserve, r and (round(r['mass_kg'], 4), np.round(r['x'], 2), r['active']), flush=True)
        save('sweeps.json', rows)
    for friction in [9., 4.5, 3., 2.25, 1.8, 1.5, 1.2, 1.0, 0.8, 0.6]:
        r = solve(with_inputs(drive_friction_coefficient=friction))
        rows.append(dict(study='preload', reserve_N=150., friction=friction, **(r or {'mass_kg': None})))
        print('friction', friction, r and (round(r['mass_kg'], 4), round(r['preload_N'], 1), np.round(r['x'], 2), r['active']), flush=True)
        save('sweeps.json', rows)


# ----------------------------------------------------------------------------
def stage_solvers():
    runs, history, summary = m.compare_optimizers(OUT / 'optimizer_comparison')
    print(summary.to_string(index=False))


# ----------------------------------------------------------------------------
def scaled_functions(inputs=None):
    lower, span = m.LOWER_MM, m.UPPER_MM - m.LOWER_MM
    mass_scale = 21.084944
    scales = m.response_scales()

    def responses(z):
        r = m.evaluate_settings(lower + np.asarray(z) * span, inputs)['residuals']
        return np.r_[r[0] / mass_scale, r[1:] / scales]
    return responses, lower, span, mass_scale, scales


def jacobian(fun, z, step=1e-5):
    cols = []
    for j in range(len(z)):
        e = np.zeros(len(z)); e[j] = step
        cols.append((fun(z + e) - fun(z - e)) / (2 * step))
    return np.array(cols).T


def stage_kkt():
    out = {}
    x, runs = reference()
    out['optimum_mm'] = x.tolist()
    out['mass_kg'] = float(runs.mass_kg.min())
    out['mass_spread_kg'] = float(runs.mass_kg.max() - runs.mass_kg.min())
    out['runs'] = runs[['run', 'iterations', 'model_evaluations', 'mass_kg', 'max_violation', 'accepted']].to_dict('records')
    activity = m.constraint_activity(x)
    out['activity'] = activity.to_dict('records')
    metrics = m.evaluate_design(x)['metrics']
    out['metrics'] = metrics
    out['families'] = (m.evaluate_design(x)['tables']['cases'].groupby('Family', sort=False)
                       .agg(cases=('Case', 'count'), stress=('Stress bound [MPa]', 'max'),
                            sag=('Deflection bound [mm]', 'max'), min_support=('Smallest support [N]', 'min'))
                       .reset_index().to_dict('records'))

    # Local monotonicity at the new optimum
    signs, note = m.local_monotonicity(m.config_for(x))
    out['monotonicity'] = signs.to_dict('records')
    print(signs.to_string(index=False), flush=True)

    # First-order KKT diagnostic in the scaled problem
    fun, lower, span, mass_scale, scales = scaled_functions()
    z = (x - lower) / span
    J = jacobian(fun, z)
    grad_f, grad_g = J[0], J[1:]
    active_g = [i for i, s in enumerate(activity.Status.iloc[:13]) if s == 'Active']
    active_lb = [j for j in range(5) if activity.Status.iloc[13 + j] == 'Active']
    active_ub = [j for j in range(5) if activity.Status.iloc[18 + j] == 'Active']
    columns = [grad_g[i] for i in active_g] + [-np.eye(5)[j] for j in active_lb] + [np.eye(5)[j] for j in active_ub]
    labels = [f'g{i+1}' for i in active_g] + [f'{m.VARIABLES[j]} lower' for j in active_lb] + [f'{m.VARIABLES[j]} upper' for j in active_ub]
    N = np.array(columns).T
    mult, *_ = np.linalg.lstsq(N, -grad_f, rcond=None)
    out['kkt'] = dict(labels=labels, multipliers=mult.tolist(), rank=int(np.linalg.matrix_rank(N)),
                      stationarity_inf_norm=float(np.max(np.abs(grad_f + N @ mult))),
                      grad_f=grad_f.tolist())
    print('KKT', dict(zip(labels, np.round(mult, 6))), out['kkt']['stationarity_inf_norm'], flush=True)
    lam = dict(zip(labels, mult))

    # Shadow prices in physical units (change in optimal mass per unit of each limit)
    price = {
        'allowable stress [kg/MPa]': -lam.get('g1', 0.) * mass_scale / scales[0] * 1e6,
        'caster reserve [kg/N]': lam.get('g13', 0.) * mass_scale / scales[12],
        'minimum wall [kg/mm]': lam.get('t lower', 0.) * mass_scale / span[2],
        'minimum wheelbase [kg/mm]': lam.get('L lower', 0.) * mass_scale / span[3],
    }
    out['shadow_prices'] = price
    save('kkt.json', out)

    # Validation: relax or tighten one limit, re-optimize, compare with the linear prediction
    base_mass = out['mass_kg']
    d0 = m.BASELINE_INPUTS['chassis']
    allow0 = d0['effective_yield_Pa'] / d0['strength_factor'] / 1e6
    checks = []
    for pct in [-5., -1., 1., 5., 10.]:
        r = solve(with_inputs(effective_yield_Pa=d0['effective_yield_Pa'] * (1 + pct / 100)))
        delta = allow0 * pct / 100
        checks.append(dict(limit='Allowable stress', unit='MPa', change=delta, predicted=price['allowable stress [kg/MPa]'] * delta,
                           actual=None if r is None else r['mass_kg'] - base_mass, active=None if r is None else r['active']))
        print(checks[-1], flush=True)
    for delta in [-50., -10., 10., 50., 150., 250.]:
        r = solve(with_inputs(minimum_caster_load_N=d0['minimum_caster_load_N'] + delta))
        checks.append(dict(limit='Caster reserve', unit='N', change=delta, predicted=price['caster reserve [kg/N]'] * delta,
                           actual=None if r is None else r['mass_kg'] - base_mass, active=None if r is None else r['active']))
        print(checks[-1], flush=True)
    for delta in [0.05, 0.2, 0.5, 1.0]:
        lo = m.LOWER_MM.copy(); lo[2] += delta
        r = solve(lower=lo)
        checks.append(dict(limit='Minimum wall', unit='mm', change=delta, predicted=price['minimum wall [kg/mm]'] * delta,
                           actual=None if r is None else r['mass_kg'] - base_mass, active=None if r is None else r['active']))
        print(checks[-1], flush=True)
    for delta in [5., 20., 50., 100.]:
        lo = m.LOWER_MM.copy(); lo[3] += delta
        r = solve(lower=lo)
        checks.append(dict(limit='Minimum wheelbase', unit='mm', change=delta, predicted=price['minimum wheelbase [kg/mm]'] * delta,
                           actual=None if r is None else r['mass_kg'] - base_mass, active=None if r is None else r['active']))
        print(checks[-1], flush=True)
    out['multiplier_validation'] = checks
    save('kkt.json', out)

    # Reduced problem: t and L on their bounds, g1 and g13 active -> one free variable (w)
    from scipy.optimize import fsolve
    reduced = []
    guess = np.array([x[1], x[4]])
    widths = np.r_[np.arange(x[0], 59.9, 2.), ]
    widths_down = np.arange(x[0] - 2., 23.9, -2.)

    def trace(width_values, start):
        g = start.copy()
        for wv in width_values:
            def eq(v):
                r = m.evaluate_settings([wv, v[0], 2., 900., v[1]])['residuals']
                return [r[1] / scales[0], r[13] / scales[12]]
            sol, info, ok, _ = fsolve(eq, g, full_output=True, xtol=1e-12)
            if ok != 1: continue
            g = sol
            design = [wv, sol[0], 2., 900., sol[1]]
            act = m.constraint_activity(design)
            reduced.append(dict(w=float(wv), h=float(sol[0]), B=float(sol[1]),
                                mass_kg=float(m.evaluate_settings(design)['residuals'][0]),
                                feasible=bool((act['Normalized residual'] <= 1e-7).all())))
    trace(widths, guess); trace(widths_down, guess)
    reduced.sort(key=lambda r: r['w'])
    out['reduced_problem'] = reduced
    save('kkt.json', out)
    print(pd.DataFrame(reduced).to_string(index=False))


# ----------------------------------------------------------------------------
def stage_discrete():
    """Assumed metric stock list; replace with the supplier's list when chosen."""
    widths, heights, walls = [20., 25., 30., 40., 50.], [40., 50., 60., 80., 100.], [2., 2.5, 3., 4.]
    scales = m.response_scales()

    def violation(design):
        try:
            r = m.evaluate_settings(design)['residuals'][1:] / scales
        except ValueError:
            return np.inf
        return float(r.max())

    rows = []
    for w in widths:
        for h in heights:
            for t in walls:
                if h < w: continue
                row = dict(w=w, h=h, t=t, feasible=False, L=900., B=None, mass_kg=None)
                if violation([w, h, t, 900., 850.]) <= m.FEASIBILITY_TOL:
                    lo, hi = 400., 850.
                    if violation([w, h, t, 900., lo]) <= m.FEASIBILITY_TOL:
                        hi = lo
                    else:
                        for _ in range(30):
                            mid = (lo + hi) / 2
                            if violation([w, h, t, 900., mid]) <= m.FEASIBILITY_TOL: hi = mid
                            else: lo = mid
                    design = [w, h, t, 900., hi]
                    res = m.evaluate_settings(design)
                    act = m.constraint_activity(design)
                    row.update(feasible=True, B=hi, mass_kg=float(res['residuals'][0]),
                               stress_MPa=res['metrics']['max_stress_MPa'], sag_mm=res['metrics']['combined_sag_mm'],
                               min_wheel_N=res['metrics']['min_wheel_normal_N'],
                               tightest=act.iloc[:13].sort_values('Normalized residual', ascending=False).Constraint.iloc[0])
                rows.append(row)
                print(row, flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / 'discrete_sections.csv', index=False)
    feasible = table.loc[table.feasible].sort_values('mass_kg')
    print(feasible.head(10).to_string(index=False))
    save('discrete.json', dict(candidates=len(table), feasible=int(table.feasible.sum()),
                               best=feasible.head(8).to_dict('records'),
                               catalogue=dict(widths=widths, heights=heights, walls=walls)))


if __name__ == '__main__':
    {'sweeps': stage_sweeps, 'solvers': stage_solvers, 'kkt': stage_kkt, 'discrete': stage_discrete}[sys.argv[1]]()
