"""Run the three robot calculations and save one readable results.txt file."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
from numbers import Real
from pathlib import Path
import subprocess
import sys
import time

from calculations.chassis import calculate as chassis
from calculations.powertrain import calculate as powertrain
from calculations.lifter import calculate as lifter
from checks.verify import simple_checks, local_monotonicity

ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / 'inputs.json'

# These names connect the three calculations. Units are part of each name.
REQUIRED = {
    'powertrain': ('battery_mass_kg', 'equipment_mass_kg', 'braking_accel_m_s2', 'turning_accel_m_s2'),
    'lifter': ('structural_mass_kg', 'lowered_height_m', 'raised_height_m',
               'arm_length_m', 'arm_depth_m', 'plate_thickness_m'),
}
SHARED_FIELDS = {
    'payload_mass_kg', 'gravity_m_s2', 'ground_clearance_m', 'pallet_underside_m',
    'entry_gap_m', 'payload_cg_height_m', 'wheel_mass_kg', 'wheel_cg_height_m',
}
CHASSIS_FIELDS = {
    'tube_width_m', 'tube_height_m', 'wall_thickness_m', 'wheelbase_m', 'track_width_m',
    'density_kg_m3', 'young_modulus_Pa', 'effective_yield_Pa', 'strength_factor',
    'bracket_mass_kg', 'payload_offset_x_m', 'payload_offset_y_m', 'deflection_limit_m',
    'minimum_ground_gap_m', 'minimum_inside_m', 'corner_mount_area_m2',
    'battery_cg_height_m', 'equipment_cg_height_m', 'stability_factor',
    'tube_price_USD_kg', 'material_use_fraction', 'cost_limit_USD',
}


def validate_outputs(owner, outputs):
    if not isinstance(outputs, dict):
        raise ValueError(f'{owner} must return a dictionary of outputs or None.')
    missing = set(REQUIRED[owner]) - set(outputs)
    if missing:
        raise ValueError(f'{owner} is missing outputs: {sorted(missing)}')
    for key, value in outputs.items():
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value < 0:
            raise ValueError(f'{owner}.{key} must be a finite, nonnegative number.')
    return {key: float(value) for key, value in outputs.items()}


def load_config(path=DEFAULT_CONFIG):
    config = json.loads(Path(path).read_text(encoding='utf-8'))
    expected = {'shared', 'chassis', 'powertrain', 'lifter', 'temporary_partner_values'}
    if not isinstance(config, dict) or set(config) != expected:
        raise ValueError(f'inputs.json must contain these sections: {sorted(expected)}')
    for section in ['shared', 'chassis', 'powertrain', 'lifter']:
        values = config[section]
        if not isinstance(values, dict):
            raise ValueError(f'{section} must contain named inputs.')
        fields = {'shared': SHARED_FIELDS, 'chassis': CHASSIS_FIELDS}.get(section)
        if fields is not None and set(values) != fields:
            raise ValueError(f'{section} inputs differ from the schema: missing={sorted(fields-set(values))}, unexpected={sorted(set(values)-fields)}')
        for key, value in values.items():
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f'{section}.{key} must be a finite, nonnegative number.')
    temporary = config['temporary_partner_values']
    if not isinstance(temporary, dict) or set(temporary) != set(REQUIRED):
        raise ValueError('temporary_partner_values must contain powertrain and lifter.')
    for owner in REQUIRED:
        validate_outputs(owner, temporary[owner])
    return config


def run_system(config, powertrain_model=None, lifter_model=None, max_iterations=50):
    """Pass outputs between the three files until feedback settles."""
    models = {
        'powertrain': powertrain if powertrain_model is None else powertrain_model,
        'lifter': lifter if lifter_model is None else lifter_model,
    }
    state = deepcopy(config['temporary_partner_values'])
    current = chassis(config['shared'], config['chassis'], state)
    state['chassis'] = current['outputs']
    history = []
    for iteration in range(1, max_iterations + 1):
        previous = deepcopy(state)
        status = {}
        for owner in ['powertrain', 'lifter']:
            context = {'shared': deepcopy(config['shared']), **deepcopy(state)}
            result = models[owner](deepcopy(config[owner]), context)
            status[owner] = 'placeholder' if result is None else 'implemented'
            values = config['temporary_partner_values'][owner] if result is None else result
            state[owner] = validate_outputs(owner, values)
        current = chassis(config['shared'], config['chassis'], state)
        state['chassis'] = current['outputs']
        history.append({'iteration': iteration, 'vehicle_mass_kg': current['metrics']['vehicle_mass_kg'],
                        'frame_mass_kg': current['metrics']['frame_mass_kg']})
        settled = all(set(previous[k]) == set(state[k]) and all(
            math.isclose(previous[k][name], value, rel_tol=1e-9, abs_tol=1e-10)
            for name, value in state[k].items()) for k in state)
        if settled:
            return {'chassis': current, 'interfaces': state,
                    'status': {'chassis': 'implemented', **status},
                    'all_subsystems_implemented': all(s == 'implemented' for s in status.values()),
                    'coupling_converged': True, 'iterations': iteration, 'history': history}
    raise RuntimeError(f'Subsystem feedback did not converge within {max_iterations} iterations.')


def save_text(path, text):
    """Replace the report only after the new text is fully written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    text = '\n'.join(line.rstrip() for line in text.splitlines()) + '\n'
    temporary.write_text(text, encoding='utf-8')
    temporary.replace(path)


def write_results(path, config, system, checks, trends, trend_note):
    metrics = system['chassis']['metrics']
    lines = ['MECH559 GROUP 3 - RESULTS', '',
             'Generated: ' + datetime.now(timezone.utc).isoformat(), '',
             'Naim: calculations included']
    for owner, name in [('powertrain', 'Abdul'), ('lifter', 'Makram')]:
        description = 'temporary values (code still blank)' if system['status'][owner] == 'placeholder' else 'calculations included'
        lines.append(f'{name}: {description}')
    if not system['all_subsystems_implemented']:
        lines += ['The full robot model is unfinished until both partner files are filled.']
    lines += ['', f"Chassis mass:             {metrics['frame_mass_kg']:.6f} kg",
              f"Total vehicle mass:       {metrics['vehicle_mass_kg']:.6f} kg",
              f"Maximum stress bound:     {metrics['max_stress_MPa']:.6f} MPa",
              f"Combined deflection:      {metrics['combined_sag_mm']:.6f} mm",
              f"Tube material cost:       {metrics['tube_cost_USD']:.2f} USD",
              f"Chassis requirements:     {metrics['requirements_passed']}/{metrics['requirements_total']} pass",
              '', 'Calculation checks: passed (beam formulas, hand calculation, balance and input changes).',
              f"Shared outputs settled after {system['iterations']} pass(es).",
              'Scope: simple beam calculations, vertical loads and four corner supports.',
              'These are design checks, not optimization results.']

    def table(title, frame, index=False):
        lines.extend(['', title, '-' * len(title), frame.to_string(index=index, float_format=lambda v: f'{v:.10g}')])

    tables = system['chassis']['tables']
    requirements = tables['requirements'].copy()
    requirements.insert(0, 'g', [f'g{i}' for i in range(1, len(requirements) + 1)])
    table('Chassis requirements', requirements)
    lines += ['', 'Local monotonicity', '------------------', trend_note,
              '+ = increases, - = decreases, blank = unchanged.',
              'w = tube width, h = tube height, t = wall thickness, L = wheelbase, B = track.',
              'Signs describe Mass and signed g residuals (g <= 0 is feasible).',
              'Only chassis dimensions vary; partner outputs stay fixed. Signs are local.']
    if trends is not None:
        lines.append(trends.to_string())
    table('Crossbar hand calculation', checks['crossbar_hand_check'])
    table('Beam formula checks', checks['beam_benchmarks'])
    table('Response to added partner mass', checks['interface_response'])
    table('Force and moment balance', tables['equilibrium'])
    table('Tube and mounting properties', tables['properties'])
    table('Nine payload positions', tables['cases'])
    table('Worst values for each member', tables['member_summary'])
    lines += ['', 'Detailed member table units: M in N m; V, RA, RB in N; deflection in m;',
              'bending, shear and stress bound in Pa; balance errors in N and N m.']
    table('All 54 member calculations', tables['members'])
    lines += ['', 'Shared outputs used by the three calculations',
              json.dumps(system['interfaces'], indent=2), '', 'Inputs used for this run',
              json.dumps(config, indent=2), '']
    save_text(path, '\n'.join(lines))


def fingerprint(config):
    paths = [Path(config), ROOT/'run.py', *sorted((ROOT/'calculations').glob('*.py')),
             ROOT/'checks/verify.py']
    return tuple((str(p), hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None) for p in paths)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--output', type=Path, default=ROOT/'results.txt')
    parser.add_argument('--watch', action='store_true', help='Rerun when you save inputs or code; Ctrl+C stops.')
    parser.add_argument('--skip-trends', action='store_true', help='Skip the local monotonicity check.')
    args = parser.parse_args()
    if args.watch:
        command = [sys.executable, str(ROOT/'run.py'), '--config', str(args.config.resolve()), '--output', str(args.output.resolve())]
        if args.skip_trends:
            command.append('--skip-trends')
        print('Watching your local inputs and code. Ctrl+C stops.', flush=True)
        previous = None
        try:
            while True:
                current = fingerprint(args.config)
                if current != previous:
                    subprocess.run(command, cwd=ROOT, check=False)
                    previous = current
                time.sleep(1)
        except KeyboardInterrupt:
            return 0
    try:
        config = load_config(args.config)
        system = run_system(config)
        checks = simple_checks(config, system)
        trends, note = (None, 'Skipped for this run.') if args.skip_trends else local_monotonicity(config, system['interfaces'])
        write_results(args.output, config, system, checks, trends, note)
    except Exception as exc:
        save_text(args.output, f'CALCULATION FAILED\n\n{exc}\n\nNo current results are available.\n')
        print(f'Calculation failed: {exc}', file=sys.stderr)
        return 1
    metrics = system['chassis']['metrics']
    print(f"Chassis: {metrics['frame_mass_kg']:.6f} kg | Stress: {metrics['max_stress_MPa']:.6f} MPa | Deflection: {metrics['combined_sag_mm']:.6f} mm")
    print(f"Chassis requirements: {metrics['requirements_passed']}/{metrics['requirements_total']} pass. Calculation checks passed.")
    for owner, name in [('powertrain', 'Abdul'), ('lifter', 'Makram')]:
        if system['status'][owner] == 'placeholder':
            print(f'{name}: using temporary values until the code is filled.')
    print('Open: ' + str(args.output.resolve()))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
