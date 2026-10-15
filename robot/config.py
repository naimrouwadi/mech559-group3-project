"""Load the single input file and validate the published interfaces."""
import json
import math
from numbers import Real
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / 'config/inputs.json'
REQUIRED = {
    'powertrain': ('battery_mass_kg','equipment_mass_kg','braking_accel_m_s2','turning_accel_m_s2'),
    'lifter': ('structural_mass_kg','lowered_height_m','raised_height_m','arm_length_m',
               'arm_depth_m','plate_thickness_m')}
SHARED_FIELDS={'payload_mass_kg','gravity_m_s2','ground_clearance_m','pallet_underside_m','entry_gap_m',
               'payload_cg_height_m','wheel_mass_kg','wheel_cg_height_m'}
CHASSIS_FIELDS={'tube_width_m','tube_height_m','wall_thickness_m','wheelbase_m','track_width_m',
                'density_kg_m3','young_modulus_Pa','effective_yield_Pa','strength_factor','bracket_mass_kg',
                'payload_offset_x_m','payload_offset_y_m','deflection_limit_m','minimum_ground_gap_m',
                'minimum_inside_m','corner_mount_area_m2','battery_cg_height_m','equipment_cg_height_m',
                'stability_factor','tube_price_USD_kg','material_use_fraction','cost_limit_USD'}

def validate_outputs(owner, outputs):
    if not isinstance(outputs,dict):
        raise ValueError(f'{owner} must return a dictionary of outputs or None.')
    missing=set(REQUIRED[owner])-set(outputs)
    if missing:
        raise ValueError(f'{owner} is missing interface outputs: {sorted(missing)}')
    for key,value in outputs.items():
        if isinstance(value,bool) or not isinstance(value,Real) or not math.isfinite(value) or value < 0:
            raise ValueError(f'{owner}.{key} must be a finite, nonnegative SI number.')
    return {key:float(value) for key,value in outputs.items()}

def load_config(path=DEFAULT_CONFIG):
    with Path(path).open(encoding='utf-8') as stream:
        cfg=json.load(stream)
    expected={'shared','chassis','powertrain','lifter','provisional_interfaces','coupling'}
    if set(cfg)!=expected:
        raise ValueError(f'Configuration must have exactly these sections: {sorted(expected)}')
    for section,fields in [('shared',SHARED_FIELDS),('chassis',CHASSIS_FIELDS)]:
        if set(cfg[section])!=fields:
            raise ValueError(f'{section} inputs differ from the schema: missing={sorted(fields-set(cfg[section]))}, unexpected={sorted(set(cfg[section])-fields)}')
    for section in ['shared','chassis','powertrain','lifter']:
        if not isinstance(cfg[section],dict):
            raise ValueError(f'{section} must be an object of named inputs.')
        for key,value in cfg[section].items():
            if type(value) not in (int,float) or not math.isfinite(value) or value < 0:
                raise ValueError(f'{section}.{key} must be a finite, nonnegative number.')
    for owner in REQUIRED:
        validate_outputs(owner,cfg['provisional_interfaces'][owner])
    opts=cfg['coupling']
    if type(opts['max_iterations']) is not int or opts['max_iterations']<1:
        raise ValueError('max_iterations must be a positive integer.')
    for key in ['relative_tolerance','absolute_tolerance']:
        value=opts[key]
        if type(value) not in (int,float) or not math.isfinite(value) or value<=0:
            raise ValueError(f'{key} must be a finite positive number.')
    return cfg
