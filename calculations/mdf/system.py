"""Couple frame geometry, lifter, powertrain and loaded frame in one feed-forward pass."""

from copy import deepcopy
from dataclasses import replace

import numpy as np

from calculations.chassis import model as chassis
from calculations.lifter import lifter_optimization as lifter
from . import powertrain

NAMES = [
    "w",
    "h",
    "t",
    "L",
    "B",
    "L_arm",
    "b_arm",
    "t_arm",
    "theta_min",
    "d",
    "p",
    "w_scr",
    "E_cap",
    "v",
    "G",
    "r_w",
    "T_rated",
]
LOWER = np.r_[chassis.LOWER_MM, lifter.LOWER, powertrain.BOUNDS[:, 0]]
UPPER = np.r_[chassis.UPPER_MM, lifter.UPPER, powertrain.BOUNDS[:, 1]]
X_ALONE = np.r_[
    chassis.REFERENCE_DESIGN_MM, lifter.REFERENCE_X, [2.7180599, 0.8633156, 13.3355701, 0.0873062, 0.8869452]
]
F_REF = dict(chassis=10.917621552, lifter=35.599307513, powertrain=1374.0463)
SHARED = chassis.BASELINE_INPUTS["shared"]
CHASSIS_SCALES = chassis.response_scales()
G_LABELS = [f"{prefix}.g{i + 1}" for prefix, count in [("c", 13), ("l", 13), ("p", 9)] for i in range(count)]


def to_x(z):
    return LOWER + np.asarray(z) * (UPPER - LOWER)


def to_z(x):
    return (np.asarray(x) - LOWER) / (UPPER - LOWER)


def analyze(x):
    """Evaluate the owners' three subsystem models for the 20 mm entry case."""
    xc, xl, xp = np.split(np.asarray(x, dtype=float), [5, 12])
    width, height, wall, length, track = xc / 1000
    frame_inputs = deepcopy(chassis.BASELINE_INPUTS)
    frame = frame_inputs["chassis"]
    area = width * height - (width - 2 * wall) * (height - 2 * wall)
    extension = max(0, 0.100 - height)
    frame_mass = (
        frame["density_kg_m3"] * area * (2 * length + 4 * track + 4 * extension) + frame["bracket_mass_kg"]
    )
    top = SHARED["ground_clearance_m"] + extension + height

    # The lifter receives its available space from the chassis.
    lift_inputs = deepcopy(lifter.BASELINE_INPUTS)
    lift_inputs["assumed_partner_values"]["chassis"].update(
        height_available_m=SHARED["pallet_underside_m"] - top - SHARED["entry_gap_m"],
        length_available_m=length,
        frame_spacing_m=track,
        chassis_top_m=top,
    )
    lift = lifter.evaluate(xl, lift_inputs, detail=False)
    out = lift["outputs"]

    # The powertrain carries both masses and supplies the lift cycle energy.
    drive_inputs = replace(
        powertrain.BASE,
        m_frame=frame_mass,
        m_lifter=out["structural_mass_kg"],
        lift_energy=out["cycle_energy_J"],
        lift_cycle_time=out["cycle_time_s"],
        wheelbase=length,
        track=track,
    )
    drive = powertrain.evaluate_powertrain(xp, drive_inputs)

    # Return motor, battery and lifter loads to the two-state frame analysis.
    partners = frame_inputs["assumed_partner_values"]
    partners["lifter"].update(
        {
            key: out[key]
            for key in (
                "structural_mass_kg",
                "lowered_height_m",
                "raised_height_m",
                "arm_length_m",
                "arm_depth_m",
                "plate_thickness_m",
            )
        }
    )
    partners["powertrain"].update(
        battery_mass_kg=drive["battery_mass"],
        equipment_mass_kg=drive_inputs.m_other_fixed + drive["motor_mass_both"],
    )
    frame_residuals = chassis.evaluate_settings(xc, frame_inputs)["residuals"]
    mass = frame_residuals[0]
    score = (
        mass / F_REF["chassis"]
        + lift["objective"] / F_REF["lifter"]
        + drive["cost_usd"] / F_REF["powertrain"]
    )
    return dict(
        f=score,
        g=np.r_[frame_residuals[1:] / CHASSIS_SCALES, lift["residuals"], drive["gn"]],
        m_f=mass,
        m_l=out["structural_mass_kg"],
        J_p=drive["cost_usd"],
    )
