"""Differentiable response equations for the published 20 mm entry MDF case.

All public responses are in the original scaled units and order. The optimizer
gets primal values from the independent subsystem models. This model supplies Jacobians.
"""

from typing import NamedTuple
import math

import torch

from . import system as M
from .beams import beam, support_extension, weak_rail, axial_envelope


class LiftOutputs(NamedTuple):
    mass: torch.Tensor
    raised_height: torch.Tensor
    collapsed_height: torch.Tensor
    energy_per_cycle: torch.Tensor
    cycle_time: torch.Tensor
    arm_length: torch.Tensor
    arm_depth: torch.Tensor
    plate_thickness: float


def tensor(value):
    return torch.as_tensor(value, dtype=torch.float64)


def stack(values):
    return torch.stack([tensor(v) for v in values])


def capacity(area, gyration, length, fixity, yield_stress, modulus):
    slenderness = length / gyration
    if slenderness >= math.sqrt(2 * math.pi**2 * fixity * modulus / yield_stress):
        return area * fixity * math.pi**2 * modulus / slenderness**2
    return area * (yield_stress - (yield_stress * slenderness / (2 * math.pi)) ** 2 / (fixity * modulus))


def lifter(x, wheelbase, track, top):
    config = M.lifter.BASELINE_INPUTS
    d, s = config["lifter"], config["shared"]
    length, depth, thick, angle, diameter, pitch, speed = x
    length, depth, thick, diameter, pitch = [v / 1000 for v in (length, depth, thick, diameter, pitch)]
    angle = torch.deg2rad(angle)
    plate, pin = d["plate_stack_m"], d["pin_diameter_m"]
    rho, modulus = d["steel_density_kg_m3"], d["steel_modulus_Pa"]
    frames, strength, buckling = d["frames"], d["strength_factor"], d["buckling_factor"]
    mu, mu_min = d["thread_friction"], d["thread_friction_min"]
    cosa = math.cos(math.radians(d["thread_half_angle_deg"]))
    available = s["pallet_underside_m"] - top - s["entry_gap_m"]
    up = available + s["entry_gap_m"] + d["lift_off_height_m"]
    raised = torch.asin((up - depth - plate) / length)
    collapsed = length * torch.sin(angle) + depth + plate
    stroke = length * (torch.cos(angle) - torch.cos(raised))
    mean_d, root_d = diameter - pitch / 2, diameter - pitch
    arms = 2 * frames * rho * length * depth * thick
    screws = frames * rho * math.pi * mean_d**2 / 4 * (stroke + d["screw_extra_length_m"])
    mass = arms + screws + d["platform_mass_kg"] + d["hardware_mass_kg"]
    moving = d["platform_mass_kg"] + arms / 2
    payload, gravity = s["payload_mass_kg"], s["gravity_m_s2"]
    weight = (payload + moving) * gravity
    raising = (pitch * cosa + math.pi * mu * mean_d) / (math.pi * mean_d * cosa - mu * pitch)
    lowering = (math.pi * mu * mean_d - pitch * cosa) / (math.pi * mean_d * cosa + mu * pitch)
    power = weight / torch.tan(angle) * mean_d * raising / 2 * speed / d["drive_efficiency"]
    time = 2 * math.pi * stroke / (pitch * speed)
    energy = (
        weight * (up - collapsed) * math.pi * mean_d * (raising + lowering) / (pitch * d["drive_efficiency"])
    )

    cases = M.lifter.case_arrays(d, config["assumed_partner_values"]["powertrain"])
    lifting = torch.tensor(cases.Angle.eq("min").to_numpy())
    ax, ay, kz, ex, ey = (tensor(cases[k].to_numpy()) for k in ("ax", "ay", "Kz", "ex", "ey"))
    theta = torch.where(lifting, angle, raised)
    c, u = torch.cos(theta), torch.sin(theta)
    spacing = length * c
    lever = s["payload_cg_height_m"] - (top + plate / 2 + depth / 2 + length * u)
    sides = []
    for sy in (-1, 1):
        fy = 0.5 + sy * ey / track
        loads = []
        for sx in (1, -1):
            fx = 0.5 + sx * ex / spacing
            loads.append(
                payload * kz * gravity * fx * fy
                + moving * kz * gravity / 4
                - sx * ax / spacing * payload * lever * fy
                - sy * ay / track * payload * lever * fx
            )
        front, rear = loads
        horizontal = -ax * (payload * fy + moving / 2)
        screw_force = (front + rear) * c / u
        Ax, Ay = screw_force - horizontal, rear - horizontal * u / c
        Ex, Ey = -Ax, front - rear + horizontal * u / c
        roller = front + horizontal * u / c
        pins = stack(
            [
                torch.hypot(Ax, Ay),
                torch.hypot(Ex, Ey),
                torch.hypot(horizontal, rear),
                torch.hypot(screw_force, roller),
                abs(front),
            ]
        )
        comp = stack([Ax * c + Ay * u, front * u, screw_force * c + roller * u, horizontal * c + rear * u])
        moment1 = abs(length * front * c / 2)
        moment2 = abs(length * (rear * c - horizontal * u) / 2)
        net_area, bending = thick * (depth - pin), 6 * depth / (thick * (depth**3 - pin**3))
        arm_stress = torch.maximum(
            comp[:2].abs().amax(0) / net_area + bending * moment1,
            comp[2:].abs().amax(0) / net_area + bending * moment2,
        )
        force = abs(screw_force)
        torque = torch.where(lifting, force * mean_d * raising / 2, 0.0)
        screw_stress = torch.hypot(
            4 * force / (math.pi * root_d**2), math.sqrt(3) * 16 * torque / (math.pi * root_d**3)
        )
        sides.append(
            [
                arm_stress.max(),
                comp.clamp_min(0).max(),
                pins.max(),
                screw_stress.max(),
                force.max(),
                torch.minimum(front, roller).min(),
            ]
        )
    arm, compression, pin_force, screw, force = [
        torch.maximum(a, b) for a, b in zip(sides[0][:5], sides[1][:5])
    ]
    contact = torch.minimum(sides[0][5], sides[1][5])
    arm_cap = capacity(
        depth * thick, thick / math.sqrt(12), length / 2, d["arm_end_constant"], d["arm_yield_Pa"], modulus
    )
    screw_cap = capacity(
        math.pi * root_d**2 / 4,
        root_d / 4,
        stroke + d["screw_extra_length_m"],
        d["screw_end_constant"],
        d["screw_yield_Pa"],
        modulus,
    )
    g = stack(
        [
            arm / (d["arm_yield_Pa"] / strength) - 1,
            buckling * compression / arm_cap - 1,
            4
            * pin_force
            / (d["pin_shear_planes"] * math.pi * pin**2)
            / (0.577 * d["pin_yield_Pa"] / strength)
            - 1,
            screw / (d["screw_yield_Pa"] / strength) - 1,
            buckling * force / screw_cap - 1,
            2 * force / (math.pi * mean_d * d["engaged_threads"] * pitch * d["bearing_pressure_Pa"]) - 1,
            pitch * cosa / (math.pi * mu_min * mean_d) - 1,
            time / d["lift_time_required_s"] - 1,
            collapsed / available - 1,
            (length * torch.cos(angle) + d["drive_end_allowance_m"]) / wheelbase - 1,
            (d["support_spacing_min_m"] ** 2 + (up - depth - plate) ** 2) / length**2 - 1,
            (pin + 2 * d["min_ligament_m"]) / depth - 1,
            -contact / (weight / 4),
        ]
    )
    outputs = LiftOutputs(mass, up, collapsed, energy, 2 * time, length, depth, plate)
    return mass + d["power_weight_kg_W"] * power, g, outputs


def powertrain(x, wheelbase, track, frame_mass, lift):
    s = M.powertrain.BASE
    E, v, G, r, T = x
    battery = 1000 * E / s.battery_wh_per_kg
    equipment = s.m_other_fixed + 2 * T / s.motor_nm_per_kg
    mass = frame_mass + lift.mass + s.m_payload + battery + equipment + s.m_unsprung
    cost = (
        s.battery_usd_per_kwh * E
        + 2 * s.motor_usd_per_nm * T
        + 2 * (s.gearhead_base_usd + s.gearhead_usd_per_ratio * G)
        + s.electronics_usd
    )
    flat = s.f_roll * mass * s.g
    ramp = mass * s.g * (s.f_roll * math.cos(s.grade_angle) + math.sin(s.grade_angle))
    peak = (mass * v / s.acceleration_time + ramp) * r / (2 * G * s.gear_efficiency)
    q = s.grade_distance_share
    rms = torch.hypot(math.sqrt(1 - q) * flat, math.sqrt(q) * ramp) * r / (2 * G * s.gear_efficiency)
    transit = s.leg_distance / v + s.acceleration_time
    eta = s.gear_efficiency * s.electrical_efficiency
    shift_energy = (
        s.n_legs * s.leg_distance * ((1 - q) * flat + q * ramp) / eta
        + s.n_legs * (mass * v * v / (2 * eta) + lift.energy_per_cycle)
        + s.auxiliary_watts * s.shift_seconds
    ) / 3.6e6
    vehicle = torch.hypot(wheelbase / 2 + s.chassis_long_offset, track / 2 + s.chassis_lateral_offset)
    pallet = math.hypot(
        s.pallet_length / 2 + s.pallet_placement_error, s.pallet_width / 2 + s.pallet_placement_error
    )
    radius = vehicle.clamp_min(pallet) + s.geometric_margin
    g = stack(
        [
            shift_energy / (s.depth_of_discharge * s.soh * E) - 1,
            rms / T - 1,
            G * v / (r * s.omega_max) - 1,
            transit / s.max_leg_seconds - 1,
            peak / (s.peak_multiplier * T) - 1,
            r / (s.rail_ground_clearance - 0.015) - 1,
            radius / (s.turning_area_width / 2) - 1,
            s.wheel_dynamic_factor * mass * s.g / (2 * s.wheel_rating_slope * r) - 1,
            s.n_legs * (transit + lift.cycle_time) / (s.shift_seconds * (1 - s.min_idle_fraction)) - 1,
        ]
    )
    return cost, g, battery, equipment


def chassis(x, lift, battery, equipment, frame_mass, area, extension):
    d, s = M.chassis.BASELINE_INPUTS["chassis"], M.SHARED
    p = M.chassis.BASELINE_INPUTS["assumed_partner_values"]["powertrain"]
    w, h, t, L, B = x
    rho, E, gravity = d["density_kg_m3"], d["young_modulus_Pa"], s["gravity_m_s2"]
    mu, mp = s["wheel_mass_kg"], s["payload_mass_kg"]
    I = (w * h**3 - (w - 2 * t) * (h - 2 * t) ** 3) / 12
    J = (h * w**3 - (h - 2 * t) * (w - 2 * t) ** 3) / 12
    Q = (w * h**2 - (w - 2 * t) * (h - 2 * t) ** 2) / 8
    Qw = (h * w**2 - (h - 2 * t) * (w - 2 * t) ** 2) / 8
    Hs = d["caster_tube_height_m"] + extension
    floor = s["ground_clearance_m"] + extension
    top, neutral = floor + h, floor + h / 2
    qa = rho * area
    extra = 4 * qa * extension
    allowance = d["bracket_mass_kg"] + extra
    ml, up, collapsed = lift.mass, lift.raised_height, lift.collapsed_height
    sprung = frame_mass + mp + ml + battery + equipment
    total = sprung + mu
    zb, zo = (d[k] + top - 0.220 for k in ("battery_cg_height_m", "equipment_cg_height_m"))
    zl, zp, zu = top + up / 2, s["payload_cg_height_m"], s["wheel_cg_height_m"]
    zextra = s["ground_clearance_m"] + extension / 2
    mass_z = (
        (frame_mass - extra) * neutral
        + extra * zextra
        + mp * zp
        + battery * zb
        + equipment * zo
        + ml * zl
        + mu * zu
    )
    mountspan = torch.sqrt(lift.arm_length**2 - (up - lift.arm_depth - lift.plate_thickness) ** 2)
    rear, front = (L - mountspan) / 2, (L + mountspan) / 2
    stations = [0 * L, L / 3, 2 * L / 3, L]
    exm, eym = d["payload_offset_x_m"], d["payload_offset_y_m"]
    ops = M.chassis.operating_conditions(d, p)
    ax, ay, kz, ex, ey, on, service = tensor(
        [
            (ax, ay, kz, ex, ey, on, service)
            for on in (0.0, 1.0)
            for _, _, ax, ay, kz, service in ops
            for ex in (-exm, 0.0, exm)
            for ey in (-eym, 0.0, eym)
        ]
    ).T
    ge = kz * gravity
    preload = (
        on
        * total
        * max(p["braking_accel_m_s2"], p["turning_accel_m_s2"])
        / (2 * d["drive_friction_coefficient"])
    )
    equip_moment = battery * (zb - neutral) + equipment * (zo - neutral)
    crossbars = []
    for j in range(4):
        m = (battery + equipment) / 2 if j in (1, 2) else 0.0
        load = m * ge
        couple = 0 * ay
        if j in (1, 2):
            load = load - (1 if j == 2 else -1) * ax * equip_moment / (L / 3)
            couple = ay * equip_moment / 2
        strong = beam(B, [(B / 2, load)], qa * ge, [(B / 2, couple)], E * I)
        # Horizontal crossbar load and its uniform self-inertia have the same sign.
        moment = abs(qa * ax * B**2 / 8 + m * ax * B / 4)
        shear = abs((qa * B + m) * ax / 2)
        crossbars.append(
            (strong, moment, shear, abs(ay) * (m + qa * B) / 2, (m + qa * B) * ax / 2, (m + qa * B) * ay / 2)
        )
    # The two mid-drive lateral reactions carry all sprung-mass lateral inertia.
    roll = sprung * ay * neutral + extra * ay * (zextra - neutral) + mu * ay * zu
    members = [(st, m, v, n) for st, m, v, n, _, _ in crossbars]
    rails = []
    for side, sy in enumerate((-1, 1)):
        fy = 0.5 + sy * ey / B
        loads, longitudinal, transverse = [], [], []
        for sx, pos in [(-1, rear), (1, front)]:
            fx = 0.5 + sx * ex / mountspan
            point_mass = mp * fx * fy + ml / 4
            load = (
                point_mass * ge
                - sx * ax / mountspan * (mp * (zp - neutral) * fy + ml * (zl - neutral) / 2)
                - sy * ay / B * (mp * (zp - neutral) * fx + ml * (zl - neutral) / 2)
            )
            loads.append((pos, load))
            longitudinal.append((pos, point_mass * ax))
            transverse.append((pos, point_mass * ay))
        for pos, (st, _, _, _, fx, fy_bar) in zip(stations, crossbars):
            loads.append((pos, st[3 + side]))
            longitudinal.append((pos, fx))
            transverse.append((pos, fy_bar))
        for pos in (stations[0], L):
            loads.append((pos, allowance * ge / 4))
            longitudinal.append((pos, allowance * ax / 4))
            transverse.append((pos, allowance * ay / 4))
        drive = sum(force for _, force in longitudinal) + qa * ax * L
        loads.append((L / 2, -sy * roll / B - preload))
        end_moment = extra * ax * (zextra - neutral) / 4
        couples = [(0 * L, end_moment), (L / 2, drive * neutral + mu * ax * zu / 2), (L, end_moment)]
        st = beam(L, loads, qa * ge, couples, E * I)
        weak_m, weak_v = weak_rail(L, transverse, qa * ay)
        axial = axial_envelope(L, longitudinal + [(L / 2, -drive)], qa * ax)
        rails.append(st)
        members.append((st, weak_m, weak_v, axial))
    allow = d["effective_yield_Pa"] / d["strength_factor"]
    stress = []
    for st, weak_m, weak_v, axial in members:
        normal = st[0] * h / (2 * I) + weak_m * w / (2 * J) + axial / area
        stress.append(
            torch.sqrt(normal**2 + 3 * ((st[1] * Q / (2 * t * I)) ** 2 + (weak_v * Qw / (2 * t * J)) ** 2))
        )
    reactions = stack([r[k] for r in rails for k in (3, 4)])
    slenderness = 2 * Hs / torch.sqrt(torch.minimum(I, J) / area)
    Sy = d["effective_yield_Pa"]
    pcr = torch.where(
        slenderness >= math.sqrt(2 * math.pi**2 * E / Sy),
        math.pi**2 * E * area / slenderness**2,
        area * (Sy - Sy**2 * slenderness**2 / (4 * math.pi**2 * E)),
    )
    caster = torch.maximum(
        reactions.abs() / area, allow * d["strength_factor"] * reactions.clamp_min(0) / pcr
    )
    sag = (
        stack([r[2] for r in rails]).amax(0)
        + stack([q[0][2] for q in crossbars]).amax(0)
        + reactions.clamp_min(0).amax(0) * Hs / (E * area)
    )
    cost = d["tube_price_USD_kg"] * (frame_mass - d["bracket_mass_kg"]) / d["material_use_fraction"]
    checks = stack(
        [
            stack(stress).max() - allow,
            sag[service.bool()].max() - d["deflection_limit_m"],
            sag.max() + d["minimum_ground_gap_m"] - floor,
            d["stability_factor"] * p["braking_accel_m_s2"] * mass_z / total
            - gravity * (L / 2 - mp * exm / total),
            d["stability_factor"] * p["turning_accel_m_s2"] * mass_z / total
            - gravity * (B / 2 - mp * eym / total),
            top + collapsed + s["entry_gap_m"] - s["pallet_underside_m"],
            cost - d["cost_limit_USD"],
            2 * eym - B,
            2 * exm - L,
            2 * t + d["minimum_inside_m"] - w,
            2 * t + d["minimum_inside_m"] - h,
            caster.max() - allow,
            d["minimum_caster_load_N"] - (reactions + mu * ge / 4).min(),
        ]
    )
    return checks / tensor(M.CHASSIS_SCALES)


def responses(z, kink_side="right"):
    x = tensor(M.LOWER) + z * tensor(M.UPPER - M.LOWER)
    xc = x[:5] / 1000
    w, h, t, L, B = xc
    d = M.chassis.BASELINE_INPUTS["chassis"]
    extension = support_extension(h, kink_side)
    top = M.SHARED["ground_clearance_m"] + extension + h
    area = w * h - (w - 2 * t) * (h - 2 * t)
    mass = d["density_kg_m3"] * area * (2 * L + 4 * B + 4 * extension) + d["bracket_mass_kg"]
    Jl, gl, lift = lifter(x[5:12], L, B, top)
    Jp, gp, battery, equipment = powertrain(x[12:], L, B, mass, lift)
    gc = chassis(xc, lift, battery, equipment, mass, area, extension)
    f = mass / M.F_REF["chassis"] + Jl / M.F_REF["lifter"] + Jp / M.F_REF["powertrain"]
    return torch.cat([f.reshape(1), gc, gl, gp])


def values_jacobian(z, kink_side="right"):
    point = tensor(z).detach().requires_grad_(True)
    out = responses(point, kink_side)
    (jac,) = torch.autograd.grad(
        out, point, grad_outputs=torch.eye(len(out), dtype=torch.float64), is_grads_batched=True
    )
    return out.detach().numpy(), jac.detach().numpy()
