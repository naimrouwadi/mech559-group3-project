"""Frame mass, load cases and engineering requirements for the Group 3 chassis."""

from copy import deepcopy
from math import pi, sqrt

import numpy as np
import pandas as pd

VARIABLES = ["w", "h", "t", "L", "B"]
DESIGN_KEYS = ["tube_width_m", "tube_height_m", "wall_thickness_m", "wheelbase_m", "track_width_m"]
# Track search floor only; actual component fit remains to be validated.
LOWER_MM = np.array([20.0, 40.0, 2.0, 900.0, 400.0])
UPPER_MM = np.array([80.0, 150.0, 6.0, 1200.0, 850.0])
FEASIBILITY_TOL = 1e-8
ACTIVITY_TOL = 1e-5


BASELINE_INPUTS = {
    "shared": {
        "payload_mass_kg": 500.0,
        "gravity_m_s2": 9.81,
        "ground_clearance_m": 0.12,
        "pallet_underside_m": 0.4,
        "entry_gap_m": 0.02,
        "payload_cg_height_m": 1.18,
        "wheel_mass_kg": 14.0,
        "wheel_cg_height_m": 0.075,
    },
    "chassis": {
        "tube_width_m": 0.05,
        "tube_height_m": 0.1,
        "wall_thickness_m": 0.004,
        "wheelbase_m": 1.05,
        "track_width_m": 0.7,
        "density_kg_m3": 2710.0,
        "young_modulus_Pa": 69000000000.0,
        "effective_yield_Pa": 100000000.0,
        "strength_factor": 1.5,
        "bracket_mass_kg": 6.0,
        "payload_offset_x_m": 0.1,
        "payload_offset_y_m": 0.08,
        "deflection_limit_m": 0.002,
        "impact_vertical_multiplier": 1.5,
        # Sprint 4 physics additions (set both to 0 to recover Sprint 3).
        # Friction between drive wheel and floor. It sets the drive-wheel
        # preload and the largest acceleration the wheels can grip.
        # 0.0 switches the drive-wheel force off (casters carry everything).
        "drive_friction_coefficient": 0.8,
        "minimum_caster_load_N": 150.0,
        "minimum_ground_gap_m": 0.03,
        "minimum_inside_m": 0.01,
        "caster_tube_height_m": 0.02,
        "battery_cg_height_m": 0.17,
        "equipment_cg_height_m": 0.23,
        "stability_factor": 1.5,
        "tube_price_USD_kg": 8.0,
        "material_use_fraction": 0.85,
        "cost_limit_USD": 3000.0,
    },
    "assumed_partner_values": {
        "powertrain": {
            "battery_mass_kg": 21.875,
            "equipment_mass_kg": 40.57142857142857,
            "braking_accel_m_s2": 1.5,
            "turning_accel_m_s2": 1.0,
        },
        "lifter": {
            "structural_mass_kg": 48.19962249245495,
            "lowered_height_m": 0.1483963474507401,
            "raised_height_m": 0.21,
            "arm_length_m": 0.75,
            "arm_depth_m": 0.05,
            "plate_thickness_m": 0.02,
        },
    },
}

# Stored regression target only; the optimization solves for its own design.
REFERENCE_DESIGN_MM = np.array([32.36023387238132, 64.42544864612249, 2.0, 900.0, 736.7452948938935])

MODEL_REVISION = "sprint4-grip-limited-drive-force-contact-reserve-v7"
MEMBERS = [
    "Left rail",
    "Right rail",
    "Rear crossbar",
    "Middle crossbar 1",
    "Middle crossbar 2",
    "Front crossbar",
]


def beam(span, loads, q, E, I, couples=()):
    """Exact simply-supported Euler--Bernoulli beam, signed forces/couples.

    Positive P is downward. Positive C raises RA and reduces RB by C/span.
    Tuple: |M|max, |V|max, |v|max, RA, RB, force error, moment error.
    """
    loads = tuple((float(a), float(P)) for a, P in loads if P != 0)
    couples = tuple((float(a), float(C)) for a, C in couples if C != 0)
    RA = q * span / 2 + sum(P * (span - a) / span for a, P in loads) + sum(C for a, C in couples) / span
    RB = q * span + sum(P for a, P in loads) - RA
    c1 = (
        -(
            RA * span**3 / 6
            - q * span**4 / 24
            - sum(P * (span - a) ** 3 / 6 for a, P in loads)
            - sum(C * (span - a) ** 2 / 2 for a, C in couples)
        )
        / span
    )
    breaks = sorted(
        {0.0, span, *[a for a, P in loads if 0 < a < span], *[a for a, C in couples if 0 < a < span]}
    )
    mm = vv = dd = 0.0
    for left, right in zip(breaks[:-1], breaks[1:]):
        ps = [(a, P) for a, P in loads if a <= left]
        cs = [(a, C) for a, C in couples if a <= left]
        p0 = sum(P for a, P in ps)
        p1 = sum(P * a for a, P in ps)
        c0 = sum(C for a, C in cs)
        a2 = -q / 2
        a1 = RA - p0
        a0 = p1 - c0
        points = [left, right]
        if q and left < a1 / q < right:
            points.append(a1 / q)
        mm = max(mm, max(abs((a2 * u + a1) * u + a0) for u in points))
        vv = max(vv, abs(a1 - q * left), abs(a1 - q * right))
        coeff = np.trim_zeros(
            np.array(
                [
                    -q / 6,
                    (RA - p0) / 2,
                    p1 - c0,
                    c1 - sum(P * a * a / 2 for a, P in ps) + sum(C * a for a, C in cs),
                ]
            ),
            "f",
        )
        roots = np.roots(coeff) if len(coeff) > 1 else []
        points = [left, right] + [
            float(z.real) for z in roots if abs(z.imag) < 1e-8 and left < z.real < right
        ]
        for u in points:
            v = (
                RA * u**3 / 6
                - q * u**4 / 24
                + c1 * u
                - sum(P * (u - a) ** 3 / 6 for a, P in ps)
                - sum(C * (u - a) ** 2 / 2 for a, C in cs)
            ) / (E * I)
            dd = max(dd, abs(v))
    return (
        mm,
        vv,
        dd,
        RA,
        RB,
        abs(RA + RB - q * span - sum(P for a, P in loads)),
        abs(RB * span - q * span**2 / 2 - sum(P * a for a, P in loads) + sum(C for a, C in couples)),
    )


def displacement_at(u, span, loads, q, E, I, couples=()):
    RA = q * span / 2 + sum(P * (span - a) / span for a, P in loads) + sum(C for a, C in couples) / span
    c1 = (
        -(
            RA * span**3 / 6
            - q * span**4 / 24
            - sum(P * (span - a) ** 3 / 6 for a, P in loads)
            - sum(C * (span - a) ** 2 / 2 for a, C in couples)
        )
        / span
    )
    return (
        RA * u**3 / 6
        - q * u**4 / 24
        + c1 * u
        - sum(P * max(u - a, 0.0) ** 3 / 6 for a, P in loads)
        - sum(C * max(u - a, 0.0) ** 2 / 2 for a, C in couples)
    ) / (E * I)


def center_supported_beam(span, loads, q, E, I):
    """Two beam arms with lateral displacement/rotation referenced at midspan.

    The ideal frame connection transfers each arm's root bending moment.
    This is a member-level load-transfer model, not a wheel-joint stiffness solve.
    End lateral forces are zero; root force and moment balance the applied loads.
    """
    center = span / 2
    peaks = []
    for reflect in [False, True]:
        arm = [
            (span - a if reflect else a, P)
            for a, P in loads
            if (a > center if reflect else a < center) and P != 0
        ]
        ell = center
        c1 = q * ell**3 / 6 + sum(P * (ell - a) ** 2 / 2 for a, P in arm)
        c0 = q * ell**4 / 24 + sum(P * (ell - a) ** 3 / 6 for a, P in arm) - c1 * ell
        breaks = sorted({0.0, ell, *[a for a, P in arm if 0 < a < ell]})
        mm = vv = dd = 0.0
        for left, right in zip(breaks[:-1], breaks[1:]):
            ps = [(a, P) for a, P in arm if a <= left]
            p0 = sum(P for a, P in ps)
            p1 = sum(P * a for a, P in ps)
            points = [left, right]
            if q and left < -p0 / q < right:
                points.append(-p0 / q)
            mm = max(mm, *[abs(-q * x * x / 2 - sum(P * (x - a) for a, P in ps)) for x in points])
            vv = max(vv, abs(-q * left - p0), abs(-q * right - p0))
            poly = np.trim_zeros(np.array([-q / 6, -p0 / 2, p1, c1 - sum(P * a * a / 2 for a, P in ps)]), "f")
            roots = np.roots(poly) if len(poly) > 1 else []
            points = [left, right] + [
                float(z.real) for z in roots if abs(z.imag) < 1e-8 and left < z.real < right
            ]
            for x in points:
                val = (-q * x**4 / 24 - sum(P * (x - a) ** 3 / 6 for a, P in ps) + c1 * x + c0) / (E * I)
                dd = max(dd, abs(val))
        peaks.append((mm, vv, dd))
    return (*np.max(peaks, axis=0), 0.0, 0.0, 0.0, 0.0)


def axial_peak(span, loads, q=0.0):
    pts = sorted({0.0, span, *[a for a, P in loads]})
    return max(
        [0.0]
        + [abs(q * u + sum(P for a, P in loads if a < u)) for u in pts]
        + [abs(q * u + sum(P for a, P in loads if a <= u)) for u in pts]
    )


def drive_preload(design, power, total_mass):
    """Sprint 4: spring preload per drive wheel, sized for the hardest single manoeuvre.

    Two drive wheels must grip:  2*mu*N_d = m_total*a_max,  a_max = max(a_x, a_y).
    Zero friction input switches the drive-wheel force off.
    """
    mu_f = design.get("drive_friction_coefficient", 0.0)
    if not mu_f:
        return 0.0
    return total_mass * max(abs(power["braking_accel_m_s2"]), abs(power["turning_accel_m_s2"])) / (2 * mu_f)


def operating_conditions(design, power):
    """Ten labeled conditions, each evaluated at nine payload positions.

    Sprint 4: with the drive-wheel force on, the wheels cannot grip more than
    a_max in total, so the combined cases keep their direction and are scaled
    to a total acceleration of a_max.
    """
    ax, ay = power["braking_accel_m_s2"], power["turning_accel_m_s2"]
    grip = (
        max(abs(ax), abs(ay)) / sqrt(ax**2 + ay**2) if design.get("drive_friction_coefficient", 0.0) else 1.0
    )
    rows = [
        ("Static", "Static", 0.0, 0.0, 1.0, True),
        ("Brake +x", "Braking", ax, 0.0, 1.0, True),
        ("Brake -x", "Braking", -ax, 0.0, 1.0, True),
        ("Turn +y", "Turning", 0.0, ay, 1.0, True),
        ("Turn -y", "Turning", 0.0, -ay, 1.0, True),
    ]
    for sx in [1, -1]:
        for sy in [1, -1]:
            rows.append(
                (f"Brake {sx:+d}x + turn {sy:+d}y", "Combined", grip * sx * ax, grip * sy * ay, 1.0, True)
            )
    rows.append(("Vertical bump", "Impact", 0.0, 0.0, design.get("impact_vertical_multiplier", 1.5), False))
    return rows


def _evaluate_drive_state(shared, design, interfaces):
    s, d = shared, design
    power, lift = interfaces["powertrain"], interfaces["lifter"]
    w, h, t, L, B = (d[key] for key in DESIGN_KEYS)
    E, rho, g = d["young_modulus_Pa"], d["density_kg_m3"], s["gravity_m_s2"]
    if min(w, h, t, L, B) <= 0 or 2 * t >= min(w, h):
        raise ValueError("Invalid tube/domain")
    A = w * h - (w - 2 * t) * (h - 2 * t)
    I = (w * h**3 - (w - 2 * t) * (h - 2 * t) ** 3) / 12
    J = (h * w**3 - (h - 2 * t) * (w - 2 * t) ** 3) / 12  # weak-axis second moment, NOT torsion constant
    Q = (w * h * h - (w - 2 * t) * (h - 2 * t) ** 2) / 8
    Qw = (h * w * w - (h - 2 * t) * (w - 2 * t) ** 2) / 8
    extension = max(0.0, 0.100 - h)
    Hs = d["caster_tube_height_m"] + extension
    cg = s["ground_clearance_m"] + extension
    ztop = cg + h
    zref = cg + h / 2
    extra = 4 * rho * A * extension
    zextra = s["ground_clearance_m"] + extension / 2
    allowance = d["bracket_mass_kg"] + extra
    tube_mass = rho * A * (2 * L + 4 * B)
    mf = tube_mass + allowance
    mp, mu = s["payload_mass_kg"], s["wheel_mass_kg"]
    mb, mo, ml = power["battery_mass_kg"], power["equipment_mass_kg"], lift["structural_mass_kg"]
    sprung = mf + mp + mb + mo + ml
    total = sprung + mu
    Nd_full = drive_preload(d, power, total)  # Sprint 4: spring preload per drive wheel
    Nd = (
        d.get("drive_force_factor", 1.0) * Nd_full
    )  # upward force on each rail at L/2 (factor 0 = wheel unloaded)
    reserve = d.get("minimum_caster_load_N", 0.0)  # Sprint 4: required caster contact force
    # Partner CGs retain their baseline offsets from the chassis top; payload
    # uses the prescribed absolute CG envelope, as in the approved model.
    zb = d["battery_cg_height_m"] + (ztop - 0.220)
    zo = d["equipment_cg_height_m"] + (ztop - 0.220)
    zl = ztop + lift["raised_height_m"] / 2
    zp = s["payload_cg_height_m"]
    zu = s["wheel_cg_height_m"]
    mass_z = (
        (tube_mass + d["bracket_mass_kg"]) * zref
        + extra * zextra
        + mp * zp
        + mb * zb
        + mo * zo
        + ml * zl
        + mu * zu
    )
    zcg = mass_z / total
    rise = lift["raised_height_m"] - lift["arm_depth_m"] - lift["plate_thickness_m"]
    mountspan = sqrt(lift["arm_length_m"] ** 2 - rise**2)
    rear = (L - mountspan) / 2
    mountx = [rear, rear + mountspan]
    barx = [0.0, L / 3, 2 * L / 3, L]
    if rear < 0:
        raise ValueError("Lifter span exceeds chassis length")
    q = rho * A * g
    qa = rho * A
    allow = d["effective_yield_Pa"] / d["strength_factor"]
    exm, eym = d["payload_offset_x_m"], d["payload_offset_y_m"]
    operations = operating_conditions(d, power)
    member_rows = []
    case_rows = []
    support_rows = []
    beam_inputs = []
    balance = []
    lam = 2 * Hs / sqrt(min(I, J) / A)  # conservative cantilever effective length
    Sy = d["effective_yield_Pa"]
    transition = sqrt(2 * pi * pi * E / Sy)
    pcr = pi * pi * E * A / lam**2 if lam >= transition else A * (Sy - Sy**2 * lam**2 / (4 * pi * pi * E))
    case = 0
    for op, family, ax, ay, kz, service in operations:
        ge = kz * g
        q = qa * ge
        for ex in [-exm, 0.0, exm]:
            for ey in [-eym, 0.0, eym]:
                case += 1
                # Inertial moments are applied through the actual pair of lifter mounts;
                # physical CG offsets are never overwritten for the tipping checks.
                pv = [[], []]
                horizontal_x = [[], []]
                horizontal_y = [[], []]
                for side, signy in enumerate([-1, 1]):
                    for signx, xx in zip([-1, 1], mountx):
                        fx, fy = 0.5 + signx * ex / mountspan, 0.5 + signy * ey / B
                        # Linear signed superposition: gravity once; no artificial ax*ay product.
                        P = mp * ge * fx * fy + ml * ge / 4
                        P -= signx * ax / mountspan * (mp * (zp - zref) * fy + ml * (zl - zref) / 2)
                        P -= signy * ay / B * (mp * (zp - zref) * fx + ml * (zl - zref) / 2)
                        pv[side].append((xx, P))
                        mpart = mp * (0.5 + signx * ex / mountspan) * (0.5 + signy * ey / B) + ml / 4
                        horizontal_x[side].append((xx, mpart * ax))
                        horizontal_y[side].append((xx, mpart * ay))
                bars = []
                bar_horizontal = []
                bar_masses = []
                for j, xx in enumerate(barx):
                    component_mass = (mb + mo) / 2 if j in [1, 2] else 0.0
                    bar_masses.append(component_mass + qa * B)
                    # Longitudinal overturning of equipment is transmitted between
                    # its two real crossbars; transverse overturning is a point couple.
                    signx = -1 if j == 1 else 1
                    P = component_mass * ge
                    if j in [1, 2]:
                        P -= signx * ax * (mb * (zb - zref) + mo * (zo - zref)) / (L / 3)
                    loads = [(B / 2, P)] if j in [1, 2] else []
                    couples = [(B / 2, ay * (mb * (zb - zref) + mo * (zo - zref)) / 2)] if j in [1, 2] else []
                    wh = beam(B, [(B / 2, component_mass * ax)] if component_mass else [], qa * ax, E, J)
                    bar_horizontal.append(wh)
                    bars.append([loads, couples])
                    for side in [0, 1]:
                        horizontal_x[side].append((xx, wh[3 + side]))
                        horizontal_y[side].append((xx, bar_masses[-1] * ay / 2))
                weak_rails = []
                drive = []
                for side in [0, 1]:
                    horizontal_x[side] += [(0.0, allowance * ax / 4), (L, allowance * ax / 4)]
                    horizontal_y[side] += [(0.0, allowance * ay / 4), (L, allowance * ay / 4)]
                    weak_rails.append(
                        center_supported_beam(L, horizontal_y[side], qa * ay, E, J) if ay else (0.0,) * 7
                    )
                    drive.append(sum(P for xx, P in horizontal_x[side]) + qa * ax * L)
                # Turning reaction at the middle drives. Transfer its ground-to-frame
                # roll moment as a zero-net vertical force pair between the rails.
                # The existing extra-support and wheel-inertia moment terms are retained.
                lateral_drive = [sum(P for xx, P in horizontal_y[side]) + qa * ay * L for side in [0, 1]]
                drive_roll = sum(lateral_drive) * zref + extra * ay * (zextra - zref) + mu * ay * zu
                bar_results = []
                for j, (loads, couples) in enumerate(bars):
                    strong = beam(B, loads, q, E, I, couples)
                    weak = bar_horizontal[j]
                    axial = abs(ay) * (bar_masses[j] / 2)
                    bar_results.append((strong, weak, axial))
                rails = []
                mount_sag = 0.0
                for side in [0, 1]:
                    loads = pv[side] + [(xx, bar_results[j][0][3 + side]) for j, xx in enumerate(barx)]
                    loads += [(0.0, allowance * ge / 4), (L, allowance * ge / 4)]
                    loads += [(L / 2, (1 if side == 0 else -1) * drive_roll / B)]
                    loads += [(L / 2, -Nd)]
                    couples = []
                    if ax:
                        couples = [
                            (L / 2, drive[side] * zref + mu / 2 * ax * zu),
                            (0.0, extra / 4 * ax * (zextra - zref)),
                            (L, extra / 4 * ax * (zextra - zref)),
                        ]
                    strong = beam(L, loads, q, E, I, couples)
                    axial = (
                        axial_peak(L, horizontal_x[side] + [(L / 2, -drive[side])], qa * ax) if ax else 0.0
                    )
                    rails.append((strong, weak_rails[side], axial))
                    for xx in mountx:
                        mount_sag = max(mount_sag, abs(displacement_at(xx, L, loads, q, E, I, couples)))
                    beam_inputs.append(
                        dict(
                            Case=case,
                            Member=MEMBERS[side],
                            span=L,
                            loads=loads,
                            q=q,
                            couples=couples,
                            horizontal_loads=horizontal_y[side] if ay else [],
                            horizontal_q=qa * ay,
                            axial=axial,
                            horizontal_support="middle",
                        )
                    )
                for j, (loads, couples) in enumerate(bars):
                    beam_inputs.append(
                        dict(
                            Case=case,
                            Member=MEMBERS[j + 2],
                            span=B,
                            loads=loads,
                            q=q,
                            couples=couples,
                            horizontal_loads=[(B / 2, ((mb + mo) / 2) * ax)] if j in [1, 2] else [],
                            horizontal_q=qa * ax,
                            axial=bar_results[j][2],
                        )
                    )
                results = rails + bar_results
                stresses = []
                for name, (st, wh, N) in zip(MEMBERS, results):
                    normal = st[0] * h / (2 * I) + wh[0] * w / (2 * J) + N / A
                    tau1 = st[1] * Q / (I * 2 * t)
                    tau2 = wh[1] * Qw / (J * 2 * t)
                    stress = sqrt(normal**2 + 3 * (tau1 * tau1 + tau2 * tau2))
                    stresses.append(stress)
                    member_rows.append(
                        [
                            case,
                            op,
                            ex * 1000,
                            ey * 1000,
                            name,
                            *st,
                            wh[0],
                            wh[1],
                            wh[2],
                            N,
                            normal,
                            tau1,
                            tau2,
                            stress,
                        ]
                    )
                corners = [rails[side][0][3 + end] for end in [0, 1] for side in [0, 1]]
                caster_demands = []
                ratios = []
                shorten = []
                for end in [0, 1]:
                    for side in [0, 1]:
                        R = rails[side][0][3 + end]
                        H = 0.0
                        M = 0.0
                        sigma = sqrt(
                            (abs(R) / A + abs(M) * w / (2 * J)) ** 2 + 3 * (H * Qw / (J * 2 * t)) ** 2
                        )
                        buck = d["strength_factor"] * max(R, 0) / pcr
                        caster_demands.append(max(sigma, allow * buck))
                        ratios.append(buck)
                        shorten.append(max(R, 0) * Hs / (E * A))
                        support_rows.append(
                            [
                                case,
                                op,
                                end,
                                side,
                                R,
                                H,
                                M,
                                R / A / 1e6,
                                sigma / 1e6,
                                buck,
                                shorten[-1] * 1000,
                                R + mu * ge / 4,
                            ]
                        )
                delta = max(st[0][2] for st in rails) + max(st[0][2] for st in bar_results) + max(shorten)
                mount_sag += max(shorten)
                lateral = max(st[1][2] for st in rails) + max(st[1][2] for st in bar_results)
                case_rows.append(
                    [
                        case,
                        op,
                        ax,
                        ay,
                        ex * 1000,
                        ey * 1000,
                        max(stresses) / 1e6,
                        delta * 1000,
                        min(corners),
                        max(corners),
                        max(caster_demands) / 1e6,
                        max(ratios),
                        mount_sag * 1000,
                        lateral * 1000,
                        family,
                        kz,
                        service,
                    ]
                )
                fx = sum(corners) + 2 * Nd - sprung * ge
                mx = (
                    sum(corners[end * 2 + 1] * B / 2 - corners[end * 2] * B / 2 for end in [0, 1])
                    - mp * ge * ey
                    + ay * mass_z
                )
                my = (corners[2] + corners[3]) * L + Nd * L - sprung * ge * L / 2 - mp * ge * ex + ax * mass_z
                for name, err, unit in [
                    ("Supported weight", fx, "N"),
                    ("Roll moment", mx, "N m"),
                    ("Pitch moment", my, "N m"),
                ]:
                    balance.append(
                        [case, op, name, abs(err), 1e-6, unit, "Pass" if abs(err) < 1e-6 else "Fail"]
                    )
    members = pd.DataFrame(
        member_rows,
        columns=[
            "Case",
            "Operation",
            "ex [mm]",
            "ey [mm]",
            "Member",
            "M",
            "V",
            "Deflection",
            "RA",
            "RB",
            "Force error",
            "Moment error",
            "Weak moment",
            "Weak shear",
            "Lateral deflection",
            "Axial force",
            "Bending",
            "Shear",
            "Weak shear stress",
            "Stress bound",
        ],
    )
    cases = pd.DataFrame(
        case_rows,
        columns=[
            "Case",
            "Operation",
            "ax",
            "ay",
            "ex [mm]",
            "ey [mm]",
            "Stress bound [MPa]",
            "Deflection bound [mm]",
            "Smallest support [N]",
            "Largest support [N]",
            "Caster strength demand [MPa]",
            "Caster buckling utilization",
            "Mount sag [mm]",
            "Lateral displacement estimate [mm]",
            "Family",
            "Vertical multiplier",
            "Service sag checked",
        ],
    )
    supports = pd.DataFrame(
        support_rows,
        columns=[
            "Case",
            "Operation",
            "End",
            "Side",
            "Vertical [N]",
            "Lateral [N]",
            "Bending moment [Nm]",
            "Compression [MPa]",
            "Combined stress [MPa]",
            "Buckling utilization",
            "Shortening [mm]",
            "Wheel normal [N]",
        ],
    )
    equilibrium = pd.DataFrame(
        balance, columns=["Case", "Operation", "Verification", "Error", "Tolerance", "Unit", "Result"]
    )
    if not equilibrium.Result.eq("Pass").all():
        raise AssertionError(equilibrium.loc[equilibrium.Result.ne("Pass")].to_string())
    normal = cases.loc[cases["Service sag checked"]]
    bump = cases.loc[cases.Family.eq("Impact")]
    stress = cases["Stress bound [MPa]"].max() * 1e6
    delta = normal["Deflection bound [mm]"].max() / 1000
    delta_all = cases["Deflection bound [mm]"].max() / 1000
    wheel_min = supports["Wheel normal [N]"].min()
    Rmax = cases["Largest support [N]"].max()
    Rmin = cases["Smallest support [N]"].min()
    caster = cases["Caster strength demand [MPa]"].max() * 1e6
    cost = d["tube_price_USD_kg"] * (tube_mass + extra) / d["material_use_fraction"]
    xcg, ycg = mp * exm / total, mp * eym / total
    # Keep the optimizer and the printed table on the same thirteen checks.
    # Compare in SI units first, then convert lengths and stresses for display.
    checks = pd.DataFrame(
        [
            ("Frame combined stress", stress, "<=", allow, "MPa"),
            ("Normal-operation sag bound", delta, "<=", d["deflection_limit_m"], "mm"),
            ("Ground gap, all cases", cg - delta_all, ">=", d["minimum_ground_gap_m"], "mm"),
            (
                "Braking stability",
                d["stability_factor"] * power["braking_accel_m_s2"] * zcg,
                "<=",
                g * (L / 2 - xcg),
                "m2/s2",
            ),
            (
                "Turning stability",
                d["stability_factor"] * power["turning_accel_m_s2"] * zcg,
                "<=",
                g * (B / 2 - ycg),
                "m2/s2",
            ),
            (
                "Pallet entry",
                ztop + lift["lowered_height_m"] + s["entry_gap_m"],
                "<=",
                s["pallet_underside_m"],
                "mm",
            ),
            ("Tube material cost", cost, "<=", d["cost_limit_USD"], "USD"),
            ("Lateral payload offset", 2 * eym, "<=", B, "mm"),
            ("Longitudinal payload offset", 2 * exm, "<=", L, "mm"),
            ("Inside tube width", w - 2 * t, ">=", d["minimum_inside_m"], "mm"),
            ("Inside tube height", h - 2 * t, ">=", d["minimum_inside_m"], "mm"),
            ("Caster combined strength/buckling", caster, "<=", allow, "MPa"),
            ("Minimum ground wheel reaction", wheel_min, ">=", reserve, "N"),
        ],
        columns=["Check", "Calculated", "Required", "Limit", "Unit"],
    )
    difference = (checks.Calculated - checks.Limit).to_numpy()
    residuals = np.r_[mf, np.where(checks.Required == "<=", difference, -difference)]
    passed = residuals[1:] <= FEASIBILITY_TOL * response_scales()
    checks["Result"] = np.where(passed, "Pass", "Fail")
    display_scale = checks.Unit.map({"MPa": 1e-6, "mm": 1000.0, "m2/s2": 1.0, "USD": 1.0, "N": 1.0})
    checks[["Calculated", "Limit"]] = checks[["Calculated", "Limit"]].mul(display_scale, axis=0)
    metrics = dict(
        frame_mass_kg=float(mf),
        vehicle_mass_kg=float(total),
        max_stress_MPa=float(stress / 1e6),
        combined_sag_mm=float(delta * 1000),
        min_corner_reaction_N=float(Rmin),
        max_corner_reaction_N=float(Rmax),
        caster_stress_MPa=float(caster / 1e6),
        caster_compression_MPa=float(Rmax / A / 1e6),
        caster_shortening_mm=float(supports["Shortening [mm]"].max()),
        tube_cost_USD=float(cost),
        requirements_passed=int(sum(passed)),
        requirements_total=13,
        member_cases=len(members),
        operating_cases=len(cases),
        support_height_mm=float(Hs * 1000),
        ground_clearance_mm=float(cg * 1000),
        chassis_top_mm=float(ztop * 1000),
        extra_support_mass_kg=float(extra),
        maximum_mount_sag_mm=float(normal["Mount sag [mm]"].max()),
        caster_buckling_utilization=float(cases["Caster buckling utilization"].max()),
        max_wheel_normal_N=float(supports["Wheel normal [N]"].max()),
        maximum_lateral_displacement_mm=float(cases["Lateral displacement estimate [mm]"].max()),
        maximum_sag_all_cases_mm=float(delta_all * 1000),
        impact_sag_mm=float(bump["Deflection bound [mm]"].max()),
        impact_stress_MPa=float(bump["Stress bound [MPa]"].max()),
        min_wheel_normal_N=float(wheel_min),
        impact_vertical_multiplier=float(d.get("impact_vertical_multiplier", 1.5)),
        normal_operating_cases=len(normal),
        impact_cases=len(bump),
        support_cases=len(supports),
        drive_preload_N=float(Nd_full),
        drive_force_applied_N=float(Nd),
        minimum_caster_load_N=float(reserve),
        flange_slenderness=float((w - 2 * t) / t),
        web_slenderness=float((h - 2 * t) / t),
        loaded_liftoff_mm=float(
            (ztop + lift["raised_height_m"] - s["pallet_underside_m"]) * 1000 - normal["Mount sag [mm]"].max()
        ),
    )
    worst = members.groupby("Member").max(numeric_only=True).reindex(MEMBERS)
    member_summary = pd.DataFrame(
        {
            "M [N m]": worst.M,
            "V [N]": worst.V,
            "Bending [MPa]": worst.Bending / 1e6,
            "Shear [MPa]": worst.Shear / 1e6,
            "Stress bound [MPa]": worst["Stress bound"] / 1e6,
            "Deflection relative to ends [mm]": worst.Deflection * 1000,
        }
    ).reset_index()
    properties = pd.DataFrame(
        [
            ["Tube area", A, "m2"],
            ["Strong second moment", I, "m4"],
            ["Weak second moment", J, "m4"],
            ["Support height", Hs, "m"],
            ["Ground gap", cg, "m"],
            ["Additional support mass", extra, "kg"],
            ["Column critical load", pcr, "N"],
        ],
        columns=["Quantity", "Value", "Unit"],
    )
    return dict(
        metrics=metrics,
        residuals=residuals,
        section=dict(A=A, I=I, Q=Q, q=qa * g, sigma_allow=allow, I_weak=J, Q_weak=Qw),
        outputs=dict(
            frame_mass_kg=float(mf),
            vehicle_mass_kg=float(total),
            cg_height_m=float(zcg),
            wheelbase_m=L,
            track_width_m=B,
            tube_height_m=h,
            ground_clearance_m=cg,
            max_deflection_m=float(delta),
        ),
        load_geometry=dict(
            raised_rise_m=rise,
            raised_span_m=mountspan,
            rear_x_m=rear,
            front_x_m=rear + mountspan,
            transverse_span_m=B,
        ),
        tables=dict(
            requirements=checks,
            members=members,
            cases=cases,
            member_summary=member_summary,
            equilibrium=equilibrium,
            properties=properties,
            supports=supports,
            operating_conditions=pd.DataFrame(
                operations,
                columns=["Operation", "Family", "ax", "ay", "Vertical multiplier", "Service sag checked"],
            ).assign(payload_positions=9),
        ),
        beam_inputs=beam_inputs,
        geometry=dict(
            support_height_m=Hs,
            ground_clearance_m=cg,
            chassis_top_m=ztop,
            frame_neutral_axis_m=zref,
            extra_mass_cg_m=zextra,
        ),
        operating_load_assumptions="Mid-rail braking and turning reactions; four vertical caster supports; middle lateral moment transfer; unchanged vertical beam model.",
    )


SMALLER_IS_WORSE = {"min_corner_reaction_N", "min_wheel_normal_N", "loaded_liftoff_mm"}


def governing_result(loaded, unloaded):
    """Sprint 4: every requirement takes the worse of drive force on and drive force off.

    A drive wheel can lose its load for a moment (a dip in the floor), so the
    frame must pass with the full preload and with none. Member forces and
    caster loads are linear in the drive force, so the worst stress, sag and
    caster load over the whole range lie at one of these two ends.
    """
    out = dict(loaded)
    out["residuals"] = np.maximum(loaded["residuals"], unloaded["residuals"])
    off_governs = unloaded["residuals"][1:] > loaded["residuals"][1:]
    same = np.isclose(unloaded["residuals"][1:], loaded["residuals"][1:], rtol=0.0, atol=1e-12)
    checks = loaded["tables"]["requirements"].copy()
    checks["Calculated"] = np.where(
        off_governs, unloaded["tables"]["requirements"].Calculated, checks.Calculated
    )
    checks["Governing drive force"] = np.where(same, "either", np.where(off_governs, "off", "on"))
    passed = out["residuals"][1:] <= FEASIBILITY_TOL * response_scales()
    checks["Result"] = np.where(passed, "Pass", "Fail")
    out["tables"] = {**loaded["tables"], "requirements": checks}
    metrics = {}
    for key, on in loaded["metrics"].items():
        off = unloaded["metrics"][key]
        metrics[key] = min(on, off) if key in SMALLER_IS_WORSE else max(on, off)
    metrics["requirements_passed"] = int(passed.sum())
    for label, source in [("drive_on", loaded["metrics"]), ("drive_off", unloaded["metrics"])]:
        for key in [
            "max_stress_MPa",
            "combined_sag_mm",
            "impact_sag_mm",
            "min_wheel_normal_N",
            "max_wheel_normal_N",
        ]:
            metrics[f"{key}_{label}"] = source[key]
    out["metrics"] = metrics
    out["outputs"] = {
        **loaded["outputs"],
        "max_deflection_m": max(
            loaded["outputs"]["max_deflection_m"], unloaded["outputs"]["max_deflection_m"]
        ),
    }
    out["drive_on"], out["drive_off"] = loaded, unloaded
    return out


def calculate(shared, design, interfaces):
    """Validate public inputs, then use the combined-maneuver and bump mechanics.

    With a drive-wheel force in the model, all 90 cases are evaluated twice
    (force on and force off) and the worse value of each requirement is returned.
    Passing 'drive_force_factor' (1 or 0) in the design returns that single pass.
    """
    height = design["caster_tube_height_m"]
    gap = shared["ground_clearance_m"]
    if not np.isfinite([height, gap]).all() or not 0 < height < gap:
        raise ValueError("Caster tube height must be positive and smaller than the baseline ground gap.")
    groups = [shared, design, *interfaces.values()]
    if not all(np.isfinite(list(group.values())).all() for group in groups):
        raise ValueError("All numerical inputs must be finite.")
    for key in [
        "young_modulus_Pa",
        "density_kg_m3",
        "effective_yield_Pa",
        "strength_factor",
        "material_use_fraction",
        "deflection_limit_m",
    ]:
        if design[key] <= 0:
            raise ValueError(f"{key} must be positive.")
    if shared["gravity_m_s2"] <= 0 or shared["payload_mass_kg"] < 0:
        raise ValueError("Gravity must be positive and payload mass non-negative.")
    if design.get("impact_vertical_multiplier", 1.5) < 1:
        raise ValueError("Impact vertical multiplier must be at least one.")
    lift = interfaces["lifter"]
    rise = lift["raised_height_m"] - lift["arm_depth_m"] - lift["plate_thickness_m"]
    if not 0 <= rise < lift["arm_length_m"]:
        raise ValueError("Raised lifter geometry is outside its analytical domain.")
    if 2 * abs(design["payload_offset_x_m"]) > np.sqrt(lift["arm_length_m"] ** 2 - rise**2):
        raise ValueError("Payload offset exceeds the lifter support span.")
    if 2 * abs(design["payload_offset_y_m"]) > design["track_width_m"]:
        raise ValueError("Payload offset exceeds the rail spacing.")
    result = _evaluate_drive_state(shared, design, interfaces)
    if "drive_force_factor" in design or not result["metrics"]["drive_preload_N"]:
        return result
    return governing_result(
        result, _evaluate_drive_state(shared, {**design, "drive_force_factor": 0.0}, interfaces)
    )


def config_for(design_mm=None, inputs=None):
    config = deepcopy(BASELINE_INPUTS if inputs is None else inputs)
    if design_mm is not None:
        x = np.asarray(design_mm, dtype=float)
        if x.shape != (5,) or not np.isfinite(x).all():
            raise ValueError("Use five finite dimensions [w,h,t,L,B] in millimetres.")
        config["chassis"].update(zip(DESIGN_KEYS, x / 1000.0))
    return config


def evaluate_design(design_mm=None):
    return evaluate_settings(design_mm)


def response_scales():
    s, d = BASELINE_INPUTS["shared"], BASELINE_INPUTS["chassis"]
    allowable = d["effective_yield_Pa"] / d["strength_factor"]
    return np.array(
        [
            allowable,
            d["deflection_limit_m"],
            s["ground_clearance_m"] - d["minimum_ground_gap_m"],
            s["gravity_m_s2"] * d["wheelbase_m"] / 2,
            s["gravity_m_s2"] * d["track_width_m"] / 2,
            s["pallet_underside_m"],
            d["cost_limit_USD"],
            d["track_width_m"],
            d["wheelbase_m"],
            d["tube_width_m"],
            d["tube_height_m"],
            allowable,
            1500.0,
        ]
    )


def evaluate_settings(design_mm, inputs=None):
    config = config_for(design_mm, inputs)
    return calculate(config["shared"], config["chassis"], config["assumed_partner_values"])
