"""Beam envelopes over simultaneous load cases, in SI units.

At a smooth interior deflection extremum the beam slope is zero, so its
location contributes no term to the first derivative (envelope theorem).
Moving span ends and load stations retain their derivatives.
"""

import numpy as np
import torch


def support_extension(height, kink_side):
    # The team reference sits exactly at 100 mm. The original forward probe in
    # h sees the taller-tube branch. Both one-sided derivatives can be checked.
    if kink_side not in ("left", "right"):
        raise ValueError("Choose left or right for the caster-extension kink.")
    extends = height < 0.100 if kink_side == "right" else height <= 0.100
    return torch.where(extends, 0.100 - height, 0.0)


def stations(span, loads, couples=()):
    points = [0 * span, span] + [a for a, _ in loads] + [a for a, _ in couples]
    return sorted({float(a.detach()): a for a in points}.values(), key=lambda a: float(a.detach()))


def sag_in_interval(left, right, quartic, cubic, quadratic, linear, constant):
    # Solve the cubic slope for each load case. The leading coefficient is
    # nonzero because all vertical load cases include tube self-weight.
    with torch.no_grad():
        a, b, c, d, e = (v.detach().numpy() for v in (quartic, cubic, quadratic, linear, constant))
        companion = np.zeros((len(a), 3, 3))
        companion[:, 0, :] = np.stack([-3 * b / (4 * a), -2 * c / (4 * a), -d / (4 * a)], axis=-1)
        companion[:, 1, 0] = companion[:, 2, 1] = 1.0
        roots = np.linalg.eigvals(companion)
        lo, hi = float(left.detach()), float(right.detach())
        valid = (abs(roots.imag) < 1.0e-8) & (roots.real > lo) & (roots.real < hi)
        candidates = np.column_stack(
            [np.full(len(a), lo), np.full(len(a), hi), np.where(valid, roots.real, lo)]
        )
        u = candidates
        deflection = (((a[:, None] * u + b[:, None]) * u + c[:, None]) * u + d[:, None]) * u + e[:, None]
        choice = np.abs(deflection).argmax(axis=1)
        inside = torch.as_tensor(candidates[np.arange(len(choice)), choice])
        choice = torch.as_tensor(choice)
    u = torch.where(choice == 0, left, torch.where(choice == 1, right, inside))
    return abs((((quartic * u + cubic) * u + quadratic) * u + linear) * u + constant)


def beam(span, loads, q, couples, stiffness):
    ra = (
        q * span / 2
        + sum(force * (span - pos) / span for pos, force in loads)
        + sum(c for _, c in couples) / span
    )
    rb = q * span + sum(f for _, f in loads) - ra
    c1 = (
        -(
            ra * span**3 / 6
            - q * span**4 / 24
            - sum(f * (span - a) ** 3 / 6 for a, f in loads)
            - sum(c * (span - a) ** 2 / 2 for a, c in couples)
        )
        / span
    )
    points = stations(span, loads, couples)
    moments, shears, displacements = [], [], []
    zero = 0 * q
    for left, right in zip(points, points[1:]):
        ps = [(a, f) for a, f in loads if bool(a <= left)]
        cs = [(a, c) for a, c in couples if bool(a <= left)]
        p0, p1, p2, p3 = [sum((f * a**n for a, f in ps), zero) for n in range(4)]
        c0, cx, cxx = [sum((c * a**n for a, c in cs), zero) for n in range(3)]
        reaction, intercept = ra - p0, p1 - c0
        vertex = torch.minimum(torch.maximum(reaction / q, left), right)
        for u in (left, right, vertex):
            moments.append(abs((-q * u / 2 + reaction) * u + intercept))
        shears.extend([abs(reaction - q * left), abs(reaction - q * right)])
        displacements.append(
            sag_in_interval(
                left, right, -q / 24, reaction / 6, intercept / 2, c1 - p2 / 2 + cx, p3 / 6 - cxx / 2
            )
        )
    return (
        torch.stack(moments).amax(0),
        torch.stack(shears).amax(0),
        torch.stack(displacements).amax(0) / stiffness,
        ra,
        rb,
    )


def weak_rail(span, loads, q):
    # Each half carries transverse inertial forces with one common sign.
    # Their bending and shear magnitudes reach a maximum at the centre support.
    mid = span / 2
    moments, shears = [], []
    for left in (True, False):
        arm = [(a, f) for a, f in loads if bool(a < mid if left else a > mid)]
        moments.append(abs(q * mid**2 / 2 + sum(f * abs(mid - a) for a, f in arm)))
        shears.append(abs(q * mid + sum(f for _, f in arm)))
    return torch.stack(moments).amax(0), torch.stack(shears).amax(0)


def axial_envelope(span, loads, q):
    forces = []
    for u in stations(span, loads):
        left = q * u + sum(f for pos, f in loads if bool(pos < u))
        right = left + sum(f for pos, f in loads if bool(pos == u))
        forces.extend([abs(left), abs(right)])
    return torch.stack(forces).amax(0)
