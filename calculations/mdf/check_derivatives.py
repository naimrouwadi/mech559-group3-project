"""Compare the exact MDF Jacobian with independent subsystem finite differences."""

import csv
import json

import numpy as np
import torch

from . import system
from .derivatives import values_jacobian
from .optimize import RESULTS, TEAM_REFERENCE

STEP = 1e-5  # fraction of the variable's permitted range


def independent_values(z):
    data = system.analyze(system.to_x(z))
    return np.r_[data["f"], data["g"]]


def check(z, *, height_side=None):
    y, jac = values_jacobian(z, kink_side=height_side or "right")
    base = independent_values(z)
    np.testing.assert_allclose(y, base, rtol=0, atol=1e-10)
    numerical = np.empty_like(jac)
    columns = [system.NAMES.index("h")] if height_side else range(len(z))
    for j in columns:
        dz = np.zeros_like(z)
        dz[j] = STEP
        if height_side or z[j] < STEP or z[j] > 1 - STEP:
            sign = -1 if height_side == "left" or z[j] > 1 - STEP else 1
            dz *= sign
            numerical[:, j] = (
                -3 * base + 4 * independent_values(z + dz) - independent_values(z + 2 * dz)
            ) / (2 * sign * STEP)
        else:
            numerical[:, j] = (independent_values(z + dz) - independent_values(z - dz)) / (2 * STEP)
    reference = numerical[:, columns]
    error = abs(jac[:, columns] - reference) / np.maximum(1, abs(reference))
    worst = float(error.max())
    if not np.isfinite(worst) or worst > 3e-6:
        raise ValueError(f"Derivative check failed: largest scaled error {worst:g}")
    return {"entries_checked": int(error.size), "largest_scaled_error": worst}, jac


def main():
    torch.set_num_threads(1)
    solutions = json.loads((RESULTS / "solutions.json").read_text())
    design = solutions["assembled_subsystem_optima"]["design"]
    solution = system.to_z([design[name] for name in system.NAMES])
    team = system.to_z(TEAM_REFERENCE)
    above = team.copy()
    above[system.NAMES.index("h")] += 0.04
    points = {
        "below_100_mm": 0.55 * system.to_z(system.X_ALONE) + 0.45 * team,
        "above_100_mm": above,
        "solution": solution,
    }
    checks = {}
    for label, z in points.items():
        checks[label], jac = check(z)
        if label == "solution":
            solution_jac = jac
    for side in ("left", "right"):
        checks[f"100_mm_height_{side}"], _ = check(team, height_side=side)
    print(json.dumps(checks, indent=2))
    (RESULTS / "derivative_checks.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
    with (RESULTS / "jacobian.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["response / unit-range variable", *system.NAMES])
        writer.writerows(zip(["objective", *system.G_LABELS], *solution_jac.T))


if __name__ == "__main__":
    main()
