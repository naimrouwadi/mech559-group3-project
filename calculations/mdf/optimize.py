"""Solve the 20 mm pallet-entry MDF case and save both starting designs' results."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize

from . import system
from .derivatives import values_jacobian

RESULTS = Path(__file__).with_name("results")
TOLERANCE = 1e-8
DOMAIN_PENALTY = np.r_[1e3, np.full(len(system.G_LABELS), 10.0)]
TEAM_REFERENCE = np.r_[
    [1000 * system.chassis.BASELINE_INPUTS["chassis"][key] for key in system.chassis.DESIGN_KEYS],
    system.lifter.BASELINE_X,
    system.powertrain.X0,
]


def response(z):
    """Use the subsystem owners' evaluators for the objective and all inequalities."""
    try:
        data = system.analyze(system.to_x(z))
    except ValueError:
        return DOMAIN_PENALTY
    return np.r_[data["f"], data["g"]]


def solve(x0):
    # SciPy asks for the objective and constraints separately at the same point.
    values = lru_cache(maxsize=None)(response)

    @lru_cache(maxsize=None)
    def jacobian(point):
        y = values(point)
        if y is DOMAIN_PENALTY:
            return np.zeros((len(y), len(point)))  # derivative of the constant domain penalty
        ad_values, jac = values_jacobian(point)
        np.testing.assert_allclose(ad_values, y, rtol=0, atol=1e-9)
        if not np.isfinite(jac).all():
            raise ValueError("MDF Jacobian contains a non-finite derivative.")
        return jac

    z0 = system.to_z(x0)
    result = minimize(
        fun=lambda z: values(tuple(z))[0],
        x0=z0,
        jac=lambda z: jacobian(tuple(z))[0],
        method="SLSQP",
        bounds=[(0, 1)] * len(z0),
        constraints=[
            {"type": "ineq", "fun": lambda z: -values(tuple(z))[1:], "jac": lambda z: -jacobian(tuple(z))[1:]}
        ],
        options={"ftol": 1e-10, "maxiter": 300},
    )
    if not result.success:
        raise RuntimeError(f"MDF solve failed: {result.message}")
    x = system.to_x(result.x)
    final = system.analyze(x)
    violation = float(np.max(np.r_[0, final["g"], -result.x, result.x - 1]))
    if not np.isfinite(violation) or violation > TOLERANCE:
        raise RuntimeError(f"Final normalized violation {violation:g} exceeds {TOLERANCE:g}")
    return {
        "objective": final["f"],
        "frame_mass_kg": final["m_f"],
        "lifter_mass_kg": final["m_l"],
        "powertrain_cost_usd": final["J_p"],
        "max_scaled_violation": violation,
        "iterations": int(result.nit),
        "design_evaluations": values.cache_info().misses,
        "exact_jacobians": jacobian.cache_info().misses,
        "starting_design": dict(zip(system.NAMES, map(float, x0))),
        "design": dict(zip(system.NAMES, map(float, x))),
        "scaled_constraints": dict(zip(system.G_LABELS, map(float, final["g"]))),
    }


def main():
    torch.set_num_threads(1)
    results = {}
    for name, start in [("assembled_subsystem_optima", system.X_ALONE), ("team_reference", TEAM_REFERENCE)]:
        run = results[name] = solve(start)
        print(
            f"{name}: F = {run['objective']:.9f}, frame = {run['frame_mass_kg']:.6f} kg, "
            f"max violation = {run['max_scaled_violation']:.2e}, "
            f"{run['design_evaluations']} design evaluations",
            flush=True,
        )
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / "solutions.json"
    path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
