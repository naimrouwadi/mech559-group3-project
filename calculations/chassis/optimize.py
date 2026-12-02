"""Minimize frame mass over five dimensions with fixed lifter and powertrain inputs."""

from copy import deepcopy
from functools import lru_cache

import numpy as np
import pandas as pd

from .model import (
    ACTIVITY_TOL,
    BASELINE_INPUTS,
    FEASIBILITY_TOL,
    LOWER_MM,
    UPPER_MM,
    VARIABLES,
    evaluate_design,
    evaluate_settings,
    response_scales,
)

SOLVER_OPTIONS = {"ftol": 1e-10, "eps": 1e-6, "maxiter": 200, "disp": False}
STARTS = [
    ("S1", [50.0, 100.0, 4.0, 1050.0, 700.0]),
    ("S2", [50.0, 95.0, 4.0, 1050.0, 700.0]),
    ("S3", [25.0, 60.0, 2.5, 900.0, 575.0]),
    ("S4", [75.0, 110.0, 5.5, 1150.0, 800.0]),
    ("S5", [50.0, 140.0, 4.0, 1050.0, 700.0]),
    ("S6", [30.0, 45.0, 2.1, 910.0, 580.0]),
]


def constraint_activity(design_mm, inputs=None, lower_mm=None, upper_mm=None):
    """Thirteen engineering inequalities and both sides of all five bounds."""
    lower = LOWER_MM if lower_mm is None else np.asarray(lower_mm, dtype=float)
    upper = UPPER_MM if upper_mm is None else np.asarray(upper_mm, dtype=float)
    result = evaluate_settings(design_mm, inputs)
    normalized = result["residuals"][1:] / response_scales()
    z = (np.asarray(design_mm) - lower) / (upper - lower)
    residuals = np.r_[normalized, -z, z - 1.0]
    feasible = np.isfinite(residuals).all() and residuals.max() <= FEASIBILITY_TOL
    labels = (
        [f"g{i}" for i in range(1, 14)]
        + [f"{v} lower" for v in VARIABLES]
        + [f"{v} upper" for v in VARIABLES]
    )
    status = [
        (
            "Violated"
            if not np.isfinite(v) or v > FEASIBILITY_TOL
            else "Active" if feasible and abs(v) <= ACTIVITY_TOL else "Inactive"
        )
        for v in residuals
    ]
    return pd.DataFrame({"Constraint": labels, "Normalized residual": residuals, "Status": status})


def solve_optimization(
    starts=None, inputs=None, lower_mm=None, upper_mm=None, verbose=True, require_all=True
):
    """Fresh scaled SLSQP solves; each model call evaluates all 90 load cases.

    The standard run retains the original six starts and S1 primary selection.
    Scenario runs use the same positive reference response/objective scales.
    """
    from scipy.optimize import minimize
    import time

    lower = np.array(LOWER_MM if lower_mm is None else lower_mm, dtype=float)
    upper = np.array(UPPER_MM if upper_mm is None else upper_mm, dtype=float)
    if (
        lower.shape != (5,)
        or upper.shape != (5,)
        or not np.isfinite([lower, upper]).all()
        or np.any(lower >= upper)
    ):
        raise ValueError("Provide five finite lower bounds strictly below the upper bounds.")
    fixed_inputs = deepcopy(BASELINE_INPUTS if inputs is None else inputs)
    objective_scale = evaluate_design()["metrics"]["frame_mass_kg"]
    scales = response_scales()
    chosen_starts = list(STARTS if starts is None else starts)
    if not chosen_starts or len({name for name, _ in chosen_starts}) != len(chosen_starts):
        raise ValueError("Provide at least one starting design with unique run names.")

    @lru_cache(maxsize=256)
    def responses(z_tuple):
        return evaluate_settings(lower + np.asarray(z_tuple) * (upper - lower), fixed_inputs)["residuals"]

    def objective(z):
        return responses(tuple(z))[0] / objective_scale

    def inequalities(z):
        return -responses(tuple(z))[1:] / scales

    def max_violation(z, data):
        values = np.r_[data[1:] / scales, -z, z - 1.0]
        return max(0.0, float(values.max())) if np.isfinite(values).all() else float("inf")

    rows, designs, histories = [], {}, []
    for run, x0 in chosen_starts:
        x0 = np.asarray(x0, dtype=float)
        if x0.shape != (5,) or not np.isfinite(x0).all() or np.any(x0 < lower) or np.any(x0 > upper):
            raise ValueError(f"{run}: starting design must be finite and within the current bounds.")
        responses.cache_clear()
        trace = []

        def record(z):
            data = responses(tuple(z))
            trace.append(
                {
                    "run": run,
                    "iteration": len(trace),
                    "mass_kg": float(data[0]),
                    "max_violation": max_violation(z, data),
                    **dict(zip(VARIABLES, lower + np.asarray(z) * (upper - lower))),
                }
            )

        z0 = (x0 - lower) / (upper - lower)
        record(z0)
        start_time = time.perf_counter()
        solution = minimize(
            objective,
            z0,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * 5,
            constraints=[{"type": "ineq", "fun": inequalities}],
            options=SOLVER_OPTIONS,
            callback=record,
        )
        x = lower + solution.x * (upper - lower)
        record(solution.x)
        residual = responses(tuple(solution.x))
        violation = max_violation(solution.x, residual)
        row = {
            "run": run,
            "success": bool(solution.success),
            "accepted": bool(solution.success and violation <= FEASIBILITY_TOL),
            "mass_kg": float(residual[0]),
            "iterations": int(solution.nit),
            "model_evaluations": responses.cache_info().misses,
            "max_violation": violation,
            "elapsed_seconds": time.perf_counter() - start_time,
            **dict(zip(VARIABLES, x)),
            "message": str(solution.message),
        }
        rows.append(row)
        designs[run] = x
        histories.extend(trace)
        if verbose:
            print(
                f"{run}: {row['mass_kg']:.9f} kg | {row['iterations']} iterations | "
                f"violation {violation:.2e} | accepted={row['accepted']}",
                flush=True,
            )
    runs = pd.DataFrame(rows)
    accepted = runs.loc[runs.accepted]
    if accepted.empty or (require_all and not runs.accepted.all()):
        raise RuntimeError("Requested optimization acceptance checks failed:\n" + runs.to_string(index=False))
    primary = "S1" if "S1" in set(accepted.run) else accepted.loc[accepted.mass_kg.idxmin(), "run"]
    return designs[primary], runs, pd.DataFrame(histories)


if __name__ == "__main__":
    design, _, _ = solve_optimization(starts=STARTS[:1])
    print("Width, height, wall, wheelbase and track (mm):", np.round(design, 4))
    print(evaluate_design(design)["tables"]["requirements"].to_string(index=False))
