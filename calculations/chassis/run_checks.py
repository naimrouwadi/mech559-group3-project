"""Chassis: evaluate the final design, re-optimize from six starts and verify independently.

    python run_checks.py

1. Evaluate the stored final design and list all thirteen requirements.
2. Solve the optimization again from six different starting designs (SLSQP).
3. Report active constraints and bounds at the solution.
4. Rebuild all 90 load cases independently: 540 member and 360 support checks.

Outputs are written to results/checks/.
"""
from pathlib import Path
from types import SimpleNamespace
import json
import warnings

import numpy as np

import chassis as model

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parent / "results" / "checks"
OUT.mkdir(parents=True, exist_ok=True)

# --- 1. Stored final design ----------------------------------------------------
stored = model.evaluate_design(model.REFERENCE_DESIGN_MM)
print("1. Stored final design [w, h, t, L, B] mm:", np.round(model.REFERENCE_DESIGN_MM, 4))
print(stored["tables"]["requirements"].to_string(index=False))

# --- 2. Fresh optimization from six starts -------------------------------------
print("\n2. Fresh optimization, six starts")
x, runs, history = model.solve_optimization(verbose=True)
result = model.evaluate_design(x)
metrics = result["metrics"]
print("\nOptimum [w, h, t, L, B] mm:", np.round(x, 4), "| mass", round(metrics["frame_mass_kg"], 6), "kg")
print("Largest difference from the stored design [mm]:", f"{np.max(np.abs(x - model.REFERENCE_DESIGN_MM)):.2e}")

# --- 3. Active constraints and bounds ------------------------------------------
activity = model.constraint_activity(x)
print("\n3. Constraint and bound activity")
print(activity.to_string(index=False))

# --- 4. Independent verification -----------------------------------------------
_, tables, summary = model.build_evidence(SimpleNamespace(calculate=model.calculate), model.config_for(x))
print("\n4. Independent verification passed:", summary["all_checks_passed"],
      f"| {summary['independently_rebuilt_member_cases']} member checks, {summary['independent_corner_checks']} support checks")

runs.to_csv(OUT / "runs.csv", index=False)
history.to_csv(OUT / "history.csv", index=False)
activity.to_csv(OUT / "constraint_activity.csv", index=False)
stored["tables"]["requirements"].to_csv(OUT / "requirements.csv", index=False)
(OUT / "summary.json").write_text(json.dumps({
    "design_mm": dict(zip(model.VARIABLES, map(float, x))), "metrics": metrics, "verification": summary,
    "mass_spread_kg": float(runs.mass_kg.max() - runs.mass_kg.min())}, indent=2, default=float), encoding="utf-8")
print("Saved to", OUT)
