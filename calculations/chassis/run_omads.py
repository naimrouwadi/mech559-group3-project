"""Chassis as an OMADS blackbox.

Follows the "Your turn" template of the course notebook
https://github.com/Ahmed-Bayoumy/MECH559/blob/DEV/L10/L10_OMADS_tutorials.ipynb
(same solve/report helpers, BASE_OPTIONS and BASE_SEARCH).

    python run_omads.py S1 S2        # run the named starting designs
    python run_omads.py S1 --budget 3000   # same start with a larger budget (saved separately)
    python run_omads.py --collect    # merge saved runs into one table and figure
"""
import contextlib
import io
import json
import sys
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from OMADS import mads

import chassis as model

OUT = Path(__file__).resolve().parent / "results" / "omads"
OUT.mkdir(parents=True, exist_ok=True)
POST_DIR = tempfile.mkdtemp(prefix="omads_post_")    # OMADS writes logs here; keep the project folder clean

BASE_OPTIONS = {"seed": 0, "budget": 1000, "tol": 1e-12, "display": False, "save_results": False,
                "check_cache": True, "store_cache": True, "rich_direction": True,
                "opportunistic": False, "is_verbose": False}
BASE_SEARCH = {"type": "sampling", "s_method": "ACTIVE", "ns": 10, "visualize": False}

LOWER, SPAN = model.LOWER_MM, model.UPPER_MM - model.LOWER_MM
SCALES = model.response_scales()
MASS_SCALE = 21.084944                               # proposal mass, the scale used by the SciPy runs
TOL = model.FEASIBILITY_TOL


def chassis_blackbox(z):
    """Normalized dimensions z in [0, 1]^5. Return [objective, [c1, ..., c13]] with c_j <= 0 feasible."""
    x = LOWER + np.asarray(z, dtype=float) * SPAN
    try:
        r = model.evaluate_design(x)["residuals"]
    except ValueError:
        return [np.inf, [0.0] * 13]                  # failed evaluation (invalid tube geometry)
    return [float(r[0] / MASS_SCALE), [float(v) for v in r[1:] / SCALES]]


def solve(blackbox, param, options=None, search_options=None):
    """Run OMADS (mads) quietly; return (summary dict, history DataFrame, wall time)."""
    calls = []

    def logged_blackbox(x):                    # OMADS requires a single-argument callable
        out = blackbox(x)
        calls.append((list(x), out))
        return out

    data = {"evaluator": {"blackbox": logged_blackbox},
            "param": {"post_dir": POST_DIR, **param},
            "options": {**BASE_OPTIONS, **(options or {})},
            "search": {**BASE_SEARCH, **(search_options or {})}}
    tic = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        summary = mads.main(data)[0]
    wall = time.perf_counter() - tic

    rows = []
    for x, (f, c) in calls:
        f = float(np.ravel(f)[0])
        worst = float(np.max(c))                                             # largest normalized residual
        rows.append({"x": x, "f": f, "worst c": worst, "feasible": worst <= TOL and np.isfinite(f)})
    hist = pd.DataFrame(rows)
    hist["best feasible f"] = hist["f"].where(hist["feasible"]).cummin()
    return summary, hist, wall


def report(name, summary, hist, wall):
    """One row per run; the best evaluated feasible point is re-checked independently."""
    best = hist.loc[hist["feasible"]].sort_values("f").iloc[0]
    x = LOWER + np.asarray(best["x"]) * SPAN
    check = model.constraint_activity(x)
    returned = chassis_blackbox(summary["xmin"])
    return {"run": name, "best feasible mass [kg]": float(best["f"] * MASS_SCALE),
            "w": x[0], "h": x[1], "t": x[2], "L": x[3], "B": x[4],
            "worst c at best": float(check["Normalized residual"].max()),
            "returned xmin feasible": bool(max(returned[1]) <= TOL),
            "returned mass [kg]": float(returned[0] * MASS_SCALE),
            "active": ", ".join(check.loc[check.Status.eq("Active"), "Constraint"]),
            "blackbox calls": len(hist), "time [s]": round(wall, 1)}


def run(start, budget=None):
    x0 = np.array(dict(model.STARTS)[start], dtype=float)
    param = {"name": f"chassis_{start}", "baseline": ((x0 - LOWER) / SPAN).tolist(), "lb": [0.0] * 5, "ub": [1.0] * 5,
             "var_names": model.VARIABLES, "scaling": 10.0, "constraints_type": ["PB"] * 13}
    summary, hist, wall = solve(chassis_blackbox, param, options={"budget": budget} if budget else None)
    row = report(start, summary, hist, wall)
    start = start if not budget else f"{start}_budget{budget}"     # extended-budget runs are saved separately
    hist.assign(mass_kg=hist["f"] * MASS_SCALE, best_mass_kg=hist["best feasible f"] * MASS_SCALE).drop(columns="x") \
        .to_csv(OUT / f"history_{start}.csv", index_label="call")
    (OUT / f"run_{start}.json").write_text(json.dumps(row, indent=2, default=float), encoding="utf-8")
    print(row, flush=True)


def collect():
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(OUT.glob("run_S?.json"))]
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "omads_runs.csv", index=False)
    print(table.drop(columns="active").to_string(index=False))
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    for p in sorted(OUT.glob("history_S?.csv")):
        hist = pd.read_csv(p)
        ax.plot(hist["call"] + 1, hist["best_mass_kg"].ffill(), lw=1.6, label=p.stem.split("_")[1])
    ax.set(xlabel="blackbox evaluations", ylabel="best feasible mass [kg]", ylim=(10.3, 12.5),
           title="Chassis: progress of OMADS (mads, PB)")
    ax.grid(alpha=0.25)
    ax.legend(ncol=3, fontsize=8)
    fig.savefig(OUT / "omads_progress.png", dpi=220, bbox_inches="tight")
    (OUT / "versions.json").write_text(json.dumps({p: version(p) for p in ["OMADS", "samplerslib", "numpy", "scipy"]}), encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1:] == ["--collect"]:
        collect()
    else:
        args = sys.argv[1:]
        budget = int(args[args.index("--budget") + 1]) if "--budget" in args else None
        for name in [a for a in args if a.startswith("S")]:
            run(name, budget)
