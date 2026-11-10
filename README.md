# MECH559 Group3 Project

Multidisciplinary design optimization of a pallet-lifting autonomous mobile robot.
A shared place for subsystem Python files and notebooks.

| Subsystem | Files |
|---|---|
| Chassis | [notebooks/chassis/chassis.ipynb](notebooks/chassis/chassis.ipynb) |
| Powertrain | [notebooks/powertrain](notebooks/powertrain), [calculations/powertrain](calculations/powertrain) |
| Lifter | [notebooks/lifter](notebooks/lifter), [calculations/lifter](calculations/lifter) |

Each subsystem's files are independent. There is no shared runner or automatic recalculation.

## Chassis structural frame (Naim El Rouwadi)

Everything is in one self-contained notebook, [chassis.ipynb](notebooks/chassis/chassis.ipynb):
the analytical model, the optimizer, the independent verification and all studies, with
their outputs. The saved study tables it displays are in
[notebooks/chassis/results](notebooks/chassis/results).

**Problem.** Minimize the mass of a rectangular 6061 aluminium tube frame for a 500 kg
payload, with five variables (tube width `w`, height `h`, wall `t`, wheelbase `L`, track `B`),
thirteen inequality constraints and 90 load cases per design (static, braking, turning,
combined braking and turning, and a 1.5x vertical bump, each at nine payload positions).

| Final design | Value |
|---|---:|
| Tube width x height x wall | 34.473 x 72.035 x 2.000 mm |
| Wheelbase x track | 900.0 x 533.8 mm |
| Chassis mass | 10.497 kg |
| Peak frame stress (allowable 66.667 MPa) | 66.667 MPa |
| Normal-operation sag (limit 2 mm) | 1.416 mm |
| Minimum caster force (required 150 N) | 150.0 N |
| Active set | frame strength, caster contact, minimum wall, minimum wheelbase |
| Lightest stock section (assumed metric list) | 30 x 80 x 2 mm, 10.611 kg |

**What the notebook contains.**

1. The model, listed in full.
2. Evaluation of the final design against all thirteen requirements.
3. SLSQP optimization from six starting designs.
4. Active constraints and an independent verification of 540 member and 360 support results.
5. Solver comparison: SLSQP, trust-constr and OMADS (set up as in the course notebook `L10/L10_OMADS_tutorials.ipynb`).
6. Monotonicity analysis.
7. Reduction of the problem to one free variable.
8. Lagrange multipliers, checked against re-optimization.
9. Sensitivity to the caster contact reserve and to a drive-wheel preload.
10. Stock tube sections.
11. Final design and limits.

**Run.** Install [requirements.txt](requirements.txt), open the notebook and run all cells
(about two minutes). Sections 5 and 7 to 10 show saved results; set `RECOMPUTE = True` in the
first code cell to run those studies again (about an hour; needs OMADS).

**Assumptions and limits.** The model is a simplified linear-elastic beam model with stated
load paths. The four casters carry all vertical load; drive-wheel traction is not checked.
The 150 N caster contact reserve, the 100 MPa effective yield strength, the 2 mm sag limit
and the stock tube list are stated project assumptions. Battery, equipment and lifter values
are fixed inputs. Agreement between starting designs and solvers supports a local optimum,
not a proven global one.
