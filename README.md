# MECH559 Group3 Project

A shared place to upload the robot's Python files and notebooks.

## Upload locations

| Subsystem | Python files (.py) | Notebooks (.ipynb) | Status |
|---|---|---|---|
| Chassis | [calculations/chassis](calculations/chassis) | [notebooks/chassis](notebooks/chassis) | Files included |
| Powertrain | [calculations/powertrain](calculations/powertrain) | [notebooks/powertrain](notebooks/powertrain) | Empty, ready for uploads |
| Lifter | [calculations/lifter](calculations/lifter) | [notebooks/lifter](notebooks/lifter) | Empty, ready for uploads |

## How to upload

1. Open the correct folder from the table.
2. Select **Add file -> Upload files**.
3. Choose your Python file or notebook.
4. Add a short description and select **Commit changes**.

Each subsystem's files are independent. There is no shared runner or automatic recalculation.

The saved chassis results are in [results.txt](results.txt). The chassis Python file and notebook each contain their own saved inputs and calculations. Their Python packages are listed in [requirements.txt](requirements.txt).

## Chassis Sprint 2 — 16 October 2026

The chassis files use the baseline reported in the [Overleaf proposal](https://www.overleaf.com/project/6ab1c595e11de71f866988d0). Shared partner masses and dimensions are saved inputs to the chassis calculation.

| Result | Baseline |
|---|---:|
| Chassis mass, including the 6 kg mounting allowance | 21.084944 kg |
| Total loaded vehicle mass | 645.730995 kg |
| Maximum frame stress bound, governing in the rails | 12.988415 MPa |
| Total displacement upper estimate | 0.438482 mm |
| Maximum caster-tube compression | 1.863174 MPa |
| Maximum caster-tube shortening | 0.00054005 mm |
| Chassis requirements | 12/12 pass |

The confirmed lifter mounts are at x = 156.5913 and 893.4087 mm from the rear support, y = ±350 mm from the centreline. Wheelbase and track (1050 × 700 mm) are analytical support-centre spans. All six members use a 50 × 100 × 4 mm hollow section with 100 mm vertical for bending. The four caster supports use the same area and an assumed 20 mm axial height; their mass is included in the mounting allowance and their shortening is included in displacement.

The analytical mass uses 4.900 m of support-centre tube length. The separate continuous-rail butt-joint cut list uses two 1100 mm rails and four 650 mm crossbars (4.800 m), giving 20.777088 kg with the same section and 6 kg allowance. The 0.307856 kg difference is due to joint/cut geometry. The reported 21.084944 kg remains the analytical model estimate; neither value is a verified SolidWorks mass-property result.

The shared inputs are payload 500 kg, structural lifter 48.19962249 kg, battery 21.875 kg, other equipment 40.57142857 kg and unsprung parts 14 kg. The 14 kg enters total vehicle mass and CG but does not load the rails above the caster tubes. Each physical mass is counted once.

Run from the repository root:

```text
python calculations/chassis/chassis.py
python calculations/chassis/verify_details.py
python -m unittest discover -s tests
```

The notebook is self-contained and can be run from top to bottom. Verification follows the paper: (1) both middle crossbars, (2) right and left rails, (3) front/rear crossbars and caster tubes, and (4) the overall conclusion. Independent formulas check all 54 beam cases and 36 corner reactions. Tables show the numerical response to 1% dimension increases and to adding 1 kg to each shared mass. The local signs are checked at four perturbation sizes. Generated CSV evidence is saved under `results/chassis_verification`.

The [first SolidWorks chassis prototype](notebooks/chassis/figures/chassis_first_prototype_annotated.png) is included in the notebook. Mount confirmation, member verification, caster compression checks, numerical sensitivities and this first CAD prototype are complete. Constrained mass optimization and verification of the resulting design are next-sprint work.

At the baseline, all twelve constraints and all five variable bounds are inactive. The tentative Sprint 3 methods are SLSQP, trust-constr and COBYLA. They will be compared from several starting designs, with before/after comparisons of mass, dimensions, stresses, displacement, margins and active constraints. Coordinated optimization with the powertrain and lifter is also planned. No chassis optimization result is claimed yet.

The baseline uses simply supported members, static vertical loads and four level corner supports. Braking/turning are checked for tipping. Material strength, hardware mass allowances, caster assembly height and load sharing remain stated design assumptions; the checks verify calculations rather than physical hardware. Joint moment transfer, torsion, local wall effects, shear deformation, impact and fatigue are outside this model.
