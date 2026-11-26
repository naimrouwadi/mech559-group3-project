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

The chassis is sized for a 500 kg payload. Five dimensions are optimized using fixed lifter and powertrain inputs. Each of the 90 operating cases is evaluated with drive-wheel preload applied and with zero drive-wheel force. Thirteen requirements are checked against the governing responses from both states.

| Chassis result | Value |
|---|---:|
| Tube width x height x wall | 32.360 x 64.425 x 2.000 mm |
| Wheelbase x caster track | 900.0 x 736.745 mm |
| Feasible frame mass | 10.917622 kg |
| Frame mass reduction from the 21.085 kg reference | 48.2% |
| Preload per drive wheel at floor friction coefficient 0.8 | 595.84 N |
| Peak frame stress with zero wheel force | 66.667 MPa |
| Maximum service sag (2 mm limit) | 1.831 mm |
| Minimum caster contact force with preload applied | 150.0 N |
| Lightest feasible catalogue tube, for fabrication | 25.4 x 63.5 x 3.175 mm; 12.819 kg frame |

Frame stress, caster contact and the lower bounds on wall thickness and wheelbase govern the nominal design. The same feasible mass was recovered from six SLSQP starts. A feasible OMADS trial from S4 matched it to six decimal places. The slightly lighter point returned by that run exceeded the feasibility tolerance.

The analytical model, solver settings, two-state verification, dimension sensitivities and catalogue comparison are in the [chassis notebook](notebooks/chassis/chassis.ipynb). The [saved results](notebooks/chassis/results) include the six-start solver tables, local sensitivity and optimality studies, and 217 operating and design scenarios.

Install [requirements.txt](requirements.txt), open the notebook and run all cells. The saved-results mode recalculates the nominal design and independently checks 1,080 member results and 720 caster reactions. Set `RECOMPUTE = True` to rerun the solver comparison and parameter and stock-section studies.

## Payload scissor-lifter (Makram Kerbage)

Two scissor frames, one on each chassis rail, each raised by a self-locking Acme lead screw. The objective is lifter mass plus a power penalty, J = m_l + 0.01 kg/W x P_lift. Seven variables (arm length, depth and thickness, collapsed angle, screw diameter, pitch and speed) are optimized against thirteen requirements. These are checked over 90 operating cases (lifting, braking, turning, braking and turning, and a 1.5g bump at nine payload positions) on both frames.

| Lifter result | Value |
|---|---:|
| Arms L x b x t | 613.3 x 62.8 x 7.56 mm |
| Collapsed angle; screw d / p; screw speed | 7.23 deg; 20.0 / 5.58 mm; 2.38 rad/s |
| Objective J | 54.56 -> 35.60 kg |
| Lifter mass | 48.20 -> 32.72 kg (32.1% lighter) |
| Peak lift power | 636 -> 288 W |
| Collapsed height / raised support span | 160.0 mm / 600 mm |
| Raise-lower cycle: time and energy | 8.0 s, 1031 J |
| Stock design (70 x 8 mm flat bar, 1-5 Acme screw) | 34.78 kg, 377 W |

Seven limits are active: pallet clearance, support span, arm strength (bump), arm buckling (lifting), self-locking, lift time and the 20 mm minimum screw diameter. SLSQP and trust-constr reach the same design from all six starts.

- [calculations/lifter/lifter_optimization.py](calculations/lifter/lifter_optimization.py): Sprint 3 optimization script. Run `python lifter_optimization.py --help` for the options. `--interface` checks the optimum on Naim's Sprint 3, final and stock chassis and re-optimizes for each.
- [notebooks/lifter/02_Lifter_Optimization.ipynb](notebooks/lifter/02_Lifter_Optimization.ipynb): the same study as a notebook.
- [notebooks/lifter/lifter.ipynb](notebooks/lifter/lifter.ipynb) and [calculations/lifter/lifter (3).py](calculations/lifter/lifter%20(3).py): Sprint 2 baseline model.

The lifter files assume the Sprint 2 chassis interface (700 mm frame spacing, 160 mm height available). On Naim's final chassis (736.7 mm track, 900 mm wheelbase), the lifter optimum stays feasible.
