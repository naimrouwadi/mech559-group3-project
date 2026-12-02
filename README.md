# MECH559 Group3 Project

Multidisciplinary design optimization of a pallet-lifting autonomous mobile robot.
Subsystem models and the coupled robot optimization.

| Subsystem | Files |
|---|---|
| Chassis | [Sizing notebook](notebooks/chassis/chassis.ipynb) · [Python model](calculations/chassis/model.py) · [Results](notebooks/chassis/results) |
| Powertrain | [notebooks/powertrain](notebooks/powertrain), [calculations/powertrain](calculations/powertrain) |
| Lifter | [notebooks/lifter](notebooks/lifter), [calculations/lifter](calculations/lifter) |
| Coupled robot | [MDF solver](calculations/mdf/optimize.py) · [Results](calculations/mdf/results/solutions.json) |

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

Open the [chassis notebook](notebooks/chassis/chassis.ipynb) to see the solved dimensions and all 13 checks. Run its three code cells to repeat the optimization from the team reference design. The [study notebook](notebooks/chassis/chassis_studies.ipynb) contains the independent beam checks, six-start solver comparison, sensitivity analysis and stock-tube selection. Its default mode reads the [saved study tables](notebooks/chassis/results).

## Coupled MDF optimization

The group robot has a 20 mm unloaded pallet-entry allowance. At each trial design, frame geometry sets the space for the lifter. The lifter sends its mass, cycle time and energy to the powertrain. The battery, motors and lifter then load the frame. One pass evaluates the complete 17-variable design.

SLSQP minimizes the sum of three equally weighted ratios for frame mass, lifter mass plus its lift-power penalty, and powertrain cost. Each ratio uses the corresponding standalone optimum as its denominator. The solver evaluates all 35 engineering inequalities using the subsystem models. PyTorch automatic differentiation supplies the objective gradient and the full constraint Jacobian in unit-range design coordinates. At an envelope tie the model uses a subgradient. At the 100 mm tube-height switch the solver uses the right-hand derivative.

| Coupled design result | Value |
|---|---:|
| Dimensionless objective | 3.065946326 |
| Frame mass | 11.919420 kg |
| Tube width × height × wall | 33.758 × 77.465 × 2.000 mm |
| Wheelbase × caster track | 900.000 × 800.680 mm |
| Lifter mass | 32.579754 kg |
| Powertrain cost | USD 1,344.28 |

Both starts reached the same local design at the precision shown. The assembled subsystem optima took 8 iterations and 9 distinct design evaluations. The team reference took 14 iterations and 17 evaluations. Both passed the scaled feasibility tolerance of `1e-8`. The coupled frame is about 1.002 kg heavier than the standalone frame because the loads and geometry reflect the jointly selected lifter and powertrain.

The [two solver results](calculations/mdf/results/solutions.json) contain all 17 design coordinates and 35 signed, scaled residuals. A residual at or below zero satisfies its limit. In the design vectors, chassis and lifter lengths are in mm, `theta_min` is in degrees and `w_scr` is in rad/s. The powertrain coordinates are battery capacity (kWh), speed (m/s), gear ratio, wheel radius (m) and rated motor torque (N·m). The [solution Jacobian](calculations/mdf/results/jacobian.csv) lists the gradient followed by the constraint rows in chassis, lifter and powertrain order. The [derivative check](calculations/mdf/results/derivative_checks.json) compares all 612 entries against finite differences of the independent subsystem models at three designs. The largest scaled error was 6.65 × 10⁻⁹ or less. Both one-sided height derivatives were also checked at 100 mm.

### Run from the repository root

```sh
python -m pip install -r requirements.txt
python -m calculations.chassis.optimize
python -m calculations.mdf.optimize
python -m calculations.mdf.check_derivatives
```

The chassis command prints the selected design and requirement table. The MDF commands regenerate the linked results. To repeat the optional OMADS studies, install `OMADS==2610` and `samplerslib==2610.0` and set `RECOMPUTE = True` in the study notebook.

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
