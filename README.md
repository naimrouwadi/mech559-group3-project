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
