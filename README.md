# MECH559 Group3 Project

Multidisciplinary design optimization of a pallet-lifting autonomous mobile robot.
A shared place for subsystem Python files and notebooks.

| Subsystem | Python files | Notebook |
|---|---|---|
| Chassis | [calculations/chassis](calculations/chassis) | [chassis.ipynb](notebooks/chassis/chassis.ipynb) |
| Powertrain | [calculations/powertrain](calculations/powertrain) | [notebooks/powertrain](notebooks/powertrain) |
| Lifter | [calculations/lifter](calculations/lifter) | [notebooks/lifter](notebooks/lifter) |

Each subsystem's files are independent. There is no shared runner or automatic recalculation.

## Chassis structural frame (Naim El Rouwadi)

Minimize the mass of a rectangular 6061 aluminium tube frame (two rails, four
crossbars, one common hollow section) for a 500 kg payload.

- **Variables:** tube width `w`, tube height `h`, wall thickness `t`, wheelbase `L`, track `B`.
- **Constraints:** thirteen inequalities in negative null form: frame strength, sag,
  ground clearance, braking and turning stability, pallet entry, cost, payload position,
  hollow-tube geometry, caster strength/buckling and caster contact.
- **Load cases:** 90 per design: static, braking, turning, combined braking and turning,
  and a 1.5x vertical bump, each at nine payload positions.

### Final design

| Quantity | Value |
|---|---:|
| Tube width x height x wall | 34.473 x 72.035 x 2.000 mm |
| Wheelbase x track | 900.0 x 533.8 mm |
| Chassis mass | 10.497 kg |
| Peak frame stress (allowable 66.667 MPa) | 66.667 MPa |
| Normal-operation sag (limit 2 mm) | 1.416 mm |
| Minimum caster force (required 150 N) | 150.0 N |
| Active set | frame strength, caster contact, minimum wall, minimum wheelbase |
| Lightest stock section (assumed metric list) | 30 x 80 x 2 mm, 10.611 kg |

### Files

| File | Purpose |
|---|---|
| [chassis.ipynb](notebooks/chassis/chassis.ipynb) | Executed notebook: model, optimization, verification and all studies |
| [chassis.py](calculations/chassis/chassis.py) | Analytical model, constraints, scaled SLSQP solver, independent verification |
| [run_checks.py](calculations/chassis/run_checks.py) | Evaluate the final design, re-solve from six starts, verify 540 member and 360 support checks |
| [optimization_analysis.py](calculations/chassis/optimization_analysis.py) | SLSQP vs trust-constr, monotonicity, reduced problem, Lagrange multipliers, sensitivity sweeps, stock sections |
| [run_omads.py](calculations/chassis/run_omads.py) | OMADS (mads) on the same problem, following the course notebook `L10/L10_OMADS_tutorials.ipynb` |
| [results](calculations/chassis/results) | Saved outputs of the scripts above |
| [test_chassis.py](tests/test_chassis.py) | Unit tests of the final model and solver |

### Run

Install [requirements.txt](requirements.txt), then from the repository root:

```text
python calculations/chassis/run_checks.py
python -m unittest discover -s tests -v
```

The longer studies are run from `calculations/chassis`:

```text
python optimization_analysis.py solvers
python optimization_analysis.py kkt
python optimization_analysis.py sweeps
python optimization_analysis.py discrete
python run_omads.py S1 S2 S3 S4 S5 S6
python run_omads.py --collect
```

### Results in brief

- **Solvers:** SLSQP and trust-constr reach the same design from all six starts
  (12 of 12 runs accepted); SLSQP needs a median of 60 model evaluations.
- **OMADS:** with 1000 blackbox evaluations, five of six starts end within 1% of the
  SLSQP optimum. The run from the proposal dimensions does not converge within the
  budget, nor with 3000 evaluations.
- **Monotonicity:** with the wall and wheelbase on their lower bounds and two active
  constraints, the problem reduces to one free variable (tube width), whose minimum
  coincides with the five-variable optimum.
- **Lagrange multipliers:** 1 mm more minimum wall costs about 1.16 kg, 100 N more caster
  reserve about 0.26 kg, 10 mm more wheelbase about 0.06 kg; 1 MPa more allowable stress
  saves about 0.03 kg. Re-optimization confirms these to within a few percent for small changes.

### Assumptions and limits

The model is a simplified linear-elastic beam model with stated load paths. The four
casters carry all vertical load; the drive wheels pass braking and turning forces into
the frame and their traction is not checked. A friction-consistent drive-wheel preload
(about 954 N per wheel at an assumed friction coefficient of 0.6) has no feasible design
inside the bounds and is left to the system-level study. The 150 N caster contact
reserve, the 100 MPa effective yield strength, the 2 mm sag limit and the stock tube
list are stated project assumptions. Battery, equipment and lifter values are fixed
inputs. Agreement between starting designs and solvers supports a local optimum, not a
proven global one.
