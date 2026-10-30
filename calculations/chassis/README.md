# Current chassis files — Sprint 3

The current 500 kg chassis model uses four corner casters for vertical support
and mid-wheelbase drive stations for both braking and turning forces. It keeps
the same 13 engineering constraints, five dimension bounds and 90 load cases.
The 2 mm sag limit applies to the 81 normal-operation cases; nine separate
vertical bump cases use a 1.5 load multiplier.

SLSQP, trust-constr and COBYLA are implemented together in the Python script
and optimization notebook. All 18 runs (six starts per method) passed. The
best masses were 10.192640144, 10.192644508 and 10.192640144 kg, respectively;
all methods gave about 429.64 mm track. Median model evaluations were 63,
153 and 162.5. These are repeatable local results, not a global-optimality proof.

The three named files below are the current organized deliverables. Older
`chassis.py`, `verify_details.py` and `chassis.ipynb` files belong to the earlier
Sprint 2 upload. Root-level results and documentation also describe that upload.

## Python and notebooks

- [Python script](chassis_optimization.py): calculations, optimization with all
  three algorithms, independent checks and sensitivity-study functions.
- [Calculations notebook](../../notebooks/chassis/01_Chassis_Calculations.ipynb).
- [Optimization notebook](../../notebooks/chassis/02_Chassis_Optimization.ipynb):
  method explanations, all three results, convergence plots and saved outputs.

From the repository root, using Python 3.12:

```sh
python -m pip install -r calculations/chassis/requirements.txt
python calculations/chassis/chassis_optimization.py --check-only
python calculations/chassis/chassis_optimization.py --compare-optimizers
```

Running the script without an option performs the original six-start SLSQP
optimization. `--starts 1` limits a check to the first start. `--sensitivity`
uses the included `data/sample_plan.csv`. Generated outputs go to the script's
`results/optimization_script` directory. The recorded comparison used SciPy
1.13.1; the chassis-specific requirements preserve that implementation.
