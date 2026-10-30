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

## Open the two current notebooks

- [01_Chassis_Calculations.ipynb](01_Chassis_Calculations.ipynb)
- [02_Chassis_Optimization.ipynb](02_Chassis_Optimization.ipynb)
- [Standalone Python script](../../calculations/chassis/chassis_optimization.py)

Both notebooks contain their model code and executed outputs. Start JupyterLab
from this directory so relative paths resolve to the included data:

```sh
python -m pip install -r calculations/chassis/requirements.txt
cd notebooks/chassis
jupyter lab
```

Run the install command from the repository root before changing directory.
The optimization notebook runs the reference SLSQP solve and reads the saved
18-run comparison in `results/optimizer_comparison`. Set
`RUN_NEW_OPTIMIZER_COMPARISON=True` to rerun all three methods from six starts.
The `data` folder contains the existing 217-scenario sensitivity study and its
sampling plan. `RUN_FULL_PARAMETER_STUDY=True` reruns that separate study.

The stored outputs were checked before upload: the calculation notebook has
16 executed code cells and the optimization notebook has 19, with no errors.
All three primary files preserve the verified local code and saved outputs; Git may normalize text line endings.
