# Abdul's space: powertrain

Your calculation file is `abdul.py`. The function is intentionally blank and returns `None`.

1. Put your design inputs in the `powertrain` section of `config/inputs.json`.
2. Read common inputs from `context['shared']` and chassis outputs from `context['chassis']`.
3. Add your own calculations to `calculate(design, context)`.
4. Return `battery_mass_kg`, `equipment_mass_kg`, `braking_accel_m_s2` and `turning_accel_m_s2`.
5. Run the project and tests from the repository root.

Your outputs replace the provisional powertrain values automatically. Do not edit Naim's code to transfer new masses. See [the interface contract](../../docs/interfaces.md). `notebooks/abdul_powertrain.ipynb` is available for explanations and plots.
