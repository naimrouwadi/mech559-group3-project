# Makram's space: lifter

Your calculation file is `makram.py`. The function is intentionally blank and returns `None`.

1. Put your design inputs in the `lifter` section of `config/inputs.json`.
2. Read common inputs from `context['shared']` and chassis outputs from `context['chassis']`.
3. Add your own calculations to `calculate(design, context)`.
4. Return the six required mass/height/geometry outputs in [the interface contract](../../docs/interfaces.md).
5. Run the project and tests from the repository root.

Your outputs replace the provisional lifter values automatically. The chassis then recalculates its loads, assumed mounting spacing and clearance. `notebooks/makram_lifter.ipynb` is available for explanations and plots.
