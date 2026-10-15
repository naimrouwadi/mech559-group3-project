# MECH559 Group3 Project

**Edit the inputs, run the project, open the results.**

These are the five files you work with:

| File | What it does |
|---|---|
| [inputs.json](inputs.json) | All input values, shared by the three of us |
| [naim.py](naim.py) | Naim's chassis calculations, already filled |
| [abdul.py](abdul.py) | Abdul's powertrain calculations, ready to fill |
| [makram.py](makram.py) | Makram's lifter calculations, ready to fill |
| [run.py](run.py) | Connects the three files and runs everything |

## How to use it

Use Python 3.12 or newer. Open a terminal in this folder and install the packages once:

```shell
python -m pip install -r requirements.txt
```

1. Change a value in **inputs.json** and save it.
2. Run **`python run.py`**.
3. Open **results.txt**. The main results are at the top; the detailed calculations follow.

For example, change `payload_mass_kg` from `500` to `510` and run again. The chassis loads, stress, deflection and requirement checks update using the new payload.

## How our parts connect

Put common values under `shared`, and each person's own inputs under `chassis`, `powertrain` or `lifter`. The payload includes the pallet. Use the units written in the names: metres, kilograms, seconds and pascals.

Abdul and Makram add calculations in their own Python files. Each file includes a short template showing which outputs to return. For example, Abdul's calculated battery mass goes straight into Naim's chassis loads. `run.py` repeats the three calculations until their shared outputs settle.

**Their files are still blank.** Until they fill them, `temporary_partner_values` supplies the earlier agreed masses and dimensions. These also provide the starting values once their code is added. The results clearly show when temporary values are being used.

## Working together

Pull the latest GitHub changes before editing. Save and run your changes, then commit and push them. The others pull to receive your update. GitHub also checks and reruns the project after each push; the single results file is available under **Actions -> latest run -> robot-results**. Overleaf is updated separately.

<details>
<summary>Optional automatic rerun and checks</summary>

Use `python run.py --watch` to rerun when you save local inputs or code. Keep the terminal open; Ctrl+C stops it. It does not automatically pull teammates' changes.

The `checks` folder contains the calculation checks and the frozen Sprint 2 reference, not another set of live inputs. You normally do not need to edit it. To check the code yourself, run:

```shell
python -m unittest discover -s checks -v
```

Naim's model uses simple beam calculations, nine payload positions and four corner supports. It has no welding, wheel springs or FEA. Local monotonicity holds partner outputs fixed and uses `+`, `-` and blank. This is the current design, not an optimized design.

</details>
