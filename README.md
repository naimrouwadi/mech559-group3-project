# MECH559 Group3 Project

**Put Python code in `calculations/`, notebooks in `notebooks/`, and input values in `inputs.json`.**

## Where each person's work goes

| Person | Subsystem | Python code used by the project | Notebook for notes and exploration |
|---|---|---|---|
| Naim El Rouwadi | Chassis | [calculations/chassis.py](calculations/chassis.py) | [notebooks/chassis.ipynb](notebooks/chassis.ipynb) |
| Abdul Saboor Khan | Powertrain | [calculations/powertrain.py](calculations/powertrain.py) | [notebooks/powertrain.ipynb](notebooks/powertrain.ipynb) |
| Makram Kerbage | Lifter | [calculations/lifter.py](calculations/lifter.py) | [notebooks/lifter.ipynb](notebooks/lifter.ipynb) |

Keep these filenames when uploading updates. The `notebooks` folder is only for `.ipynb` files.

Your chassis code is filled. Abdul and Makram have blank templates in both folders. Their Python files show exactly where to add calculations and which results to return. Keep the `calculate(...)` function and the output names shown in each template.

| Other file | Purpose |
|---|---|
| [inputs.json](inputs.json) | Shared inputs and each subsystem's own inputs |
| [run.py](run.py) | Runs and connects the three Python files |
| [results.txt](results.txt) | Saved results from the last committed calculation run |
| `checks/` | Automatic checks; normally no edits needed |

## Run the project

Use Python 3.12 or newer. From the main project folder, install the packages once:

```shell
python -m pip install -r requirements.txt
```

After changing any input or calculation, run:

```shell
python run.py
```

Open **[results.txt](results.txt)**. It contains the main results, requirement checks, monotonicity table and detailed calculations. Every run replaces this file. Generate it with the code; do not type results into it by hand.

For automatic reruns when you save a local input or Python file, use `python run.py --watch`. Keep the terminal open; Ctrl+C stops it.

## Add your calculations and shared values

1. Put your own input numbers under `chassis`, `powertrain` or `lifter` in `inputs.json`. Put common numbers such as payload and gravity under `shared`. The payload includes the pallet; units are written in the names.
2. Add your equations inside your subsystem's `calculate(...)` function. Abdul and Makram read common values from `context['shared']` and other subsystem results from `context['chassis']`, `context['powertrain']` or `context['lifter']`.
3. Return the calculated values using the names shown in your template. For example, Abdul returns `battery_mass_kg`, and the chassis automatically uses it for its loads.
4. Run `python run.py` again. It repeats the connected calculations until their shared outputs settle.

Until Abdul and Makram fill their functions, `temporary_partner_values` supplies their earlier agreed masses and dimensions. The report clearly marks these as temporary. These values also provide starting guesses after the functions are filled.

Changing only a notebook does not change the shared robot calculation. Move finished equations into your `.py` file. Naim's notebook already runs the shared code and shows its current results. Open notebooks in Jupyter or a notebook editor; for Jupyter, install it separately with `python -m pip install notebook`, then run `python -m notebook` from the project folder.

## Upload files using the GitHub website

You need collaborator access to this private repository first.

1. Open this repository on GitHub, then open **calculations** for Python code or **notebooks** for a notebook.
2. Choose **Add file -> Upload files**.
3. Select your file using the name in the owner table. For example, Abdul uploads `powertrain.py` inside `calculations` and `powertrain.ipynb` inside `notebooks`.
4. Review the file and write a short description, such as `Update powertrain calculations`.
5. Choose **Commit changes** to save it. For a review by the team first, choose a new branch and create a pull request.
6. Update your values in `inputs.json` as needed. Once code and inputs are saved, open **Actions** and wait for the latest calculation run to pass.

To replace an uploaded file later, repeat these steps with the **same folder and filename**. For a small Python or input edit, open the file, click the pencil icon, edit it, then choose **Commit changes**. See GitHub's [upload instructions](https://docs.github.com/en/repositories/working-with-files/managing-files/adding-a-file-to-a-repository) and [editing instructions](https://docs.github.com/en/repositories/working-with-files/managing-files/editing-files).

## Update from your computer

With Git installed, download a working copy once:

```shell
git clone https://github.com/naimrouwadi/mech559-group3-project.git
cd mech559-group3-project
python -m pip install -r requirements.txt
```

Each time you work:

1. Start with `git pull` to get the team's latest changes.
2. Edit your files and the relevant inputs.
3. Recalculate and check the project:

```shell
python run.py
python -m unittest discover -s checks -v
```

4. Review your changes with `git diff`, then upload them, including the freshly generated report:

```shell
git add calculations notebooks inputs.json results.txt
git commit -m "Update subsystem calculations and results"
git push
```

Use a commit message naming the subsystem you changed. Everyone else runs `git pull` to receive the update. GitHub is not live shared editing; saving a local file alone does not upload it.

## Get the latest results

The repository's **[results.txt](results.txt)** is a saved snapshot, with the run time and inputs included. After a website upload, GitHub recalculates a fresh report under **Actions -> latest successful run for your change -> robot-results**. Download and unzip that report. The automatic run does not replace the committed snapshot.

To refresh the saved snapshot, run `python run.py` locally and commit `results.txt` with your code, or upload the fresh Actions report to the main project folder. Check that the report belongs to the latest code and inputs.

Naim's model uses simple beams, nine payload positions and four corner supports. It has no welding, wheel springs or FEA. Local monotonicity holds partner outputs fixed and uses `+`, `-` and blank. These are current design checks, not optimization results. Overleaf is updated separately.
