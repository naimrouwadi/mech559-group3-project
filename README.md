# MECH559 Group3 Project

One shared project for the robot's chassis, powertrain and lifter calculations.

| Owner | Subsystem | Calculation file | Current state |
|---|---|---|---|
| Naim El Rouwadi | Chassis | [naim.py](subsystems/chassis/naim.py) | Filled with the verified Sprint 2 calculations |
| Abdul Saboor Khan | Powertrain | [abdul.py](subsystems/powertrain/abdul.py) | Blank calculation slot |
| Makram Kerbage | Lifter | [makram.py](subsystems/lifter/makram.py) | Blank calculation slot |

Abdul and Makram's code is not implemented here. Their last agreed interface values are clearly marked under `provisional_interfaces`. These let Naim's model run while they fill their sections. Every generated report identifies that the project is still partial.

## Start here

Use Python 3.12 or newer. From this repository folder:

```shell
python -m pip install -r requirements.txt
python run.py
```

Open `results/report.md` for the readable results. The `results` folder also contains the input snapshot, shared outputs, all 54 member cases, requirement checks, hand calculation and local monotonicity table.

To recalculate automatically after saving a local input or calculation file:

```shell
python run.py --watch
```

Keep that terminal open; Ctrl+C stops watching. For a quicker run without the local derivative checks, use `python run.py --skip-trends`.

## Where to change a variable

Edit [config/inputs.json](config/inputs.json). It is the single place for the current numerical inputs:

- `shared`: payload, gravity and common layout requirements.
- `chassis`: Naim's geometry, material assumptions and limits.
- `powertrain`: space for Abdul's own design inputs.
- `lifter`: space for Makram's own design inputs.
- `provisional_interfaces`: temporary partner outputs until their models are implemented.
- `coupling`: convergence settings for feedback between subsystems.

For example, change `shared.payload_mass_kg` and rerun. The chassis loads, stresses, sag, stability, requirements and generated results are recalculated together. While Abdul's module is blank, change `provisional_interfaces.powertrain.battery_mass_kg` to update the chassis battery load. Once Abdul returns calculated outputs, his outputs take over automatically.

## How the three codes connect

Each subsystem reads the shared inputs and returns named outputs with units in the names. The coordinator passes those outputs to the other subsystems. It repeats the calculations when there is feedback, such as battery mass depending on total vehicle mass. A run fails clearly if the interfaces do not converge.

See [the shared-output contract](docs/interfaces.md), [Abdul's instructions](subsystems/powertrain/README.md) and [Makram's instructions](subsystems/lifter/README.md).

The notebook [naim_chassis.ipynb](notebooks/naim_chassis.ipynb) runs the same project and displays its results. Keep equations in the Python modules; use notebooks for explanations and plots. The two partner notebooks are blank spaces ready for their work.

## Stay coordinated

1. Pull the newest `main` before starting work.
2. Make a branch for your change. Edit your own subsystem and the relevant shared inputs.
3. Run `python run.py` and `python -m unittest discover -s tests -v`.
4. Push the branch and open a pull request so changes to shared variables are visible to everyone.
5. Merge, then everyone pulls the updated `main`.

GitHub runs the tests and recalculates results on every push and pull request. Download the `robot-results` artifact from the completed Actions run. Local watch mode reacts to files on your own computer; teammates receive changes after pulling. The runner generates calculation reports; the Overleaf paper is updated separately.

## Chassis scope and verified reference

Naim's model uses six simply supported members, nine payload positions and four corner supports. Verification uses simple beam formulas, a worked crossbar example, force/moment balance, limiting cases and input response checks. Welding and wheel springs are outside the current scope. The effective strength stays at the stated 100 MPa assumption with safety factor 1.5.

At the original 500 kg reference input, the chassis mass is 21.084944 kg, maximum member stress bound is 12.988415 MPa, and combined sag estimate is 0.437942 mm. All twelve stated requirements pass. These are a reference design, not optimization results. See [the calculation explanation](docs/chassis_formulas.md).

The regression fixtures freeze the original reference case. Changing the live inputs updates the results without pretending the old reference values are the new answer.

## Team access

This is a private repository. Add collaborators through **Settings → Collaborators → Add people** using a GitHub username or email address. GitHub invitations are specific to a recipient; the repository URL is not a general access-granting invite link. [GitHub instructions](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/repository-access-and-collaboration/inviting-collaborators-to-a-personal-repository).
