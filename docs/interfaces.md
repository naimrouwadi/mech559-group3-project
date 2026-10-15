# Shared inputs and outputs

Use SI units in calculations: m, kg, N, Pa and seconds. Only result tables convert to mm and MPa.

## Ownership

| Quantity | Owner / location | Used by |
|---|---|---|
| Payload, gravity, stand height and layout clearances | `config/inputs.json` → `shared` | All three |
| Tube dimensions, wheelbase, track and material assumptions | `chassis` inputs | Chassis; geometry exported to partners |
| Battery and other equipment masses; braking and turning acceleration | Powertrain outputs | Chassis loading, stability and total mass |
| Lifter structural mass, raised/lowered height and arm geometry | Lifter outputs | Chassis loads, clearance and assumed mounting spacing |
| Frame mass, total vehicle mass, CG and frame geometry | Chassis outputs | Partner calculations |

The payload includes the pallet. Lifter mass is structural mass only. `equipment_mass_kg` includes the 40 kg equipment/lift-drive allowance plus the traction motor mass in the current provisional value. The chassis already adds frame, payload, battery, equipment, lifter and wheel masses to obtain total vehicle mass. Avoid counting any of them twice.

## Partner function contract

```python
def calculate(design, context):
    # design = this owner's input dictionary from config/inputs.json
    # context['shared'] = common project inputs
    # context['chassis'], ['powertrain'], ['lifter'] = latest outputs
    return None  # Keep this until the actual calculations are implemented.
```

Once implemented, return a dictionary containing every required output below. An incomplete dictionary fails rather than silently mixing calculated and provisional outputs. Values must be finite, nonnegative numerical scalars; use the units in each key. Inputs are copied before each call, so changing `context` inside a function does not modify another subsystem.

### Abdul: powertrain outputs

| Key | Meaning |
|---|---|
| `battery_mass_kg` | Battery pack mass |
| `equipment_mass_kg` | Other supported equipment and drive masses; excludes chassis, payload, battery and lifter structure |
| `braking_accel_m_s2` | Braking acceleration magnitude used for the tipping check |
| `turning_accel_m_s2` | Lateral acceleration magnitude used for the tipping check |

### Makram: lifter outputs

| Key | Meaning |
|---|---|
| `structural_mass_kg` | Lifter structural mass, excluding payload and equipment already counted above |
| `lowered_height_m` | Collapsed lifter height |
| `raised_height_m` | Raised lifter height |
| `arm_length_m` | Lifter arm length used for mount spacing |
| `arm_depth_m` | Arm section depth used for mount spacing |
| `plate_thickness_m` | Plate thickness used for mount spacing |

### Naim: chassis outputs

`frame_mass_kg`, `vehicle_mass_kg`, `cg_height_m`, `wheelbase_m`, `track_width_m`, `tube_height_m`, `ground_clearance_m`, `max_deflection_m`.

These are accessible through `context['chassis']`. All three output dictionaries are saved in `results/summary.json`.

## Calculation order and feedback

The coordinator first calculates a starting chassis using the provisional partner interfaces. It then evaluates powertrain, lifter and chassis in that order, passing fresh outputs forward. It repeats until every shared output changes by less than the configured absolute/relative tolerances. Default maximum: 50 passes. The provisional values serve as starting guesses even after both models are implemented.

A `placeholder` status means the corresponding model returned `None`; its values are still manual assumptions. Numerical convergence with placeholders does not mean all three subsystem calculations are complete. Local monotonicity varies only the five chassis dimensions with partner outputs fixed; it is not a full coupled-system sensitivity calculation.

## Adding another shared quantity

Agree on its owner and unit, add it to the owner's returned output dictionary, and read it from `context` in the receiving model. Update this document and the regression/integration tests. If it becomes a required partner output, add it to `REQUIRED` in `robot/config.py` and give it an initial value in `provisional_interfaces`.
