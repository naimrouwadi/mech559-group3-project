# Naim's space: chassis

`naim.py` contains the existing analytical Sprint 2 calculations, refactored into a function with explicit inputs. The original 54 member cases and twelve requirement values were checked against the previous notebook.

Change current numerical inputs in `config/inputs.json`. Edit this module when changing equations. The powertrain and lifter interface dictionaries arrive from the coordinator; do not paste their numbers into this file.

`robot/verification.py` contains the independent standard-formula checks, actual crossbar hand calculation, shared-input response checks and the + / - / blank local monotonicity table. `docs/chassis_formulas.md` explains the equations. The notebook runs this same code rather than maintaining another calculation copy.
