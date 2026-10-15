"""Abdul's powertrain calculations. Add your work inside calculate()."""


def calculate(design, context):
    """design contains your inputs from inputs.json -> powertrain.

    Read common inputs with context['shared']['payload_mass_kg'], for example.
    Read total mass with context['chassis']['vehicle_mass_kg'].
    context['lifter'] contains Makram's latest outputs.
    Put calculations below, then replace return None with your output dictionary.
    """
    # Add your calculations here.

    # Return these four calculated values when ready:
    # return {
    #     'battery_mass_kg': battery_mass,
    #     'equipment_mass_kg': equipment_mass,
    #     'braking_accel_m_s2': braking_acceleration,
    #     'turning_accel_m_s2': turning_acceleration,
    # }
    # Equipment includes other equipment and drives; exclude the frame, payload,
    # battery, wheels and lifter structure so their masses are not counted twice.
    # Use positive acceleration magnitudes. Units are written in the key names.
    return None  # Keep temporary values in use until your calculations are ready.
