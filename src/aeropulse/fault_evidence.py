"""Summarize turbofan sensor contributions as inspection clues."""

SENSOR_GROUPS = {
    "HPC": ("s3", "s7", "s11", "s12"),
    "FAN": ("s8", "s13", "s15"),
}
GROUP_LABELS = {
    "HPC": "High-pressure compressor",
    "FAN": "Fan / low-pressure compressor",
    "MIXED": "Mixed sensor evidence",
    "UNKNOWN": "No clear component",
}


def explain_sensor_contributions(feature_names, contributions):
    """Rank sensor families by total contribution magnitude and retain signed shifts."""
    signed = {}
    magnitude = {}
    for name, contribution in zip(feature_names, contributions, strict=True):
        sensor = name.split("_", 1)[0]
        if not (sensor.startswith("s") and sensor[1:].isdigit()):
            continue
        value = float(contribution)
        signed[sensor] = signed.get(sensor, 0.0) + value
        magnitude[sensor] = magnitude.get(sensor, 0.0) + abs(value)

    top = sorted(
        (sensor for sensor, value in magnitude.items() if value > 0),
        key=lambda sensor: (-magnitude[sensor], sensor),
    )[:3]
    counts = {group: sum(sensor in sensors for sensor in top) for group, sensors in SENSOR_GROUPS.items()}
    if counts["HPC"] and counts["FAN"]:
        clue = "MIXED"
    else:
        clue = next((group for group, count in counts.items() if count >= 2), "UNKNOWN")

    return {
        "inspection_clue": clue,
        "top_sensors": [
            {
                "sensor": sensor,
                "group": next((group for group, sensors in SENSOR_GROUPS.items() if sensor in sensors), None),
                "signed_cycles": signed[sensor],
                "importance_cycles": magnitude[sensor],
            }
            for sensor in top
        ],
    }
