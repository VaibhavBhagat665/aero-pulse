"""Build a portable snapshot of a simulated replay decision."""

from collections.abc import Iterable, Mapping


def build_decision_report(
    unit: int,
    forecast: Mapping,
    decision: Mapping,
    event_ids: Iterable[str],
    work_orders: Iterable[Mapping],
    review_items: Iterable[Mapping],
    drift_rows: list[dict] | None,
    drift_sensor_threshold: int,
    run_timestamp: str | None,
    model_name: str | None,
) -> dict:
    cycle = int(forecast["cycle"])
    asset_id = f"TF-{unit:03d}"
    eligible_events = set(event_ids)

    def included(records, key):
        return [
            dict(record) for record in records
            if record.get("asset_id") == asset_id
            and record.get(key) in eligible_events
            and record.get("cycle") is not None
            and int(record["cycle"]) <= cycle
        ]

    if drift_rows:
        flagged = sum(bool(row["Flagged"]) for row in drift_rows)
        drift = {
            "status": "alert" if flagged >= drift_sensor_threshold else "no_alert",
            "sensors_flagged": flagged,
            "sensors_scored": len(drift_rows),
            "sensor_results": drift_rows,
        }
    else:
        drift = {"status": "unavailable", "sensor_results": []}

    return {
        "schema_version": 1,
        "source": "simulated_replay",
        "demo_run_timestamp": run_timestamp,
        "asset_id": asset_id,
        "cycle": cycle,
        "forecast": {
            "model": model_name,
            "remaining_cycles": float(forecast["RUL_predicted"]),
            "lower_cycles": float(forecast["RUL_lower"]),
            "upper_cycles": float(forecast["RUL_upper"]),
        },
        "triage": {
            "previous_state": str(decision["state_from"]),
            "state": str(decision["state_to"]),
            "reason": str(decision["reason"]),
            "action": str(decision["action"]),
            "anomaly_score": float(decision["anomaly_score"]),
            "forecast_slope": float(decision["velocity"]),
            "missing_fraction": float(decision["missing_fraction"]),
        },
        "sensor_drift": drift,
        "work_orders_through_cycle": included(work_orders, "work_order_id"),
        "review_items_through_cycle": included(review_items, "review_id"),
    }
