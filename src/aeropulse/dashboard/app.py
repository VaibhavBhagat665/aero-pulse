"""AERO-PULSE dashboard for the standalone turbofan simulation."""

import base64
import json
from pathlib import Path
import sys
from time import monotonic

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


OUTPUTS = Path(__file__).resolve().parents[3] / "proof_outputs"
SOURCE_DIR = str(Path(__file__).resolve().parents[2])
if SOURCE_DIR not in sys.path:
    sys.path.insert(0, SOURCE_DIR)
from aeropulse.fault_evidence import GROUP_LABELS
from aeropulse.dashboard.decision_report import build_decision_report
from aeropulse.mlops.drift import PSI_ALERT_FLOOR, replay_sensor_drift
from aeropulse.mlops.promotion import promotion_checks

HERO_IMAGE = Path(__file__).with_name("turbofan-blue-hero.jpg")
DASHBOARD_CSS = Path(__file__).with_name("dashboard.css")
DEMO_COMMAND = (
    "uv run --no-project --python 3.11 --with numpy --with pandas --with scipy "
    "--with scikit-learn --with lightgbm --with polars --with pydantic --with structlog --with requests "
    "python PROOF_OF_CONCEPT.py"
)
FORECAST = "#1259cd"
MUTED = "#4f6277"
GRID = "#dbe5f0"
PLAYBACK_INTERVAL = 0.5
DRIFT_SENSOR_THRESHOLD = 3

st.set_page_config(page_title="AERO-PULSE | Fleet Operations", layout="wide")


@st.cache_data(show_spinner=False, max_entries=16)
def load_json(path, modified_ns):
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False, max_entries=12)
def load_csv(path, modified_ns, options):
    return pd.read_csv(path, **options)


@st.cache_data(show_spinner=False, max_entries=4)
def hero_image_data(path, modified_ns):
    return base64.b64encode(path.read_bytes()).decode("ascii")


st.html("<style>" + DASHBOARD_CSS.read_text(encoding="utf-8") + "</style>")


def read_json(filename, default):
    path = OUTPUTS / filename
    if not path.is_file():
        return default
    return load_json(path, path.stat().st_mtime_ns)


def engine_label(unit):
    return f"TF-{unit:03d}"


def read_csv_if_present(filename, **options):
    path = OUTPUTS / filename
    return load_csv(path, path.stat().st_mtime_ns, options) if path.is_file() else None


demo_error = None
try:
    predictions = read_csv_if_present("04_predictions.csv")
    orders = read_json("06_work_orders.json", [])
    reviews = read_json("08_review_queue.json", [])
    summary = read_json("00_SUMMARY_REPORT.json", {})
    telemetry = read_csv_if_present("01_raw_data.csv")
    replay = read_csv_if_present("07_triage_replay.csv", keep_default_na=False)
except (ValueError, OSError) as error:
    demo_error = f"Could not read the demo outputs: {error}"
    predictions = telemetry = replay = None
    orders = []
    reviews = []
    summary = {}

required = {"unit_id", "cycle", "RUL", "RUL_predicted", "RUL_lower", "RUL_upper"}
if predictions is not None and (predictions.empty or not required.issubset(predictions.columns)):
    demo_error = "The prediction file has no usable forecasts. Regenerate the demo outputs."
    predictions = None

engine_options = []
if predictions is not None:
    predictions = predictions.sort_values(["unit_id", "cycle"])
    engine_options = predictions["unit_id"].drop_duplicates().tolist()
performance = summary.get("model_performance", {})
orders_by_asset = {order["asset_id"]: order for order in orders}
reference_units = set(telemetry["unit_id"].unique()) - set(engine_options) if telemetry is not None else set()
state_names = {
    "S0": "Healthy", "S1": "Watch", "S2": "Preventive",
    "S3": "Critical", "S4": "Human review",
}


def stop_playback():
    st.session_state["replay_playing"] = False


def show_sensor_drift(unit, cycle):
    if telemetry is None:
        return
    drift = replay_sensor_drift(telemetry, reference_units, unit, int(cycle))
    if drift.empty:
        st.caption("Sensor drift is available once at least 20 age-matched readings can be compared.")
        return
    flagged = int(drift["Flagged"].sum())
    status = "Drift alert" if flagged >= DRIFT_SENSOR_THRESHOLD else "No drift alert"
    with st.expander(f"Sensor drift · {status} · {flagged} of {len(drift)} sensors flagged"):
        st.caption(
            "Compares the last 30 operating cycles with the same ages on the demo's reference engines. "
            f"A sensor is flagged when PSI reaches {PSI_ALERT_FLOOR:.2f} and exceeds "
            "the observed variation among reference engines. Three flagged sensors raise an alert."
        )
        st.dataframe(
            drift.sort_values(["Flagged", "PSI"], ascending=False).round(
                {"PSI": 3, "Reference variation": 3}
            ),
            hide_index=True,
            use_container_width=True,
        )
    return drift.to_dict(orient="records")


def replay_cycle(unit, engine_replay):
    cycles = engine_replay["cycle"].tolist()
    event_cycles = set(engine_replay.loc[engine_replay["event_id"] != "", "cycle"])
    cycle_key = f"cycle-{unit}"
    state = st.session_state
    selected = state.get(cycle_key, cycles[-1])
    if selected not in cycles:
        selected = cycles[-1]
    playing = state.get("replay_playing", False)
    next_event = min((cycle for cycle in event_cycles if cycle > selected), default=None)
    play, jump = st.columns(2)
    label = "Pause replay" if playing else "Replay from start" if selected == cycles[-1] else "Play replay"
    if play.button(label, key="replay-toggle"):
        if playing:
            stop_playback()
        else:
            if selected == cycles[-1]:
                selected = cycles[0]
            state[cycle_key] = selected
            state["replay_playing"] = True
            state["replay_next_tick"] = monotonic() + PLAYBACK_INTERVAL
        st.rerun()
    if jump.button("Next work order or review", disabled=next_event is None or playing):
        selected = next_event

    if playing and monotonic() >= state["replay_next_tick"]:
        next_index = min(cycles.index(selected) + 1, len(cycles) - 1)
        selected = cycles[next_index]
        state["replay_next_tick"] = monotonic() + PLAYBACK_INTERVAL
        if selected in event_cycles or next_index == len(cycles) - 1:
            state[cycle_key] = selected
            stop_playback()
            st.rerun()

    state[cycle_key] = selected
    selected = st.select_slider(
        "Replay through cycle", options=cycles, key=cycle_key, disabled=playing,
    )
    st.caption("Recorded demo playback. Automatically pauses at new work orders and review items.")
    return selected


@st.fragment(run_every=PLAYBACK_INTERVAL if st.session_state.get("replay_playing") else None)
def show_engine_replay(unit):
    decision = None
    events_through_cycle = []
    main, detail = st.columns([2.3, 1], gap="large")
    with main:
        series = predictions[predictions["unit_id"] == unit]
        engine_replay = None
        if replay is not None:
            engine_replay = replay[replay["unit_id"] == unit].sort_values("cycle")
            engine_replay = engine_replay[engine_replay["cycle"].isin(series["cycle"])]
            if not engine_replay.empty:
                selected_cycle = replay_cycle(unit, engine_replay)
                engine_replay = engine_replay[engine_replay["cycle"] <= selected_cycle]
                series = series[series["cycle"] <= selected_cycle]
        current = series.iloc[-1]
        st.subheader("1. Sensor readings")
        if telemetry is not None:
            readings = telemetry.loc[
                (telemetry["unit_id"] == unit) & (telemetry["cycle"] <= current["cycle"])
            ].sort_values("cycle")
            sensor = st.selectbox(
                "Sensor", ["T24", "T30", "T50", "Nc"],
                format_func=lambda name: {
                    "T24": "T24 · Low pressure compressor outlet temperature",
                    "T30": "T30 · High pressure compressor outlet temperature",
                    "T50": "T50 · Low pressure turbine outlet temperature",
                    "Nc": "Nc · Core speed",
                }[name],
            )
            if readings.empty:
                st.info("This engine has no recorded sensor readings.")
            else:
                sensor_chart = go.Figure(go.Scatter(
                    x=readings["cycle"], y=readings[sensor], mode="lines",
                    line=dict(color=FORECAST, width=2),
                ))
                sensor_chart.update_layout(
                    height=210, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#f2f6fc",
                    font=dict(color=MUTED), margin=dict(l=12, r=12, t=12, b=12),
                    xaxis=dict(title="Operating cycle", gridcolor=GRID),
                    yaxis=dict(title=sensor, gridcolor=GRID),
                )
                st.plotly_chart(sensor_chart, use_container_width=True, theme=None,
                                config={"displayModeBar": False}, key="sensor-history")
                st.caption("This is one of the recorded sensor channels. The model uses features derived from multiple channels.")
        else:
            st.info("Rerun the proof of concept to generate the sensor history.")

        st.subheader("2. Remaining life forecast")
        st.caption("Compare the model forecast with the known remaining life in the simulation.")
        fig = go.Figure()
        fig.add_scatter(x=series["cycle"], y=series["RUL_lower"], mode="lines",
                        line=dict(width=0), hoverinfo="skip", showlegend=False)
        fig.add_scatter(x=series["cycle"], y=series["RUL_upper"], mode="lines",
                        line=dict(width=0), fill="tonexty", fillcolor="rgba(18,89,205,.14)",
                        name="Prediction interval", hoverinfo="skip")
        fig.add_scatter(x=series["cycle"], y=series["RUL"], mode="lines", name="Simulated actual",
                        line=dict(color=MUTED, dash="dot"))
        fig.add_scatter(x=series["cycle"], y=series["RUL_predicted"], mode="lines", name="Forecast",
                        line=dict(color=FORECAST, width=3))
        fig.update_layout(
            height=415, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#f2f6fc",
            font=dict(color=MUTED), hovermode="x unified",
            margin=dict(l=12, r=12, t=15, b=12),
            legend=dict(orientation="h", y=-0.22),
            xaxis=dict(title="Operating cycle", gridcolor=GRID),
            yaxis=dict(title="Remaining life (cycles)", gridcolor=GRID),
        )
        st.plotly_chart(fig, use_container_width=True, theme=None, config={"displayModeBar": False})
    with detail:
        st.subheader("3. Maintenance decision")
        st.subheader(engine_label(unit))
        st.metric("Predicted life remaining", f"{current['RUL_predicted']:.1f} cycles")
        st.caption(f"Cycle {current['cycle']:.0f} · Prediction interval "
                   f"{current['RUL_lower']:.1f}–{current['RUL_upper']:.1f} cycles")
        order = orders_by_asset.get(engine_label(unit))
        if engine_replay is not None and not engine_replay.empty:
            decision = engine_replay.iloc[-1]
            before, after = decision["state_from"], decision["state_to"]
            st.metric("Triage state", f"{after} · {state_names[after]}")
            if before != after:
                st.caption(f"Transition at this cycle: {before} → {after}")
            st.write(decision["reason"])
            st.caption(f"Anomaly score {decision['anomaly_score']:.2f} · "
                       f"Forecast slope {decision['velocity']:.2f} cycles per cycle · "
                       f"Missing sensor readings {decision['missing_fraction']:.1%}")
            if after in {"S2", "S3", "S4"}:
                st.warning(decision["action"])
            else:
                st.info(decision["action"])
            events = engine_replay.loc[
                engine_replay["event_id"] != "", ["cycle", "state_to", "event_id"]
            ]
            events_through_cycle = events["event_id"].tolist()
            if not events.empty:
                st.caption("Work orders and review items through this cycle")
                st.dataframe(events.rename(columns={
                    "cycle": "Cycle", "state_to": "State", "event_id": "Reference"
                }), hide_index=True, use_container_width=True)
        elif order:
            st.warning(order["recommended_action"])
            st.caption(f"{order['priority'].title()} priority · {order['work_order_id']}")
        else:
            st.info("No work order in this demo run.")

    drift_rows = show_sensor_drift(unit, current["cycle"])
    if decision is not None:
        report = build_decision_report(
            unit, current, decision, events_through_cycle, orders, reviews, drift_rows,
            DRIFT_SENSOR_THRESHOLD, summary.get("execution_timestamp"), performance.get("model_type"),
        )
        st.download_button(
            "Download decision report",
            data=json.dumps(report, indent=2, allow_nan=False),
            file_name=f"{report['asset_id']}-cycle-{report['cycle']}-decision.json",
            mime="application/json",
            disabled=st.session_state.get("replay_playing", False),
        )

def show_fleet():
    st.title("Fleet replay")
    if not engine_options:
        st.info(demo_error or "Generate the standalone demo outputs to replay an engine.")
        with st.expander("Demo setup"):
            st.code(DEMO_COMMAND, language="powershell")
        return
    if replay is None:
        st.info("These demo outputs predate cycle replay. Regenerate them to enable playback.")
    default_unit = min(
        engine_options,
        key=lambda unit: orders_by_asset.get(engine_label(unit), {}).get("predicted_rul", float("inf")),
    )
    unit = st.selectbox(
        "Engine", engine_options, index=engine_options.index(default_unit),
        format_func=engine_label, on_change=stop_playback,
    )
    show_engine_replay(unit)


def show_maintenance():
    st.title("Maintenance")
    if demo_error:
        st.warning(demo_error)
    order_count, review_count = st.columns(2)
    order_count.metric("Generated work orders", len(orders))
    review_count.metric("Human review items", len(reviews))
    review_first = st.session_state.get("review-queue-first", False)
    if review_first:
        show_review_items()
    st.subheader("Generated work orders")
    if orders:
        columns = {
            "work_order_id": "Work order", "asset_id": "Engine", "cycle": "Cycle", "priority": "Priority",
            "recommended_action": "Recommended action", "estimated_cost": "Estimated cost (USD)",
        }
        queue = pd.DataFrame(orders).reindex(columns=list(columns)).rename(columns=columns)
        st.dataframe(queue, hide_index=True, use_container_width=True, column_config={
            "Estimated cost (USD)": st.column_config.NumberColumn(format="%.0f"),
        })
    else:
        st.info("No generated work orders are available.")
    if not review_first:
        show_review_items()


def show_review_items():
    st.subheader("Human review", anchor="review-queue")
    if reviews:
        st.dataframe(pd.DataFrame(reviews).rename(columns={
            "review_id": "Review item", "asset_id": "Engine", "cycle": "Cycle",
            "reason": "Reason", "recommended_action": "Recommended action",
        }), hide_index=True, use_container_width=True)
    else:
        st.info("No human review items were recorded for this demo run.")

def show_demo_metrics():
    st.subheader("Evaluation on simulated engine data")
    if performance:
        rmse, mae, coverage = st.columns(3)
        rmse.metric("RMSE", f"{performance['test_rmse']:.2f} cycles")
        mae.metric("MAE", f"{performance['test_mae']:.2f} cycles")
        coverage.metric("Prediction interval coverage", f"{performance['prediction_coverage']:.1%}")
        st.caption("Coverage is the share of evaluated readings where the simulated remaining life fell inside the model's interval.")
    else:
        st.info("No evaluation summary is available.")

def show_promotion_check(models, subset):
    champion = "LightGBM"
    challengers = [name for name in models if name.startswith("LightGBM (")]
    if champion not in models or not challengers:
        return
    st.subheader("Offline promotion check")
    candidate = st.selectbox("Challenger model", challengers, key=f"challenger-{subset}")
    st.caption(
        "Standard LightGBM is the comparison champion. Both models were scored on the "
        "same test engines. A pass here is an offline result; deployment requires separate validation."
    )
    try:
        checks = promotion_checks(models[champion], models[candidate])
    except ValueError as error:
        st.info(str(error))
        return

    rows = []
    for check in checks:
        value_format = ",.2f" if check.metric == "NASA score" else ".1%"
        rows.append({
            "Metric": check.metric,
            "Champion": format(check.champion, value_format),
            "Challenger": format(check.challenger, value_format),
            "Requirement": check.requirement,
            "Result": "Pass" if check.passed else "Fail",
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    if all(check.passed for check in checks):
        st.success(f"{candidate} passes the offline promotion check.")
    else:
        failures = ", ".join(check.metric.lower() for check in checks if not check.passed)
        st.warning(f"Keep {champion}. The challenger missed: {failures}.")


def show_benchmark_scores(models):
    rows = []
    for name, result in models.items():
        rows.append({
            "Model": name,
            "RMSE (cycles)": f"{result['rmse']:.2f}",
            "MAE (cycles)": f"{result['mae']:.2f}",
            "NASA score": f"{result['nasa_score']:.2f}",
            "Late forecasts": f"{result['late_rate']:.1%}" if "late_rate" in result else "—",
            "Observed coverage": f"{result['coverage']:.1%}",
            "Mean interval width (cycles)": f"{result['mean_interval_width']:.2f}",
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)


def show_nasa_benchmark():
    st.subheader("NASA C-MAPSS benchmark")
    subset = st.selectbox("Benchmark subset", ["FD001", "FD002", "FD003", "FD004"])
    report_path = benchmark_path(subset)
    if report_path.is_file():
        try:
            report = load_json(report_path, report_path.stat().st_mtime_ns)
            show_benchmark_scores(report["models"])
            st.caption(
                f"{report['test_engines']} official test engines, one forecast per engine. "
                f"Poster targets: RMSE ≤ {report['targets']['rmse']} cycles and "
                f"NASA score ≤ {report['targets']['nasa_score']}. "
                f"Nominal interval coverage: {report['nominal_coverage']:.0%}. "
                "A forecast is late when it overestimates the known remaining life."
            )
            if report.get("operating_regimes", 1) == 6:
                st.caption("The regime-aware model normalizes sensor readings using six operating conditions learned from fitting engines.")
            show_promotion_check(report["models"], subset)
        except (OSError, ValueError, KeyError, TypeError):
            st.warning(f"The {subset} report could not be read. Rerun the benchmark to regenerate it.")
    else:
        st.info(f"Download the {subset} report from the NASA C-MAPSS GitHub Actions run "
                f"and place it in reports/{subset.lower()}.json.")


def benchmark_path(subset):
    return OUTPUTS.parent / "reports" / f"{subset.lower()}.json"


def show_hybrid_benchmark():
    st.subheader("FD001 hybrid benchmark")
    path = benchmark_path("FD001-hybrid")
    if not path.is_file():
        st.info("The hosted hybrid benchmark report is required for this view.")
        return
    try:
        report = load_json(path, path.stat().st_mtime_ns)
        show_benchmark_scores(report["models"])
        st.caption(
            f"{report['fit_engines']} base fitting engines, {report['blend_engines']} blending engines, "
            f"{report['calibration_engines']} calibration engines, and {report['test_engines']} "
            f"official test engines. The temporal model uses up to {report['sequence_window']} observed cycles."
        )
        st.caption(
            f"Poster targets: RMSE ≤ {report['targets']['rmse']} cycles and "
            f"NASA score ≤ {report['targets']['nasa_score']}. The four-subset benchmark uses a different fitting split."
        )
    except (OSError, ValueError, KeyError, TypeError):
        st.warning("The hosted hybrid report could not be read.")


def show_evaluation():
    st.title("Model evaluation")
    source = st.radio("Evaluation source", ["NASA C-MAPSS", "FD001 hybrid", "Simulated demo"], horizontal=True)
    if source == "NASA C-MAPSS":
        show_nasa_benchmark()
    elif source == "FD001 hybrid":
        show_hybrid_benchmark()
    else:
        show_demo_metrics()


def show_fault_evidence(evidence):
    engines = {item["unit_id"]: item for item in evidence.get("engines", [])}
    if not engines:
        return
    st.subheader("Sensor evidence for inspection")
    selected = st.selectbox(
        "FD004 test engine", sorted(engines), format_func=lambda unit: f"FD004 engine {unit:03d}",
    )
    engine = engines[selected]
    st.caption(
        f"{evidence['model']} · {evidence['method']} at the last recorded cycle ({engine['cycle']}). "
        "The sensor groups are inspection clues. The benchmark does not verify a fault diagnosis for each engine."
    )
    forecast, clue = st.columns(2)
    forecast.metric("Remaining life forecast", f"{engine['forecast_cycles']:.1f} cycles")
    clue.metric("Inspection clue", GROUP_LABELS[engine["inspection_clue"]])
    rows = [{
        "Sensor": sensor["sensor"].upper(),
        "Sensor group": GROUP_LABELS.get(sensor["group"], "Other"),
        "Net forecast impact (cycles)": f"{sensor['signed_cycles']:+.2f}",
        "Total contribution magnitude": f"{sensor['importance_cycles']:.2f}",
    } for sensor in engine["top_sensors"]]
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    else:
        st.info("The model assigned no nonzero contribution to sensor features for this forecast.")
    st.caption(
        f"Expected model output {engine['baseline_cycles']:.2f} cycles, "
        f"other features {engine['other_feature_cycles']:+.2f} cycles, "
        f"raw forecast {engine['raw_forecast_cycles']:.2f} cycles. "
        "Positive impacts raise the forecast. Negative impacts lower it."
    )


def show_inspection():
    st.title("Inspection evidence")
    path = benchmark_path("FD004")
    try:
        evidence = load_json(path, path.stat().st_mtime_ns).get("fault_evidence")
        if evidence:
            show_fault_evidence(evidence)
            return
    except (FileNotFoundError, ValueError, OSError, KeyError, TypeError):
        pass
    st.info("The FD004 report with sensor evidence is required for this view.")


def go_to(view, review_first=False):
    stop_playback()
    st.session_state["dashboard-view"] = view
    st.session_state["review-queue-first"] = review_first
    if st.query_params.get("view") != view:
        st.query_params["view"] = view


def section_changed():
    go_to(st.session_state.get("dashboard-view") or st.query_params.get("view", "overview"))


def show_overview():
    st.html(
        """
        <section class="ap-hero" aria-labelledby="overview-title">
          <img class="ap-engine" src="data:image/jpeg;base64,HERO_IMAGE_DATA"
               alt="Close-up of titanium turbofan blades under cool blue hangar lighting">
          <div class="ap-hero-copy">
            <h1 id="overview-title">Turbofan fleet health</h1>
            <p>Replay engine readings, see how forecasts lead to maintenance decisions, and compare model performance on NASA benchmarks.</p>
            <a class="ap-hero-link" href="#overview-tools">Explore the dashboard <span aria-hidden="true">&#8595;</span></a>
          </div>
        </section>
        """.replace("HERO_IMAGE_DATA", hero_image_data(HERO_IMAGE, HERO_IMAGE.stat().st_mtime_ns)),
    )
    engines, work, review, benchmark = st.columns(4)
    engines.metric("Demo engines", len(engine_options) if engine_options else "Not loaded")
    work.metric("Work orders", len(orders))
    review.metric("Review items", len(reviews))
    benchmark.metric("NASA benchmark reports", sum(
        benchmark_path(subset).is_file() for subset in ("FD001", "FD002", "FD003", "FD004")
    ))
    st.header("Explore AERO-PULSE", anchor="overview-tools")
    left, right = st.columns(2)
    cards = (
        (left, "fleet-replay", "Follow an engine from its sensor readings to its triage decision."),
        (right, "maintenance", "Review the generated work orders and items awaiting human sign-off."),
        (left, "model-evaluation", "Compare NASA benchmark scores and check whether a challenger qualifies."),
        (right, "inspection-evidence", "See which FD004 sensors influenced a forecast and by how much."),
    )
    for column, slug, description in cards:
        label, _ = views[slug]
        with column, st.container(border=True):
            st.subheader(label)
            st.write(description)
            st.button(f"Open {label.lower()}", on_click=go_to, args=(slug,))


views = {
    "overview": ("Overview", show_overview),
    "fleet-replay": ("Fleet replay", show_fleet),
    "maintenance": ("Maintenance", show_maintenance),
    "model-evaluation": ("Model evaluation", show_evaluation),
    "inspection-evidence": ("Inspection evidence", show_inspection),
}

if "dashboard-view" not in st.session_state:
    initial_view = st.query_params.get("view", "overview")
    st.session_state["dashboard-view"] = initial_view if initial_view in views else "overview"

with st.container(key="ap-masthead"):
    brand, navigation, action = st.columns([1, 4, 1], vertical_alignment="center")
    with brand:
        st.button("AERO-PULSE", key="masthead-brand", on_click=go_to, args=("overview",))
    with navigation:
        st.segmented_control(
            "Dashboard navigation", list(views), format_func=lambda slug: views[slug][0],
            key="dashboard-view", label_visibility="collapsed", on_change=section_changed,
        )
    with action:
        st.button("Review queue", key="masthead-action", on_click=go_to, args=("maintenance", True))

selected_view = st.session_state["dashboard-view"] or "overview"
views[selected_view][1]()

if selected_view in {"fleet-replay", "maintenance"} and summary.get("execution_timestamp"):
    st.caption(f"Demo run: {summary['execution_timestamp'].replace('T', ' ', 1)[:19]}")
