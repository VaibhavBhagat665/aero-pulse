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
from aeropulse.dashboard.decision_report import build_decision_report
from aeropulse.mlops.drift import PSI_ALERT_FLOOR, replay_sensor_drift
from aeropulse.mlops.promotion import promotion_checks

HERO_IMAGE = Path(__file__).with_name("turbofan-hero.jpg")
DEMO_COMMAND = (
    "uv run --no-project --python 3.11 --with numpy --with pandas --with scipy "
    "--with scikit-learn --with lightgbm --with polars --with pydantic --with structlog --with requests "
    "python PROOF_OF_CONCEPT.py"
)
FORECAST = "#345846"
MUTED = "#615d51"
GRID = "#ded7c8"
PLAYBACK_INTERVAL = 0.5
DRIFT_SENSOR_THRESHOLD = 3

st.set_page_config(page_title="AERO-PULSE | Fleet Operations", layout="wide")
st.markdown(
    """
    <style>
    :root {color-scheme:light;}
    .stApp {background:#f4f0e7; color:#25302a;}
    [data-testid="stHeader"] {background:transparent;}
    .block-container {max-width:1240px; padding:3rem 2rem 4rem;}
    .ap-header {display:flex; justify-content:space-between; align-items:center;
                flex-wrap:wrap; gap:1rem; border-bottom:1px solid #c8c1b2; padding-bottom:1rem;}
    .ap-brand {color:#25302a; font-weight:700; letter-spacing:.16em;}
    .ap-mode {color:#55584b; font-size:.79rem; letter-spacing:.07em;}
    .ap-hero {display:grid; grid-template-columns:1.25fr 1fr; align-items:center;
              gap:clamp(1rem,5vw,5rem); padding:clamp(2rem,6vw,6rem) 0 2rem;}
    .ap-hero h1 {font-family:Georgia,serif; font-weight:400; font-size:clamp(3rem,7vw,6.6rem);
                 line-height:.94; letter-spacing:-.065em; margin:0 0 1.1rem; padding:0; color:#25302a;}
    .ap-hero p {color:#55584b; max-width:32rem; margin:0; line-height:1.6;}
    .ap-figure {margin:0;}
    .ap-engine {display:block; width:100%; height:auto; aspect-ratio:3 / 2;
                object-fit:cover; background:#19261f;}
    .ap-figure figcaption {border-bottom:1px solid #c8c1b2; padding:.65rem 0;
                           color:#55584b; font-size:.75rem; letter-spacing:.08em;}
    [data-testid="stMetric"] {border-top:1px solid #a7a08e; padding:.9rem 0;}
    [data-testid="stMetricLabel"] p {color:#55584b;}
    [data-testid="stMetricValue"] {color:#25302a; font-family:Georgia,serif;}
    .stApp h2,.stApp h3 {font-family:Georgia,serif; color:#25302a; font-weight:400;}
    .stApp [data-testid="stCaptionContainer"], .stApp [data-testid="stWidgetLabel"] p {color:#55584b;}
    .stApp [data-baseweb="select"] > div {background:#fffaf0;color:#25302a;border-color:#c8c1b2;}
    .stTabs [data-baseweb="tab-list"] {gap:.8rem; margin-top:1rem; border-bottom:1px solid #c8c1b2;}
    .stTabs [role="tab"] {color:#55584b;}
    .stTabs [aria-selected="true"] {color:#873c28;}
    .stTabs [data-baseweb="tab-highlight"] {background-color:#873c28;}
    .stApp [data-testid="stButton"] button {
        background:#fffaf0; color:#25302a; border-color:#a7a08e;
    }
    .stApp [data-testid="stButton"] button:hover:not(:disabled) {
        background:#eae5d8; color:#25302a; border-color:#345846;
    }
    .stApp [data-testid="stButton"] button:focus-visible {outline:2px solid #345846; outline-offset:2px;}
    .stApp [data-testid="stButton"] button:disabled {background:#eee9df; color:#706d62; opacity:1;}
    .stApp [data-testid="stButton"] button p {color:inherit;}
    @media (max-width:700px) {.ap-hero {grid-template-columns:1fr;} .block-container {padding-inline:1rem;}}
    </style>
    <div class="ap-header">
      <div class="ap-brand">AERO-PULSE</div>
      <div class="ap-mode">SIMULATED ENGINE DATA</div>
    </div>
    <div class="ap-hero">
      <div>
        <h1>Fleet<br>operations</h1>
        <p>See how simulated sensor readings become a forecast of engine life and a maintenance work order.</p>
      </div>
      <figure class="ap-figure">
        <img class="ap-engine" src="data:image/jpeg;base64,HERO_IMAGE_DATA"
             width="1536" height="1024" alt="Front view of a turbofan engine in a dim aircraft hangar">
        <figcaption>TURBOFAN ENGINE</figcaption>
      </figure>
    </div>
    """.replace("HERO_IMAGE_DATA", base64.b64encode(HERO_IMAGE.read_bytes()).decode("ascii")),
    unsafe_allow_html=True,
)


def read_json(filename, default):
    path = OUTPUTS / filename
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def engine_label(unit):
    return f"TF-{unit:03d}"


try:
    predictions = pd.read_csv(OUTPUTS / "04_predictions.csv")
    orders = read_json("06_work_orders.json", [])
    summary = read_json("00_SUMMARY_REPORT.json", {})
    reviews = read_json("08_review_queue.json", [])
    telemetry_path = OUTPUTS / "01_raw_data.csv"
    telemetry = pd.read_csv(telemetry_path) if telemetry_path.is_file() else None
    replay_path = OUTPUTS / "07_triage_replay.csv"
    replay = pd.read_csv(replay_path, keep_default_na=False) if replay_path.is_file() else None
except FileNotFoundError:
    st.info("Run the proof of concept from the project folder, then reload this page.")
    st.code(DEMO_COMMAND, language="powershell")
    st.stop()
except (ValueError, OSError) as error:
    st.error(f"Could not read the demo outputs: {error}")
    st.stop()

required = {"unit_id", "cycle", "RUL", "RUL_predicted", "RUL_lower", "RUL_upper"}
if predictions.empty or not required.issubset(predictions.columns):
    st.error("The prediction file has no usable forecasts. Rerun the proof of concept.")
    st.stop()

predictions = predictions.sort_values(["unit_id", "cycle"])
latest = predictions.groupby("unit_id", as_index=False).tail(1)
performance = summary.get("model_performance", {})
orders_by_asset = {order["asset_id"]: order for order in orders}
engine_options = latest["unit_id"].tolist()
reference_units = set(telemetry["unit_id"].unique()) - set(engine_options) if telemetry is not None else set()
default_unit = min(
    engine_options,
    key=lambda unit: orders_by_asset.get(engine_label(unit), {}).get(
        "predicted_rul", float("inf")
    ),
)
state_names = {
    "S0": "Healthy", "S1": "Watch", "S2": "Preventive",
    "S3": "Critical", "S4": "Human review",
}

if replay is None:
    st.info("These are older demo outputs. Regenerate them to enable cycle replay.")
    with st.expander("Show the command"):
        st.code(DEMO_COMMAND, language="powershell")

a, b, c, d = st.columns(4)
a.metric("Engines forecast", len(latest))
b.metric("Lowest forecast", f"{latest['RUL_predicted'].min():.1f} cycles")
c.metric("Generated work orders", len(orders))
d.metric("Model", performance.get("model_type", "—"))

fleet, maintenance, metrics, nasa = st.tabs([
    "Engine forecasts", "Maintenance queue", "Demo performance", "NASA benchmark",
])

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
    st.caption("Recorded demo playback ? Automatically pauses at new work orders and review items.")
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
                st.line_chart(readings, x="cycle", y=sensor, color=FORECAST,
                              x_label="Operating cycle", y_label=sensor, height=210)
                st.caption("This is one of the recorded sensor channels. The model uses features derived from multiple channels.")
        else:
            st.info("Rerun the proof of concept to generate the sensor history.")

        st.subheader("2. Remaining life forecast")
        st.caption("Compare the model forecast with the known remaining life in the simulation.")
        fig = go.Figure()
        fig.add_scatter(x=series["cycle"], y=series["RUL_lower"], mode="lines",
                        line=dict(width=0), hoverinfo="skip", showlegend=False)
        fig.add_scatter(x=series["cycle"], y=series["RUL_upper"], mode="lines",
                        line=dict(width=0), fill="tonexty", fillcolor="rgba(85,120,94,.22)",
                        name="Prediction interval", hoverinfo="skip")
        fig.add_scatter(x=series["cycle"], y=series["RUL"], mode="lines", name="Simulated actual",
                        line=dict(color=MUTED, dash="dot"))
        fig.add_scatter(x=series["cycle"], y=series["RUL_predicted"], mode="lines", name="Forecast",
                        line=dict(color=FORECAST, width=3))
        fig.update_layout(
            height=415, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#faf6ed",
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

with fleet:
    unit = st.selectbox(
        "Engine", engine_options, index=engine_options.index(default_unit),
        format_func=engine_label, on_change=stop_playback,
    )
    show_engine_replay(unit)

with maintenance:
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
    st.subheader("Human review")
    if reviews:
        st.dataframe(pd.DataFrame(reviews).rename(columns={
            "review_id": "Review item", "asset_id": "Engine", "cycle": "Cycle",
            "reason": "Reason", "recommended_action": "Recommended action",
        }), hide_index=True, use_container_width=True)
    else:
        st.info("No human review items were recorded for this demo run.")

with metrics:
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


with nasa:
    st.subheader("NASA C-MAPSS benchmark")
    subset = st.selectbox("Benchmark subset", ["FD001", "FD002", "FD003", "FD004"])
    report_path = OUTPUTS.parent / "reports" / f"{subset.lower()}.json"
    if report_path.is_file():
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
            benchmark_rows = []
            for name, result in report["models"].items():
                benchmark_rows.append({
                    "Model": name,
                    "RMSE (cycles)": f"{result['rmse']:.2f}",
                    "MAE (cycles)": f"{result['mae']:.2f}",
                    "NASA score": f"{result['nasa_score']:.2f}",
                    "Late forecasts": f"{result['late_rate']:.1%}" if "late_rate" in result else "—",
                    "Observed coverage": f"{result['coverage']:.1%}",
                    "Mean interval width (cycles)": f"{result['mean_interval_width']:.2f}",
                })
            st.dataframe(pd.DataFrame(benchmark_rows), hide_index=True, use_container_width=True)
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

if summary.get("execution_timestamp"):
    st.caption(f"Demo run · {summary['execution_timestamp'].replace('T', ' ', 1)[:19]}")
