"""FacilityOps dashboard.  Run:  py -m streamlit run app.py   (from the fo folder)"""
import os
from pathlib import Path
import joblib
import pandas as pd
import plotly.express as px
import streamlit as st
import facility_orchestrator
import facility_report
import requests
import anomaly
import gemini_agent
import maintenance
import cost_optimization_agent
# ---- Configurable dataset folder ----
BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = Path(
    os.getenv("DATA_DIR", str(BASE_DIR / "data"))
)

if not DATA_DIR.is_absolute():
    DATA_DIR = BASE_DIR / DATA_DIR

ENERGY_PATH = DATA_DIR / "energy.csv"
OCCUPANCY_PATH = DATA_DIR / "Occupancy.csv"
SECURITY_LOGS_PATH = DATA_DIR / "security_logs.csv"
SECURITY_ALERTS_PATH = DATA_DIR / "security_alerts.csv"
st.set_page_config(page_title="FacilityOps | Energy & Maintenance", page_icon="⚡", layout="wide")

# ---- optional Gemini key (kept in .streamlit/secrets.toml, never committed to GitHub) ----
try:
    os.environ["GEMINI_API_KEY"] = st.secrets["GEMINI_API_KEY"].strip()
except Exception:
    pass

# ------------------------------------------------------------------ look and feel
PALETTE = ["#2dd4bf", "#60a5fa", "#a78bfa", "#fbbf24", "#f472b6", "#34d399"]
STATUS_COLORS = {"Excellent": "#34d399", "Good": "#2dd4bf", "Warning": "#fbbf24", "Critical": "#f87171"}

st.markdown("""
<style>
.block-container {padding-top: 1.4rem; max-width: 1320px;}
#MainMenu, footer {visibility: hidden;}
.hero {background: linear-gradient(120deg, #0f766e 0%, #1d4ed8 100%); border-radius: 18px;
       padding: 22px 28px; margin-bottom: 18px;}
.hero h1 {margin: 0; font-size: 1.85rem; color: #ffffff; letter-spacing: -0.01em;}
.hero p {margin: 6px 0 0; color: #d6e4ff; font-size: 0.98rem;}
.kpi {background: #111a2e; border: 1px solid #1f2b45; border-radius: 14px; padding: 14px 16px; height: 100%;}
.kpi .l {font-size: 0.74rem; color: #8da2c0; text-transform: uppercase; letter-spacing: 0.07em;}
.kpi .v {font-size: 1.55rem; font-weight: 700; color: #e6edf7; margin: 2px 0;}
.kpi .s {font-size: 0.78rem; color: #2dd4bf;}
.kpi.warn .s {color: #fbbf24;}
.kpi.bad .s {color: #f87171;}
/* Professional tab navigation */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    border-bottom: 1px solid #1f2b45;
    flex-wrap: wrap;
}

.stTabs [data-baseweb="tab"] {
    background: #111a2e;
    border: 1px solid #1f2b45;
    border-radius: 10px 10px 0 0;
    padding: 10px 16px;
    color: #b8c7dc;
    transition: all 0.2s ease;
}

.stTabs [data-baseweb="tab"]:hover {
    background: #173047;
    color: #ffffff;
}

.stTabs [aria-selected="true"] {
    background: #0f766e;
    color: #ffffff;
    border-bottom: 2px solid #2dd4bf;
}
.badge {display: inline-block; padding: 2px 11px; border-radius: 999px; font-size: 0.75rem;
        background: #12324a; color: #7dd3fc; border: 1px solid #1e4e73;}
.note {color: #8da2c0; font-size: 0.82rem;}

section[data-testid="stSidebar"] {
    width: 260px !important;
    min-width: 260px !important;
    max-width: 260px !important;
}

section[data-testid="stSidebar"] > div {
    width: 260px !important;
}

</style>
""", unsafe_allow_html=True)


def kpi(col, label, value, sub="", tone=""):
    col.markdown(f'<div class="kpi {tone}"><div class="l">{label}</div><div class="v">{value}</div>'
                 f'<div class="s">{sub}</div></div>', unsafe_allow_html=True)


def style(fig, height=360):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      height=height, margin=dict(l=10, r=10, t=50, b=10), colorway=PALETTE,
                      title_font_size=16, legend=dict(orientation="h", y=-0.18))
    fig.update_xaxes(gridcolor="#1f2b45", zeroline=False)
    fig.update_yaxes(gridcolor="#1f2b45", zeroline=False)
    return fig


def section(title, caption=""):
    st.markdown(f"#### {title}")
    if caption:
        st.markdown(f'<div class="note">{caption}</div>', unsafe_allow_html=True)


# ------------------------------------------------------------------ data
# ---- FastAPI connection
API_URL = os.environ.get(
    "API_URL",
    "http://127.0.0.1:8000"
).rstrip("/")

@st.cache_data(ttl=60)
def get_energy_summary():
    response = requests.get(
        f"{API_URL}/api/energy/summary",
        timeout=10
    )
    response.raise_for_status()
    return response.json()
@st.cache_data(ttl=60)
def get_energy_anomalies():
    response = requests.get(
        f"{API_URL}/api/energy/anomalies",
        timeout=180
    )
    response.raise_for_status()
    return response.json()
@st.cache_data(ttl=300)
def get_daily_consumption():
    response = requests.get(
        f"{API_URL}/api/energy/daily",
        timeout=30
    )
    response.raise_for_status()
    return response.json()["daily_consumption"]
@st.cache_data(ttl=300)
def get_energy_forecast(block, weeks):
        response = requests.get(
            f"{API_URL}/api/energy/forecast",
            params={
                "block": block,
                "weeks": weeks
            },
            timeout=60
        )
        response.raise_for_status()
        return response.json()
st.markdown('<div class="hero"><h1>⚡ FacilityOps</h1>'
            '<p>Energy monitoring, anomaly detection and predictive maintenance for campus buildings.</p></div>',
            unsafe_allow_html=True)
# Test FastAPI connection
try:
    api_summary = get_energy_summary()

    st.success("Connected to FastAPI successfully!")

    st.write(
        "Total Energy from API:",
        api_summary["total_energy_kwh"],
        "kWh"
    )

except Exception as e:
    api_summary = None
    st.warning(f"FastAPI connection failed: {e}")
if not ENERGY_PATH.exists():
    st.error(f"{ENERGY_PATH} not found.")
    st.stop()


@st.cache_data
def energy_data():
   return anomaly.detect(anomaly.load(str(ENERGY_PATH)))


@st.cache_data
def maintenance_data():
    return maintenance.run()

@st.cache_data
def predictive_maintenance_data():
    health_path = "models/engine_health_scores.csv"
    schedule_path = "models/maintenance_schedule.csv"

    if not os.path.exists(health_path) or not os.path.exists(schedule_path):
        return None

    return {
        "health": pd.read_csv(health_path),
        "schedule": pd.read_csv(schedule_path)
    }

df = energy_data()
st.sidebar.write("DEBUG DATA DIR:", str(DATA_DIR))
st.sidebar.write("DEBUG ENERGY FILE:", str(ENERGY_PATH))
st.sidebar.write("FILE EXISTS:", ENERGY_PATH.exists())
with st.sidebar:
   
    st.markdown("### ⚙️ Settings")

    tariff = st.number_input(
        "Electricity Tariff (₹ per kWh)",
        min_value=0.0,
        value=8.0,
        step=0.5
    )

    co2 = st.number_input(
        "Grid CO₂ (kg per kWh)",
        min_value=0.0,
        value=0.727,
        step=0.01,
        format="%.3f"
    )

    st.markdown("---")

    st.markdown("### ℹ️ About FacilityOps")

    st.markdown(
        f"""
        <div class="note">
            <b>Dataset:</b> {
    "Synthetic demo data"
    if DATA_DIR.name == "demo_data"
    else "Original ASHRAE dataset"
}<br><br>
            <b>Period:</b> {df.timestamp.min():%d %b %Y}
            to {df.timestamp.max():%d %b %Y}<br><br>
            <b>Anomaly Detection:</b> ML-based detection<br><br>
            <b>Maintenance:</b> NASA C-MAPSS dataset
        </div>
        """,
        unsafe_allow_html=True
    )


tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8  = st.tabs([
    "Energy",
    "Maintenance",
    "Ask the Agent",
    "NASA Predictive Maintenance",
    "Occupancy",
    "Security",
    "Cost Optimization",
    "Facility Intelligence"
])

# ------------------------------------------------------------------ tab 1: energy
with tab1:
       # Get KPI data from FastAPI
    if api_summary is not None:
        try:
            api_anomalies = get_energy_anomalies()

            by_block = pd.Series(
                api_summary["block_wise_consumption"],
                name="kwh"
            ).round(0)

            total = api_summary["total_energy_kwh"]
            flagged = api_anomalies["total_anomalies"]
            top_block = api_summary["highest_consuming_block"]
            total_readings = api_summary["total_readings"]

        except Exception as e:
            st.error(f"Could not load KPI data from API: {e}")
            st.stop()
    else:
        st.error("FastAPI is not connected. Please start the backend.")
        st.stop()

    c1, c2, c3, c4, c5 = st.columns(5)

    kpi(c1, "Total energy", f"{total:,.0f} kWh",
        f"{total_readings:,} hourly readings")

    kpi(c2, "Highest block", top_block,
        f"{by_block.max() / total:.0%} of total")

    kpi(c3, "Anomalous hours", f"{flagged:,}",
        f"{flagged / total_readings:.2%} of all hours",
        "warn" if flagged else "")

    kpi(c4, "Estimated cost", f"Rs {total * tariff:,.0f}",
        f"at Rs {tariff:g} per kWh")

    kpi(c5, "CO2 emitted", f"{total * co2:,.0f} kg",
        f"at {co2:g} kg per kWh")

    st.write("")
        # Block-wise charts using FastAPI data
    chart_df = by_block.rename_axis("block").reset_index()

    left, right = st.columns(2)

    bar_df = chart_df.sort_values("kwh")

    left.plotly_chart(
        style(px.bar(
            bar_df,
            x="kwh",
            y="block",
            orientation="h",
            text_auto=",.0f",
            title="Block-wise electricity (kWh)"
        )),
        use_container_width=True
    )

    right.plotly_chart(
        style(px.pie(
            chart_df,
            names="block",
            values="kwh",
            hole=0.55,
            title="Share of total consumption"
        )),
        use_container_width=True
    )
   
    section("Block explorer", "Daily consumption with the days that contain a flagged hour highlighted.")
    # Get daily consumption from FastAPI
    daily_data = pd.DataFrame(get_daily_consumption())

    daily_data["date"] = pd.to_datetime(daily_data["date"])

    block = st.radio(
        "Choose a block",
        sorted(by_block.index),
        horizontal=True,
        label_visibility="collapsed"
    )

    # Filter selected block using API data
    daily = daily_data[daily_data["block"] == block].copy()

    daily = daily.rename(columns={
        "date": "timestamp",
        "energy_kwh": "kwh"
    })

# Keep local anomaly information for highlighting flagged days
    d = df[df.block == block]
    fig = px.area(daily, x="timestamp", y="kwh", title=f"{block}: daily electricity (kWh)")
    fig.update_traces(line_color=PALETTE[0], fillcolor="rgba(45,212,191,0.15)")
    flag_days = set(d[d.anomaly].timestamp.dt.floor("D"))
    marks = daily[daily.timestamp.isin(flag_days)]
    fig.add_scatter(x=marks.timestamp, y=marks.kwh, mode="markers", name="Day with a flagged hour",
                    marker=dict(color="#f87171", size=8, line=dict(color="#0b1220", width=1)))
    st.plotly_chart(style(fig, 380), use_container_width=True)
    section("Energy Forecast", "Predict energy consumption for the next 7 days.")

    forecast_block = st.selectbox(
        "Select block for forecasting",
        sorted(by_block.index)
    )

    if st.button("Generate Forecast"):
        try:
            forecast = get_energy_forecast(forecast_block, 4)

            if forecast.get("forecast_not_reliable"):
                st.warning(
                    forecast.get(
                        "note",
                        "Forecast is not reliable for this block."
                    )
                )
            else:
                st.subheader(f"Forecast: {forecast['scope']}")

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Predicted Energy",
                    f"{forecast['total_kwh']:,.1f} kWh"
                )
                col2.metric(
                    "Estimated Cost",
                    f"₹{forecast['cost_rs']:,.0f}"
                )
                col3.metric(
                    "Estimated CO₂",
                    f"{forecast['co2_kg']:,.0f} kg"
                )

                daily_forecast = pd.DataFrame(
                    list(forecast["daily_kwh"].items()),
                    columns=["Date", "Energy (kWh)"]
                )

                fig = px.bar(
                    daily_forecast,
                    x="Date",
                    y="Energy (kWh)",
                    title="Predicted Daily Energy Consumption"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                st.info(
                    f"Peak consumption hour: "
                    f"{forecast['peak_hour_of_day']}:00"
                )

                st.write(
                    "Daily backtest accuracy:",
                    f"{forecast['backtest_daily_accuracy_pct']}%"
                )

                st.caption(forecast["note"])

        except Exception as e:
            st.error(f"Forecast API error: {e}")


          
    section(
        "Flagged anomalies",
        "Latest anomalies detected by Isolation Forest and the baseline rule."
    )

    # Get anomaly records from FastAPI
    anomaly_df = pd.DataFrame(
        api_anomalies["latest_anomalies"]
    )

    if not anomaly_df.empty:

        anomaly_df["timestamp"] = pd.to_datetime(
            anomaly_df["timestamp"]
        )

        anomaly_df = anomaly_df.rename(columns={
            "timestamp": "When",
            "block": "Block",
            "building_id": "Building ID",
            "kwh": "Energy (kWh)",
            "reason": "Why flagged",
            "iso_flag": "Isolation Forest",
            "rule_flag": "Baseline Rule"
        })

        st.dataframe(
            anomaly_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "When": st.column_config.DatetimeColumn("When"),
                "Energy (kWh)": st.column_config.NumberColumn(
                    "Energy (kWh)", format="%.1f"
                )
            }
        )

    else:
        st.success("No anomalies detected.")
    with st.expander("Model evaluation (on planted spikes)"):

        if st.button("Run evaluation"):

            try:
                response = requests.get(
                    f"{API_URL}/api/energy/evaluation",
                    timeout=120
                )
                response.raise_for_status()

                result = response.json()

                st.subheader("Overall Evaluation")
                overall_df = pd.DataFrame(result["overall_evaluation"])
                st.dataframe(
                    overall_df,
                    use_container_width=True,
                    hide_index=True
                )

                st.subheader("Block-wise Evaluation")
                block_df = pd.DataFrame(result["block_wise_evaluation"])
                st.dataframe(
                    block_df,
                    use_container_width=True,
                    hide_index=True
                )
                st.subheader("Data Quality Analysis")

                quality_df = pd.DataFrame(result["data_quality"])

                st.dataframe(
                    quality_df,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "stuck_hours_pct": st.column_config.NumberColumn(
                            "Stuck readings (%)",
                            format="%.1f%%"
                        )
                    }
                )
                st.caption(
                    "Evaluation uses artificially planted spikes, "
                    "not real-world confirmed anomaly labels."
                )

            except Exception as e:
                st.error(f"Evaluation API error: {e}")
        
# ------------------------------------------------------------------ tab 2: maintenance
with tab2:
    status, orders, hist, metrics = maintenance_data()
    high = int((status.risk >= 0.5).sum())
    m1, m2, m3, m4 = st.columns(4)
    kpi(m1, "Assets monitored", len(status), "lifts, generators, HVAC")
    kpi(m2, "High-risk assets", high, "risk of 50% or more", "bad" if high else "")
    kpi(m3, "Open work orders", len(orders), "needs inspection", "warn" if len(orders) else "")
    kpi(m4, "Model F1 score", f"{metrics['f1']:.2f}", "on unseen assets (simulated data)")
    st.write("")

    cl, cr = st.columns([1, 2])
    counts = status.status.value_counts().reset_index()
    counts.columns = ["status", "assets"]
    cl.plotly_chart(style(px.pie(counts, names="status", values="assets", hole=0.55, title="Equipment health",
                                 color="status", color_discrete_map=STATUS_COLORS), 360), use_container_width=True)
    with cr:
        section("Asset health", "Lowest health first.")
        st.dataframe(status, use_container_width=True, hide_index=True, height=320, column_config={
            "asset": "Asset", "kind": "Type",
            "temperature": st.column_config.NumberColumn("Temp (C)", format="%.1f"),
            "vibration": st.column_config.NumberColumn("Vibration (mm/s)", format="%.2f"),
            "risk": st.column_config.ProgressColumn("Failure risk (7 days)", min_value=0, max_value=1, format="%.2f"),
            "health_score": st.column_config.ProgressColumn("Health", min_value=0, max_value=100, format="%d"),
            "status": "Status", "recommendation": "Recommendation"})

    section("Maintenance work orders")
    if len(orders):
        st.dataframe(orders, use_container_width=True, hide_index=True)
    else:
        st.success("No work orders.")

    section("Asset history")
    asset = st.selectbox("Choose an asset", sorted(hist.asset.unique()), label_visibility="collapsed")
    h = hist[hist.asset == asset]
    t1, t2 = st.columns(2)
    t1.plotly_chart(style(px.line(h, x="day", y="temperature", title=f"{asset}: temperature (C)"), 300),
                    use_container_width=True)
    t2.plotly_chart(style(px.line(h, x="day", y="vibration", title=f"{asset}: vibration (mm/s)"), 300),
                    use_container_width=True)
    st.caption("Simulated lift, generator and HVAC sensor data.")

# ------------------------------------------------------------------ tab 3: agent
with tab3:
    mode = "Gemini with offline fallback" if os.environ.get("GEMINI_API_KEY") else "Offline mode"
    st.markdown(f'<span class="badge">{mode}</span>', unsafe_allow_html=True)
    st.markdown("Ask about energy use, costs, carbon, anomalies, savings or equipment health.")

    if "chat" not in st.session_state:
        st.session_state.chat = []

    suggestions = ["Which block uses the most electricity?", "Where are we wasting energy at night?",
                   "Which equipment needs attention?", "How much can we save if we cut 15%?"]
    cols = st.columns(len(suggestions))
    for col, text in zip(cols, suggestions):
        if col.button(text, use_container_width=True):
            st.session_state.pending = text

    for m in st.session_state.chat:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

    prompt = st.chat_input("Type your question...") or st.session_state.pop("pending", None)
    if prompt:
        with st.chat_message("user"):
            st.markdown(prompt)
        bot = gemini_agent.GeminiAgent(
            df,
            tariff,
            co2,
            maintenance_data=maintenance_data(),
            predictive_maintenance_data=predictive_maintenance_data()
        )
        with st.chat_message("assistant"):
            with st.spinner("Analysing your data..."):
                answer = bot.ask(prompt, st.session_state.chat)
            st.markdown(answer)
        st.session_state.chat += [{"role": "user", "content": prompt},
                                  {"role": "assistant", "content": answer}]

    if st.session_state.chat and st.button("Clear conversation"):
        st.session_state.chat = []
        st.rerun()


# ------------------------------------------------------------------
# tab 4: NASA predictive maintenance
with tab4:
    st.markdown("### NASA Turbofan Predictive Maintenance")
    st.caption(
        "Engine degradation analysis using NASA C-MAPSS FD001 dataset "
        "and Random Forest RUL predictions."
    )

    nasa_data = predictive_maintenance_data()

    if nasa_data is None:
        st.warning(
            "NASA predictive-maintenance files are missing. "
            "Run src/health_scoring.py and src/maintenance_scheduler.py first."
        )
    else:
        health = nasa_data["health"].copy()
        schedule = nasa_data["schedule"].copy()

        healthy_count = int((health["status"] == "Healthy").sum())
        warning_count = int((health["status"] == "Warning").sum())
        critical_count = int((health["status"] == "Critical").sum())

        # Summary metrics
        st.markdown("#### Engine Health Overview")
        c1, c2, c3, c4 = st.columns(4)

        kpi(c1, "Total engines", len(health), "NASA FD001 test engines")
        kpi(c2, "Healthy", healthy_count, "Health score >= 80")
        kpi(c3, "Warning", warning_count, "Health score 50–79", "warn")
        kpi(c4, "Critical", critical_count, "Health score below 50", "bad")

        st.write("")
        # Prepare block-wise data for charts
               # Health distribution chart
        left, right = st.columns(2)

        status_counts = health["status"].value_counts().reset_index()
        status_counts.columns = ["Status", "Engines"]

        left.plotly_chart(
            style(px.pie(
                status_counts,
                names="Status",
                values="Engines",
                hole=0.55,
                title="Engine Health Distribution",
                color="Status",
                color_discrete_map=STATUS_COLORS
            )),
            use_container_width=True
        )

        # Maintenance priority chart
        priority_counts = schedule["priority"].value_counts().reindex(
            ["High", "Medium", "Low"], fill_value=0
        ).reset_index()
        priority_counts.columns = ["Priority", "Engines"]

        right.plotly_chart(
            style(px.bar(
                priority_counts,
                x="Priority",
                y="Engines",
                title="Maintenance Priority Distribution",
                color="Priority"
            )),
            use_container_width=True
        )

        # Individual engine details
        section("Individual Engine Health", "Select an engine to inspect its prediction.")

        engine_ids = sorted(health["engine"].astype(int).unique())
        selected_engine = st.selectbox(
            "Select Engine ID",
            engine_ids,
            key="nasa_engine_select"
        )

        engine = health[health["engine"] == selected_engine].iloc[0]

        a, b, c = st.columns(3)
        kpi(a, "Engine status", engine["status"])
        kpi(b, "Predicted RUL", f"{engine['predicted_RUL']:.2f} cycles")
        kpi(c, "Health score", f"{engine['health_score']:.2f}/100")

        if "actual_RUL" in engine.index:
            st.metric("Actual RUL (reference)", f"{engine['actual_RUL']} cycles")

        if "recommendation" in engine.index:
            st.info(f"Recommendation: {engine['recommendation']}")

        # Full engine table
        section("All Engine Predictions", "Sorted by lowest predicted RUL first.")

        display_columns = [
            col for col in [
                "engine", "predicted_RUL", "actual_RUL",
                "health_score", "status", "recommendation"
            ] if col in health.columns
        ]

        st.dataframe(
            health[display_columns].sort_values("predicted_RUL"),
            use_container_width=True,
            hide_index=True
        )

        # Maintenance schedule
        section("NASA Maintenance Schedule", "Rule-based maintenance priorities.")

        schedule_columns = [
            col for col in [
                "engine", "health_score", "priority",
                "action", "recommended_schedule"
            ] if col in schedule.columns
        ]

        st.dataframe(
            schedule[schedule_columns].sort_values("health_score"),
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Note: Health thresholds and maintenance timelines are "
            "project-defined heuristics, not official NASA standards "
            "or exact failure dates."
        )

# ==============================
# OCCUPANCY INTELLIGENCE
# ==============================


with tab5:
    st.header("Occupancy Intelligence")
    st.write("AI-powered room occupancy monitoring and analytics")

    try:
        occupancy_df = pd.read_csv(OCCUPANCY_PATH)
        occupancy_df["date"] = pd.to_datetime(occupancy_df["date"])

        total_records = len(occupancy_df)
        occupied = int(occupancy_df["Occupancy"].sum())
        unoccupied = total_records - occupied
        occupancy_percentage = (occupied / total_records) * 100

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Readings", f"{total_records:,}")
        col2.metric("Occupied Readings", f"{occupied:,}")
        col3.metric("Unoccupied Readings", f"{unoccupied:,}")
        col4.metric("Occupancy Rate", f"{occupancy_percentage:.2f}%")

        st.divider()
        st.subheader("Occupancy Distribution")

        distribution = pd.DataFrame({
            "Status": ["Occupied", "Unoccupied"],
            "Readings": [occupied, unoccupied]
        })

        st.bar_chart(distribution.set_index("Status"))

        st.subheader("Occupancy Trend")

        hourly_occupancy = (
            occupancy_df.set_index("date")["Occupancy"]
            .resample("1h").mean() * 100
        ).dropna()

        st.line_chart(hourly_occupancy)

        st.caption("Hourly occupancy rate calculated from historical sensor readings.")

    except Exception as e:
        st.error(f"Unable to load occupancy data: {e}")

    # Sensor input form
    st.divider()
    st.subheader("AI Occupancy Prediction")

    with st.form("occupancy_prediction_form"):
        col1, col2 = st.columns(2)

        with col1:
            temperature = st.number_input("Temperature (°C)", value=23.5)
            humidity = st.number_input("Humidity (%)", value=27.0)
            light = st.number_input("Light", value=450.0)
            sensor_co2 = st.number_input("CO2 (ppm)", value=600.0)

        with col2:
            humidity_ratio = st.number_input(
                "Humidity Ratio", value=0.0048, format="%.5f"
            )
            hour = st.number_input("Hour", 0, 23, 14)
            minute = st.number_input("Minute", 0, 59, 30)
            day = st.number_input("Day (Monday=0, Sunday=6)", 0, 6, 1)

        predict_button = st.form_submit_button("Predict Occupancy")
        forecast_button = st.form_submit_button(
            "Forecast Occupancy (Next 10 Minutes)"
        )

    # Prepare sensor readings
    sample = pd.DataFrame([{
        "Temperature": temperature,
        "Humidity": humidity,
        "Light": light,
        "CO2": sensor_co2,
        "HumidityRatio": humidity_ratio,
        "Hour": hour,
        "Minute": minute,
        "Day": day
    }])

    if predict_button:
        try:
            occupancy_model = joblib.load("models/occupancy_model.pkl")
            prediction = occupancy_model.predict(sample)[0]

            if prediction == 1:
                st.success("Room Status: OCCUPIED")
            else:
                st.info("Room Status: UNOCCUPIED")

        except Exception as e:
            st.error(f"Prediction failed: {e}")

    if forecast_button:
        try:
            forecast_model = joblib.load(
                "models/occupancy_forecast_model.pkl"
            )

            forecast_result = forecast_model.predict(sample)[0]

            if forecast_result == 1:
                st.success("Forecast: OCCUPIED after 10 minutes")
            else:
                st.info("Forecast: UNOCCUPIED after 10 minutes")

        except Exception as e:
            st.error(f"Occupancy forecast failed: {e}")
# ================= SECURITY TAB =================

with tab6:
    st.header("🔐 Security Intelligence Dashboard")

    security_file = SECURITY_LOGS_PATH
    alerts_file = SECURITY_ALERTS_PATH

    try:
        security_df = pd.read_csv(security_file)
        alerts_df = pd.read_csv(alerts_file)

        # KPI Metrics
        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Total Access Records", len(security_df))

        with col2:
            st.metric("Total Security Alerts", len(alerts_df))

        with col3:
            denied_count = (
                security_df["Access_Status"]
                .astype(str).str.strip().str.lower() == "denied"
            ).sum()
            st.metric("Denied Access Records", int(denied_count))

        st.divider()

        # Alert Distribution
        st.subheader("Security Alert Distribution")

        if not alerts_df.empty:
            alert_counts = alerts_df["Alert_Type"].value_counts()

            st.bar_chart(alert_counts)

            st.subheader("Suspicious Activity Details")
            st.dataframe(alerts_df, use_container_width=True)

        else:
            st.success("No suspicious activities detected.")

        # Original Access Logs
        st.subheader("Access Log Records")
        st.dataframe(security_df, use_container_width=True)

    except FileNotFoundError:
        st.error("Security dataset or alerts file not found.")

    except Exception as e:
        st.error(f"Error loading security data: {e}")

# ================= COST OPTIMIZATION TAB =================

with tab7:
    st.header("💰 Cost Optimization Dashboard")
    st.write(
        "Analyze electricity expenditure, identify cost-saving "
        "opportunities and estimate potential savings."
    )

    try:
        # Initialize Cost Optimization Agent
        cost_agent = cost_optimization_agent.CostOptimizationAgent(
            df,
            tariff=tariff,
            co2_factor=co2
        )

        # Analyze electricity costs
        cost_summary = cost_agent.analyze_costs()

        st.subheader("Facility Electricity Cost Overview")

        total_energy = cost_summary["total_consumption_kwh"].sum()
        total_cost = cost_summary["total_cost_rs"].sum()
        total_co2 = cost_summary["co2_emissions_kg"].sum()

        c1, c2, c3 = st.columns(3)

        c1.metric("Total Energy", f"{total_energy:,.0f} kWh")
        c2.metric("Total Electricity Cost", f"₹{total_cost:,.0f}")
        c3.metric("CO₂ Emissions", f"{total_co2:,.0f} kg")

        st.divider()

        # Block-wise cost analysis
        st.subheader("Block-wise Electricity Cost")

        left, right = st.columns(2)

        left.plotly_chart(
            style(px.bar(
                cost_summary,
                x="block",
                y="total_cost_rs",
                color="block",
                title="Electricity Cost by Block",
                labels={
                    "block": "Building Block",
                    "total_cost_rs": "Cost (₹)"
                }
            )),
            use_container_width=True
        )

        right.plotly_chart(
            style(px.bar(
                cost_summary,
                x="block",
                y="total_consumption_kwh",
                color="block",
                title="Energy Consumption by Block",
                labels={
                    "block": "Building Block",
                    "total_consumption_kwh": "Energy (kWh)"
                }
            )),
            use_container_width=True
        )

        st.dataframe(
            cost_summary,
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        # Cost-saving opportunities
        st.subheader("Cost-Saving Opportunities")

        opportunities = cost_agent.identify_opportunities()

        if opportunities:
            opportunity_df = pd.DataFrame(opportunities)
            st.dataframe(
                opportunity_df,
                use_container_width=True,
                hide_index=True
            )
        else:
            st.info("No cost-saving opportunities identified.")

        st.divider()

        # Potential savings scenario
        st.subheader("💡 Savings Simulation")

        reduction = st.slider(
            "Select possible energy reduction (%)",
            min_value=5,
            max_value=30,
            value=10,
            step=5
        )

        scenario = cost_agent.savings_scenario(
            percentage=reduction
        )

        s1, s2, s3 = st.columns(3)

        s1.metric(
            "Potential Energy Savings",
            f"{scenario['potential_savings_kwh']:,.0f} kWh"
        )

        s2.metric(
            "Potential Money Savings",
            f"₹{scenario['potential_savings_rs']:,.0f}"
        )

        s3.metric(
            "Potential CO₂ Reduction",
            f"{scenario['potential_co2_reduction_kg']:,.0f} kg"
        )

        st.info(
            f"If energy consumption is reduced by {reduction}%, "
            f"the estimated electricity cost could decrease from "
            f"₹{scenario['current_cost_rs']:,.0f} to "
            f"₹{scenario['estimated_reduced_cost_rs']:,.0f}."
        )

        st.caption(
            "Note: This is a hypothetical savings scenario, "
            "not a guarantee of actual savings."
        )

        st.divider()

        # Recommendations
        st.subheader("Agent Recommendations")

        recommendations = cost_agent.generate_recommendations()

        if recommendations:
            st.dataframe(
                pd.DataFrame(recommendations),
                use_container_width=True,
                hide_index=True
            )
        else:
            st.info("No recommendations available.")

    except Exception as e:
        st.error(f"Cost Optimization Dashboard error: {e}")

# ==========================================
# TAB 8: FACILITY INTELLIGENCE
# ==========================================

with tab8:
    section("Facility Intelligence",
            "Combined insights from all facility agents")

    if st.button("Generate Facility Intelligence Report"):

        with st.spinner("Coordinating facility agents..."):

            report = facility_orchestrator.generate_facility_report(
                energy_df=df,
                tariff=tariff,
                co2_factor=co2,
                maintenance_results=maintenance_data()
            )
            # Generate downloadable PDF
        pdf_file = facility_report.generate_pdf_report(report)

# Read PDF
        with open(pdf_file, "rb") as pdf:
                pdf_bytes = pdf.read()

            # Download button
        st.download_button(
        label="Download Facility Intelligence Report (PDF)",
        data=pdf_bytes,
        file_name="Facility_Intelligence_Report.pdf",
        mime="application/pdf",
        key="facility_intelligence_pdf_download"
)

        st.success("Facility Intelligence Report Generated!")

        # ENERGY SUMMARY
        st.subheader("1. Energy Intelligence")

        energy = report["energy"]

        if energy:
            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Energy Consumption",
                f'{energy["total_energy_kwh"]:,.2f} kWh'
            )

            c2.metric(
                "Electricity Cost",
                f'₹{energy["total_cost_rs"]:,.2f}'
            )

            c3.metric(
                "CO2 Emissions",
                f'{energy["co2_emissions_kg"]:,.2f} kg'
            )

        # MAINTENANCE SUMMARY
        st.subheader("2. Maintenance Intelligence")

        maintenance_info = report["maintenance"]

        if "error" not in maintenance_info and maintenance_info:
            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Total Assets",
                maintenance_info["total_assets"]
            )

            c2.metric(
                "Critical Assets",
                maintenance_info["critical_assets"]
            )

            c3.metric(
                "Work Orders",
                maintenance_info["work_orders"]
            )

            if not maintenance_info["orders"].empty:
                st.write("Maintenance Work Orders")
                st.dataframe(
                    maintenance_info["orders"],
                    use_container_width=True
                )
        else:
            st.warning(
                maintenance_info.get("error", "Maintenance data unavailable")
            )

        # OCCUPANCY SUMMARY
        st.subheader("3. Occupancy Intelligence")

        occupancy_info = report["occupancy"]

        if occupancy_info and "error" not in occupancy_info:
            c1, c2 = st.columns(2)

            c1.metric(
                "Total Sensor Readings",
                occupancy_info["total_readings"]
            )

            c2.metric(
                "Historical Occupancy",
                f'{occupancy_info["occupancy_percentage"]}%'
            )
        else:
            st.info("Occupancy information is unavailable.")

        # SECURITY SUMMARY
        st.subheader("4. Security Intelligence")

        security_info = report["security"]

        if "error" not in security_info:
            st.metric(
                "Generated Security Alerts",
                security_info.get("total_alerts", 0)
            )

            if "alerts" in security_info and not security_info["alerts"].empty:
                st.dataframe(
                    security_info["alerts"],
                    use_container_width=True
                )
        else:
            st.warning(security_info["error"])

        # COST OPTIMIZATION SUMMARY
        st.subheader("5. Cost Optimization Intelligence")

        cost_info = report["cost_optimization"]

        if "error" not in cost_info:
            savings = cost_info["savings_scenario"]

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Potential Energy Savings",
                f'{savings["potential_savings_kwh"]:,.2f} kWh'
            )

            c2.metric(
                "Potential Cost Savings",
                f'₹{savings["potential_savings_rs"]:,.2f}'
            )

            c3.metric(
                "Potential CO2 Reduction",
                f'{savings["potential_co2_reduction_kg"]:,.2f} kg'
            )

            st.write("Cost Analysis")
            st.dataframe(
                cost_info["cost_analysis"],
                use_container_width=True
            )
        else:
            st.warning(cost_info["error"])

        # NASA PREDICTIVE MAINTENANCE
        st.subheader("6. NASA Predictive Maintenance")

        nasa_info = report["nasa_maintenance"]

        if "error" not in nasa_info:
            c1, c2 = st.columns(2)

            c1.metric(
                "NASA Engine Records",
                nasa_info.get("engine_count", 0)
            )

            c2.metric(
                "Scheduled Maintenance Records",
                nasa_info.get("scheduled_tasks", 0)
            )

            if "health_data" in nasa_info:
                st.write("Engine Health Information")
                st.dataframe(
                    nasa_info["health_data"],
                    use_container_width=True
                )

            if "schedule" in nasa_info:
                st.write("Maintenance Schedule")
                st.dataframe(
                    nasa_info["schedule"],
                    use_container_width=True
                )
        else:
            st.warning(nasa_info["error"])

        # COMBINED RECOMMENDATIONS
        st.subheader("7. Overall Facility Recommendations")

        recommendations = report["recommendations"]

        if recommendations:
            for i, recommendation in enumerate(recommendations, 1):
                st.write(f"**{i}.** {recommendation}")
        else:
            st.info("No recommendations generated.")
