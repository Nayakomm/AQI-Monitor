import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go

from pathlib import Path


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="AQI MONITOR | Air Intelligence",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)


def render_html(content):
    """Render raw HTML. st.html is not affected by Markdown's
    'indented text = code block' rule, so cards render correctly."""
    st.html(content)


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "dataset"

ESTIMATION_MODEL_PATH = DATA_DIR / "aqi_estimation_model.pkl"
FUTURE_MODEL_PATH = DATA_DIR / "future_aqi_model.pkl"
DATA_PATH = DATA_DIR / "aqi_features.csv"

POLLUTANTS = [
    "PM2.5",
    "PM10",
    "NO2",
    "SO2",
    "CO",
    "OZONE",
    "NH3"
]

AQI_COLORS = {
    "Good": "#22c55e",
    "Satisfactory": "#84cc16",
    "Moderate": "#eab308",
    "Poor": "#f97316",
    "Very Poor": "#ef4444",
    "Severe": "#a855f7"
}


# =========================================================
# 2. PREMIUM DARK GREEN THEME
# =========================================================
# CSS goes through st.markdown: a <style> block is a single HTML
# block in Markdown, so indentation inside it is safe.

CUSTOM_CSS = """
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(ellipse at top left, #153b35 0%, transparent 45%),
        linear-gradient(135deg, #071b1a, #0b2925 55%, #102e2a);
    color: #ecfdf5;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* SIDEBAR */

section[data-testid="stSidebar"] {
    background: #061b19;
    border-right: 1px solid rgba(255,255,255,0.08);
}

section[data-testid="stSidebar"] * {
    color: #e2f5ed;
}

section[data-testid="stSidebar"] div[role="radiogroup"] label {
    background: rgba(255,255,255,0.04);
    padding: 10px 14px;
    border-radius: 10px;
    margin-bottom: 7px;
    transition: 0.2s;
}

section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    background: rgba(34,197,94,0.16);
}

/* HERO */

.hero {
    min-height: 320px;
    padding: 48px;
    background:
        radial-gradient(circle at 85% 35%, rgba(52,211,153,.28), transparent 28%),
        linear-gradient(120deg, #092b26, #105044, #092b26);
    border: 1px solid rgba(52,211,153,.35);
    border-radius: 28px;
    box-shadow: 0 15px 50px rgba(0,0,0,.25);
    position: relative;
    overflow: hidden;
    margin-bottom: 30px;
}

.hero:after {
    content: "🌿";
    position: absolute;
    font-size: 190px;
    right: 45px;
    top: 30px;
    opacity: 0.10;
    pointer-events: none;
}

.hero-tag {
    display: inline-block;
    padding: 8px 15px;
    border-radius: 30px;
    background: rgba(16,185,129,0.17);
    border: 1px solid rgba(110,231,183,.3);
    color: #6ee7b7;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1px;
}

.hero h1 {
    font-size: clamp(36px, 5vw, 58px);
    font-weight: 900;
    line-height: 1.15;
    letter-spacing: -2px;
    color: #f0fdf4;
    margin: 22px 0 12px;
}

.hero h1 span {
    color: #34d399;
}

.hero p {
    font-size: 16px;
    color: #b7d8cb;
    max-width: 650px;
    line-height: 1.8;
}

/* SECTION HEADINGS */

.home-heading {
    font-size: 25px;
    font-weight: 800;
    color: #ecfdf5;
    margin-top: 35px;
    margin-bottom: 5px;
}

.home-caption {
    color: #9fc6b7;
    font-size: 13px;
    margin-bottom: 20px;
}

/* METRIC CARDS */

.metric-card {
    background: linear-gradient(145deg, #143b34, #0e2b27);
    border: 1px solid rgba(110,231,183,0.14);
    border-radius: 19px;
    padding: 23px;
    min-height: 135px;
    box-shadow: 0 10px 30px rgba(0,0,0,0.15);
    transition: 0.25s;
}

.metric-card:hover {
    transform: translateY(-5px);
    border-color: rgba(52,211,153,0.55);
}

.metric-icon {
    font-size: 25px;
    margin-bottom: 12px;
}

.metric-label {
    color: #9fc6b7;
    font-size: 13px;
    font-weight: 600;
}

.metric-value {
    color: #ecfdf5;
    font-size: 27px;
    font-weight: 800;
    margin-top: 5px;
}

/* FEATURE CARDS */

.feature-card {
    background: linear-gradient(145deg, #143a33, #0e2925);
    border: 1px solid rgba(110,231,183,0.15);
    padding: 25px;
    border-radius: 19px;
    min-height: 185px;
    transition: 0.25s;
}

.feature-card:hover {
    transform: translateY(-4px);
    border-color: #34d399;
}

.feature-icon {
    font-size: 34px;
    margin-bottom: 14px;
}

.feature-card h3 {
    color: #ecfdf5;
    font-size: 18px;
    font-weight: 800;
}

.feature-card p {
    color: #a9cbbd;
    font-size: 13px;
    line-height: 1.7;
}

/* GLASS CARDS */

.glass-card {
    background: linear-gradient(145deg, #17443b, #0b2925);
    border: 1px solid rgba(110,231,183,.2);
    padding: 22px;
    border-radius: 20px;
    box-shadow: 0 12px 30px rgba(0,0,0,.18);
}

.glass-card h3 {
    font-size: 17px;
    color: #ecfdf5;
}

.glass-card p {
    color: #a9cbbd;
    font-size: 13px;
}

/* PILL */

.pill {
    display: inline-block;
    padding: 7px 13px;
    border-radius: 20px;
    background: rgba(52,211,153,.15);
    color: #6ee7b7;
    font-size: 12px;
    font-weight: 700;
}

/* CHARTS */

div[data-testid="stPlotlyChart"] {
    background: #102e29;
    border: 1px solid rgba(110,231,183,.18);
    border-radius: 20px;
    padding: 12px;
}

/* HEADINGS AND TEXT */

h1, h2, h3 {
    color: #ecfdf5 !important;
}

p, label {
    color: #c4ded3;
}

/* BUTTONS */

.stButton button,
.stDownloadButton button,
.stFormSubmitButton button {
    background: linear-gradient(90deg, #059669, #14b8a6);
    color: white !important;
    border: none;
    border-radius: 10px;
    font-weight: 700;
    padding: 10px 20px;
    transition: 0.2s;
}

.stButton button:hover,
.stDownloadButton button:hover,
.stFormSubmitButton button:hover {
    background: linear-gradient(90deg, #047857, #0d9488);
    border: none;
    transform: translateY(-2px);
}

/* INPUTS */

.stNumberInput input,
.stSelectbox div[data-baseweb="select"] {
    background-color: #153832;
    color: white;
    border-radius: 9px;
}

/* METRICS */

div[data-testid="stMetric"] {
    background: #143a33;
    padding: 15px;
    border-radius: 12px;
    border: 1px solid rgba(110,231,183,.12);
}

/* RESULT CARD */

.result-card {
    background: linear-gradient(135deg, #064e3b, #0f766e);
    border: 1px solid rgba(110,231,183,0.3);
    border-radius: 20px;
    text-align: center;
    padding: 30px;
    margin-top: 20px;
}

.result-value {
    font-size: 48px;
    font-weight: 900;
    color: white;
}

/* FOOTER */

.footer {
    text-align: center;
    padding: 35px 20px;
    margin-top: 50px;
    border-top: 1px solid rgba(110,231,183,0.15);
    color: #8fb6a7;
    font-size: 12px;
    line-height: 1.8;
}

.footer-title {
    font-size: 22px;
    font-weight: 900;
    color: #34d399;
    letter-spacing: 2px;
}

.footer-tagline {
    color: #6ee7b7;
    font-size: 13px;
    font-weight: 600;
}

/* RESPONSIVE */

@media (max-width: 768px) {
    .hero {
        padding: 28px;
        min-height: auto;
    }

    .hero:after {
        font-size: 100px;
        right: 10px;
        top: 10px;
    }

    .hero h1 {
        font-size: 34px;
    }

    .metric-value {
        font-size: 22px;
    }
}

</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# =========================================================
# 3. LOAD MODELS AND DATA
# =========================================================

@st.cache_resource
def load_models():

    estimation_model = joblib.load(ESTIMATION_MODEL_PATH)
    future_model = joblib.load(FUTURE_MODEL_PATH)

    return estimation_model, future_model


@st.cache_data
def load_data():

    data = pd.read_csv(DATA_PATH)

    required_columns = [
        "city",
        "Date",
        "AQI",
        *POLLUTANTS,
        "Temperature_C",
        "Humidity_%",
        "Wind_Speed_kmh"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing dataset columns: {missing_columns}"
        )

    data["Date"] = pd.to_datetime(
        data["Date"],
        errors="coerce"
    )

    numeric_columns = [
        "AQI",
        *POLLUTANTS,
        "Temperature_C",
        "Humidity_%",
        "Wind_Speed_kmh"
    ]

    for col in numeric_columns:
        data[col] = pd.to_numeric(
            data[col],
            errors="coerce"
        )

    data = data.dropna(
        subset=["Date", "AQI", "city"]
    )

    data["city"] = data["city"].astype(str)

    return data


try:

    estimation_model, future_model = load_models()
    df = load_data()

except Exception as error:

    st.error(f"Unable to load project files: {error}")

    st.info(
        "Check that your dataset and both model files "
        "are available inside the dataset folder."
    )

    st.stop()


if df.empty:
    st.error("The dataset contains no valid observations.")
    st.stop()


# =========================================================
# 4. HELPER FUNCTIONS
# =========================================================

def get_aqi_category(aqi):

    if aqi <= 50:
        return "Good", "🟢"

    elif aqi <= 100:
        return "Satisfactory", "🟡"

    elif aqi <= 200:
        return "Moderate", "🟠"

    elif aqi <= 300:
        return "Poor", "🔴"

    elif aqi <= 400:
        return "Very Poor", "🟣"

    return "Severe", "⚫"


def show_aqi_result(value, title):

    category, emoji = get_aqi_category(value)

    render_html(f"""
<div class="result-card">
<h3>{title}</h3>
<div class="result-value">{value:.2f}</div>
<h3>{emoji} {category}</h3>
</div>
""")


def metric_card(icon, label, value):

    render_html(f"""
<div class="metric-card">
<div class="metric-icon">{icon}</div>
<div class="metric-label">{label}</div>
<div class="metric-value">{value}</div>
</div>
""")


def section_heading(title, description=""):

    render_html(f"""
<div class="home-heading">{title}</div>
<div class="home-caption">{description}</div>
""")


def feature_card(icon, title, text):

    render_html(f"""
<div class="feature-card">
<div class="feature-icon">{icon}</div>
<h3>{title}</h3>
<p>{text}</p>
</div>
""")


def style_chart(fig, height=390):

    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor="#102e29",
        plot_bgcolor="#102e29",
        font=dict(color="#ecfdf5"),
        margin=dict(l=20, r=20, t=35, b=20)
    )

    return fig


def get_season(month):

    if month in [12, 1, 2]:
        return "Winter"

    elif month in [3, 4, 5]:
        return "Summer"

    elif month in [6, 7, 8, 9]:
        return "Monsoon"

    return "Post-Monsoon"


def show_footer():

    render_html("""
<div class="footer">
<div style="font-size:30px;margin-bottom:12px;">🌿</div>
<div class="footer-title">AQI MONITOR</div>
<div style="margin-top:12px;color:#c4ded3;">INTELLIGENT AIR QUALITY MONITORING PLATFORM</div>
<div style="margin-top:18px;color:#8fb6a7;">Built with Python · Machine Learning · Plotly · Streamlit</div>
<div class="footer-tagline" style="margin-top:12px;">Turning Environmental Data Into Intelligence.</div>
<div style="margin-top:20px;color:#668b7d;font-size:11px;">© 2026 AQI MONITOR | Academic Machine Learning Project</div>
</div>
""")


# =========================================================
# 5. SIDEBAR NAVIGATION
# =========================================================

with st.sidebar:

    render_html("""
<div style="text-align:center; padding:20px 5px;">
<div style="font-size:45px;">🌿</div>
<h2 style="color:#34d399; margin:5px 0;">AQI MONITOR</h2>
<p style="font-size:11px; color:#9fc6b7;">AIR QUALITY INTELLIGENCE</p>
</div>
""")

    page = st.radio(
        "EXPLORE PLATFORM",
        [
            "Home",
            "AQI Estimation",
            "Future Prediction",
            "City Analysis",
            "AQI Analytics",
            "Model Performance",
            "About Project"
        ]
    )

    st.divider()

    st.success("AI Models Loaded")

    render_html("""
<div style="font-size:11px; color:#8fb6a7; text-align:center;">
MACHINE LEARNING POWERED<br>
AIR QUALITY PLATFORM
</div>
""")


# =========================================================
# 6. PREMIUM AI AQI HOME DASHBOARD
# =========================================================

if page == "Home":

    # -----------------------------------------------------
    # PREPARE DATA
    # -----------------------------------------------------

    home_df = df.copy()

    home_df["Date"] = pd.to_datetime(
        home_df["Date"],
        errors="coerce"
    )

    home_df = home_df.dropna(
        subset=["Date", "AQI", "city"]
    )

    avg_aqi = home_df["AQI"].mean()

    category, emoji = get_aqi_category(avg_aqi)

    latest_date = home_df["Date"].max().strftime("%d %b %Y")

    total_records = len(home_df)
    total_cities = home_df["city"].nunique()

    # -----------------------------------------------------
    # PREMIUM HERO
    # -----------------------------------------------------

    render_html("""
    <div style="
        background:
        radial-gradient(circle at 90% 10%, #176b50 0%, transparent 35%),
        linear-gradient(125deg, #071d19, #103c30, #071d19);
        border:1px solid rgba(110,231,183,0.25);
        border-radius:25px;
        padding:48px 38px;
        margin-bottom:25px;
        box-shadow:0 15px 45px rgba(0,0,0,0.25);
    ">

        <div style="
            display:inline-block;
            padding:9px 15px;
            border-radius:30px;
            background:rgba(52,211,153,0.12);
            color:#6ee7b7;
            font-size:12px;
            font-weight:800;
            letter-spacing:2px;
        ">
            🌍 AI ENVIRONMENTAL INTELLIGENCE
        </div>

        <h1 style="
            color:#ecfdf5;
            font-size:clamp(32px,5vw,52px);
            font-weight:900;
            line-height:1.15;
            margin-top:25px;
        ">
            Monitor the Air.<br>
            <span style="color:#6ee7b7;">
                Understand the Future.
            </span>
        </h1>

        <p style="
            color:#b8d9cb;
            font-size:16px;
            line-height:1.8;
            max-width:700px;
        ">
            An intelligent air quality monitoring and prediction
            platform powered by machine learning. Discover pollution
            trends, explore city intelligence and understand
            environmental patterns through interactive analytics.
        </p>

        <div style="
            display:flex;
            flex-wrap:wrap;
            gap:12px;
            margin-top:25px;
        ">
            <span style="
                background:#10b981;
                color:#052e24;
                padding:11px 19px;
                border-radius:9px;
                font-weight:800;
                font-size:13px;
            ">
                ✦ MACHINE LEARNING
            </span>

            <span style="
                border:1px solid #438b70;
                color:#a7f3d0;
                padding:11px 19px;
                border-radius:9px;
                font-weight:700;
                font-size:13px;
            ">
                📊 ADVANCED ANALYTICS
            </span>

            <span style="
                border:1px solid #438b70;
                color:#a7f3d0;
                padding:11px 19px;
                border-radius:9px;
                font-weight:700;
                font-size:13px;
            ">
                🔮 AQI PREDICTION
            </span>
        </div>
    </div>
    """)

    # -----------------------------------------------------
    # KPI CARDS
    # -----------------------------------------------------

    section_heading(
        "📊 Environmental Overview",
        "A snapshot of the air quality dataset."
    )

    k1, k2, k3, k4 = st.columns(4)

    with k1:
        metric_card(
            "📁",
            "OBSERVATIONS",
            f"{total_records:,}"
        )

    with k2:
        metric_card(
            "🏙️",
            "CITIES",
            f"{total_cities:,}"
        )

    with k3:
        metric_card(
            "🌫️",
            "AVERAGE AQI",
            f"{avg_aqi:.2f}"
        )

    with k4:
        metric_card(
            "📅",
            "LATEST UPDATE",
            latest_date
        )

    st.markdown("---")

    # -----------------------------------------------------
    # AQI STATUS AND DATASET SUMMARY
    # -----------------------------------------------------

    left, right = st.columns([1, 2])

    with left:

        render_html(f"""
        <div class="glass-card" style="height:180px;">
            <div style="font-size:13px;color:#9fc6b7;">
                OVERALL AIR QUALITY
            </div>

            <div style="
                font-size:35px;
                font-weight:900;
                color:#6ee7b7;
                margin-top:22px;
            ">
                {emoji} {category}
            </div>

            <div style="color:#b8d9cb;margin-top:12px;">
                Dataset average AQI: {avg_aqi:.2f}
            </div>
        </div>
        """)

    with right:

        render_html(f"""
        <div class="glass-card" style="height:180px;">
            <div style="font-size:13px;color:#9fc6b7;">
                ENVIRONMENTAL DATA COVERAGE
            </div>

            <div style="
                font-size:35px;
                font-weight:900;
                color:#6ee7b7;
                margin-top:22px;
            ">
                {total_cities} Cities
            </div>

            <div style="color:#b8d9cb;margin-top:12px;">
                {total_records:,} historical observations available
            </div>
        </div>
        """)

    # -----------------------------------------------------
    # AQI HISTORICAL TREND
    # -----------------------------------------------------

    section_heading(
        "📈 Air Quality Trend Intelligence",
        "Explore how average recorded AQI changes over time."
    )

    daily_aqi = (
        home_df.groupby(
            home_df["Date"].dt.date
        )["AQI"]
        .mean()
        .reset_index()
    )

    daily_aqi.columns = ["Date", "Average AQI"]

    fig_trend = px.area(
        daily_aqi,
        x="Date",
        y="Average AQI",
        template="plotly_dark",
        markers=True
    )

    fig_trend.update_traces(
        line=dict(color="#34d399", width=3),
        fillcolor="rgba(52,211,153,0.13)",
        hovertemplate=(
            "<b>%{x}</b><br>"
            "Average AQI: %{y:.2f}<extra></extra>"
        )
    )

    fig_trend.update_layout(
        height=420,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#ecfdf5",
        xaxis_title="Observation Date",
        yaxis_title="Average AQI",
        hovermode="x unified"
    )

    fig_trend = style_chart(fig_trend)

    st.plotly_chart(
        fig_trend,
        use_container_width=True
    )

    # -----------------------------------------------------
    # MONTHLY AQI TREND
    # -----------------------------------------------------

    left, right = st.columns(2)

    with left:

        st.markdown("### 📅 Monthly AQI Trend")

        monthly_aqi = (
            home_df.assign(
                Month=home_df["Date"].dt.to_period("M").astype(str)
            )
            .groupby("Month")["AQI"]
            .mean()
            .reset_index()
        )

        fig_monthly = px.line(
            monthly_aqi,
            x="Month",
            y="AQI",
            markers=True,
            template="plotly_dark"
        )

        fig_monthly.update_traces(
            line=dict(color="#60a5fa", width=3),
            marker=dict(size=8)
        )

        fig_monthly.update_layout(
            height=350,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#ecfdf5",
            xaxis_title="Month",
            yaxis_title="Average AQI"
        )

        fig_monthly = style_chart(fig_monthly)

        st.plotly_chart(
            fig_monthly,
            use_container_width=True
        )

    # -----------------------------------------------------
    # AQI CATEGORY DISTRIBUTION
    # -----------------------------------------------------

    with right:

        st.markdown("### 🍩 AQI Category Distribution")

        bins = [-0.001, 50, 100, 200, 300, 400, 500]

        labels = [
            "Good",
            "Satisfactory",
            "Moderate",
            "Poor",
            "Very Poor",
            "Severe"
        ]

        category_counts = (
            pd.cut(
                home_df["AQI"].clip(0, 500),
                bins=bins,
                labels=labels
            )
            .value_counts()
            .reindex(labels, fill_value=0)
        )

        category_df = category_counts.reset_index()

        category_df.columns = [
            "Category",
            "Records"
        ]

        fig_donut = px.pie(
            category_df,
            names="Category",
            values="Records",
            hole=0.65,
            color="Category",
            color_discrete_map=AQI_COLORS,
            template="plotly_dark"
        )

        fig_donut.update_traces(
            textinfo="percent",
            hovertemplate=(
                "<b>%{label}</b><br>"
                "Records: %{value}<br>"
                "Share: %{percent}<extra></extra>"
            )
        )

        fig_donut.update_layout(
            height=350,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#ecfdf5",
            showlegend=True
        )

        fig_donut = style_chart(fig_donut)

        st.plotly_chart(
            fig_donut,
            use_container_width=True
        )

    # -----------------------------------------------------
    # CITY AQI RANKING
    # -----------------------------------------------------

    section_heading(
        "🏙️ City Performance Intelligence",
        "Compare average recorded AQI across cities."
    )

    city_avg = (
        home_df.groupby("city")["AQI"]
        .mean()
        .dropna()
        .sort_values(ascending=False)
    )

    top_cities = (
        city_avg.head(10)
        .sort_values()
        .reset_index()
    )

    top_cities.columns = [
        "City",
        "Average AQI"
    ]

    fig_city = px.bar(
        top_cities,
        x="Average AQI",
        y="City",
        orientation="h",
        color="Average AQI",
        color_continuous_scale="Teal",
        text_auto=".1f",
        template="plotly_dark"
    )

    fig_city.update_layout(
        height=440,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#ecfdf5",
        xaxis_title="Average AQI",
        yaxis_title="City",
        coloraxis_showscale=False
    )

    fig_city = style_chart(fig_city)

    st.plotly_chart(
        fig_city,
        use_container_width=True
    )

    # -----------------------------------------------------
    # PM2.5 VS AQI CORRELATION
    # -----------------------------------------------------

    section_heading(
        "🔬 Pollution Relationship Analysis",
        "Explore the relationship between PM2.5 concentration and AQI."
    )

    if "PM2.5" in home_df.columns:

        scatter_df = home_df[
            ["PM2.5", "AQI", "city"]
        ].dropna()

        scatter_df = scatter_df[
            (scatter_df["PM2.5"] >= 0) &
            (scatter_df["AQI"] >= 0)
        ]

        if not scatter_df.empty:

            fig_scatter = px.scatter(
                scatter_df,
                x="PM2.5",
                y="AQI",
                color="city",
                opacity=0.55,
                template="plotly_dark",
                hover_data=["city"]
            )

            fig_scatter.update_traces(
                marker=dict(size=7)
            )

            fig_scatter.update_layout(
                height=440,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#ecfdf5",
                xaxis_title="PM2.5 Concentration",
                yaxis_title="AQI",
                showlegend=False
            )

            fig_scatter = style_chart(fig_scatter)

            st.plotly_chart(
                fig_scatter,
                use_container_width=True
            )

    # -----------------------------------------------------
    # POLLUTANT COMPARISON
    # -----------------------------------------------------

    section_heading(
        "🧪 Pollutant Intelligence",
        "Average concentration of measured air pollutants."
    )

    available_pollutants = [
        p for p in POLLUTANTS
        if p in home_df.columns
    ]

    pollutant_avg = (
        home_df[available_pollutants]
        .mean()
        .dropna()
        .reset_index()
    )

    pollutant_avg.columns = [
        "Pollutant",
        "Average Concentration"
    ]

    fig_pollutant = px.bar(
        pollutant_avg,
        x="Pollutant",
        y="Average Concentration",
        color="Pollutant",
        text_auto=".2f",
        template="plotly_dark"
    )

    fig_pollutant.update_layout(
        height=400,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#ecfdf5",
        showlegend=False,
        xaxis_title="Pollutant",
        yaxis_title="Average Concentration"
    )

    fig_pollutant = style_chart(fig_pollutant)

    st.plotly_chart(
        fig_pollutant,
        use_container_width=True
    )

    st.caption(
        "Pollutants may use different measurement units. "
        "Their average numerical values are not directly comparable."
    )

    # -----------------------------------------------------
    # CITY AND MONTH HEATMAP
    # -----------------------------------------------------

    section_heading(
        "🔥 City Pollution Heatmap",
        "Visualize average AQI across cities and months."
    )

    heat_df = home_df.copy()

    heat_df["Month"] = heat_df["Date"].dt.strftime("%b %Y")

    heat_cities = (
        heat_df.groupby("city")["AQI"]
        .mean()
        .nlargest(12)
        .index
    )

    heat_data = heat_df[
        heat_df["city"].isin(heat_cities)
    ]

    heat_pivot = heat_data.pivot_table(
        index="city",
        columns="Month",
        values="AQI",
        aggfunc="mean",
        observed=False
    )

    heat_pivot = heat_pivot.reindex(
        index=heat_cities
    )

    heat_pivot = heat_pivot.reindex(
        columns=sorted(
            heat_pivot.columns,
            key=lambda x: pd.to_datetime(x, format="%b %Y")
        )
    )

    if not heat_pivot.empty:

        fig_heatmap = go.Figure(
            data=go.Heatmap(
                z=heat_pivot.values,
                x=heat_pivot.columns,
                y=heat_pivot.index,
                colorscale="RdYlGn_r",
                colorbar=dict(
                    title="Average AQI"
                ),
                hovertemplate=(
                    "City: %{y}<br>"
                    "Month: %{x}<br>"
                    "Average AQI: %{z:.2f}"
                    "<extra></extra>"
                )
            )
        )

        fig_heatmap.update_layout(
            height=480,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#ecfdf5",
            xaxis_title="Month",
            yaxis_title="City"
        )

        fig_heatmap = style_chart(fig_heatmap)

        st.plotly_chart(
            fig_heatmap,
            use_container_width=True
        )

    # -----------------------------------------------------
    # LATEST OBSERVATIONS
    # -----------------------------------------------------

    section_heading(
        "🗓️ Latest Air Quality Observations",
        "Recently recorded measurements from the dataset."
    )

    recent = (
        home_df.sort_values("Date", ascending=False)
        [["city", "Date", "AQI", "PM2.5", "PM10"]]
        .head(10)
        .copy()
    )

    recent["Date"] = recent["Date"].dt.strftime(
        "%d %b %Y"
    )

    st.dataframe(
        recent,
        use_container_width=True,
        hide_index=True
    )

    # -----------------------------------------------------
    # DISCLAIMER AND FOOTER
    # -----------------------------------------------------

    st.markdown("---")

    st.info(
        "🌿 AQI MONITOR uses historical dataset observations and "
        "machine learning models. It is not connected to a live "
        "monitoring service. Future predictions are experimental "
        "estimates, not guaranteed daily forecasts."
    )

    show_footer()
# =========================================================
# 7. PREMIUM AQI ESTIMATION DASHBOARD
# =========================================================

elif page == "AQI Estimation":

    st.title("🌫️ AI-Powered AQI Estimation")

    st.markdown(
        "### Understand your air quality through machine learning."
    )

    st.write(
        "Enter pollutant measurements below to estimate "
        "the Air Quality Index using our trained Extra Trees model."
    )

    st.divider()

    # -----------------------------------------------------
    # 1. POLLUTANT INPUT SECTION
    # -----------------------------------------------------

    st.subheader("🧪 Enter Pollutant Measurements")

    st.info(
        "Enter values using the same units and measurement "
        "format as your model's training dataset."
    )

    with st.form("estimation_form"):

        st.markdown("#### 🌫️ Particulate Matter")

        c1, c2 = st.columns(2)

        with c1:
            pm25 = st.number_input(
                "PM2.5",
                min_value=0.0,
                value=0.0,
                step=1.0,
                help="Fine particulate matter."
            )

        with c2:
            pm10 = st.number_input(
                "PM10",
                min_value=0.0,
                value=0.0,
                step=1.0,
                help="Coarse particulate matter."
            )

        st.markdown("#### 🧪 Gaseous Pollutants")

        c1, c2, c3 = st.columns(3)

        with c1:
            no2 = st.number_input(
                "NO2",
                min_value=0.0,
                value=0.0,
                step=1.0
            )

        with c2:
            so2 = st.number_input(
                "SO2",
                min_value=0.0,
                value=0.0,
                step=1.0
            )

        with c3:
            co = st.number_input(
                "CO",
                min_value=0.0,
                value=0.0,
                step=1.0
            )

        c1, c2 = st.columns(2)

        with c1:
            ozone = st.number_input(
                "OZONE",
                min_value=0.0,
                value=0.0,
                step=1.0
            )

        with c2:
            nh3 = st.number_input(
                "NH3",
                min_value=0.0,
                value=0.0,
                step=1.0
            )

        st.divider()

        submit = st.form_submit_button(
            "🌍 ESTIMATE AIR QUALITY",
            use_container_width=True,
            type="primary"
        )

    # -----------------------------------------------------
    # 2. PREDICTION
    # -----------------------------------------------------

    if submit:

        input_data = pd.DataFrame([{
            "PM2.5": pm25,
            "PM10": pm10,
            "NO2": no2,
            "SO2": so2,
            "CO": co,
            "OZONE": ozone,
            "NH3": nh3
        }])

        if input_data.iloc[0].sum() == 0:

            st.warning(
                "Please enter realistic pollutant measurements "
                "before estimating AQI."
            )

        else:

            try:

                prediction = estimation_model.predict(
                    input_data
                )[0]

                prediction = float(
                    np.clip(prediction, 0, 500)
                )

                category, emoji = get_aqi_category(
                    prediction
                )

                # -----------------------------------------
                # 3. RESULT SUMMARY
                # -----------------------------------------

                st.divider()

                st.subheader("🎯 AQI Prediction Results")

                result_col1, result_col2 = st.columns(2)

                with result_col1:

                    st.metric(
                        "Predicted AQI",
                        f"{prediction:.2f}"
                    )

                with result_col2:

                    st.metric(
                        "Air Quality Category",
                        f"{emoji} {category}"
                    )

                # -----------------------------------------
                # 4. INTERACTIVE AQI GAUGE
                # -----------------------------------------

                if prediction <= 50:
                    gauge_color = "#00e400"
                elif prediction <= 100:
                    gauge_color = "#ffff00"
                elif prediction <= 200:
                    gauge_color = "#ff7e00"
                elif prediction <= 300:
                    gauge_color = "#ff0000"
                elif prediction <= 400:
                    gauge_color = "#8f3f97"
                else:
                    gauge_color = "#7e0023"

                fig = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=prediction,
                        number={
                            "font": {
                                "size": 48,
                                "color": "white"
                            }
                        },
                        title={
                            "text": "AIR QUALITY INDEX",
                            "font": {
                                "size": 20,
                                "color": "white"
                            }
                        },
                        gauge={
                            "axis": {
                                "range": [0, 500],
                                "tickwidth": 1
                            },
                            "bar": {
                                "color": gauge_color
                            },
                            "bgcolor": "#10251f",
                            "borderwidth": 2,
                            "bordercolor": "#34574a",
                            "steps": [
                                {
                                    "range": [0, 50],
                                    "color": "#00e400"
                                },
                                {
                                    "range": [50, 100],
                                    "color": "#ffff00"
                                },
                                {
                                    "range": [100, 200],
                                    "color": "#ff7e00"
                                },
                                {
                                    "range": [200, 300],
                                    "color": "#ff0000"
                                },
                                {
                                    "range": [300, 400],
                                    "color": "#8f3f97"
                                },
                                {
                                    "range": [400, 500],
                                    "color": "#7e0023"
                                }
                            ],
                            "threshold": {
                                "line": {
                                    "color": "white",
                                    "width": 4
                                },
                                "thickness": 0.8,
                                "value": prediction
                            }
                        }
                    )
                )

                fig.update_layout(
                    template="plotly_dark",
                    height=350,
                    margin=dict(
                        l=30,
                        r=30,
                        t=70,
                        b=20
                    ),
                    paper_bgcolor="rgba(0,0,0,0)"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                st.success(
                    f"{emoji} Estimated Air Quality: {category}"
                )

                # -----------------------------------------
                # 5. HEALTH RECOMMENDATIONS
                # -----------------------------------------

                st.subheader("🩺 Health Recommendations")

                category_lower = category.lower()

                if "good" in category_lower:

                    st.success(
                        "Air quality is considered good. "
                        "Enjoy your normal outdoor activities."
                    )

                elif "satisfactory" in category_lower:

                    st.info(
                        "Air quality is generally acceptable. "
                        "Sensitive individuals should monitor "
                        "their symptoms."
                    )

                elif "moderate" in category_lower:

                    st.warning(
                        "People with asthma or respiratory "
                        "conditions should consider reducing "
                        "prolonged outdoor exertion."
                    )

                elif "poor" in category_lower:

                    st.warning(
                        "Reduce prolonged outdoor activities. "
                        "Sensitive individuals should take "
                        "extra precautions."
                    )

                elif "very poor" in category_lower:

                    st.error(
                        "Avoid prolonged outdoor exertion. "
                        "Follow local health advisories."
                    )

                else:

                    st.error(
                        "Air quality is severely polluted. "
                        "Avoid outdoor physical activity and "
                        "follow official health guidance."
                    )

                # -----------------------------------------
                # 6. INPUT MEASUREMENTS
                # -----------------------------------------

                st.divider()

                st.subheader("📋 Input Measurement Summary")

                st.dataframe(
                    input_data.T.rename(
                        columns={0: "Input Value"}
                    ),
                    use_container_width=True
                )

                # -----------------------------------------
                # 7. DOWNLOAD REPORT
                # -----------------------------------------

                report = input_data.copy()

                report["Predicted_AQI"] = prediction
                report["AQI_Category"] = category

                report["Prediction_Model"] = "Extra Trees"

                csv_report = report.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    label="📥 Download AQI Prediction Report",
                    data=csv_report,
                    file_name="AQI_Prediction_Report.csv",
                    mime="text/csv",
                    use_container_width=True
                )

                st.caption(
                    "Disclaimer: This is a machine learning estimate, "
                    "not an official environmental measurement. "
                    "Actual air quality may differ."
                )

            except Exception as error:

                st.error(
                    f"Prediction failed: {error}"
                )

# =========================================================
# 8. FUTURE AQI PREDICTION DASHBOARD
# =========================================================

elif page == "Future Prediction":

    st.markdown("""
        <h1 style="color:#E2F5EA;">🔮 Future AQI Prediction</h1>
        <p style="color:#A9C7B7; font-size:16px;">
            Predict estimated future air quality using machine learning.
        </p>
    """, unsafe_allow_html=True)

    st.warning(
        "⚠️ Experimental prediction: The model estimates the next "
        "available observation within 1–7 days. It does not guarantee "
        "tomorrow's AQI or a daily forecast."
    )

    st.markdown("---")

    # -----------------------------------------------------
    # INPUT FORM
    # -----------------------------------------------------

    st.subheader("🌍 Enter Environmental Information")

    cities = sorted(df["city"].dropna().unique())

    with st.form("future_form"):

        city = st.selectbox(
            "📍 Select City",
            cities
        )

        current_aqi = st.number_input(
            "Current AQI",
            min_value=0.0,
            max_value=500.0,
            value=100.0,
            step=1.0
        )

        st.markdown("### 🌫️ Air Pollutant Measurements")

        c1, c2, c3 = st.columns(3)

        with c1:
            pm25 = st.number_input("PM2.5", min_value=0.0)
            pm10 = st.number_input("PM10", min_value=0.0)
            no2 = st.number_input("NO2", min_value=0.0)

        with c2:
            so2 = st.number_input("SO2", min_value=0.0)
            co = st.number_input("CO", min_value=0.0)
            ozone = st.number_input("OZONE", min_value=0.0)

        with c3:
            nh3 = st.number_input("NH3", min_value=0.0)

        st.markdown("### 🌤️ Weather Information")

        w1, w2, w3 = st.columns(3)

        with w1:
            temperature = st.number_input(
                "Temperature (°C)",
                value=25.0
            )

        with w2:
            humidity = st.number_input(
                "Humidity (%)",
                min_value=0.0,
                max_value=100.0,
                value=50.0
            )

        with w3:
            wind = st.number_input(
                "Wind Speed (km/h)",
                min_value=0.0,
                value=5.0
            )

        submit = st.form_submit_button(
            "🔮 Predict Future AQI",
            use_container_width=True
        )

    # -----------------------------------------------------
    # PREDICTION
    # -----------------------------------------------------

    if submit:

        try:

            today = pd.Timestamp.today().normalize()

            future_input = pd.DataFrame([{

                "AQI": current_aqi,

                "PM2.5": pm25,
                "PM10": pm10,
                "NO2": no2,
                "SO2": so2,
                "CO": co,
                "OZONE": ozone,
                "NH3": nh3,

                "Temperature_C": temperature,
                "Humidity_%": humidity,
                "Wind_Speed_kmh": wind,

                "Days_Gap": np.nan,

                "Year": today.year,
                "Month": today.month,
                "Day": today.day,
                "Day_of_Week": today.dayofweek,

                "city": city,
                "Season": get_season(today.month)

            }])

            prediction = future_model.predict(future_input)[0]

            prediction = float(np.clip(prediction, 0, 500))

            category, emoji = get_aqi_category(prediction)

            difference = prediction - current_aqi

            # -------------------------------------------------
            # RESULT HEADER
            # -------------------------------------------------

            st.markdown("---")

            st.markdown(
                "## 🎯 Future AQI Prediction Result"
            )

            st.success(
                f"Prediction completed successfully for {city}!"
            )

            # -------------------------------------------------
            # KPI CARDS
            # -------------------------------------------------

            k1, k2, k3 = st.columns(3)

            with k1:
                st.metric(
                    "Current AQI",
                    f"{current_aqi:.2f}"
                )

            with k2:
                st.metric(
                    "Predicted AQI",
                    f"{prediction:.2f}",
                    delta=f"{difference:+.2f}",
                    delta_color="inverse"
                )

            with k3:
                st.metric(
                    "Predicted Category",
                    f"{emoji} {category}"
                )

            # -------------------------------------------------
            # AQI GAUGE
            # -------------------------------------------------

            st.markdown("### 📊 Predicted Air Quality Level")

            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=prediction,
                    number={
                        "font": {
                            "size": 48,
                            "color": "#E2F5EA"
                        }
                    },
                    title={
                        "text": "Predicted AQI",
                        "font": {
                            "size": 22,
                            "color": "#E2F5EA"
                        }
                    },
                    gauge={
                        "axis": {
                            "range": [0, 500],
                            "tickcolor": "#E2F5EA"
                        },
                        "bar": {
                            "color": "#43D9A3"
                        },
                        "bgcolor": "#142C27",
                        "borderwidth": 0,
                        "steps": [
                            {"range": [0, 50], "color": "#00B050"},
                            {"range": [50, 100], "color": "#92D050"},
                            {"range": [100, 200], "color": "#FFFF00"},
                            {"range": [200, 300], "color": "#FF9900"},
                            {"range": [300, 400], "color": "#FF0000"},
                            {"range": [400, 500], "color": "#99004C"}
                        ]
                    }
                )
            )

            fig_gauge.update_layout(
                height=350,
                paper_bgcolor="rgba(0,0,0,0)",
                font_color="#E2F5EA",
                margin=dict(l=30, r=30, t=70, b=20)
            )

            st.plotly_chart(
                fig_gauge,
                use_container_width=True
            )

            # -------------------------------------------------
            # CURRENT VS FUTURE COMPARISON
            # -------------------------------------------------

            st.markdown("### 📈 Current vs Predicted AQI")

            comparison = pd.DataFrame({
                "AQI Type": [
                    "Current AQI",
                    "Predicted Future AQI"
                ],
                "AQI Value": [
                    current_aqi,
                    prediction
                ]
            })

            fig_comparison = px.bar(
                comparison,
                x="AQI Type",
                y="AQI Value",
                text="AQI Value",
                color="AQI Type",
                color_discrete_sequence=[
                    "#4C9BE8",
                    "#43D9A3"
                ]
            )

            fig_comparison.update_traces(
                texttemplate="%{text:.2f}",
                textposition="outside"
            )

            fig_comparison.update_layout(
                height=350,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#E2F5EA",
                showlegend=False,
                yaxis_title="Air Quality Index",
                xaxis_title=""
            )

            st.plotly_chart(
                fig_comparison,
                use_container_width=True
            )

            # -------------------------------------------------
            # HEALTH RECOMMENDATIONS
            # -------------------------------------------------

            st.markdown("### 🩺 Health Recommendations")

            category_text = str(category).lower()

            if "good" in category_text:
                st.success(
                    "Air quality is estimated to be good. "
                    "Enjoy normal outdoor activities."
                )

            elif "satisfactory" in category_text:
                st.success(
                    "Air quality is satisfactory. "
                    "Most people can continue normal outdoor activities."
                )

            elif "moderate" in category_text:
                st.info(
                    "Sensitive individuals should consider limiting "
                    "prolonged outdoor exertion."
                )

            elif "poor" in category_text:
                st.warning(
                    "Reduce prolonged outdoor activities, especially "
                    "if you have respiratory or heart conditions."
                )

            elif "very poor" in category_text:
                st.error(
                    "Avoid prolonged outdoor exertion. "
                    "Sensitive individuals should take extra precautions."
                )

            elif "severe" in category_text:
                st.error(
                    "Avoid outdoor physical activities where possible. "
                    "Follow local air-quality health advisories."
                )

            else:
                st.info(
                    "Check local air-quality guidance and take precautions "
                    "according to the estimated AQI."
                )

            # -------------------------------------------------
            # INPUT SUMMARY
            # -------------------------------------------------

            with st.expander("🔍 View Prediction Input Details"):

                st.dataframe(
                    future_input,
                    use_container_width=True,
                    hide_index=True
                )

            # -------------------------------------------------
            # DOWNLOAD REPORT
            # -------------------------------------------------

            st.markdown("### 📥 Download Prediction Report")

            report = pd.DataFrame({

                "City": [city],
                "Prediction_Date": [
                    today.strftime("%Y-%m-%d")
                ],
                "Current_AQI": [current_aqi],
                "Estimated_Future_AQI": [prediction],
                "Predicted_Category": [category],
                "AQI_Change": [difference],

                "PM2.5": [pm25],
                "PM10": [pm10],
                "NO2": [no2],
                "SO2": [so2],
                "CO": [co],
                "OZONE": [ozone],
                "NH3": [nh3],

                "Temperature_C": [temperature],
                "Humidity_%": [humidity],
                "Wind_Speed_kmh": [wind]

            })

            st.download_button(
                label="📥 Download Future AQI Report",
                data=report.to_csv(index=False),
                file_name="future_aqi_prediction_report.csv",
                mime="text/csv",
                use_container_width=True
            )

            st.caption(
                "Note: This is an experimental machine-learning estimate, "
                "not an official air-quality forecast."
            )

        except Exception as error:

            st.error(
                f"Prediction failed: {error}"
            )


# =========================================================
# 9. CITY ANALYSIS DASHBOARD
# =========================================================

elif page == "City Analysis":

    st.markdown("""
        <h1 style="color:#E2F5EA;">🏙️ City-wise AQI Analysis</h1>
        <p style="color:#A9C7B7; font-size:16px;">
            Explore air quality trends, pollution levels and city performance.
        </p>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # -----------------------------------------------------
    # CITY SELECTION AND FILTERS
    # -----------------------------------------------------

    cities = sorted(df["city"].dropna().unique())

    city = st.selectbox(
        "📍 Select a City",
        cities
    )

    city_data = df[df["city"] == city].copy()

    city_data["Date"] = pd.to_datetime(
        city_data["Date"],
        errors="coerce"
    )

    city_data = city_data.dropna(
        subset=["Date", "AQI"]
    ).sort_values("Date")

    if city_data.empty:

        st.warning("No records are available for this city.")

    else:

        # -------------------------------------------------
        # DATE FILTER
        # -------------------------------------------------

        st.subheader("📅 Analysis Period")

        min_date = city_data["Date"].min().date()
        max_date = city_data["Date"].max().date()

        date_range = st.date_input(
            "Select date range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date
        )

        if isinstance(date_range, (tuple, list)) and len(date_range) == 2:

            start_date, end_date = date_range

            filtered_city = city_data[
                (city_data["Date"].dt.date >= start_date) &
                (city_data["Date"].dt.date <= end_date)
            ].copy()

        else:
            filtered_city = city_data.copy()

        if filtered_city.empty:

            st.warning("No records found for the selected date range.")

        else:

            # -------------------------------------------------
            # KPI METRICS
            # -------------------------------------------------

            st.markdown("## 📊 City Performance Overview")

            avg_aqi = filtered_city["AQI"].mean()
            max_aqi = filtered_city["AQI"].max()
            min_aqi = filtered_city["AQI"].min()
            total_records = len(filtered_city)

            k1, k2, k3, k4 = st.columns(4)

            k1.metric(
                "Average AQI",
                f"{avg_aqi:.2f}"
            )

            k2.metric(
                "Highest AQI",
                f"{max_aqi:.2f}"
            )

            k3.metric(
                "Lowest AQI",
                f"{min_aqi:.2f}"
            )

            k4.metric(
                "Total Records",
                f"{total_records:,}"
            )

            # -------------------------------------------------
            # AQI CATEGORY
            # -------------------------------------------------

            category, emoji = get_aqi_category(avg_aqi)

            st.info(
                f"Overall Air Quality in {city}: "
                f"{emoji} **{category}**"
            )

            st.markdown("---")

            # -------------------------------------------------
            # AQI HISTORICAL TREND
            # -------------------------------------------------

            st.subheader("📈 Historical AQI Trend")

            fig_trend = px.line(
                filtered_city,
                x="Date",
                y="AQI",
                markers=True,
                template="plotly_dark",
                color_discrete_sequence=["#43D9A3"],
                hover_data=["city"]
            )

            fig_trend.add_hline(
                y=100,
                line_dash="dash",
                line_color="#FACC15",
                annotation_text="AQI 100"
            )

            fig_trend.update_layout(
                height=420,
                xaxis_title="Date",
                yaxis_title="Air Quality Index",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)"
            )

            fig_trend = style_chart(fig_trend)

            st.plotly_chart(
                fig_trend,
                use_container_width=True
            )

            # -------------------------------------------------
            # AQI DISTRIBUTION
            # -------------------------------------------------

            st.subheader("📊 AQI Distribution")

            fig_distribution = px.histogram(
                filtered_city,
                x="AQI",
                nbins=25,
                template="plotly_dark",
                color_discrete_sequence=["#43D9A3"],
                marginal="box"
            )

            fig_distribution.update_layout(
                height=380,
                xaxis_title="AQI",
                yaxis_title="Number of Records",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)"
            )

            fig_distribution = style_chart(fig_distribution)

            st.plotly_chart(
                fig_distribution,
                use_container_width=True
            )

            # -------------------------------------------------
            # POLLUTANT ANALYSIS
            # -------------------------------------------------

            st.markdown("---")

            st.subheader("🌫️ Pollutant Analysis")

            pollutants = [
                "PM2.5",
                "PM10",
                "NO2",
                "SO2",
                "CO",
                "OZONE",
                "NH3"
            ]

            available_pollutants = [
                col for col in pollutants
                if col in filtered_city.columns
            ]

            pollutant_avg = (
                filtered_city[available_pollutants]
                .mean()
                .dropna()
                .reset_index()
            )

            pollutant_avg.columns = [
                "Pollutant",
                "Average Value"
            ]

            if not pollutant_avg.empty:

                fig_pollutants = px.bar(
                    pollutant_avg,
                    x="Pollutant",
                    y="Average Value",
                    text="Average Value",
                    template="plotly_dark",
                    color="Pollutant",
                    color_discrete_sequence=px.colors.sequential.Greens
                )

                fig_pollutants.update_traces(
                    texttemplate="%{text:.2f}",
                    textposition="outside"
                )

                fig_pollutants.update_layout(
                    height=400,
                    showlegend=False,
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    xaxis_title="Pollutant",
                    yaxis_title="Average Concentration"
                )

                fig_pollutants = style_chart(fig_pollutants)

                st.plotly_chart(
                    fig_pollutants,
                    use_container_width=True
                )

                st.caption(
                    "Note: Pollutant concentrations may use different "
                    "units. Compare each pollutant with its own standards."
                )

            else:

                st.info("Pollutant data is not available.")

            # -------------------------------------------------
            # POLLUTANT TREND
            # -------------------------------------------------

            st.subheader("📉 Individual Pollutant Trend")

            selected_pollutant = st.selectbox(
                "Choose Pollutant",
                available_pollutants
            )

            fig_pollutant_trend = px.line(
                filtered_city,
                x="Date",
                y=selected_pollutant,
                markers=True,
                template="plotly_dark",
                color_discrete_sequence=["#60A5FA"]
            )

            fig_pollutant_trend.update_layout(
                height=350,
                xaxis_title="Date",
                yaxis_title=selected_pollutant,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)"
            )

            fig_pollutant_trend = style_chart(
                fig_pollutant_trend
            )

            st.plotly_chart(
                fig_pollutant_trend,
                use_container_width=True
            )

            # -------------------------------------------------
            # RECENT RECORDS
            # -------------------------------------------------

            st.markdown("---")

            st.subheader("🗓️ Recent City Records")

            display_columns = [
                col for col in [
                    "Date",
                    "city",
                    "AQI",
                    "PM2.5",
                    "PM10",
                    "NO2",
                    "SO2",
                    "CO",
                    "OZONE",
                    "NH3"
                ]
                if col in filtered_city.columns
            ]

            recent_city = (
                filtered_city
                .sort_values("Date", ascending=False)
                [display_columns]
                .head(15)
            )

            st.dataframe(
                recent_city,
                use_container_width=True,
                hide_index=True
            )

            # -------------------------------------------------
            # DOWNLOAD REPORT
            # -------------------------------------------------

            st.markdown("### 📥 Download City Analysis Report")

            st.download_button(
                label="📥 Download Complete City Data",
                data=filtered_city.to_csv(index=False),
                file_name=f"{city}_aqi_analysis.csv",
                mime="text/csv",
                use_container_width=True
            )

            st.success(
                f"City analysis completed for {city}."
            )
# =========================================================
# 10. PREMIUM AQI ANALYTICS DASHBOARD
# =========================================================

elif page == "AQI Analytics":

    st.title("📊 AQI Analytics Dashboard")

    st.markdown(
        "Explore air quality patterns, city comparisons and pollutant measurements."
    )

    # -----------------------------------------------------
    # 1. PREPARE DATA
    # -----------------------------------------------------

    analytics_df = df.copy()

    analytics_df["AQI"] = pd.to_numeric(
        analytics_df["AQI"], errors="coerce"
    )

    analytics_df = analytics_df.dropna(subset=["AQI"])

    if analytics_df.empty:

        st.warning("No valid AQI data available.")

    else:

        # -------------------------------------------------
        # 2. INTERACTIVE FILTERS
        # -------------------------------------------------

        st.subheader("🔎 Explore Your Data")

        filter_col1, filter_col2 = st.columns(2)

        with filter_col1:

            available_cities = sorted(
                analytics_df["city"].dropna().unique().tolist()
            )

            selected_cities = st.multiselect(
                "Select Cities",
                options=available_cities,
                default=available_cities,
                help="Choose one or more cities to analyze."
            )

        with filter_col2:

            min_aqi = float(analytics_df["AQI"].min())
            max_aqi = float(analytics_df["AQI"].max())

            if min_aqi < max_aqi:

                selected_aqi = st.slider(
                    "AQI Range",
                    min_value=min_aqi,
                    max_value=max_aqi,
                    value=(min_aqi, max_aqi)
                )

            else:
                selected_aqi = (min_aqi, max_aqi)

        filtered_df = analytics_df.copy()

        if selected_cities:
            filtered_df = filtered_df[
                filtered_df["city"].isin(selected_cities)
            ]
        else:
            filtered_df = filtered_df.iloc[0:0]

        filtered_df = filtered_df[
            filtered_df["AQI"].between(
                selected_aqi[0],
                selected_aqi[1]
            )
        ]

        if filtered_df.empty:

            st.warning("No records match your selected filters.")

        else:

            # -------------------------------------------------
            # 3. KEY PERFORMANCE INDICATORS
            # -------------------------------------------------

            st.divider()

            st.subheader("📌 Air Quality Overview")

            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "Average AQI",
                f"{filtered_df['AQI'].mean():.2f}"
            )

            col2.metric(
                "Maximum AQI",
                f"{filtered_df['AQI'].max():.2f}"
            )

            col3.metric(
                "Minimum AQI",
                f"{filtered_df['AQI'].min():.2f}"
            )

            col4.metric(
                "Total Records",
                f"{len(filtered_df):,}"
            )

            # -------------------------------------------------
            # 4. AQI DISTRIBUTION
            # -------------------------------------------------

            st.divider()

            st.subheader("📈 AQI Distribution")

            fig1 = px.histogram(
                filtered_df,
                x="AQI",
                nbins=40,
                marginal="box",
                template="plotly_dark",
                color_discrete_sequence=["#34d399"],
                title="Distribution of Air Quality Index"
            )

            fig1.update_layout(
                xaxis_title="Air Quality Index",
                yaxis_title="Number of Observations",
                bargap=0.08,
                title_x=0.02
            )

            fig1 = style_chart(fig1, 420)

            st.plotly_chart(
                fig1,
                use_container_width=True
            )

            # -------------------------------------------------
            # 5. CITY COMPARISON
            # -------------------------------------------------

            st.divider()

            st.subheader("🏙️ City Pollution Comparison")

            city_avg = (
                filtered_df.groupby("city")["AQI"]
                .mean()
                .sort_values(ascending=False)
                .head(15)
                .reset_index()
            )

            city_avg = city_avg.sort_values(
                "AQI",
                ascending=True
            )

            fig2 = px.bar(
                city_avg,
                x="AQI",
                y="city",
                orientation="h",
                template="plotly_dark",
                color="AQI",
                color_continuous_scale="Tealgrn",
                text_auto=".1f",
                title="Top 15 Cities by Average AQI"
            )

            fig2.update_layout(
                xaxis_title="Average AQI",
                yaxis_title="City",
                coloraxis_showscale=False,
                title_x=0.02
            )

            fig2 = style_chart(fig2, 550)

            st.plotly_chart(
                fig2,
                use_container_width=True
            )

            # -------------------------------------------------
            # 6. POLLUTANT ANALYSIS
            # -------------------------------------------------

            st.divider()

            st.subheader("🧪 Pollutant Intelligence")

            pollutant_data = filtered_df[
                POLLUTANTS
            ].apply(
                pd.to_numeric,
                errors="coerce"
            ).mean().dropna().reset_index()

            pollutant_data.columns = [
                "Pollutant",
                "Average Value"
            ]

            col1, col2 = st.columns(2)

            with col1:

                fig3 = px.bar(
                    pollutant_data,
                    x="Pollutant",
                    y="Average Value",
                    template="plotly_dark",
                    color="Average Value",
                    color_continuous_scale="Teal",
                    text_auto=".2f",
                    title="Average Pollutant Measurements"
                )

                fig3.update_layout(
                    xaxis_title="Pollutant",
                    yaxis_title="Mean Recorded Value",
                    coloraxis_showscale=False
                )

                fig3 = style_chart(fig3, 420)

                st.plotly_chart(
                    fig3,
                    use_container_width=True
                )

            with col2:

                available_pollutants = [
                    p for p in POLLUTANTS
                    if p in filtered_df.columns
                    and filtered_df[p].notna().any()
                ]

                if available_pollutants:

                    selected_pollutant = st.selectbox(
                        "Select Pollutant",
                        available_pollutants
                    )

                    pollutant_values = pd.to_numeric(
                        filtered_df[selected_pollutant],
                        errors="coerce"
                    ).dropna()

                    fig4 = px.histogram(
                        x=pollutant_values,
                        nbins=30,
                        template="plotly_dark",
                        color_discrete_sequence=["#2dd4bf"],
                        title=f"{selected_pollutant} Distribution"
                    )

                    fig4.update_layout(
                        xaxis_title=f"{selected_pollutant} Measurement",
                        yaxis_title="Number of Observations"
                    )

                    fig4 = style_chart(fig4, 420)

                    st.plotly_chart(
                        fig4,
                        use_container_width=True
                    )

            st.caption(
                "Note: Pollutant measurements may use different units. "
                "Their raw averages should not be interpreted as a "
                "direct comparison of pollution severity."
            )

            # -------------------------------------------------
            # 7. DOWNLOAD ANALYTICS DATA
            # -------------------------------------------------

            st.divider()

            st.subheader("📥 Export Analytics")

            csv_data = filtered_df.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                label="⬇️ Download Filtered AQI Dataset",
                data=csv_data,
                file_name="AQI_Analytics_Report.csv",
                mime="text/csv",
                use_container_width=True
            )

            st.success(
                f"Analytics generated successfully for "
                f"{len(filtered_df):,} records."
            )

# =========================================================
# 11. MODEL PERFORMANCE
# =========================================================

elif page == "Model Performance":

    st.title("📈 Machine Learning Model Performance")

    # ESTIMATION MODEL

    st.subheader("🌫️ AQI Estimation Model")

    st.success("Selected Algorithm: Extra Trees Regressor")

    c1, c2, c3 = st.columns(3)

    c1.metric("MAE", "5.80")
    c2.metric("RMSE", "7.33")
    c3.metric("R² Score", "0.6458")

    st.caption(
        "Evaluation used a test set of 43 observations "
        "from a dataset containing 211 complete pollutant records."
    )

    with st.expander("Estimation model limitations"):

        st.write(
            "The estimation model was trained using only 211 records "
            "containing all seven pollutant measurements. "
            "Each complete record represents a different city. "
            "Therefore, the model's evaluation on a small test set "
            "does not guarantee reliable performance across all "
            "cities or environmental conditions."
        )

    st.divider()

    # FUTURE MODEL

    st.subheader("🔮 Future AQI Prediction Model")

    st.success("Selected Algorithm: Gradient Boosting Regressor")

    c1, c2, c3 = st.columns(3)

    c1.metric("MAE", "67.20")
    c2.metric("RMSE", "83.28")
    c3.metric("R² Score", "0.0532")

    st.warning(
        "The future prediction model has weak predictive performance. "
        "Its predictions should be treated as experimental estimates, "
        "not reliable forecasts."
    )

    st.caption(
        "The future model was evaluated using a chronological "
        "train/test split with a leakage-prevention process."
    )

    st.subheader("Understanding Evaluation Metrics")

    st.markdown(
        "- **MAE:** Average absolute difference between actual and predicted AQI.\n"
        "- **RMSE:** Measures prediction error while penalizing larger errors.\n"
        "- **R² Score:** Indicates how much variation in the target is explained by the model."
    )


# =========================================================
# 12. ABOUT PROJECT
# =========================================================

elif page == "About Project":

    st.title("ℹ️ About AQI MONITOR")

    # Plain Markdown (no HTML) - written flush-left so it is not
    # mistaken for an indented code block.
    st.markdown("""
## 🌿 AI-Based AQI Estimation & Future Prediction System

AQI MONITOR is a machine learning and data science project
designed to explore historical air quality measurements,
estimate AQI values, and experiment with future AQI prediction.

### 🎯 Project Objectives

- Estimate AQI using pollutant measurements.
- Explore air quality patterns across Indian cities.
- Analyze pollution distributions.
- Experiment with future AQI prediction.
- Evaluate machine learning model performance.

### 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Plotly
- Streamlit
- Joblib

### 🤖 Machine Learning Algorithms

- Random Forest Regressor
- Extra Trees Regressor
- Gradient Boosting Regressor

### 📊 Project Modules

1. AQI Estimation
2. Future AQI Prediction
3. City-wise AQI Analysis
4. AQI Analytics
5. Model Performance Evaluation

### 📁 Dataset Information

- Total Records: 4,788
- Total Cities: 268
- Dataset Period: 2025–2026

### ⚠️ Important Limitations

- Historical dataset observations are not live measurements.
- Pollutant data contains substantial missing values.
- The estimation model uses a relatively small complete dataset.
- Future AQI prediction has weak measured performance.
- Predictions should be treated as experimental estimates.

**Project Type:** Machine Learning and Data Science

**Application:** AQI Estimation and Environmental Data Analysis
""")

    st.divider()

    show_footer()