"""
Interactive Maternal Health Dashboard
======================================
Launch with: streamlit run dashboard/app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path
import json

st.set_page_config(
    page_title="Maternal & Newborn Health Pipeline",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ──
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;700&display=swap');
    .stApp { font-family: 'DM Sans', sans-serif; }
    .metric-card {
        background: linear-gradient(135deg, #1B4965 0%, #2A6F97 100%);
        padding: 20px; border-radius: 12px; color: white; text-align: center;
        box-shadow: 0 4px 15px rgba(27,73,101,0.2);
    }
    .metric-card h2 { font-size: 2.2rem; margin: 0; font-weight: 700; }
    .metric-card p { font-size: 0.85rem; margin: 5px 0 0 0; opacity: 0.85; }
    .alert-card {
        background: linear-gradient(135deg, #BF2C34 0%, #D64550 100%);
        padding: 20px; border-radius: 12px; color: white; text-align: center;
    }
    .alert-card h2 { font-size: 2.2rem; margin: 0; font-weight: 700; }
    .alert-card p { font-size: 0.85rem; margin: 5px 0 0 0; opacity: 0.85; }
    .success-card {
        background: linear-gradient(135deg, #2D6A4F 0%, #40916C 100%);
        padding: 20px; border-radius: 12px; color: white; text-align: center;
    }
    .success-card h2 { font-size: 2.2rem; margin: 0; font-weight: 700; }
    .success-card p { font-size: 0.85rem; margin: 5px 0 0 0; opacity: 0.85; }
    div[data-testid="stSidebar"] { background: #F0F4F8; }
</style>
""", unsafe_allow_html=True)

PALETTE = ["#264653", "#2A9D8F", "#E9C46A", "#F4A261", "#E76F51"]


@st.cache_data
def load_data():
    """Load the processed dataset."""
    paths = [
        Path("data/processed/harmonized_final.csv"),
        Path("../data/processed/harmonized_final.csv"),
    ]
    for p in paths:
        if p.exists():
            return pd.read_csv(p, parse_dates=["enrollment_date", "delivery_date"])
    st.error("❌ Dataset not found. Run the pipeline first: `python run_pipeline.py`")
    st.stop()


@st.cache_data
def load_model_results():
    """Load model results if available."""
    paths = [
        Path("outputs/models/model_results.json"),
        Path("../outputs/models/model_results.json"),
    ]
    for p in paths:
        if p.exists():
            with open(p) as f:
                return json.load(f)
    return None


def render_kpi_card(label, value, card_type="metric"):
    css_class = {"metric": "metric-card", "alert": "alert-card", "success": "success-card"}[card_type]
    st.markdown(f'<div class="{css_class}"><h2>{value}</h2><p>{label}</p></div>', unsafe_allow_html=True)


def main():
    df = load_data()
    model_results = load_model_results()

    # ── Sidebar ──
    st.sidebar.title("🏥 MNH Pipeline")
    st.sidebar.markdown("**Maternal & Newborn Health**\nData Harmonization Dashboard")
    st.sidebar.divider()

    page = st.sidebar.radio("Navigate", [
        "📊 Overview",
        "🔍 Data Quality",
        "📈 Site Comparison",
        "🧬 Risk Analysis",
        "🤖 Model Performance",
        "📋 Data Explorer",
    ])

    sites = st.sidebar.multiselect("Filter Sites", df["site"].unique(), default=df["site"].unique())
    df_f = df[df["site"].isin(sites)]

    if page == "📊 Overview":
        st.title("Maternal & Newborn Health Outcomes")
        st.caption("Multi-site harmonized data pipeline — real-time monitoring dashboard")

        c1, c2, c3, c4, c5 = st.columns(5)
        with c1: render_kpi_card("Total Enrolled", f"{len(df_f):,}")
        with c2: render_kpi_card("Active Sites", f"{df_f['site'].nunique()}")
        with c3: render_kpi_card("Preterm Rate", f"{df_f['preterm_birth'].mean()*100:.1f}%", "alert")
        with c4: render_kpi_card("LBW Rate", f"{df_f['low_birth_weight'].mean()*100:.1f}%", "alert")
        with c5: render_kpi_card("ANC 4+ Coverage", f"{(df_f['anc_visits']>=4).mean()*100:.1f}%", "success")

        st.divider()
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Monthly Enrollment Trend")
            df_f["month"] = df_f["delivery_date"].dt.to_period("M").astype(str)
            trend = df_f.groupby(["month", "site"]).size().reset_index(name="count")
            fig = px.bar(trend, x="month", y="count", color="site", color_discrete_sequence=PALETTE,
                         barmode="stack")
            fig.update_layout(xaxis_tickangle=-45, height=400, margin=dict(t=20))
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.subheader("Birthweight Distribution")
            fig = px.histogram(df_f, x="birthweight_g", color="site", nbins=50,
                               color_discrete_sequence=PALETTE, opacity=0.7, barmode="overlay")
            fig.add_vline(x=2500, line_dash="dash", line_color="red", annotation_text="LBW cutoff")
            fig.update_layout(height=400, margin=dict(t=20))
            st.plotly_chart(fig, use_container_width=True)

    elif page == "🔍 Data Quality":
        st.title("Data Quality Assessment")

        qpath = Path("data/processed/quality_summary.json")
        if not qpath.exists():
            qpath = Path("../data/processed/quality_summary.json")
        if qpath.exists():
            with open(qpath) as f:
                qs = json.load(f)
            c1, c2, c3 = st.columns(3)
            with c1: render_kpi_card("Issues Detected", f"{qs['total_issues']}", "alert")
            with c2: render_kpi_card("Affected Subjects", f"{qs['affected_subjects']}")
            with c3: render_kpi_card("Records Scanned", f"{qs['total_records']:,}")

            st.divider()
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("Issues by Type")
                if qs["by_type"]:
                    fig = px.pie(names=list(qs["by_type"].keys()), values=list(qs["by_type"].values()),
                                 color_discrete_sequence=PALETTE)
                    st.plotly_chart(fig, use_container_width=True)
            with col2:
                st.subheader("Completeness by Site")
                if qs["completeness_by_site"]:
                    sites_c = list(qs["completeness_by_site"].keys())
                    vals = list(qs["completeness_by_site"].values())
                    fig = px.bar(x=[s.replace("_", " ") for s in sites_c], y=vals,
                                 color=vals, color_continuous_scale="Greens")
                    fig.update_layout(yaxis_range=[95, 100.5])
                    st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Run the pipeline first to generate quality assessment data.")

    elif page == "📈 Site Comparison":
        st.title("Multi-Site Comparison")

        indicators = {
            "preterm_birth": "Preterm Birth (%)", "low_birth_weight": "Low Birth Weight (%)",
            "anemia": "Anemia (%)", "stillbirth": "Stillbirth (%)",
        }
        selected = st.selectbox("Select Indicator", list(indicators.keys()),
                                format_func=lambda x: indicators[x])

        rates = df_f.groupby("site")[selected].mean() * 100
        fig = px.bar(x=[s.replace("_", " ") for s in rates.index], y=rates.values,
                     color=rates.values, color_continuous_scale="Reds",
                     labels={"x": "Site", "y": indicators[selected]})
        fig.update_layout(height=450)
        st.plotly_chart(fig, use_container_width=True)

        st.divider()
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Gestational Age Distribution")
            fig = px.violin(df_f, x="site", y="gestational_age_weeks", color="site",
                            color_discrete_sequence=PALETTE, box=True)
            fig.add_hline(y=37, line_dash="dash", line_color="red")
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            st.subheader("BMI by Education Level")
            fig = px.box(df_f, x="education_level", y="bmi_prepregnancy", color="education_level",
                         color_discrete_sequence=PALETTE,
                         category_orders={"education_level": ["None", "Primary", "Secondary", "Tertiary"]})
            st.plotly_chart(fig, use_container_width=True)

    elif page == "🧬 Risk Analysis":
        st.title("Risk Factor Analysis")

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Risk Factor Correlation Heatmap")
            risk_cols = ["maternal_age", "bmi_prepregnancy", "hemoglobin_gdl", "anc_visits",
                         "anemia", "preeclampsia", "preterm_birth", "low_birth_weight", "birthweight_g"]
            corr = df_f[risk_cols].corr()
            fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r",
                            zmin=-1, zmax=1, aspect="auto")
            fig.update_layout(height=500)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.subheader("Outcome Rates by Education")
            edu_order = ["None", "Primary", "Secondary", "Tertiary"]
            edu_rates = df_f.groupby("education_level")[["preterm_birth", "low_birth_weight"]].mean() * 100
            edu_rates = edu_rates.reindex(edu_order)
            fig = go.Figure()
            fig.add_trace(go.Bar(name="Preterm", x=edu_order, y=edu_rates["preterm_birth"],
                                 marker_color=PALETTE[0]))
            fig.add_trace(go.Bar(name="LBW", x=edu_order, y=edu_rates["low_birth_weight"],
                                 marker_color=PALETTE[3]))
            fig.update_layout(barmode="group", height=500)
            st.plotly_chart(fig, use_container_width=True)

        st.divider()
        st.subheader("Birthweight vs Gestational Age — Scatter")
        fig = px.scatter(df_f.sample(min(2000, len(df_f))), x="gestational_age_weeks", y="birthweight_g",
                         color="site", opacity=0.5, color_discrete_sequence=PALETTE,
                         hover_data=["maternal_age", "anemia", "preeclampsia"])
        fig.add_hline(y=2500, line_dash="dash", line_color="red")
        fig.add_vline(x=37, line_dash="dash", line_color="orange")
        fig.update_layout(height=500)
        st.plotly_chart(fig, use_container_width=True)

    elif page == "🤖 Model Performance":
        st.title("Predictive Model Performance")
        st.caption("Pre-delivery risk factor models — honest evaluation with leave-one-site-out validation")

        if model_results:
            for outcome, res in model_results.items():
                st.subheader(f"📌 {res['label']}")
                st.markdown(f"**Prevalence:** {res['prevalence']:.1%} | **Best Model:** {res['best_model']}")

                cols = st.columns(len(res["models"]))
                for i, (mname, metrics) in enumerate(res["models"].items()):
                    with cols[i]:
                        is_best = mname == res["best_model"]
                        card = "success" if is_best else "metric"
                        render_kpi_card(
                            f"{'★ ' if is_best else ''}{mname}",
                            f"AUC: {metrics['cv_auc']:.3f}",
                            card
                        )
                        st.caption(f"CV Acc: {metrics['cv_accuracy']:.3f} | LOSO: {metrics['loso_auc']:.3f}")

                st.divider()

            # Show model comparison chart
            st.subheader("Model Comparison Across Outcomes")
            chart_data = []
            for outcome, res in model_results.items():
                for mname, metrics in res["models"].items():
                    chart_data.append({
                        "Outcome": res["label"], "Model": mname,
                        "CV AUC": metrics["cv_auc"], "LOSO AUC": metrics["loso_auc"],
                    })
            cdf = pd.DataFrame(chart_data)
            fig = px.bar(cdf, x="Outcome", y="CV AUC", color="Model", barmode="group",
                         color_discrete_sequence=PALETTE, text_auto=".3f")
            fig.update_layout(height=450)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Run the pipeline first to generate model results.")

        # Show saved plots
        for fname in ["model_low_birth_weight.png", "model_preterm_birth.png"]:
            for prefix in ["outputs/models/", "../outputs/models/"]:
                p = Path(prefix + fname)
                if p.exists():
                    st.image(str(p), use_container_width=True)

    elif page == "📋 Data Explorer":
        st.title("Data Explorer")

        st.subheader("Dataset Summary")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Total Records", f"{len(df_f):,}")
            st.metric("Sites", df_f["site"].nunique())
            st.metric("Date Range", f"{df_f['enrollment_date'].min():%Y-%m} to {df_f['enrollment_date'].max():%Y-%m}")
        with col2:
            st.metric("Columns", len(df_f.columns))
            st.metric("Missing Values", f"{df_f.isna().sum().sum():,}")
            st.metric("Mean Birthweight", f"{df_f['birthweight_g'].mean():.0f}g")

        st.divider()
        st.subheader("Browse Data")
        cols_to_show = st.multiselect("Select columns", df_f.columns.tolist(),
                                       default=["subject_id", "site", "maternal_age", "birthweight_g",
                                                 "gestational_age_weeks", "preterm_birth", "low_birth_weight"])
        st.dataframe(df_f[cols_to_show].head(100), use_container_width=True, height=400)

        st.divider()
        st.subheader("Descriptive Statistics")
        st.dataframe(df_f.describe().round(2), use_container_width=True)


if __name__ == "__main__":
    main()
