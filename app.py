"""
app.py — FinSight AI  |  Main Streamlit Application
A complete end-to-end AI-powered financial analysis dashboard.
"""

# ── Standard library ──────────────────────────────────────────────────────────
import warnings
warnings.filterwarnings("ignore")

# ── Third-party ───────────────────────────────────────────────────────────────
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

# ── Local modules ─────────────────────────────────────────────────────────────
from utils import (
    load_csv, load_sample_data, clean_data,
    monthly_totals, category_totals, detect_anomalies,
    generate_insights, to_csv_bytes,
    _find_col, DATE_ALIASES, AMOUNT_ALIASES, CATEGORY_ALIASES,
)
from model import run_pipeline

# ═══════════════════════════════════════════════════════════════════════════════
#  PAGE CONFIG & GLOBAL STYLE
# ═══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="FinSight AI",
    page_icon="💹",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS (dark-card aesthetic with gold accents) ────────────────────────
st.markdown("""
<style>
/* ── Google Fonts ── */
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display&family=DM+Sans:wght@300;400;500;600&display=swap');

/* ── Base ── */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}
.stApp {
    background: #0f1117;
    color: #e8e8e8;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: #161b27 !important;
    border-right: 1px solid #2a2f3e;
}
[data-testid="stSidebar"] .stRadio > label {
    color: #a0a8c0 !important;
    font-size: 0.85rem;
    letter-spacing: 0.04em;
    text-transform: uppercase;
}
[data-testid="stSidebar"] .stRadio div[role="radiogroup"] > label {
    background: transparent;
    border-radius: 8px;
    padding: 10px 14px;
    margin-bottom: 4px;
    transition: background 0.2s;
    color: #c8cedf !important;
    font-size: 0.95rem;
    text-transform: none;
    letter-spacing: 0;
}
[data-testid="stSidebar"] .stRadio div[role="radiogroup"] > label:hover {
    background: #1e2535;
}

/* ── Metric cards ── */
div[data-testid="metric-container"] {
    background: #1a1f2e;
    border: 1px solid #2a2f3e;
    border-radius: 12px;
    padding: 20px 24px !important;
}
div[data-testid="metric-container"] label {
    color: #8892aa !important;
    font-size: 0.75rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}
div[data-testid="metric-container"] [data-testid="stMetricValue"] {
    color: #f0c040 !important;
    font-family: 'DM Serif Display', serif;
    font-size: 1.8rem !important;
}

/* ── Headings ── */
h1, h2, h3 {
    font-family: 'DM Serif Display', serif !important;
    color: #f0f0f0 !important;
}
h1 { font-size: 2.4rem !important; }
h2 { font-size: 1.6rem !important; }

/* ── Section divider ── */
hr { border-color: #2a2f3e; }

/* ── Dataframe ── */
[data-testid="stDataFrame"] { border-radius: 10px; overflow: hidden; }

/* ── Buttons ── */
.stDownloadButton > button, .stButton > button {
    background: #f0c040 !important;
    color: #0f1117 !important;
    font-weight: 600 !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 10px 24px !important;
    transition: opacity 0.2s;
}
.stDownloadButton > button:hover, .stButton > button:hover {
    opacity: 0.85 !important;
}

/* ── Insight boxes ── */
.insight-box {
    background: #1a1f2e;
    border-left: 3px solid #f0c040;
    border-radius: 0 10px 10px 0;
    padding: 12px 18px;
    margin: 8px 0;
    font-size: 0.95rem;
    color: #d0d8f0;
}
.anomaly-box {
    background: #2a1a1f;
    border-left: 3px solid #e05555;
    border-radius: 0 10px 10px 0;
    padding: 12px 18px;
    margin: 8px 0;
    font-size: 0.9rem;
    color: #f0c0c0;
}

/* ── Page header banner ── */
.page-header {
    background: linear-gradient(135deg, #1a1f2e 0%, #0f1117 100%);
    border: 1px solid #2a2f3e;
    border-radius: 14px;
    padding: 28px 32px;
    margin-bottom: 28px;
}
.page-header h1 { margin: 0 !important; }
.page-header p  { color: #8892aa; margin: 6px 0 0; font-size: 0.95rem; }

/* ── Expanders ── */
.streamlit-expanderHeader {
    background: #1a1f2e !important;
    border-radius: 8px !important;
    color: #c8cedf !important;
}

/* ── Info / success / warning ── */
div[data-testid="stAlert"] {
    border-radius: 10px;
    border: none;
}
</style>
""", unsafe_allow_html=True)

# ── Matplotlib global theme ────────────────────────────────────────────────────
DARK_BG  = "#0f1117"
CARD_BG  = "#1a1f2e"
ACCENT   = "#f0c040"
ACCENT2  = "#5b8af5"
GRID_CLR = "#2a2f3e"
TEXT_CLR = "#c8cedf"

plt.rcParams.update({
    "figure.facecolor":  CARD_BG,
    "axes.facecolor":    CARD_BG,
    "axes.edgecolor":    GRID_CLR,
    "axes.labelcolor":   TEXT_CLR,
    "xtick.color":       TEXT_CLR,
    "ytick.color":       TEXT_CLR,
    "text.color":        TEXT_CLR,
    "grid.color":        GRID_CLR,
    "grid.linewidth":    0.6,
    "axes.grid":         True,
    "axes.titlecolor":   "#f0f0f0",
    "axes.titlesize":    13,
    "axes.titleweight":  "bold",
    "font.family":       "sans-serif",
})

# ═══════════════════════════════════════════════════════════════════════════════
#  SESSION STATE
# ═══════════════════════════════════════════════════════════════════════════════
if "df_raw"     not in st.session_state: st.session_state["df_raw"]     = None
if "df_clean"   not in st.session_state: st.session_state["df_clean"]   = None
if "clean_rpt"  not in st.session_state: st.session_state["clean_rpt"]  = None
if "ml_result"  not in st.session_state: st.session_state["ml_result"]  = None


# ═══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR — NAVIGATION
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style="padding: 16px 0 24px;">
        <div style="font-family:'DM Serif Display',serif;font-size:1.5rem;color:#f0c040;">
            💹 FinSight AI
        </div>
        <div style="color:#8892aa;font-size:0.8rem;margin-top:4px;">
            Financial Intelligence Platform
        </div>
    </div>
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigation",
        ["🏠  Home", "📂  Upload Data", "📊  Analysis", "🤖  Prediction"],
        label_visibility="collapsed",
    )
    page = page.split("  ")[-1]   # strip emoji prefix

    st.markdown("---")
    st.markdown("<div style='color:#8892aa;font-size:0.75rem;'>DATA STATUS</div>",
                unsafe_allow_html=True)

    if st.session_state["df_clean"] is not None:
        n = len(st.session_state["df_clean"])
        st.success(f"✅ Dataset loaded — {n} rows")
    else:
        st.info("No data loaded yet")

    st.markdown("---")
    if st.sidebar.button("🗑️  Clear Data"):
        for k in ["df_raw", "df_clean", "clean_rpt", "ml_result"]:
            st.session_state[k] = None
        st.rerun()


# ═══════════════════════════════════════════════════════════════════════════════
#  HELPER — figure wrapper
# ═══════════════════════════════════════════════════════════════════════════════
def new_fig(w=10, h=4):
    fig, ax = plt.subplots(figsize=(w, h))
    fig.patch.set_facecolor(CARD_BG)
    return fig, ax


# ═══════════════════════════════════════════════════════════════════════════════
#  PAGE: HOME
# ═══════════════════════════════════════════════════════════════════════════════
def page_home():
    st.markdown("""
    <div class="page-header">
        <h1>Welcome to FinSight AI 💹</h1>
        <p>Your intelligent financial analysis companion — upload data, visualise trends,
        detect anomalies, and forecast future expenses with machine learning.</p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("📂 Upload", "CSV / Manual", "Your Data")
    c2.metric("🧹 Clean", "Auto", "Missing & Dupes")
    c3.metric("📊 Analyse", "5 Chart Types", "Trends & More")
    c4.metric("🤖 Predict", "Linear Regression", "Future Spend")

    st.markdown("---")
    st.subheader("How It Works")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        **Step 1 — Upload Data**
        Navigate to *Upload Data* and either upload your own CSV file or use the built-in
        sample dataset to explore the platform immediately.

        **Step 2 — Automatic Cleaning**
        FinSight AI detects and fills missing values, removes duplicates, parses dates,
        and coerces numeric types automatically.

        **Step 3 — Visual Analysis**
        Explore your data through line charts (monthly trends), pie charts
        (expense distribution), bar charts (category breakdown), and anomaly tables.
        """)
    with col2:
        st.markdown("""
        **Step 4 — Machine Learning Forecast**
        A Linear Regression model is trained on your monthly aggregates and projects
        future spending up to 12 months ahead with confidence bounds.

        **Step 5 — Actionable Insights**
        FinSight surfaces savings suggestions, flags unusual transactions, and highlights
        which categories are consuming the most of your budget.

        **Step 6 — Download**
        Export the cleaned dataset as a CSV at any time for use in other tools.
        """)

    st.markdown("---")
    st.info("👈  Use the sidebar to navigate between sections.")


# ═══════════════════════════════════════════════════════════════════════════════
#  PAGE: UPLOAD DATA
# ═══════════════════════════════════════════════════════════════════════════════
def page_upload():
    st.markdown("""
    <div class="page-header">
        <h1>Upload Data 📂</h1>
        <p>Upload a CSV file or use our sample dataset to get started instantly.</p>
    </div>
    """, unsafe_allow_html=True)

    # ── Tabs: File Upload / Sample Data / Manual Entry ─────────────────────
    tab_file, tab_sample, tab_manual = st.tabs(
        ["📁 Upload CSV", "🗂 Sample Dataset", "✏️ Manual Entry"]
    )

    # ── Tab 1: CSV Upload ──────────────────────────────────────────────────
    with tab_file:
        st.markdown("Upload a CSV with columns such as `date`, `category`, `amount`, `income`.")
        uploaded = st.file_uploader("Choose a CSV file", type=["csv"])
        if uploaded:
            raw = load_csv(uploaded)
            clean, report = clean_data(raw)
            st.session_state["df_raw"]    = raw
            st.session_state["df_clean"]  = clean
            st.session_state["clean_rpt"] = report
            st.session_state["ml_result"] = None   # reset model
            st.success("✅ File loaded and cleaned!")
            _show_load_summary(raw, clean, report)

    # ── Tab 2: Sample Data ─────────────────────────────────────────────────
    with tab_sample:
        st.markdown("Click the button below to load a pre-built 12-month financial dataset.")
        if st.button("Load Sample Dataset"):
            raw = load_sample_data()
            clean, report = clean_data(raw)
            st.session_state["df_raw"]    = raw
            st.session_state["df_clean"]  = clean
            st.session_state["clean_rpt"] = report
            st.session_state["ml_result"] = None
            st.success("✅ Sample dataset loaded!")
            _show_load_summary(raw, clean, report)

        if st.session_state["df_clean"] is not None:
            _show_load_summary(
                st.session_state["df_raw"],
                st.session_state["df_clean"],
                st.session_state["clean_rpt"],
            )

    # ── Tab 3: Manual Entry ────────────────────────────────────────────────
    with tab_manual:
        st.markdown("Add individual transactions manually.")
        with st.form("manual_form"):
            col1, col2 = st.columns(2)
            m_date  = col1.date_input("Date")
            m_cat   = col2.selectbox("Category",
                          ["Housing","Food","Transport","Entertainment",
                           "Healthcare","Utilities","Shopping","Savings","Other"])
            col3, col4 = st.columns(2)
            m_amt   = col3.number_input("Amount (₹)", min_value=0.0, step=100.0)
            m_inc   = col4.number_input("Income (₹)", min_value=0.0, step=500.0)
            submitted = st.form_submit_button("➕ Add Transaction")

        if submitted:
            new_row = pd.DataFrame([{
                "date": str(m_date), "category": m_cat,
                "amount": m_amt, "income": m_inc,
            }])
            if st.session_state["df_clean"] is not None:
                combined = pd.concat([st.session_state["df_clean"], new_row],
                                     ignore_index=True)
            else:
                combined = new_row

            clean, report = clean_data(combined)
            st.session_state["df_clean"]  = clean
            st.session_state["clean_rpt"] = report
            st.session_state["ml_result"] = None
            st.success(f"✅ Transaction added. Dataset now has {len(clean)} rows.")

        if st.session_state["df_clean"] is not None:
            st.dataframe(st.session_state["df_clean"].tail(10),
                         use_container_width=True)


def _show_load_summary(raw, clean, report):
    """Show a quick summary after loading a dataset."""
    st.markdown("---")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows (raw)",    report.get("rows_before", len(raw)))
    c2.metric("Rows (clean)",  report.get("rows_after",  len(clean)))
    c3.metric("Missing filled",report.get("missing_filled", 0))
    c4.metric("Dupes removed", report.get("duplicates_removed", 0))

    with st.expander("🔍 Preview Dataset (first 20 rows)"):
        st.dataframe(clean.head(20), use_container_width=True)

    with st.expander("📋 Column Info"):
        info = pd.DataFrame({
            "dtype":    clean.dtypes.astype(str),
            "non-null": clean.notnull().sum(),
            "unique":   clean.nunique(),
        })
        st.dataframe(info, use_container_width=True)

    st.download_button(
        "⬇️  Download Cleaned CSV",
        data=to_csv_bytes(clean),
        file_name="finsight_clean.csv",
        mime="text/csv",
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  PAGE: ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════
def page_analysis():
    st.markdown("""
    <div class="page-header">
        <h1>Analysis 📊</h1>
        <p>Explore your financial data through interactive visualizations and AI insights.</p>
    </div>
    """, unsafe_allow_html=True)

    df = st.session_state["df_clean"]
    if df is None:
        st.warning("⚠️ No data loaded. Please visit **Upload Data** first.")
        return

    # ── KPI Strip ──────────────────────────────────────────────────────────
    amt_col = _find_col(df, AMOUNT_ALIASES)
    cat_col = _find_col(df, CATEGORY_ALIASES)
    if amt_col:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Spend",   f"₹{df[amt_col].sum():,.0f}")
        c2.metric("Avg / Entry",   f"₹{df[amt_col].mean():,.0f}")
        c3.metric("Max Entry",     f"₹{df[amt_col].max():,.0f}")
        c4.metric("Transactions",  f"{len(df):,}")
    st.markdown("---")

    # ── Chart 1: Monthly Trend ────────────────────────────────────────────
    st.subheader("📈 Monthly Spend Trend")
    monthly = monthly_totals(df)
    if not monthly.empty:
        fig, ax = new_fig(11, 4)
        ax.plot(monthly["Month"], monthly["Total"], color=ACCENT,
                linewidth=2.5, marker="o", markersize=6, zorder=3)
        ax.fill_between(monthly["Month"], monthly["Total"],
                        alpha=0.15, color=ACCENT)
        ax.set_xlabel("Month"); ax.set_ylabel("Total Spend (₹)")
        ax.set_title("Total Monthly Expenditure")
        plt.xticks(rotation=45, ha="right", fontsize=8)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(
            lambda x, _: f"₹{x/1000:.0f}K"))
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.info("Date column not detected — trend chart unavailable.")

    # ── Charts 2 & 3: Pie + Bar side-by-side ─────────────────────────────
    cat_agg = category_totals(df)
    if not cat_agg.empty:
        col_pie, col_bar = st.columns(2)

        with col_pie:
            st.subheader("🥧 Expense Distribution")
            fig, ax = new_fig(6, 5)
            palette = [ACCENT, ACCENT2, "#e05555", "#55c8a0",
                       "#c055e0", "#55a0e0", "#e08055", "#a0e055"]
            wedges, texts, autotexts = ax.pie(
                cat_agg["Total"], labels=None,
                autopct="%1.1f%%", startangle=140,
                colors=palette[:len(cat_agg)],
                pctdistance=0.82,
                wedgeprops=dict(linewidth=1.5, edgecolor=CARD_BG),
            )
            for at in autotexts:
                at.set_color("#0f1117"); at.set_fontsize(8)
            ax.legend(cat_agg["Category"], loc="lower center",
                      bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=7,
                      framealpha=0, labelcolor=TEXT_CLR)
            ax.set_title("Spend by Category")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        with col_bar:
            st.subheader("📊 Category Bar Chart")
            fig, ax = new_fig(6, 5)
            colors = [ACCENT if i == 0 else ACCENT2
                      for i in range(len(cat_agg))]
            bars = ax.barh(cat_agg["Category"], cat_agg["Total"],
                           color=colors, edgecolor="none", height=0.6)
            ax.xaxis.set_major_formatter(mticker.FuncFormatter(
                lambda x, _: f"₹{x/1000:.0f}K"))
            ax.set_xlabel("Total Spend (₹)")
            ax.set_title("Category-wise Spend")
            ax.invert_yaxis()
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    # ── Chart 4: Heatmap (month × category) ──────────────────────────────
    date_col = _find_col(df, DATE_ALIASES)
    if date_col and cat_col and amt_col:
        st.subheader("🔥 Monthly × Category Heatmap")
        tmp = df.copy()
        tmp["_month"] = pd.to_datetime(tmp[date_col], errors="coerce").dt.to_period("M").astype(str)
        pivot = tmp.pivot_table(values=amt_col, index="_month",
                                columns=cat_col, aggfunc="sum", fill_value=0)
        if not pivot.empty:
            fig, ax = new_fig(11, max(3, len(pivot) * 0.45))
            sns.heatmap(pivot, ax=ax, cmap="YlOrBr", linewidths=0.4,
                        linecolor=CARD_BG, annot=len(pivot) <= 15,
                        fmt=".0f", cbar_kws={"shrink": 0.7})
            ax.set_title("Spend Heatmap (Month × Category)")
            ax.set_xlabel(""); ax.set_ylabel("")
            plt.xticks(rotation=30, ha="right", fontsize=8)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    # ── Anomaly Detection ─────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("🚨 Anomaly Detection")
    z_thresh = st.slider("Z-score threshold", 1.5, 4.0, 2.5, 0.1)
    anomalies = detect_anomalies(df, z_thresh)
    if anomalies.empty:
        st.success(f"✅ No anomalies detected at Z ≥ {z_thresh}")
    else:
        st.error(f"⚠️ {len(anomalies)} anomalous transaction(s) found:")
        st.dataframe(anomalies, use_container_width=True)

    # ── AI Insights ────────────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("💡 AI Insights & Savings Suggestions")
    insights = generate_insights(df)
    for ins in insights:
        st.markdown(f'<div class="insight-box">{ins}</div>', unsafe_allow_html=True)

    # ── Download ───────────────────────────────────────────────────────────
    st.markdown("---")
    st.download_button(
        "⬇️  Download Cleaned Data",
        data=to_csv_bytes(df),
        file_name="finsight_clean.csv",
        mime="text/csv",
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  PAGE: PREDICTION
# ═══════════════════════════════════════════════════════════════════════════════
def page_prediction():
    st.markdown("""
    <div class="page-header">
        <h1>Expense Prediction 🤖</h1>
        <p>Linear Regression model trained on your monthly expense data to forecast future spending.</p>
    </div>
    """, unsafe_allow_html=True)

    df = st.session_state["df_clean"]
    if df is None:
        st.warning("⚠️ No data loaded. Please visit **Upload Data** first.")
        return

    # ── Train / Re-train ──────────────────────────────────────────────────
    n_months = st.slider("Months to forecast ahead", 1, 12, 6)

    if st.button("🚀 Train Model & Forecast"):
        with st.spinner("Training Linear Regression model …"):
            result = run_pipeline(df, n_months=n_months)
        if result is None:
            st.error("Not enough monthly data points to train the model. "
                     "Ensure your dataset has at least 4 distinct months.")
            return
        st.session_state["ml_result"] = result
        st.success("✅ Model trained successfully!")

    result = st.session_state["ml_result"]
    if result is None:
        st.info("Click **Train Model & Forecast** to run the ML pipeline.")
        return

    # ── Model Metrics ──────────────────────────────────────────────────────
    st.subheader("📐 Model Metrics")
    c1, c2, c3 = st.columns(3)
    c1.metric("MAE  (Mean Absolute Error)", f"₹{result['mae']:,.0f}" if not np.isnan(result['mae']) else "N/A")
    c2.metric("RMSE", f"₹{result['rmse']:,.0f}" if not np.isnan(result['rmse']) else "N/A")
    c3.metric("R² Score", f"{result['r2']:.3f}" if not np.isnan(result['r2']) else "N/A")

    st.markdown("---")

    # ── Actual vs Predicted ────────────────────────────────────────────────
    st.subheader("📈 Actual vs Predicted (Training Set)")
    monthly = result["monthly"]
    split   = result["split_idx"]

    fig, ax = new_fig(11, 4)
    x_all   = monthly["Month_Num"].values

    # Train section
    ax.plot(x_all[:split], result["y_train"], color=TEXT_CLR,
            linewidth=2, label="Actual (train)", marker="o", markersize=4)
    ax.plot(x_all[:split], result["y_train_pred"], color=ACCENT,
            linewidth=2, linestyle="--", label="Predicted (train)")

    # Test section
    if len(result["y_test"]) > 0:
        x_test = x_all[split:]
        ax.plot(x_test, result["y_test"], color=TEXT_CLR,
                linewidth=2, marker="s", markersize=5, label="Actual (test)")
        ax.plot(x_test, result["y_test_pred"], color=ACCENT2,
                linewidth=2, linestyle="--", label="Predicted (test)")
        ax.axvline(x_all[split - 1], color="#e05555",
                   linewidth=1.2, linestyle=":", label="Train/Test split")

    ax.yaxis.set_major_formatter(mticker.FuncFormatter(
        lambda x, _: f"₹{x/1000:.0f}K"))
    ax.set_xlabel("Month Index"); ax.set_ylabel("Monthly Spend (₹)")
    ax.set_title("Actual vs Predicted Monthly Spend")
    ax.legend(fontsize=8, framealpha=0.15)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # ── Future Forecast ────────────────────────────────────────────────────
    st.subheader(f"🔮 {n_months}-Month Forecast")
    future = result["future"]

    fig, ax = new_fig(11, 4)
    hist_x = list(range(1, len(monthly) + 1))
    ax.plot(hist_x, monthly["Total"].values, color=TEXT_CLR,
            linewidth=2, marker="o", markersize=4, label="Historical Spend")

    fut_x = list(range(len(monthly) + 1, len(monthly) + len(future) + 1))
    ax.plot(fut_x, future["Predicted_Spend"].values, color=ACCENT,
            linewidth=2.5, marker="D", markersize=6, linestyle="--",
            label="Forecasted Spend")
    ax.fill_between(fut_x, future["Predicted_Spend"] * 0.9,
                    future["Predicted_Spend"] * 1.1,
                    alpha=0.15, color=ACCENT, label="±10% band")

    ax.axvline(len(monthly), color="#e05555",
               linewidth=1.2, linestyle=":", label="Forecast start")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(
        lambda x, _: f"₹{x/1000:.0f}K"))
    ax.set_xlabel("Month Index"); ax.set_ylabel("Spend (₹)")
    ax.set_title(f"Expense Forecast — Next {n_months} Months")
    ax.legend(fontsize=8, framealpha=0.15)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # ── Forecast Table ─────────────────────────────────────────────────────
    st.subheader("📋 Forecast Table")
    future_display = future.copy()
    future_display["Predicted_Spend"] = future_display["Predicted_Spend"].apply(
        lambda x: f"₹{x:,.0f}")
    st.dataframe(future_display.rename(columns={
        "Period": "Month", "Predicted_Spend": "Predicted Expense"
    }), use_container_width=True)

    # Quick insight on trend
    preds = result["future"]["Predicted_Spend"].values
    trend_pct = (preds[-1] - preds[0]) / preds[0] * 100 if preds[0] != 0 else 0
    if trend_pct > 5:
        st.warning(f"📈 Forecasted spend is trending **up {trend_pct:.1f}%** over the next "
                   f"{n_months} months — consider reviewing discretionary expenses.")
    elif trend_pct < -5:
        st.success(f"📉 Forecasted spend is trending **down {abs(trend_pct):.1f}%** — "
                   "your cost-cutting efforts appear to be working!")
    else:
        st.info("📊 Forecasted spend is **relatively stable** over the forecast horizon.")

    # Download forecast
    st.download_button(
        "⬇️  Download Forecast CSV",
        data=to_csv_bytes(result["future"]),
        file_name="finsight_forecast.csv",
        mime="text/csv",
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  ROUTER
# ═══════════════════════════════════════════════════════════════════════════════
if   page == "Home":        page_home()
elif page == "Upload Data": page_upload()
elif page == "Analysis":    page_analysis()
elif page == "Prediction":  page_prediction()
