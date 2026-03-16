"""
Automated Data Scientist — Streamlit Dashboard
================================================
A professional multi-page AutoML dashboard that wraps the existing
``run_pipeline()`` back-end.  Users can upload a CSV, explore it,
pick a target column, run automated ML, compare models, inspect the
best model, and download the trained artefact.

Launch:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
import io
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                       # headless backend for Streamlit
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

# ---------------------------------------------------------------------------
# Ensure project root is on sys.path so ``src.*`` imports resolve correctly
# when Streamlit is launched from any directory.
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.data_loader import load_dataset
from src.data.data_profiler import detect_feature_types, detect_problem_type, profile_data
from src.data.data_cleaner import clean_data
from src.features.feature_engineer import prepare_features, split_data
from src.models.model_trainer import train_models
from src.models.model_evaluator import evaluate_models
from src.models.model_selector import select_best_model
from src.models.model_saver import save_model
from src.utils.helper_functions import create_directory
from src.utils.leaderboard import update_leaderboard
from src.utils.evaluation_report import write_evaluation_report

from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import LabelEncoder

# ---------------------------------------------------------------------------
# Page config — MUST be the first Streamlit command
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Automated Data Scientist",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Ensure artefact directories exist
# ---------------------------------------------------------------------------
MODELS_DIR = create_directory(PROJECT_ROOT / "models")
REPORTS_DIR = create_directory(PROJECT_ROOT / "reports")
PLOTS_DIR = create_directory(PROJECT_ROOT / "reports" / "plots")
RAW_DIR = create_directory(PROJECT_ROOT / "data" / "raw")

# ===================== THEME / CSS ==========================================

def inject_css(dark: bool) -> None:
    """Inject custom CSS that adapts to dark / light mode."""
    if dark:
        bg           = "#0e1117"
        card_bg      = "#1a1c23"
        text         = "#e6edf3"
        muted        = "#8b949e"
        accent       = "#7c3aed"
        accent2      = "#a78bfa"
        border       = "#30363d"
        metric_bg    = "linear-gradient(135deg, #1e1b4b 0%, #312e81 100%)"
        hero_bg      = "linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%)"
        sidebar_bg   = "#161b22"
        btn_bg       = "linear-gradient(135deg, #7c3aed 0%, #6d28d9 100%)"
        btn_text     = "#ffffff"
        chart_style  = "dark_background"
    else:
        bg           = "#f8f9fc"
        card_bg      = "#ffffff"
        text         = "#1e293b"
        muted        = "#64748b"
        accent       = "#6d28d9"
        accent2      = "#8b5cf6"
        border       = "#e2e8f0"
        metric_bg    = "linear-gradient(135deg, #ede9fe 0%, #ddd6fe 100%)"
        hero_bg      = "linear-gradient(135deg, #f5f3ff 0%, #ede9fe 50%, #e0e7ff 100%)"
        sidebar_bg   = "#f1f5f9"
        btn_bg       = "linear-gradient(135deg, #7c3aed 0%, #6d28d9 100%)"
        btn_text     = "#ffffff"
        chart_style  = "seaborn-v0_8-whitegrid"

    st.session_state["_chart_style"] = chart_style

    css = f"""
    <style>
    /* --- Import Google Font --- */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    /* --- Global --- */
    html, body, .stApp {{
        font-family: 'Inter', sans-serif;
        background-color: {bg};
        color: {text};
    }}

    /* --- Sidebar --- */
    section[data-testid="stSidebar"] {{
        background-color: {sidebar_bg};
        border-right: 1px solid {border};
    }}
    section[data-testid="stSidebar"] .stRadio label {{
        font-weight: 500;
    }}

    /* --- Cards --- */
    .card {{
        background: {card_bg};
        border: 1px solid {border};
        border-radius: 16px;
        padding: 1.5rem;
        margin-bottom: 1rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.08);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }}
    .card:hover {{
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(124,58,237,0.12);
    }}

    /* --- Hero banner --- */
    .hero {{
        background: {hero_bg};
        border-radius: 20px;
        padding: 3rem 2.5rem;
        margin-bottom: 2rem;
        text-align: center;
    }}
    .hero h1 {{
        font-size: 2.6rem;
        font-weight: 800;
        background: linear-gradient(135deg, {accent} 0%, {accent2} 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }}
    .hero p {{
        color: {muted};
        font-size: 1.15rem;
        max-width: 680px;
        margin: 0 auto;
    }}

    /* --- Section title --- */
    .section-title {{
        font-size: 1.35rem;
        font-weight: 700;
        color: {accent};
        margin: 1.5rem 0 0.75rem 0;
        letter-spacing: -0.02em;
    }}

    /* --- Metric cards --- */
    .metric-card {{
        background: {metric_bg};
        border-radius: 14px;
        padding: 1.2rem 1.4rem;
        text-align: center;
    }}
    .metric-card .value {{
        font-size: 2rem;
        font-weight: 800;
        color: {accent};
    }}
    .metric-card .label {{
        font-size: 0.85rem;
        color: {muted};
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin-top: 0.25rem;
    }}

    /* --- Workflow step --- */
    .wf-step {{
        text-align: center;
        padding: 1rem 0.5rem;
    }}
    .wf-icon {{
        font-size: 2.2rem;
        margin-bottom: 0.3rem;
    }}
    .wf-label {{
        font-weight: 600;
        font-size: 0.85rem;
        color: {text};
    }}
    .wf-arrow {{
        font-size: 1.6rem;
        color: {accent2};
        line-height: 5rem;
    }}

    /* --- Divider --- */
    .divider {{
        border: none;
        border-top: 1px solid {border};
        margin: 1.5rem 0;
    }}

    /* --- Feature pills --- */
    .pill {{
        display: inline-block;
        background: {metric_bg};
        border-radius: 20px;
        padding: 0.3rem 0.85rem;
        margin: 0.2rem;
        font-size: 0.82rem;
        font-weight: 500;
        color: {accent};
        border: 1px solid {border};
    }}

    /* --- Hide Streamlit default top padding --- */
    .block-container {{
        padding-top: 2rem;
    }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


# ===================== HELPERS ==============================================

def _chart_ctx():
    """Return a Matplotlib style context matching the active theme."""
    style = st.session_state.get("_chart_style", "dark_background")
    try:
        return plt.style.context(style)
    except Exception:
        return plt.style.context("dark_background")


def metric_card(label: str, value: str) -> str:
    return f"""
    <div class="metric-card">
        <div class="value">{value}</div>
        <div class="label">{label}</div>
    </div>"""


def pill_list(items: list[str]) -> str:
    return " ".join(f'<span class="pill">{i}</span>' for i in items)


# ===================== PAGES ================================================

# ---- Page 1: Home ---------------------------------------------------------

def page_home():
    st.markdown(
        """<div class="hero">
        <h1>🧠 Automated Data Scientist</h1>
        <p>Upload your dataset, sit back, and let the machine figure out
        the best model for you — no code required.</p>
        </div>""",
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-title">How It Works</div>', unsafe_allow_html=True)

    steps = [
        ("📤", "Upload Dataset"),
        ("🔍", "Explore Data"),
        ("🎯", "Select Target"),
        ("⚙️", "Run AutoML"),
        ("🏆", "View Leaderboard"),
        ("📊", "Inspect Best Model"),
        ("💾", "Download Model"),
    ]

    cols = st.columns(len(steps) * 2 - 1)
    for idx, (icon, label) in enumerate(steps):
        col_idx = idx * 2
        with cols[col_idx]:
            st.markdown(
                f'<div class="wf-step"><div class="wf-icon">{icon}</div>'
                f'<div class="wf-label">{label}</div></div>',
                unsafe_allow_html=True,
            )
        if idx < len(steps) - 1:
            with cols[col_idx + 1]:
                st.markdown('<div class="wf-arrow">→</div>', unsafe_allow_html=True)

    st.markdown('<hr class="divider">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">✨ Key Features</div>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    features = [
        ("🔄", "Auto Preprocessing", "Missing values, encoding, and scaling handled automatically."),
        ("🤖", "Multi-Model Training", "Trains Logistic / Linear, Random Forest, and XGBoost in one click."),
        ("🏅", "Smart Selection", "Automatically picks the best model based on the right metric."),
        ("📥", "One-Click Download", "Download the production-ready .joblib model instantly."),
    ]
    for col, (ic, title, desc) in zip([c1, c2, c3, c4], features):
        with col:
            st.markdown(
                f'<div class="card"><div style="font-size:2rem;margin-bottom:0.4rem">{ic}</div>'
                f'<strong>{title}</strong><br><span style="font-size:0.88rem">{desc}</span></div>',
                unsafe_allow_html=True,
            )


# ---- Page 2: Upload & Explore ---------------------------------------------

def page_upload():
    st.markdown('<div class="section-title">📂 Upload & Explore Your Dataset</div>', unsafe_allow_html=True)

    uploaded = st.file_uploader("Upload a CSV file", type=["csv"], key="csv_uploader")

    if uploaded is not None:
        df = pd.read_csv(uploaded)
        # Persist to disk so the pipeline can find it
        save_path = RAW_DIR / "uploaded_dataset.csv"
        df.to_csv(save_path, index=False)
        st.session_state["dataset_path"] = save_path
        st.session_state["uploaded_df"] = df
        st.session_state["dataset_name"] = uploaded.name.rsplit(".", 1)[0]

    df: pd.DataFrame | None = st.session_state.get("uploaded_df")
    if df is None:
        st.info("⬆️ Upload a CSV file to get started.")
        return

    # --- preview ---
    st.markdown('<div class="section-title">🔎 Preview</div>', unsafe_allow_html=True)
    st.dataframe(df.head(20), use_container_width=True)

    # --- summary metrics ---
    c1, c2, c3 = st.columns(3)
    c1.markdown(metric_card("Rows", f"{df.shape[0]:,}"), unsafe_allow_html=True)
    c2.markdown(metric_card("Columns", f"{df.shape[1]:,}"), unsafe_allow_html=True)
    c3.markdown(metric_card("Missing Cells", f"{int(df.isnull().sum().sum()):,}"), unsafe_allow_html=True)

    # --- data types ---
    with st.expander("📋 Column Data Types"):
        st.dataframe(df.dtypes.rename("dtype").to_frame(), use_container_width=True)

    # --- missing values bar chart ---
    missing = df.isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    if not missing.empty:
        st.markdown('<div class="section-title">⚠️ Missing Values</div>', unsafe_allow_html=True)
        with _chart_ctx():
            fig, ax = plt.subplots(figsize=(10, max(3, 0.35 * len(missing) + 1)))
            sns.barplot(x=missing.values, y=missing.index, ax=ax, palette="rocket_r")
            ax.set_xlabel("Count")
            ax.set_title("Missing Values per Column")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
    else:
        st.success("✅ No missing values detected!")

    # --- correlation heatmap ---
    num_cols = df.select_dtypes(include="number")
    if num_cols.shape[1] >= 2:
        st.markdown('<div class="section-title">🔗 Correlation Heatmap</div>', unsafe_allow_html=True)
        with _chart_ctx():
            fig, ax = plt.subplots(figsize=(min(14, num_cols.shape[1] + 2),
                                            min(12, num_cols.shape[1] + 1)))
            sns.heatmap(
                num_cols.corr(),
                annot=num_cols.shape[1] <= 15,
                fmt=".2f",
                cmap="mako",
                linewidths=0.4,
                ax=ax,
            )
            ax.set_title("Feature Correlation Matrix")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    # --- descriptive statistics ---
    with st.expander("📊 Descriptive Statistics"):
        st.dataframe(df.describe(include="all").T, use_container_width=True)


# ---- Page 3: Feature Analysis ---------------------------------------------

def page_features():
    st.markdown('<div class="section-title">🔬 Feature Analysis</div>', unsafe_allow_html=True)

    df: pd.DataFrame | None = st.session_state.get("uploaded_df")
    if df is None:
        st.warning("Please upload a dataset first (go to **Dataset Upload**).")
        return

    numerical, categorical = detect_feature_types(df)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f'<div class="card"><strong>Numerical Features ({len(numerical)})</strong><br>'
                     f'{pill_list(numerical) if numerical else "<em>None detected</em>"}</div>',
                     unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="card"><strong>Categorical Features ({len(categorical)})</strong><br>'
                     f'{pill_list(categorical) if categorical else "<em>None detected</em>"}</div>',
                     unsafe_allow_html=True)

    # --- target column selector ---
    st.markdown('<hr class="divider">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">🎯 Select Target Column</div>', unsafe_allow_html=True)
    target = st.selectbox("Choose the target column for prediction", df.columns.tolist(), key="target_select")
    st.session_state["target_column"] = target

    problem = detect_problem_type(df, target)
    st.info(f"Detected problem type: **{problem.capitalize()}**")

    # --- distribution histograms ---
    st.markdown('<hr class="divider">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">📈 Numerical Feature Distributions</div>', unsafe_allow_html=True)

    num_to_plot = [c for c in numerical if c != target]
    if not num_to_plot:
        st.info("No numerical features to plot.")
        return

    # Show up to 12 features in a 3-column grid
    display_cols = num_to_plot[:12]
    for row_start in range(0, len(display_cols), 3):
        cols = st.columns(3)
        for j, col in enumerate(cols):
            idx = row_start + j
            if idx >= len(display_cols):
                break
            feat = display_cols[idx]
            with col:
                with _chart_ctx():
                    fig, ax = plt.subplots(figsize=(4, 3))
                    sns.histplot(df[feat].dropna(), kde=True, ax=ax, color="#7c3aed")
                    ax.set_title(feat, fontsize=10)
                    ax.tick_params(labelsize=8)
                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)


# ---- Page 4: Pipeline Execution -------------------------------------------

def page_pipeline():
    st.markdown('<div class="section-title">⚙️ AutoML Pipeline Execution</div>', unsafe_allow_html=True)

    df: pd.DataFrame | None = st.session_state.get("uploaded_df")
    dataset_path: Path | None = st.session_state.get("dataset_path")
    target_column: str | None = st.session_state.get("target_column")

    if df is None or dataset_path is None:
        st.warning("Please upload a dataset first (go to **Dataset Upload**).")
        return
    if target_column is None:
        st.warning("Please select a target column first (go to **Feature Analysis**).")
        return

    st.markdown(
        f'<div class="card">'
        f'<strong>Dataset:</strong> {st.session_state.get("dataset_name", "uploaded_dataset")}<br>'
        f'<strong>Target Column:</strong> {target_column}<br>'
        f'<strong>Shape:</strong> {df.shape[0]:,} rows × {df.shape[1]} columns'
        f'</div>',
        unsafe_allow_html=True,
    )

    if st.button("🚀 Run Automated Machine Learning Pipeline", type="primary", use_container_width=True):
        dataset_name = st.session_state.get("dataset_name", "uploaded_dataset")

        with st.status("Running AutoML Pipeline …", expanded=True) as status:
            # Step 1 — Load
            st.write("📥 Loading dataset …")
            df_loaded = load_dataset(dataset_path)

            # Step 2 — Profile
            st.write("📊 Profiling dataset …")
            profile = profile_data(df_loaded)

            # Step 3 — Feature types & problem type
            st.write("🔍 Detecting features & problem type …")
            numerical, categorical = detect_feature_types(df_loaded)
            problem_type = detect_problem_type(df_loaded, target_column)
            st.session_state["problem_type"] = problem_type

            # Step 4 — Clean
            st.write("🧹 Cleaning data …")
            df_clean = clean_data(df_loaded)
            st.session_state["df_clean"] = df_clean

            # Step 5 — Feature engineering
            st.write("🛠️ Engineering features …")
            X_processed, y, _scaler = prepare_features(df_clean, target_column=target_column)
            st.session_state["feature_names"] = X_processed.columns.tolist()

            # Store processed dataset (features + target) for download
            df_processed = X_processed.copy()
            df_processed[target_column] = y.values if hasattr(y, 'values') else y
            st.session_state["df_processed"] = df_processed

            if problem_type == "classification":
                le = LabelEncoder()
                y = le.fit_transform(y)

            X_train, X_test, y_train, y_test = split_data(X_processed, y)

            # Step 6 — Train
            st.write("🤖 Training models …")
            trained_models = train_models(X_train, y_train, problem_type=problem_type)

            # Step 7 — Evaluate
            st.write("📏 Evaluating models …")
            scores = evaluate_models(trained_models, X_test, y_test, problem_type=problem_type)
            st.session_state["scores"] = scores

            # Step 8 — Select best
            st.write("🏆 Selecting best model …")
            best_name, best_model, best_score = select_best_model(scores, trained_models, problem_type=problem_type)
            st.session_state["best_model_name"] = best_name
            st.session_state["best_model"] = best_model
            st.session_state["best_score"] = best_score

            # Step 9 — Save artefacts
            st.write("💾 Saving model & reports …")
            model_file = f"{dataset_name}_{best_name}.joblib"
            save_model(best_model, MODELS_DIR / model_file)
            st.session_state["model_path"] = MODELS_DIR / model_file
            update_leaderboard(dataset_name, scores)
            write_evaluation_report(dataset_name, scores, best_name, best_score)

            # Confusion matrix data (classification only)
            if problem_type == "classification":
                y_pred = best_model.predict(X_test)
                st.session_state["y_test"] = y_test
                st.session_state["y_pred"] = y_pred

            # Store X_test for feature-importance later
            st.session_state["X_test"] = X_test
            st.session_state["trained_models"] = trained_models

            status.update(label="✅ Pipeline finished!", state="complete", expanded=False)

        st.balloons()
        st.success(f"Best model: **{best_name}** — Score: **{best_score:.4f}**")


# ---- Page 5: Model Leaderboard --------------------------------------------

def page_leaderboard():
    st.markdown('<div class="section-title">🏅 Model Leaderboard</div>', unsafe_allow_html=True)

    scores: dict | None = st.session_state.get("scores")
    if scores is None:
        st.warning("Run the pipeline first (go to **Pipeline Execution**).")
        return

    # Build a DataFrame from the scores dict
    df_scores = pd.DataFrame.from_dict(scores, orient="index")
    df_scores.index.name = "Model"
    df_scores = df_scores.reset_index()

    # Determine primary metric
    problem_type = st.session_state.get("problem_type", "classification")
    primary_metric = "accuracy" if problem_type == "classification" else "r2"
    df_scores = df_scores.sort_values(primary_metric, ascending=False)

    # Display table
    st.dataframe(
        df_scores.style.format({c: "{:.4f}" for c in df_scores.columns if c != "Model"})
                       .highlight_max(subset=[primary_metric], color="#7c3aed40"),
        use_container_width=True,
        hide_index=True,
    )

    # Bar chart
    st.markdown('<div class="section-title">📊 Model Comparison</div>', unsafe_allow_html=True)
    with _chart_ctx():
        fig, ax = plt.subplots(figsize=(10, max(3.5, 0.5 * len(df_scores) + 1)))
        palette = sns.color_palette("rocket_r", n_colors=len(df_scores))
        sns.barplot(data=df_scores, x=primary_metric, y="Model", ax=ax, palette=palette)
        ax.set_title(f"Model Comparison — {primary_metric.upper()}")
        ax.set_xlabel(primary_metric.upper())
        for container in ax.containers:
            ax.bar_label(container, fmt="%.4f", padding=4, fontsize=9)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


# ---- Page 6: Best Model Results -------------------------------------------

def page_best_model():
    st.markdown('<div class="section-title">🏆 Best Model Results</div>', unsafe_allow_html=True)

    best_name = st.session_state.get("best_model_name")
    best_model = st.session_state.get("best_model")
    best_score = st.session_state.get("best_score")
    scores: dict | None = st.session_state.get("scores")

    if best_name is None or scores is None:
        st.warning("Run the pipeline first (go to **Pipeline Execution**).")
        return

    problem_type = st.session_state.get("problem_type", "classification")

    # --- Best model headline ---
    st.markdown(
        f'<div class="hero" style="padding:2rem">'
        f'<h1 style="font-size:2rem">🥇 {best_name}</h1>'
        f'<p>Primary score: <strong>{best_score:.4f}</strong></p></div>',
        unsafe_allow_html=True,
    )

    # --- All metrics for the best model ---
    best_metrics = scores.get(best_name, {})
    cols = st.columns(len(best_metrics))
    for col, (metric, val) in zip(cols, best_metrics.items()):
        with col:
            st.markdown(metric_card(metric.upper(), f"{val:.4f}"), unsafe_allow_html=True)

    st.markdown('<hr class="divider">', unsafe_allow_html=True)

    # --- Feature Importance ---
    feature_names = st.session_state.get("feature_names", [])
    if hasattr(best_model, "feature_importances_"):
        st.markdown('<div class="section-title">📊 Feature Importance</div>', unsafe_allow_html=True)
        importances = np.asarray(best_model.feature_importances_, dtype=float)
        if len(importances) == len(feature_names):
            order = np.argsort(importances)[::-1][:20]
            sorted_names = [feature_names[i] for i in order]
            sorted_imp = importances[order]
            with _chart_ctx():
                fig, ax = plt.subplots(figsize=(10, max(4, 0.35 * len(sorted_names) + 1)))
                sns.barplot(x=sorted_imp, y=sorted_names, ax=ax, palette="mako_r")
                ax.set_title("Top Feature Importances")
                ax.set_xlabel("Importance")
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
    elif hasattr(best_model, "coef_"):
        st.markdown('<div class="section-title">📊 Feature Importance (|Coefficients|)</div>', unsafe_allow_html=True)
        coef = np.asarray(best_model.coef_, dtype=float)
        importances = np.mean(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef)
        if len(importances) == len(feature_names):
            order = np.argsort(importances)[::-1][:20]
            sorted_names = [feature_names[i] for i in order]
            sorted_imp = importances[order]
            with _chart_ctx():
                fig, ax = plt.subplots(figsize=(10, max(4, 0.35 * len(sorted_names) + 1)))
                sns.barplot(x=sorted_imp, y=sorted_names, ax=ax, palette="mako_r")
                ax.set_title("Top Feature Importances (|Coefficients|)")
                ax.set_xlabel("Absolute Coefficient")
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
    else:
        st.info("This model does not expose feature importances or coefficients.")

    # --- Confusion Matrix (classification only) ---
    if problem_type == "classification":
        y_test = st.session_state.get("y_test")
        y_pred = st.session_state.get("y_pred")
        if y_test is not None and y_pred is not None:
            st.markdown('<div class="section-title">🔢 Confusion Matrix</div>', unsafe_allow_html=True)
            cm = confusion_matrix(y_test, y_pred)
            with _chart_ctx():
                fig, ax = plt.subplots(figsize=(6, 5))
                sns.heatmap(cm, annot=True, fmt="d", cmap="rocket_r", cbar=False, ax=ax)
                ax.set_xlabel("Predicted")
                ax.set_ylabel("Actual")
                ax.set_title("Confusion Matrix")
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)


# ---- Page 7: Download Model -----------------------------------------------

def page_download():
    st.markdown('<div class="section-title">💾 Downloads & Export</div>', unsafe_allow_html=True)

    has_pipeline = st.session_state.get("best_model_name") is not None

    if not has_pipeline:
        st.warning("Run the pipeline first (go to **Pipeline Execution**).")
        return

    # ── 1. Cleaned Dataset ──────────────────────────────────────────────
    st.markdown('<div class="section-title">🧹 Cleaned Dataset</div>', unsafe_allow_html=True)
    df_clean: pd.DataFrame | None = st.session_state.get("df_clean")
    if df_clean is not None:
        st.markdown(
            f'<div class="card">'
            f'<strong>Rows:</strong> {df_clean.shape[0]:,} &nbsp;|&nbsp; '
            f'<strong>Columns:</strong> {df_clean.shape[1]} &nbsp;|&nbsp; '
            f'<strong>Missing cells:</strong> {int(df_clean.isnull().sum().sum()):,}'
            f'</div>',
            unsafe_allow_html=True,
        )
        with st.expander("Preview cleaned dataset"):
            st.dataframe(df_clean.head(20), use_container_width=True)

        csv_clean = df_clean.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Download Cleaned Dataset (.csv)",
            data=csv_clean,
            file_name="cleaned_dataset.csv",
            mime="text/csv",
            use_container_width=True,
            key="dl_cleaned",
        )
    else:
        st.info("Cleaned dataset not available. Re-run the pipeline.")

    st.markdown('<hr class="divider">', unsafe_allow_html=True)

    # ── 2. Processed Dataset ────────────────────────────────────────────
    st.markdown('<div class="section-title">⚙️ Processed Dataset (Encoded &amp; Scaled)</div>', unsafe_allow_html=True)
    df_processed: pd.DataFrame | None = st.session_state.get("df_processed")
    if df_processed is not None:
        st.markdown(
            f'<div class="card">'
            f'<strong>Rows:</strong> {df_processed.shape[0]:,} &nbsp;|&nbsp; '
            f'<strong>Columns:</strong> {df_processed.shape[1]} &nbsp;|&nbsp; '
            f'Includes one-hot encoded categoricals and scaled numericals'
            f'</div>',
            unsafe_allow_html=True,
        )
        with st.expander("Preview processed dataset"):
            st.dataframe(df_processed.head(20), use_container_width=True)

        csv_proc = df_processed.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Download Processed Dataset (.csv)",
            data=csv_proc,
            file_name="processed_dataset.csv",
            mime="text/csv",
            use_container_width=True,
            key="dl_processed",
        )
    else:
        st.info("Processed dataset not available. Re-run the pipeline.")

    st.markdown('<hr class="divider">', unsafe_allow_html=True)

    # ── 3. Best Model ───────────────────────────────────────────────────
    st.markdown('<div class="section-title">🤖 Best Trained Model</div>', unsafe_allow_html=True)
    model_path: Path | None = st.session_state.get("model_path")
    best_name = st.session_state.get("best_model_name")

    if model_path is not None and model_path.exists():
        model_filename = model_path.name
        st.markdown(
            f'<div class="card">'
            f'<strong>Model:</strong> {best_name}<br>'
            f'<strong>Format:</strong> .joblib (scikit-learn compatible)<br>'
            f'<strong>Size:</strong> {model_path.stat().st_size / 1024:.1f} KB'
            f'</div>',
            unsafe_allow_html=True,
        )

        # Read into bytes first — passing a file handle causes UUID filenames
        model_bytes = model_path.read_bytes()
        st.download_button(
            label="📥 Download Best Model (.joblib)",
            data=model_bytes,
            file_name=model_filename,
            mime="application/octet-stream",
            use_container_width=True,
            type="primary",
            key="dl_model",
        )

        st.info("**Tip:** Load the model in Python with `joblib.load('model.joblib')`")
    else:
        st.info("Model file not found. Re-run the pipeline.")


# ===================== NAVIGATION & MAIN ====================================

PAGES = {
    "🏠 Home":                page_home,
    "📂 Dataset Upload":      page_upload,
    "🔬 Feature Analysis":    page_features,
    "⚙️ Pipeline Execution":  page_pipeline,
    "🏅 Model Leaderboard":   page_leaderboard,
    "🏆 Best Model Results":  page_best_model,
    "💾 Downloads":           page_download,
}


def main():
    # --- Sidebar --------------------------------------------------------
    with st.sidebar:
        st.markdown(
            '<div style="text-align:center;margin-bottom:1rem">'
            '<span style="font-size:2.4rem">🧠</span><br>'
            '<strong style="font-size:1.1rem">Auto Data Scientist</strong></div>',
            unsafe_allow_html=True,
        )

        # Theme toggle
        dark_mode = st.toggle("🌙 Dark Mode", value=True, key="dark_toggle")

        st.markdown('<hr class="divider">', unsafe_allow_html=True)

        selection = st.radio("Navigate", list(PAGES.keys()), label_visibility="collapsed")

        st.markdown('<hr class="divider">', unsafe_allow_html=True)

        # Quick status
        if st.session_state.get("uploaded_df") is not None:
            st.success(f"📄 Dataset loaded ({st.session_state['uploaded_df'].shape[0]:,} rows)")
        if st.session_state.get("best_model_name"):
            st.success(f"🏆 Best: {st.session_state['best_model_name']}")

    # --- Inject theme CSS -----------------------------------------------
    inject_css(dark=dark_mode)

    # --- Render selected page -------------------------------------------
    PAGES[selection]()


if __name__ == "__main__":
    main()
