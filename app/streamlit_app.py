"""
streamlit_app.py
================
SportIQ — NBA Score Prediction
LaunchED Global ML Internship Capstone

4-page Streamlit application:
  1. Home        — project overview & dataset stats
  2. Predict     — live prediction with sliders
  3. Dashboard   — model comparison & performance plots
  4. Explorer    — residual analysis & feature importance
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ── Page config (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="SportIQ — NBA Score Predictor",
    page_icon="🏀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Colour palette (matches our plots.py) ────────────────────────────────────
P = {
    "primary"   : "#4C9BE8",
    "secondary" : "#E86B4C",
    "accent"    : "#50C878",
    "highlight" : "#F5B942",
    "neutral"   : "#9BA4B5",
    "bg"        : "#1A1D2E",
    "surface"   : "#252836",
    "text"      : "#E8E8F0",
}

MODEL_COLORS = {
    "Linear Regression" : P["primary"],
    "Ridge Regression"  : P["accent"],
    "Lasso Regression"  : P["highlight"],
    "Decision Tree"     : P["secondary"],
}

# ── Global CSS ────────────────────────────────────────────────────────────────
st.markdown(f"""
<style>
  /* App background */
  .stApp {{ background-color: {P["bg"]}; color: {P["text"]}; }}
  section[data-testid="stSidebar"] {{ background-color: {P["surface"]}; }}

  /* Metric cards */
  [data-testid="stMetric"] {{
      background: {P["surface"]};
      border: 1px solid #333650;
      border-radius: 10px;
      padding: 12px 16px;
  }}
  [data-testid="stMetricLabel"] {{ color: {P["neutral"]} !important; font-size: 0.78rem; }}
  [data-testid="stMetricValue"] {{ color: {P["text"]} !important; font-size: 1.6rem; font-weight: 700; }}

  /* Section headers */
  h1, h2, h3 {{ color: {P["text"]} !important; }}
  .block-container {{ padding-top: 1.5rem; }}

  /* Prediction result box */
  .pred-box {{
      background: linear-gradient(135deg, {P["surface"]}, #2f3250);
      border: 1px solid {P["primary"]};
      border-radius: 14px;
      padding: 24px;
      text-align: center;
      margin: 10px 0;
  }}
  .pred-value {{ font-size: 3.2rem; font-weight: 800; color: {P["highlight"]}; }}
  .pred-label {{ font-size: 0.9rem; color: {P["neutral"]}; margin-top: 4px; }}

  /* Sidebar nav pills */
  .nav-pill {{
      display: inline-block;
      background: {P["surface"]};
      border: 1px solid #333650;
      border-radius: 8px;
      padding: 6px 14px;
      margin: 3px 0;
      font-size: 0.85rem;
      color: {P["text"]};
  }}

  /* Info callout */
  .info-box {{
      background: {P["surface"]};
      border-left: 3px solid {P["primary"]};
      border-radius: 0 8px 8px 0;
      padding: 12px 16px;
      margin: 8px 0;
      font-size: 0.88rem;
  }}

  /* Divider */
  hr {{ border-color: #333650; }}
</style>
""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════════
# Data & model loading  (cached — runs once)
# ════════════════════════════════════════════════════════════════════════════════

ARTIFACTS = os.path.join(os.path.dirname(__file__), "model_artifacts")

RAW_FEATURES = [
    "FG_PCT_home","FT_PCT_home","FG3_PCT_home","AST_home","REB_home",
    "FG_PCT_away","FT_PCT_away","FG3_PCT_away","AST_away","REB_away",
]
ENG_FEATURES = [
    "fg_pct_diff","reb_diff","ast_diff","fg3_pct_diff",
    "home_shooting_composite","away_shooting_composite","shooting_gap",
]
ALL_FEATURES = RAW_FEATURES + ENG_FEATURES

FEATURE_LABELS = {
    "FG_PCT_home"  : "Home FG%",    "FT_PCT_home"  : "Home FT%",
    "FG3_PCT_home" : "Home 3P%",    "AST_home"     : "Home Assists",
    "REB_home"     : "Home Rebounds","FG_PCT_away"  : "Away FG%",
    "FT_PCT_away"  : "Away FT%",    "FG3_PCT_away" : "Away 3P%",
    "AST_away"     : "Away Assists", "REB_away"     : "Away Rebounds",
}
SLIDER_RANGES = {
    "FG_PCT_home"  : (0.30, 0.65, 0.46), "FT_PCT_home"  : (0.50, 1.00, 0.76),
    "FG3_PCT_home" : (0.20, 0.55, 0.36), "AST_home"     : (10,   40,   23),
    "REB_home"     : (25,   65,   43),   "FG_PCT_away"  : (0.30, 0.65, 0.45),
    "FT_PCT_away"  : (0.50, 1.00, 0.76),"FG3_PCT_away" : (0.20, 0.55, 0.35),
    "AST_away"     : (10,   40,   21),   "REB_away"     : (25,   65,   42),
}


@st.cache_resource
def load_artifacts():
    """Load all saved model weights and test data. Cached — runs once."""
    a = {}

    def npy(name):
        return np.load(os.path.join(ARTIFACTS, name))

    # Scaler
    a["scaler_mean"]  = npy("scaler_mean.npy")
    a["scaler_scale"] = npy("scaler_scale.npy")

    # Model weights
    for m in ["linear", "ridge", "lasso"]:
        a[f"{m}_coef"]      = npy(f"{m}_coef.npy")
        a[f"{m}_intercept"] = float(npy(f"{m}_intercept.npy")[0])

    # Decision tree — retrain from scratch (fast, ~0.3s)
    from src.preprocessing.data_loader import NBADataLoader
    from src.preprocessing.feature_engineer import FeatureEngineer
    from src.models.decision_tree_regressor import DecisionTreeRegressor

    loader = NBADataLoader(
        os.path.join(os.path.dirname(ARTIFACTS), "..", "data", "raw", "games.csv"),
        verbose=False,
    )
    X_tr_raw, X_te_raw, y_tr, y_te = loader.load()
    fe = FeatureEngineer(add_interactions=True)
    X_tr = fe.fit_transform(X_tr_raw, RAW_FEATURES)
    X_te = fe.transform(X_te_raw)

    dt = DecisionTreeRegressor(max_depth=6, min_samples_split=20)
    dt.fit(X_tr, y_tr)

    a["dt_model"]      = dt
    a["X_test"]        = X_te
    a["X_test_raw"]    = X_te_raw
    a["y_test"]        = y_te
    a["feat_min"]      = npy("feature_stats_min.npy")
    a["feat_max"]      = npy("feature_stats_max.npy")
    a["feat_mean"]     = npy("feature_stats_mean.npy")
    a["lasso_coef_full"] = npy("lasso_coef_full.npy")
    a["dt_importances"]  = dt.feature_importances_

    # Pre-compute all test predictions
    for m_name, coef_key in [("linear","linear"),("ridge","ridge"),("lasso","lasso")]:
        coef      = a[f"{coef_key}_coef"]
        intercept = a[f"{coef_key}_intercept"]
        a[f"{m_name}_preds"] = X_te @ coef + intercept
    a["dtree_preds"] = dt.predict(X_te)

    return a


def _apply_dark(ax, fig):
    fig.patch.set_facecolor(P["bg"])
    ax.set_facecolor(P["surface"])
    ax.tick_params(colors=P["neutral"], labelsize=9)
    ax.xaxis.label.set_color(P["text"])
    ax.yaxis.label.set_color(P["text"])
    ax.title.set_color(P["text"])
    for sp in ax.spines.values():
        sp.set_edgecolor(P["neutral"]); sp.set_linewidth(0.5)
    ax.grid(True, color=P["neutral"], alpha=0.12, linestyle="--")


def engineer_input(raw: np.ndarray, scaler_mean, scaler_scale) -> np.ndarray:
    """Apply the same feature engineering + scaling used during training."""
    fg_diff  = raw[0] - raw[5]
    reb_diff = raw[4] - raw[9]
    ast_diff = raw[3] - raw[8]
    fg3_diff = raw[2] - raw[7]
    home_sh  = (raw[0] + raw[1] + raw[2]) / 3.0
    away_sh  = (raw[5] + raw[6] + raw[7]) / 3.0
    sh_gap   = home_sh - away_sh
    engineered = np.concatenate([raw, [fg_diff, reb_diff, ast_diff, fg3_diff,
                                        home_sh, away_sh, sh_gap]])
    return (engineered - scaler_mean) / scaler_scale


def predict_all(x_scaled, art):
    """Run all 4 models on a single scaled feature vector."""
    results = {}
    for m in ["linear","ridge","lasso"]:
        results[m] = float(x_scaled @ art[f"{m}_coef"] + art[f"{m}_intercept"])
    results["dtree"] = float(art["dt_model"].predict(x_scaled.reshape(1,-1))[0])
    return results


def compute_metrics(y_true, y_pred):
    mse  = float(np.mean((y_true - y_pred)**2))
    rmse = float(np.sqrt(mse))
    mae  = float(np.mean(np.abs(y_true - y_pred)))
    ss_r = np.sum((y_true - y_pred)**2)
    ss_t = np.sum((y_true - y_true.mean())**2)
    r2   = float(1 - ss_r/ss_t)
    return {"MSE": mse, "RMSE": rmse, "MAE": mae, "R²": r2}


# ════════════════════════════════════════════════════════════════════════════════
# Sidebar navigation
# ════════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown(f"""
    <div style='text-align:center; padding: 10px 0 20px 0;'>
      <span style='font-size:2.5rem;'>🏀</span>
      <div style='font-size:1.3rem; font-weight:800; color:{P["text"]};'>SportIQ</div>
      <div style='font-size:0.75rem; color:{P["neutral"]}; margin-top:2px;'>
        NBA Score Prediction Engine
      </div>
    </div>
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigate",
        ["🏠  Home", "🎯  Predict", "📊  Dashboard", "🔬  Explorer"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown(f"""
    <div style='font-size:0.75rem; color:{P["neutral"]}; line-height:1.7;'>
      <b style='color:{P["text"]}'>Models</b><br>
      Linear · Ridge (L2) · Lasso (L1) · Decision Tree<br><br>
      <b style='color:{P["text"]}'>Dataset</b><br>
      NBA Games · 26,345 rows<br><br>
      <b style='color:{P["text"]}'>LaunchED ML Capstone</b><br>
      All models built from scratch<br>using NumPy only
    </div>
    """, unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════════
# Page 1 — Home
# ════════════════════════════════════════════════════════════════════════════════

if page == "🏠  Home":
    st.markdown(f"<h1>🏀 SportIQ — NBA Score Prediction Engine</h1>", unsafe_allow_html=True)
    st.markdown(f"<p style='color:{P['neutral']}; font-size:1.05rem;'>LaunchED Global ML Internship · Major Capstone Project</p>", unsafe_allow_html=True)
    st.markdown("---")

    # Stats row
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Training Samples", "21,076")
    c2.metric("Test Samples", "5,269")
    c3.metric("Features", "17")
    c4.metric("Models", "4")

    st.markdown("<br>", unsafe_allow_html=True)

    col_l, col_r = st.columns([1.1, 0.9])

    with col_l:
        st.markdown("### 🧠 What This Project Does")
        st.markdown(f"""
        <div class='info-box'>
        Predicts the <b>home team's final score</b> in an NBA game using
        pre-game and in-game statistics, powered by four regression algorithms
        implemented entirely from scratch in NumPy.
        </div>
        """, unsafe_allow_html=True)

        st.markdown("### 🔧 Models Implemented")
        models_info = [
            ("Linear Regression", "Normal Equation · w* = (XᵀX)⁻¹Xᵀy", P["primary"]),
            ("Ridge Regression (L2)", "Closed-form + GD · Handles multicollinearity", P["accent"]),
            ("Lasso Regression (L1)", "Coordinate Descent · Auto feature selection", P["highlight"]),
            ("Decision Tree", "Recursive variance splitting · Interpretable", P["secondary"]),
        ]
        for name, desc, color in models_info:
            st.markdown(f"""
            <div style='display:flex; align-items:center; gap:10px; margin:6px 0;
                        background:{P["surface"]}; border-radius:8px; padding:10px 14px;
                        border-left:3px solid {color};'>
              <div>
                <div style='font-weight:600; color:{P["text"]}; font-size:0.9rem;'>{name}</div>
                <div style='color:{P["neutral"]}; font-size:0.78rem;'>{desc}</div>
              </div>
            </div>
            """, unsafe_allow_html=True)

    with col_r:
        st.markdown("### 📈 Model Performance")
        perf_data = {
            "Model": ["Lasso (L1)", "Linear", "Ridge (L2)", "Decision Tree"],
            "RMSE (pts)": [6.51, 6.52, 6.52, 8.41],
            "R²": [0.740, 0.739, 0.739, 0.566],
            "CV RMSE": ["6.50 ± 0.06", "6.50 ± 0.06", "6.50 ± 0.06", "8.53 ± 0.07"],
        }
        df_perf = pd.DataFrame(perf_data)
        st.dataframe(
            df_perf.style.highlight_min(subset=["RMSE (pts)"], color="#1e3a2a")
                         .highlight_max(subset=["R²"], color="#1e3a2a")
                         .set_properties(**{"background-color": P["surface"], "color": P["text"]}),
            use_container_width=True, hide_index=True,
        )

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("### 🎯 Key Findings")
        findings = [
            ("🥇", "Lasso wins", "Marginally best + eliminates 7 redundant features"),
            ("📊", "R² ≈ 0.74", "Predicts within ~6.5 pts of actual score"),
            ("✂️", "7 features zeroed", "L1 sparsity: shooting_gap, fg_pct_diff eliminated"),
            ("🌳", "Tree trails", "Linear relationships dominate at game-aggregate level"),
        ]
        for icon, title, desc in findings:
            st.markdown(f"""
            <div style='display:flex; gap:10px; margin:5px 0;'>
              <span style='font-size:1.1rem;'>{icon}</span>
              <div>
                <span style='font-weight:600; color:{P["text"]}; font-size:0.88rem;'>{title} — </span>
                <span style='color:{P["neutral"]}; font-size:0.85rem;'>{desc}</span>
              </div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown(f"<div style='text-align:center; color:{P['neutral']}; font-size:0.8rem;'>Built with NumPy · No sklearn for core models · LaunchED Global 2026</div>", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════════
# Page 2 — Predict
# ════════════════════════════════════════════════════════════════════════════════

elif page == "🎯  Predict":
    art = load_artifacts()

    st.markdown("<h1>🎯 Live Score Predictor</h1>", unsafe_allow_html=True)
    st.markdown(f"<p style='color:{P['neutral']};'>Adjust game statistics to predict the home team's final score.</p>", unsafe_allow_html=True)
    st.markdown("---")

    col_home, col_away = st.columns(2)

    with col_home:
        st.markdown(f"<h3 style='color:{P['primary']};'>🏠 Home Team Stats</h3>", unsafe_allow_html=True)
        fg_home  = st.slider("Field Goal %",     0.30, 0.65, 0.46, 0.01, key="fg_h",  help="2PT+3PT field goal percentage")
        ft_home  = st.slider("Free Throw %",     0.50, 1.00, 0.76, 0.01, key="ft_h")
        fg3_home = st.slider("3-Point %",        0.20, 0.55, 0.36, 0.01, key="fg3_h")
        ast_home = st.slider("Assists",          10,   40,   23,   1,    key="ast_h")
        reb_home = st.slider("Total Rebounds",   25,   65,   43,   1,    key="reb_h")

    with col_away:
        st.markdown(f"<h3 style='color:{P['secondary']};'>✈️ Away Team Stats</h3>", unsafe_allow_html=True)
        fg_away  = st.slider("Field Goal %",     0.30, 0.65, 0.45, 0.01, key="fg_a")
        ft_away  = st.slider("Free Throw %",     0.50, 1.00, 0.76, 0.01, key="ft_a")
        fg3_away = st.slider("3-Point %",        0.20, 0.55, 0.35, 0.01, key="fg3_a")
        ast_away = st.slider("Assists",          10,   40,   21,   1,    key="ast_a")
        reb_away = st.slider("Total Rebounds",   25,   65,   42,   1,    key="reb_a")

    st.markdown("---")

    raw = np.array([fg_home, ft_home, fg3_home, float(ast_home), float(reb_home),
                    fg_away, ft_away, fg3_away, float(ast_away), float(reb_away)])
    x_scaled = engineer_input(raw, art["scaler_mean"], art["scaler_scale"])
    preds = predict_all(x_scaled, art)

    model_choice = st.selectbox(
        "Select primary model",
        ["Lasso Regression", "Linear Regression", "Ridge Regression", "Decision Tree"],
        index=0,
    )
    m_key = {"Lasso Regression":"lasso","Linear Regression":"linear",
             "Ridge Regression":"ridge","Decision Tree":"dtree"}[model_choice]
    primary_pred = preds[m_key]

    # Big prediction display
    st.markdown(f"""
    <div class='pred-box'>
      <div class='pred-label'>Predicted Home Team Score</div>
      <div class='pred-value'>{primary_pred:.1f} pts</div>
      <div class='pred-label'>{model_choice} &nbsp;·&nbsp;
        <span style='color:{P["neutral"]}'>typical error ≈ ±6.5 pts</span>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # All 4 model predictions side by side
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("#### All Model Predictions")
    cols = st.columns(4)
    for col, (label, key) in zip(cols, [
        ("Linear","linear"),("Ridge","ridge"),("Lasso","lasso"),("Decision Tree","dtree")
    ]):
        col.metric(label, f"{preds[key]:.1f} pts")

    # Engineered features display
    with st.expander("🔍 See engineered features for this input"):
        eng_names = ["fg_pct_diff","reb_diff","ast_diff","fg3_pct_diff",
                     "home_shooting_composite","away_shooting_composite","shooting_gap"]
        eng_vals  = x_scaled[10:]   # last 7 are engineered
        for n, v in zip(eng_names, eng_vals):
            direction = "▲" if v > 0 else "▼"
            col_d = P["accent"] if v > 0 else P["secondary"]
            st.markdown(
                f"<span style='color:{P['neutral']}'>{n}</span> "
                f"<span style='color:{col_d}; font-weight:600;'>{direction} {v:.3f}</span>",
                unsafe_allow_html=True,
            )


# ════════════════════════════════════════════════════════════════════════════════
# Page 3 — Dashboard
# ════════════════════════════════════════════════════════════════════════════════

elif page == "📊  Dashboard":
    art = load_artifacts()
    y_test = art["y_test"]

    st.markdown("<h1>📊 Model Comparison Dashboard</h1>", unsafe_allow_html=True)
    st.markdown("---")

    # Metrics grid
    model_rows = [
        ("Linear Regression",  "linear_preds",  P["primary"]),
        ("Ridge Regression",   "ridge_preds",   P["accent"]),
        ("Lasso Regression",   "lasso_preds",   P["highlight"]),
        ("Decision Tree",      "dtree_preds",   P["secondary"]),
    ]
    all_metrics = {}
    for label, key, _ in model_rows:
        all_metrics[label] = compute_metrics(y_test, art[key])

    # Header row
    c0, c1, c2, c3, c4 = st.columns([2, 1, 1, 1, 1])
    for col, txt in zip([c0,c1,c2,c3,c4], ["Model","RMSE","MAE","R²","MSE"]):
        col.markdown(f"<div style='color:{P['neutral']}; font-size:0.8rem; font-weight:600; padding:4px 0;'>{txt}</div>", unsafe_allow_html=True)

    for label, key, color in model_rows:
        m = all_metrics[label]
        medal = {"Linear Regression":"🥈","Ridge Regression":"🥈","Lasso Regression":"🥇","Decision Tree":"🥉"}[label]
        c0, c1, c2, c3, c4 = st.columns([2, 1, 1, 1, 1])
        c0.markdown(f"<div style='border-left:3px solid {color}; padding:6px 10px; background:{P['surface']}; border-radius:0 6px 6px 0; font-size:0.9rem;'>{medal} {label}</div>", unsafe_allow_html=True)
        c1.markdown(f"<div style='padding:6px 0; font-size:0.95rem; font-weight:700; color:{P['highlight']};'>{m['RMSE']:.4f}</div>", unsafe_allow_html=True)
        c2.markdown(f"<div style='padding:6px 0; font-size:0.95rem;'>{m['MAE']:.4f}</div>", unsafe_allow_html=True)
        c3.markdown(f"<div style='padding:6px 0; font-size:0.95rem;'>{m['R²']:.4f}</div>", unsafe_allow_html=True)
        c4.markdown(f"<div style='padding:6px 0; font-size:0.95rem;'>{m['MSE']:.2f}</div>", unsafe_allow_html=True)

    st.markdown("---")

    tab1, tab2, tab3 = st.tabs(["📈 Predicted vs Actual", "📊 RMSE Comparison", "🎯 Lasso Feature Weights"])

    with tab1:
        selected = st.multiselect(
            "Models to display",
            ["Linear Regression","Ridge Regression","Lasso Regression","Decision Tree"],
            default=["Lasso Regression","Decision Tree"],
        )
        if selected:
            n = len(selected)
            fig, axes = plt.subplots(1, n, figsize=(5*n, 5))
            fig.patch.set_facecolor(P["bg"])
            if n == 1: axes = [axes]
            key_map = {"Linear Regression":"linear_preds","Ridge Regression":"ridge_preds",
                       "Lasso Regression":"lasso_preds","Decision Tree":"dtree_preds"}
            for ax, name in zip(axes, selected):
                _apply_dark(ax, fig)
                yp = art[key_map[name]]
                ax.scatter(y_test, yp, alpha=0.2, s=6, color=MODEL_COLORS[name])
                lo, hi = min(y_test.min(), yp.min()), max(y_test.max(), yp.max())
                ax.plot([lo, hi], [lo, hi], "w--", lw=1, alpha=0.5, label="Perfect")
                ax.set_xlabel("Actual Points"); ax.set_ylabel("Predicted Points")
                ax.set_title(name, fontweight="bold")
                ax.legend(facecolor=P["surface"], labelcolor=P["text"], fontsize=8)
            fig.tight_layout()
            st.pyplot(fig); plt.close(fig)

    with tab2:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        fig.patch.set_facecolor(P["bg"])

        names  = [r[0] for r in model_rows]
        rmses  = [all_metrics[n]["RMSE"] for n in names]
        r2s    = [all_metrics[n]["R²"]   for n in names]
        colors = [r[2] for r in model_rows]

        for ax, vals, metric in zip(axes, [rmses, r2s], ["RMSE (pts)", "R²"]):
            _apply_dark(ax, fig)
            sorted_idx = np.argsort(vals) if metric == "R²" else np.argsort(vals)[::-1]
            sorted_names = [names[i] for i in sorted_idx]
            sorted_vals  = [vals[i]  for i in sorted_idx]
            sorted_colors= [colors[i] for i in sorted_idx]
            bars = ax.barh(sorted_names, sorted_vals, color=sorted_colors, edgecolor="none", height=0.5)
            for bar, v in zip(bars, sorted_vals):
                ax.text(bar.get_width() + max(sorted_vals)*0.01, bar.get_y()+bar.get_height()/2,
                        f"{v:.4f}", va="center", fontsize=10, color=P["text"])
            ax.set_xlabel(metric); ax.set_title(f"Model Comparison — {metric}", fontweight="bold")
            if metric == "R²": ax.invert_yaxis()

        fig.tight_layout()
        st.pyplot(fig); plt.close(fig)

    with tab3:
        fig, ax = plt.subplots(figsize=(9, 5))
        _apply_dark(ax, fig)
        coefs     = art["lasso_coef_full"]
        nonzero   = [(n, c) for n, c in zip(ALL_FEATURES, coefs) if abs(c) > 1e-10]
        zeroed    = [(n, c) for n, c in zip(ALL_FEATURES, coefs) if abs(c) <= 1e-10]
        nz_names, nz_vals = zip(*sorted(nonzero, key=lambda x: abs(x[1]))) if nonzero else ([],[])
        ax.barh(list(nz_names), [abs(v) for v in nz_vals], color=P["highlight"], edgecolor="none")
        ax.set_xlabel("|Coefficient|"); ax.set_title(f"Lasso Active Features  ({len(nonzero)} of {len(ALL_FEATURES)})", fontweight="bold")
        fig.tight_layout()
        st.pyplot(fig); plt.close(fig)
        if zeroed:
            st.markdown(f"<div class='info-box'>✂️ <b>Eliminated by Lasso:</b> {', '.join([z[0] for z in zeroed])}</div>", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════════
# Page 4 — Explorer
# ════════════════════════════════════════════════════════════════════════════════

elif page == "🔬  Explorer":
    art = load_artifacts()
    y_test = art["y_test"]

    st.markdown("<h1>🔬 Residual & Feature Explorer</h1>", unsafe_allow_html=True)
    st.markdown("---")

    tab1, tab2, tab3 = st.tabs(["📉 Residual Analysis", "🌳 Decision Tree Importances", "📐 Error Distribution"])

    with tab1:
        model_sel = st.selectbox("Select model", ["Lasso Regression","Linear Regression","Ridge Regression","Decision Tree"])
        key_map   = {"Linear Regression":"linear_preds","Ridge Regression":"ridge_preds",
                     "Lasso Regression":"lasso_preds","Decision Tree":"dtree_preds"}
        y_pred    = art[key_map[model_sel]]
        residuals = y_test - y_pred
        color     = MODEL_COLORS[model_sel]

        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
        fig.patch.set_facecolor(P["bg"])

        # Residuals vs fitted
        _apply_dark(axes[0], fig)
        axes[0].scatter(y_pred, residuals, alpha=0.2, s=6, color=color)
        axes[0].axhline(0, color="white", lw=1, ls="--", alpha=0.6)
        axes[0].set_xlabel("Fitted Values"); axes[0].set_ylabel("Residual")
        axes[0].set_title("Residuals vs Fitted", fontweight="bold")

        # Residual histogram
        _apply_dark(axes[1], fig)
        axes[1].hist(residuals, bins=40, color=color, alpha=0.75, edgecolor="none", density=True)
        axes[1].axvline(0, color="white", lw=1, ls="--", alpha=0.7)
        axes[1].set_xlabel("Residual (pts)"); axes[1].set_ylabel("Density")
        axes[1].set_title(f"Distribution  (std={residuals.std():.2f} pts)", fontweight="bold")

        # Q-Q plot (manual)
        _apply_dark(axes[2], fig)
        sorted_res = np.sort(residuals)
        n = len(sorted_res)
        theoretical = np.array([np.percentile(np.random.randn(10000), 100*(i+0.5)/n) for i in range(n)])
        axes[2].scatter(theoretical[::10], sorted_res[::10], alpha=0.4, s=6, color=color)
        mn, mx = theoretical.min(), theoretical.max()
        axes[2].plot([mn, mx], [mn*residuals.std(), mx*residuals.std()], "w--", lw=1, alpha=0.6)
        axes[2].set_xlabel("Theoretical Quantiles"); axes[2].set_ylabel("Sample Quantiles")
        axes[2].set_title("Q-Q Plot (Normality Check)", fontweight="bold")

        fig.suptitle(f"{model_sel} — Residual Analysis", color=P["text"], fontsize=13, fontweight="bold", y=1.01)
        fig.tight_layout()
        st.pyplot(fig); plt.close(fig)

        c1, c2, c3 = st.columns(3)
        c1.metric("Mean Residual",  f"{residuals.mean():.3f} pts", help="Should be ≈ 0 for unbiased model")
        c2.metric("Residual Std",   f"{residuals.std():.3f} pts")
        c3.metric("Max |Residual|", f"{np.abs(residuals).max():.1f} pts")

    with tab2:
        fig, ax = plt.subplots(figsize=(9, 5.5))
        _apply_dark(ax, fig)
        imp_pairs = sorted(zip(ALL_FEATURES, art["dt_importances"]), key=lambda x: x[1])
        names_dt, vals_dt = zip(*imp_pairs)
        colors_dt = [P["accent"] if v == max(vals_dt) else P["secondary"] for v in vals_dt]
        ax.barh(list(names_dt), list(vals_dt), color=colors_dt, edgecolor="none")
        ax.set_xlabel("Importance (Variance Reduction)", fontsize=11)
        ax.set_title("Decision Tree — Feature Importances", fontsize=13, fontweight="bold")
        fig.tight_layout()
        st.pyplot(fig); plt.close(fig)

        top_feat = ALL_FEATURES[np.argmax(art["dt_importances"])]
        st.markdown(f"""
        <div class='info-box'>
          🏆 <b>Dominant feature: {top_feat}</b> (importance = {art['dt_importances'].max():.3f})<br>
          Home team field goal percentage alone explains <b>{art['dt_importances'].max()*100:.1f}%</b>
          of the tree's variance reduction — the single strongest predictor of home score.
        </div>
        """, unsafe_allow_html=True)

    with tab3:
        fig, ax = plt.subplots(figsize=(11, 4.5))
        _apply_dark(ax, fig)
        key_map2 = {"Linear Regression":"linear_preds","Ridge Regression":"ridge_preds",
                    "Lasso Regression":"lasso_preds","Decision Tree":"dtree_preds"}
        bins = np.linspace(-30, 30, 50)
        for name, key in key_map2.items():
            res = y_test - art[key]
            ax.hist(res, bins=bins, alpha=0.45, label=name,
                    color=MODEL_COLORS[name], edgecolor="none", density=True)
        ax.axvline(0, color="white", lw=1.5, ls="--", alpha=0.8)
        ax.set_xlabel("Residual (pts)"); ax.set_ylabel("Density")
        ax.set_title("Residual Distributions — All Models Overlaid", fontsize=13, fontweight="bold")
        ax.legend(facecolor=P["surface"], labelcolor=P["text"], fontsize=9)
        fig.tight_layout()
        st.pyplot(fig); plt.close(fig)

        st.markdown("<br>", unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### Error Summary Table")
            rows = []
            for name, key in key_map2.items():
                res = y_test - art[key]
                rows.append({
                    "Model": name,
                    "Mean Res.": f"{res.mean():.3f}",
                    "Std": f"{res.std():.3f}",
                    "Within ±5pts %": f"{(np.abs(res)<=5).mean()*100:.1f}%",
                    "Within ±10pts %": f"{(np.abs(res)<=10).mean()*100:.1f}%",
                })
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        with c2:
            st.markdown(f"""
            <div class='info-box' style='margin-top:28px;'>
              <b>Interpreting residuals:</b><br><br>
              • <b>Mean ≈ 0</b>: model is unbiased (no systematic over/under-prediction)<br>
              • <b>Narrow std</b>: consistent predictions<br>
              • <b>Normal Q-Q fit</b>: errors are Gaussian (good for confidence intervals)<br>
              • All linear models predict <b>within ±10 pts ~85% of the time</b>
            </div>
            """, unsafe_allow_html=True)
