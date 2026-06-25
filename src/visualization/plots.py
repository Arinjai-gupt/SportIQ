"""
plots.py
========
SportIQ — NBA Score Prediction Project

Reusable, publication-quality plotting functions.

All functions accept data arrays / dicts and return matplotlib Figure objects
so they can be used both in Jupyter notebooks and in Streamlit (st.pyplot).

Style philosophy
----------------
* Dark background with accent colours — looks professional in presentations
* Every plot is self-labelled — title, axis labels, and legend included
* Functions never call plt.show() — the caller decides when to render
"""

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from typing import Dict, List, Optional

# ──────────────────────────────────────────────────────────────────────────────
# Global style
# ──────────────────────────────────────────────────────────────────────────────

PALETTE = {
    "primary"    : "#4C9BE8",   # cool blue
    "secondary"  : "#E86B4C",   # warm coral
    "accent"     : "#50C878",   # emerald
    "highlight"  : "#F5B942",   # amber
    "neutral"    : "#9BA4B5",   # slate
    "bg"         : "#1A1D2E",   # dark navy
    "surface"    : "#252836",   # card surface
    "text"       : "#E8E8F0",   # near-white
}

MODEL_COLORS = {
    "Linear Regression"   : PALETTE["primary"],
    "Ridge Regression"    : PALETTE["accent"],
    "Lasso Regression"    : PALETTE["highlight"],
    "Decision Tree"       : PALETTE["secondary"],
    "sklearn Baseline"    : PALETTE["neutral"],
}

def _apply_style(ax: plt.Axes, fig: plt.Figure) -> None:
    """Apply SportIQ dark theme to an axes object."""
    fig.patch.set_facecolor(PALETTE["bg"])
    ax.set_facecolor(PALETTE["surface"])
    ax.tick_params(colors=PALETTE["neutral"], labelsize=10)
    ax.xaxis.label.set_color(PALETTE["text"])
    ax.yaxis.label.set_color(PALETTE["text"])
    ax.title.set_color(PALETTE["text"])
    for spine in ax.spines.values():
        spine.set_edgecolor(PALETTE["neutral"])
        spine.set_linewidth(0.5)
    ax.grid(True, color=PALETTE["neutral"], alpha=0.15, linestyle="--")


# ──────────────────────────────────────────────────────────────────────────────
# EDA plots
# ──────────────────────────────────────────────────────────────────────────────

def plot_target_distribution(y: np.ndarray, title: str = "Home Team Points — Distribution") -> plt.Figure:
    """
    Histogram + KDE of the regression target.
    Helps identify skew, outliers, and approximate normality.
    """
    fig, ax = plt.subplots(figsize=(9, 4))
    _apply_style(ax, fig)

    # Histogram
    ax.hist(y, bins=40, color=PALETTE["primary"], alpha=0.75, edgecolor="none", density=True, label="Frequency")

    # KDE approximation (manual, using Gaussian kernel)
    y_range = np.linspace(y.min() - 5, y.max() + 5, 300)
    bw = 1.06 * y.std() * len(y) ** (-0.2)   # Silverman's rule
    kde = np.mean(
        np.exp(-0.5 * ((y_range[:, None] - y[None, :]) / bw) ** 2) / (bw * np.sqrt(2 * np.pi)),
        axis=1,
    )
    ax.plot(y_range, kde, color=PALETTE["highlight"], linewidth=2, label="KDE")

    ax.axvline(y.mean(), color=PALETTE["secondary"], linestyle="--", linewidth=1.5,
               label=f"Mean = {y.mean():.1f}")
    ax.axvline(np.median(y), color=PALETTE["accent"], linestyle=":", linewidth=1.5,
               label=f"Median = {np.median(y):.1f}")

    ax.set_xlabel("Points Scored (home team)", fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
    ax.legend(facecolor=PALETTE["surface"], labelcolor=PALETTE["text"], fontsize=9)
    fig.tight_layout()
    return fig


def plot_correlation_heatmap(df: pd.DataFrame, title: str = "Feature Correlation Matrix") -> plt.Figure:
    """
    Heatmap of Pearson correlations — highlights multicollinearity risks.
    """
    corr = df.corr()
    n = len(corr)

    fig, ax = plt.subplots(figsize=(10, 8))
    _apply_style(ax, fig)

    cmap = matplotlib.colormaps.get_cmap("coolwarm")
    im = ax.imshow(corr.values, cmap=cmap, vmin=-1, vmax=1, aspect="auto")

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(corr.columns, fontsize=8)

    # Annotate cells
    for i in range(n):
        for j in range(n):
            val = corr.values[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=7, color="white" if abs(val) > 0.5 else PALETTE["text"])

    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.04)
    cb.ax.yaxis.set_tick_params(color=PALETTE["neutral"])
    plt.setp(cb.ax.yaxis.get_ticklabels(), color=PALETTE["text"])

    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
    fig.tight_layout()
    return fig


def plot_feature_vs_target(
    X: np.ndarray, y: np.ndarray,
    feature_names: List[str],
    n_cols: int = 3,
) -> plt.Figure:
    """
    Scatter grid: each feature vs. target with a linear trend line.
    Identifies which raw features have the strongest linear relationship with PTS_home.
    """
    n_feats = len(feature_names)
    n_rows = (n_feats + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
    fig.patch.set_facecolor(PALETTE["bg"])
    axes = axes.flatten()

    for i, name in enumerate(feature_names):
        ax = axes[i]
        _apply_style(ax, fig)
        ax.scatter(X[:, i], y, alpha=0.15, s=6, color=PALETTE["primary"])

        # Trend line via least-squares
        m, b = np.polyfit(X[:, i], y, 1)
        x_line = np.linspace(X[:, i].min(), X[:, i].max(), 100)
        ax.plot(x_line, m * x_line + b, color=PALETTE["highlight"], linewidth=1.5)

        ax.set_xlabel(name, fontsize=9)
        ax.set_ylabel("PTS_home", fontsize=9)
        ax.set_title(name, fontsize=10, fontweight="bold")

    # Hide unused axes
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Feature vs Target — Scatter Analysis", fontsize=15,
                 fontweight="bold", color=PALETTE["text"], y=1.01)
    fig.tight_layout()
    return fig


# ──────────────────────────────────────────────────────────────────────────────
# Model evaluation plots
# ──────────────────────────────────────────────────────────────────────────────

def plot_predictions_vs_actual(
    y_true: np.ndarray,
    predictions: Dict[str, np.ndarray],
) -> plt.Figure:
    """
    Predicted vs. Actual scatter for each model.
    The diagonal is the perfect prediction line.
    """
    n = len(predictions)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 5))
    if n == 1:
        axes = [axes]
    fig.patch.set_facecolor(PALETTE["bg"])

    for ax, (name, y_pred) in zip(axes, predictions.items()):
        _apply_style(ax, fig)
        color = MODEL_COLORS.get(name, PALETTE["primary"])
        ax.scatter(y_true, y_pred, alpha=0.25, s=8, color=color)

        lo = min(y_true.min(), y_pred.min())
        hi = max(y_true.max(), y_pred.max())
        ax.plot([lo, hi], [lo, hi], "w--", linewidth=1, alpha=0.6, label="Perfect")

        ax.set_xlabel("Actual Points", fontsize=10)
        ax.set_ylabel("Predicted Points", fontsize=10)
        ax.set_title(name, fontsize=11, fontweight="bold")
        ax.legend(facecolor=PALETTE["surface"], labelcolor=PALETTE["text"], fontsize=8)

    fig.suptitle("Predicted vs. Actual", fontsize=14, fontweight="bold",
                 color=PALETTE["text"], y=1.02)
    fig.tight_layout()
    return fig


def plot_residuals(
    y_true: np.ndarray,
    predictions: Dict[str, np.ndarray],
) -> plt.Figure:
    """
    Residual analysis: residual vs. fitted value + residual distribution.
    A well-fit model shows random scatter around zero (no pattern).
    Heteroscedasticity, fan shapes, or curves indicate model mis-specification.
    """
    n = len(predictions)
    fig = plt.figure(figsize=(12, 5 * n))
    fig.patch.set_facecolor(PALETTE["bg"])
    gs = gridspec.GridSpec(n, 2, figure=fig, hspace=0.45, wspace=0.3)

    for i, (name, y_pred) in enumerate(predictions.items()):
        residuals = y_true - y_pred
        color = MODEL_COLORS.get(name, PALETTE["primary"])

        # Left: Residuals vs. fitted
        ax_l = fig.add_subplot(gs[i, 0])
        _apply_style(ax_l, fig)
        ax_l.scatter(y_pred, residuals, alpha=0.25, s=8, color=color)
        ax_l.axhline(0, color="white", linestyle="--", linewidth=1, alpha=0.5)
        ax_l.set_xlabel("Fitted (Predicted Points)", fontsize=10)
        ax_l.set_ylabel("Residual", fontsize=10)
        ax_l.set_title(f"{name} — Residuals vs. Fitted", fontsize=11, fontweight="bold")

        # Right: Residual distribution
        ax_r = fig.add_subplot(gs[i, 1])
        _apply_style(ax_r, fig)
        ax_r.hist(residuals, bins=35, color=color, alpha=0.75, edgecolor="none", density=True)
        ax_r.axvline(0, color="white", linestyle="--", linewidth=1, alpha=0.7)
        ax_r.set_xlabel("Residual Value", fontsize=10)
        ax_r.set_ylabel("Density", fontsize=10)
        ax_r.set_title(f"{name} — Residual Distribution  (std={residuals.std():.2f})",
                       fontsize=11, fontweight="bold")

    fig.suptitle("Residual Analysis", fontsize=15, fontweight="bold",
                 color=PALETTE["text"])
    return fig


def plot_model_comparison_bar(results_list: list, metric: str = "rmse") -> plt.Figure:
    """
    Horizontal bar chart comparing models on a chosen metric.
    Best model highlighted in accent colour.
    """
    ascending = metric not in ("r2", "adj_r2")
    ranked = sorted(results_list, key=lambda d: d[metric], reverse=not ascending)
    names  = [r["model"] for r in ranked]
    values = [r[metric]  for r in ranked]

    fig, ax = plt.subplots(figsize=(9, max(3, len(names) * 0.8)))
    _apply_style(ax, fig)

    colors = [PALETTE["accent"] if i == 0 else PALETTE["primary"] for i in range(len(names))]
    bars = ax.barh(names, values, color=colors, edgecolor="none", height=0.55)

    for bar, val in zip(bars, values):
        ax.text(bar.get_width() + max(values) * 0.01, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", fontsize=10, color=PALETTE["text"])

    ax.set_xlabel(metric.upper(), fontsize=12)
    ax.set_title(f"Model Comparison — {metric.upper()}", fontsize=14, fontweight="bold")
    ax.invert_yaxis()
    fig.tight_layout()
    return fig


def plot_convergence(loss_history: Dict[str, list], title: str = "Training Loss Convergence") -> plt.Figure:
    """
    Gradient-descent convergence plot for iterative models (Ridge, Lasso).
    Shows loss decreasing over iterations — confirms the algorithm is working.
    """
    fig, ax = plt.subplots(figsize=(9, 4))
    _apply_style(ax, fig)

    for name, losses in loss_history.items():
        color = MODEL_COLORS.get(name, PALETTE["primary"])
        ax.plot(losses, color=color, linewidth=2, label=name)

    ax.set_xlabel("Iteration", fontsize=12)
    ax.set_ylabel("MSE Loss", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(facecolor=PALETTE["surface"], labelcolor=PALETTE["text"], fontsize=10)
    ax.set_yscale("log")   # log scale reveals convergence behaviour clearly
    fig.tight_layout()
    return fig


def plot_regularisation_path(
    lambdas: np.ndarray,
    coef_matrix: np.ndarray,
    feature_names: List[str],
    title: str = "Regularisation Path",
) -> plt.Figure:
    return plot_regularization_path(lambdas, coef_matrix, feature_names, title)


def plot_regularization_path(
    lambdas: np.ndarray,
    coef_matrix: np.ndarray,
    feature_names: List[str],
    title: str = "Regularisation Path",
) -> plt.Figure:
    """
    Shows how Ridge/Lasso coefficients shrink as λ increases.
    This is one of the most visually impressive and conceptually rich plots
    in a regularisation project — it directly shows sparsity (Lasso) vs.
    shrinkage (Ridge).
    """
    fig, ax = plt.subplots(figsize=(11, 5))
    _apply_style(ax, fig)

    cmap_vals = plt.cm.tab20(np.linspace(0, 1, coef_matrix.shape[1]))
    for j, name in enumerate(feature_names):
        ax.plot(lambdas, coef_matrix[:, j], label=name,
                color=cmap_vals[j], linewidth=1.5, alpha=0.85)

    ax.axhline(0, color="white", linestyle="--", linewidth=0.8, alpha=0.4)
    ax.set_xscale("log")
    ax.set_xlabel("λ (Regularisation Strength)", fontsize=12)
    ax.set_ylabel("Coefficient Value", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(facecolor=PALETTE["surface"], labelcolor=PALETTE["text"],
              fontsize=7, ncol=2, loc="upper right")
    fig.tight_layout()
    return fig
