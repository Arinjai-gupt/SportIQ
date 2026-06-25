"""
metrics.py
==========
SportIQ — NBA Score Prediction Project

All evaluation metrics implemented from scratch using NumPy.
No sklearn.metrics is used here — the math is explicit and documented.

Metrics provided
----------------
mse            : Mean Squared Error
rmse           : Root Mean Squared Error
mae            : Mean Absolute Error
r_squared      : Coefficient of Determination (R²)
adjusted_r2    : Adjusted R² (accounts for number of features)
evaluate_model : Convenience function returning a full report dict

Mathematical notes are inline beside each function.
"""

import numpy as np
from typing import Dict


# ──────────────────────────────────────────────────────────────────────────────
# Individual metrics
# ──────────────────────────────────────────────────────────────────────────────

def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Mean Squared Error.

        MSE = (1/n) Σ (y_i − ŷ_i)²

    Penalises large errors quadratically, making it sensitive to outliers.
    Unit: points² — so always pair with RMSE for interpretability.
    """
    return float(np.mean((y_true - y_pred) ** 2))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Root Mean Squared Error.

        RMSE = √MSE

    Same unit as the target (points), making it directly interpretable:
    'on average our prediction is off by X points.'
    """
    return float(np.sqrt(mse(y_true, y_pred)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Mean Absolute Error.

        MAE = (1/n) Σ |y_i − ŷ_i|

    More robust to outliers than RMSE. Useful for comparing alongside RMSE:
    if RMSE >> MAE, large individual errors are inflating the squared loss.
    """
    return float(np.mean(np.abs(y_true - y_pred)))


def r_squared(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Coefficient of Determination (R²).

        R² = 1 − SS_res / SS_tot

    where:
        SS_res = Σ (y_i − ŷ_i)²       (residual sum of squares)
        SS_tot = Σ (y_i − ȳ)²         (total sum of squares)

    Interpretation:
        R² = 1.0  → perfect predictions
        R² = 0.0  → model is as good as predicting the mean
        R² < 0.0  → model is WORSE than predicting the mean (overfitting / bug)

    Important: R² can be misleading with more features — use adjusted_r2.
    """
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot == 0:
        return 0.0  # target is constant — degenerate case
    return float(1.0 - ss_res / ss_tot)


def adjusted_r2(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_features: int,
) -> float:
    """
    Adjusted R².

        R²_adj = 1 − (1 − R²) × (n − 1) / (n − p − 1)

    where n = number of samples, p = number of features.

    Why it matters: plain R² always increases when you add more features,
    even if they're noise. Adjusted R² penalises unnecessary complexity.
    A model with 17 features scoring R²_adj < one with 10 features is
    almost certainly overfit.
    """
    n = len(y_true)
    p = n_features
    r2 = r_squared(y_true, y_pred)
    if n - p - 1 <= 0:
        return float("nan")
    return float(1.0 - (1.0 - r2) * (n - 1) / (n - p - 1))


# ──────────────────────────────────────────────────────────────────────────────
# Convenience evaluator
# ──────────────────────────────────────────────────────────────────────────────

def evaluate_model(
    model_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_features: int,
    print_report: bool = True,
) -> Dict[str, float]:
    """
    Compute and optionally print a full evaluation report.

    Returns
    -------
    dict with keys: mse, rmse, mae, r2, adj_r2
    """
    results = {
        "model"  : model_name,
        "mse"    : mse(y_true, y_pred),
        "rmse"   : rmse(y_true, y_pred),
        "mae"    : mae(y_true, y_pred),
        "r2"     : r_squared(y_true, y_pred),
        "adj_r2" : adjusted_r2(y_true, y_pred, n_features),
    }

    if print_report:
        print(f"\n{'─' * 48}")
        print(f"  Model : {model_name}")
        print(f"{'─' * 48}")
        print(f"  MSE      : {results['mse']:>10.4f}  pts²")
        print(f"  RMSE     : {results['rmse']:>10.4f}  pts")
        print(f"  MAE      : {results['mae']:>10.4f}  pts")
        print(f"  R²       : {results['r2']:>10.4f}")
        print(f"  Adj. R²  : {results['adj_r2']:>10.4f}")
        print(f"{'─' * 48}\n")

    return results


def compare_models(results_list: list, sort_by: str = "rmse") -> None:
    """
    Print a ranked comparison table from a list of evaluate_model dicts.

    Parameters
    ----------
    results_list : list of dicts returned by evaluate_model()
    sort_by      : metric to rank by ('rmse', 'r2', 'mae', etc.)
    """
    ascending = sort_by != "r2"  # lower is better for error metrics
    ranked = sorted(results_list, key=lambda d: d[sort_by], reverse=not ascending)

    print("\n" + "═" * 72)
    print(f"  {'MODEL':<28} {'MSE':>9} {'RMSE':>9} {'MAE':>9} {'R²':>8} {'Adj.R²':>8}")
    print("═" * 72)
    for i, r in enumerate(ranked):
        medal = ["🥇", "🥈", "🥉", "  "][min(i, 3)]
        print(
            f"  {medal} {r['model']:<26} "
            f"{r['mse']:>9.4f} {r['rmse']:>9.4f} "
            f"{r['mae']:>9.4f} {r['r2']:>8.4f} {r['adj_r2']:>8.4f}"
        )
    print("═" * 72 + "\n")
