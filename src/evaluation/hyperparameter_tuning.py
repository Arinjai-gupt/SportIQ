"""
hyperparameter_tuning.py
========================
SportIQ — NBA Score Prediction Project

Grid search for optimal alpha in Ridge and Lasso,
plus regularisation path computation for the path plot.
All from scratch — no sklearn GridSearchCV.
"""

import numpy as np
from typing import Dict, List, Tuple
from src.evaluation.cross_validation import KFoldCV


class AlphaGridSearch:
    """
    Cross-validated grid search over regularisation strength alpha.

    Parameters
    ----------
    alphas      : array-like — Candidate alpha values to search.
    k           : int        — CV folds (default 5).
    random_seed : int        — Reproducibility.

    Usage
    -----
        gs = AlphaGridSearch(alphas=np.logspace(-3, 2, 30))
        best_alpha, results = gs.fit(RidgeRegression, {"solver":"closed_form"}, X, y)
    """

    def __init__(
        self,
        alphas: np.ndarray = None,
        k: int = 5,
        random_seed: int = 42,
    ) -> None:
        self.alphas      = alphas if alphas is not None else np.logspace(-3, 2, 30)
        self.k           = k
        self.random_seed = random_seed
        self.results_: List[Dict] = []
        self.best_alpha_: float   = None
        self.best_rmse_: float    = float("inf")

    def fit(
        self,
        model_class,
        base_kwargs: dict,
        X: np.ndarray,
        y: np.ndarray,
    ) -> Tuple[float, List[Dict]]:
        """
        Search over self.alphas, pick the one with lowest CV RMSE.

        Returns
        -------
        best_alpha : float
        results    : list of dicts with alpha, mean_rmse, std_rmse, mean_r2
        """
        cv = KFoldCV(k=self.k, random_seed=self.random_seed)
        self.results_ = []

        for alpha in self.alphas:
            kwargs = {**base_kwargs, "alpha": float(alpha)}
            scores = cv.evaluate(model_class, kwargs, X, y)
            self.results_.append({
                "alpha"     : float(alpha),
                "mean_rmse" : scores["mean_rmse"],
                "std_rmse"  : scores["std_rmse"],
                "mean_r2"   : scores["mean_r2"],
            })
            if scores["mean_rmse"] < self.best_rmse_:
                self.best_rmse_  = scores["mean_rmse"]
                self.best_alpha_ = float(alpha)

        return self.best_alpha_, self.results_

    def print_report(self) -> None:
        """Print top 5 alpha candidates."""
        ranked = sorted(self.results_, key=lambda d: d["mean_rmse"])
        print(f"\n  Best alpha : {self.best_alpha_:.6f}")
        print(f"  Best RMSE  : {self.best_rmse_:.4f}")
        print(f"\n  Top 5 candidates:")
        print(f"  {'Alpha':>12}  {'RMSE mean':>10}  {'RMSE std':>10}  {'R²':>8}")
        print(f"  {'─'*46}")
        for r in ranked[:5]:
            print(f"  {r['alpha']:>12.6f}  {r['mean_rmse']:>10.4f}  "
                  f"{r['std_rmse']:>10.4f}  {r['mean_r2']:>8.4f}")


def compute_regularisation_path(
    model_class,
    base_kwargs: dict,
    X: np.ndarray,
    y: np.ndarray,
    alphas: np.ndarray = None,
    feature_names: List[str] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute how coefficients change across a range of alpha values.

    This produces the data for the Regularisation Path Plot —
    one of the most visually impressive and theoretically rich
    plots in a regularisation project.

    Returns
    -------
    alphas       : np.ndarray shape (n_alphas,)
    coef_matrix  : np.ndarray shape (n_alphas, n_features)
                   coef_matrix[i, j] = coefficient of feature j at alphas[i]
    """
    if alphas is None:
        alphas = np.logspace(-3, 2, 60)

    coef_rows = []
    for alpha in alphas:
        kwargs = {**base_kwargs, "alpha": float(alpha)}
        model  = model_class(**kwargs)
        model.fit(X, y)
        coef_rows.append(model.coef_.copy())

    return alphas, np.array(coef_rows)
