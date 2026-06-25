"""
linear_regression.py
====================
SportIQ — NBA Score Prediction Project

Linear Regression implemented from scratch using NumPy only.

Mathematical Foundation
-----------------------
We model the relationship:

    ŷ = Xw + b  →  (with bias absorbed into X)  ŷ = X̃w̃

Objective: minimise the Mean Squared Error (MSE) cost function:

    J(w) = (1/2n) ‖y − Xw‖²
         = (1/2n) Σᵢ (yᵢ − wᵀxᵢ)²

Closed-Form Solution — The Normal Equation
------------------------------------------
Setting ∂J/∂w = 0:

    ∂J/∂w = -(1/n) Xᵀ(y − Xw) = 0
    ⟹  XᵀXw = Xᵀy
    ⟹  w* = (XᵀX)⁻¹ Xᵀy

This is the exact optimal solution — no iteration required.

Why this is powerful: in one matrix operation we find the globally
optimal weights.  No learning rate, no epochs, no risk of non-convergence.

Limitation: (XᵀX) must be invertible (no perfectly correlated features).
We use np.linalg.lstsq as a numerically stable alternative to direct
inversion, which handles near-singular cases gracefully.

Complexity: O(n·p + p³)  where p = number of features.
For p ~ 17 (our project) this is instantaneous.
"""

import numpy as np
from typing import Optional


class LinearRegression:
    """
    Ordinary Least Squares Linear Regression.

    Solves the Normal Equation:  w* = (XᵀX)⁻¹ Xᵀy

    Parameters
    ----------
    fit_intercept : bool
        If True (default), a bias column of ones is prepended to X
        before solving, so the model learns:  ŷ = w₀ + w₁x₁ + … + wₚxₚ

    Attributes (post-fit)
    ---------------------
    coef_      : np.ndarray  shape (n_features,)  — learned weights w₁…wₚ
    intercept_ : float                            — learned bias w₀
    weights_   : np.ndarray  shape (n_features+1,) — [w₀, w₁…wₚ] combined
    """

    def __init__(self, fit_intercept: bool = True) -> None:
        self.fit_intercept = fit_intercept
        self.coef_: Optional[np.ndarray] = None
        self.intercept_: float = 0.0
        self.weights_: Optional[np.ndarray] = None

    # ── public API ────────────────────────────────────────────────────────────

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearRegression":
        """
        Solve the Normal Equation on training data.

        Parameters
        ----------
        X : np.ndarray  shape (n_samples, n_features)
        y : np.ndarray  shape (n_samples,)

        Returns self for method chaining.
        """
        X_b = self._add_bias(X)  # (n, p+1)

        # np.linalg.lstsq is numerically stabler than np.linalg.inv(X_b.T @ X_b) @ X_b.T @ y
        # It uses SVD internally — handles ill-conditioned XᵀX gracefully.
        self.weights_, _, _, _ = np.linalg.lstsq(X_b, y, rcond=None)

        self.intercept_ = self.weights_[0]
        self.coef_      = self.weights_[1:]
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Compute predictions  ŷ = X̃w̃

        Parameters
        ----------
        X : np.ndarray  shape (n_samples, n_features)

        Returns
        -------
        np.ndarray  shape (n_samples,)
        """
        self._check_fitted()
        return self._add_bias(X) @ self.weights_

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Return R² on the given data."""
        y_pred = self.predict(X)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2)
        return 1.0 - ss_res / ss_tot

    def get_feature_importance(self, feature_names: list) -> dict:
        """
        Return absolute coefficient magnitudes as a proxy for importance.
        Note: only meaningful after StandardScaling — raw coefficients are
        scale-dependent and not directly comparable across features.
        """
        self._check_fitted()
        return {name: abs(w) for name, w in zip(feature_names, self.coef_)}

    # ── private ───────────────────────────────────────────────────────────────

    def _add_bias(self, X: np.ndarray) -> np.ndarray:
        """Prepend a column of ones to absorb the intercept into w."""
        if self.fit_intercept:
            return np.column_stack([np.ones(len(X)), X])
        return X

    def _check_fitted(self) -> None:
        if self.weights_ is None:
            raise RuntimeError("Model not fitted. Call fit() first.")

    # ── dunder ────────────────────────────────────────────────────────────────

    def __repr__(self) -> str:
        status = "fitted" if self.weights_ is not None else "unfitted"
        return f"LinearRegression(fit_intercept={self.fit_intercept}) [{status}]"
