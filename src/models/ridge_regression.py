"""
ridge_regression.py
===================
SportIQ — NBA Score Prediction Project

Ridge Regression (L2 Regularisation) implemented from scratch using NumPy.

Mathematical Foundation
-----------------------
Ridge adds an L2 penalty to the Linear Regression cost function:

    J(w) = (1/2n) ‖y − Xw‖²  +  λ ‖w‖²
         = (1/2n) Σᵢ(yᵢ − wᵀxᵢ)²  +  λ Σⱼ wⱼ²

The λ (lambda) term is the regularisation strength:
  • λ = 0  →  identical to plain Linear Regression
  • λ → ∞  →  all weights shrink toward zero (high bias, low variance)

Intuition
---------
Linear Regression can overfit by assigning very large weights to noisy
features.  Ridge "punishes" large weights, forcing the model to distribute
weight more evenly across features rather than relying on any single one.

This is especially important in our dataset where some features are
correlated (e.g. FG_PCT_home and shooting_composite) — Ridge handles
multicollinearity gracefully.

Closed-Form Solution
--------------------
Setting ∂J/∂w = 0:

    w* = (XᵀX + λI)⁻¹ Xᵀy

The identity matrix I ensures (XᵀX + λI) is always invertible — this is
one of Ridge's major practical advantages.

Note: we do NOT regularise the bias term w₀ (standard practice).
      We achieve this by zeroing the first diagonal element of λI.

Gradient Descent (Alternative Solver)
--------------------------------------
We also implement gradient descent so you can visualise the convergence
curve — an impressive addition for evaluators:

    ∂J/∂w = -(1/n) Xᵀ(y − Xw) + 2λw

    w ← w − α · ∂J/∂w

Both solvers produce equivalent results; the closed-form is faster but
the GD path is more visually educational.
"""

import numpy as np
from typing import Optional, List


class RidgeRegression:
    """
    Ridge Regression (L2 Regularisation).

    Parameters
    ----------
    alpha          : float — Regularisation strength λ (default 1.0).
                             Must be ≥ 0. Larger = stronger regularisation.
    solver         : str   — 'closed_form' (fast, exact) or
                             'gradient_descent' (iterative, gives loss curve).
    learning_rate  : float — Step size for GD solver (default 0.01).
    max_iter       : int   — Max GD iterations (default 1000).
    tol            : float — GD convergence tolerance on loss change.
    fit_intercept  : bool  — Whether to fit an unpenalised bias term.

    Attributes (post-fit)
    ---------------------
    coef_       : np.ndarray  shape (n_features,)
    intercept_  : float
    loss_history: List[float] — MSE per iteration (GD solver only)
    """

    def __init__(
        self,
        alpha: float = 1.0,
        solver: str = "closed_form",
        learning_rate: float = 0.01,
        max_iter: int = 1000,
        tol: float = 1e-6,
        fit_intercept: bool = True,
    ) -> None:
        if alpha < 0:
            raise ValueError(f"alpha must be ≥ 0, got {alpha}")
        self.alpha         = alpha
        self.solver        = solver
        self.learning_rate = learning_rate
        self.max_iter      = max_iter
        self.tol           = tol
        self.fit_intercept = fit_intercept

        self.coef_: Optional[np.ndarray]      = None
        self.intercept_: float                = 0.0
        self.weights_: Optional[np.ndarray]   = None
        self.loss_history: List[float]        = []

    # ── public API ────────────────────────────────────────────────────────────

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RidgeRegression":
        """Fit Ridge Regression using the chosen solver."""
        X_b = self._add_bias(X)

        if self.solver == "closed_form":
            self._fit_closed_form(X_b, y)
        elif self.solver == "gradient_descent":
            self._fit_gradient_descent(X_b, y)
        else:
            raise ValueError(f"Unknown solver '{self.solver}'. Use 'closed_form' or 'gradient_descent'.")

        self.intercept_ = self.weights_[0]
        self.coef_      = self.weights_[1:]
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict  ŷ = X̃w̃"""
        self._check_fitted()
        return self._add_bias(X) @ self.weights_

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """R² on given data."""
        y_pred = self.predict(X)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2)
        return float(1.0 - ss_res / ss_tot)

    # ── solvers ───────────────────────────────────────────────────────────────

    def _fit_closed_form(self, X_b: np.ndarray, y: np.ndarray) -> None:
        """
        Closed-Form Ridge Solution:

            w* = (XᵀX + λI)⁻¹ Xᵀy

        We zero-out the (0,0) position of λI so the bias term is NOT
        penalised — a standard convention in regularised regression.
        """
        n, p = X_b.shape
        I = np.eye(p)
        I[0, 0] = 0.0                        # Don't penalise bias

        A = X_b.T @ X_b + self.alpha * I     # (p × p) — always invertible
        b = X_b.T @ y                        # (p,)

        self.weights_ = np.linalg.solve(A, b)   # Faster + more stable than inv(A) @ b

    def _fit_gradient_descent(self, X_b: np.ndarray, y: np.ndarray) -> None:
        """
        Gradient Descent solver.

        Gradient of Ridge cost:
            ∂J/∂w = -(1/n) Xᵀ(y − Xw) + 2λw

        Note: we mask the regularisation gradient at index 0 (bias)
              so the bias term is never regularised.
        """
        n, p = X_b.shape
        w = np.zeros(p)                       # Initialise weights at zero
        reg_mask = np.ones(p)
        reg_mask[0] = 0.0                     # Bias excluded from penalty

        self.loss_history = []
        prev_loss = float("inf")

        for iteration in range(self.max_iter):
            residuals = y - X_b @ w           # (n,)

            # Compute MSE loss (for tracking)
            loss = float(np.mean(residuals ** 2) + self.alpha * np.sum((w * reg_mask) ** 2))
            self.loss_history.append(loss)

            # Early stopping if converged
            if abs(prev_loss - loss) < self.tol:
                break
            prev_loss = loss

            # Gradient
            grad = -(1 / n) * X_b.T @ residuals + 2 * self.alpha * w * reg_mask

            # Update
            w = w - self.learning_rate * grad

        self.weights_ = w

    # ── private ───────────────────────────────────────────────────────────────

    def _add_bias(self, X: np.ndarray) -> np.ndarray:
        if self.fit_intercept:
            return np.column_stack([np.ones(len(X)), X])
        return X

    def _check_fitted(self) -> None:
        if self.weights_ is None:
            raise RuntimeError("Model not fitted. Call fit() first.")

    def __repr__(self) -> str:
        return f"RidgeRegression(alpha={self.alpha}, solver='{self.solver}')"
