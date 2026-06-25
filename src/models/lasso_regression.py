"""
lasso_regression.py
===================
SportIQ — NBA Score Prediction Project

Lasso Regression (L1 Regularisation) implemented from scratch using NumPy.

Mathematical Foundation
-----------------------
Lasso adds an L1 penalty to the cost function:

    J(w) = (1/2n) ‖y − Xw‖²  +  λ ‖w‖₁
         = (1/2n) Σᵢ(yᵢ − wᵀxᵢ)²  +  λ Σⱼ |wⱼ|

The critical difference from Ridge:  |wⱼ| vs wⱼ²

Intuition: Why L1 produces SPARSE solutions
-------------------------------------------
The L2 penalty (Ridge) creates a circular constraint region — it shrinks
ALL weights toward zero but rarely to exactly zero.

The L1 penalty (Lasso) creates a DIAMOND-shaped constraint region.
The corners of the diamond sit on the axes (where exactly one weight = 0).
The optimal solution is geometrically more likely to hit a corner →
many weights become exactly zero → automatic feature selection.

In our NBA context: Lasso might zero out FT_PCT_away entirely if it adds
no predictive value, while Ridge would just make it small. This is
powerful for interpretability and model compression.

Why Gradient Descent Fails for Lasso
-------------------------------------
The L1 term |w| is NOT differentiable at w = 0.
Standard GD requires gradients everywhere → cannot be directly applied.

Solution: Coordinate Descent with Soft Thresholding
----------------------------------------------------
Instead of updating all weights simultaneously, we update ONE weight at
a time while holding others fixed.

For each weight wⱼ, the sub-problem is:
    minimise  (1/2n) r_j² + λ|wⱼ|
    where r_j = yᵢ − Σ_{k≠j} wₖxᵢₖ  (partial residual)

This has an exact closed-form solution via the SOFT THRESHOLD operator:

    S(z, λ) = sign(z) · max(|z| − λ, 0)

Derivation of the update:
    ρⱼ = (1/n) Σᵢ xᵢⱼ · rᵢⱼ    (correlation of feature j with partial residual)
    wⱼ ← S(ρⱼ, λ)

Intuition of soft threshold:
  • If |ρⱼ| < λ  →  wⱼ = 0          (feature zeroed out — sparsity!)
  • If  ρⱼ > λ   →  wⱼ = ρⱼ − λ    (positive shrinkage)
  • If  ρⱼ < −λ  →  wⱼ = ρⱼ + λ    (negative shrinkage)
"""

import numpy as np
from typing import Optional, List


class LassoRegression:
    """
    Lasso Regression (L1 Regularisation) via Coordinate Descent.

    Parameters
    ----------
    alpha         : float — Regularisation strength λ (default 0.1).
                            Lasso is more sensitive to alpha than Ridge;
                            0.01–1.0 is a typical search range.
    max_iter      : int   — Max coordinate descent iterations (default 1000).
    tol           : float — Convergence tolerance on max weight change.
    fit_intercept : bool  — Unpenalised intercept term (default True).

    Attributes (post-fit)
    ---------------------
    coef_        : np.ndarray  shape (n_features,)
    intercept_   : float
    loss_history : List[float] — MSE per iteration
    n_nonzero_   : int — Number of non-zero coefficients (sparsity measure)
    """

    def __init__(
        self,
        alpha: float = 0.1,
        max_iter: int = 1000,
        tol: float = 1e-4,
        fit_intercept: bool = True,
    ) -> None:
        if alpha < 0:
            raise ValueError(f"alpha must be ≥ 0, got {alpha}")
        self.alpha         = alpha
        self.max_iter      = max_iter
        self.tol           = tol
        self.fit_intercept = fit_intercept

        self.coef_: Optional[np.ndarray]    = None
        self.intercept_: float              = 0.0
        self.loss_history: List[float]      = []
        self.n_nonzero_: int                = 0

    # ── public API ────────────────────────────────────────────────────────────

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LassoRegression":
        """
        Fit Lasso via Coordinate Descent with Soft Thresholding.

        Coordinate descent is guaranteed to converge for Lasso because
        each sub-problem (one weight at a time) is convex and has an
        exact closed-form solution.
        """
        n, p = X.shape
        w = np.zeros(p)          # feature weights (no bias yet)
        b = 0.0                  # intercept handled separately

        self.loss_history = []

        for iteration in range(self.max_iter):
            w_old = w.copy()

            # ── Update intercept (unpenalised) ─────────────────────────────
            if self.fit_intercept:
                b = np.mean(y - X @ w)

            # ── Coordinate descent over each feature ───────────────────────
            for j in range(p):
                # Partial residual: what's left after all other features
                residual_j = (y - b) - X @ w + X[:, j] * w[j]

                # Correlation of feature j with partial residual
                rho_j = (1 / n) * X[:, j] @ residual_j

                # Soft threshold — the heart of Lasso
                w[j] = self._soft_threshold(rho_j, self.alpha)

            # ── Track loss ─────────────────────────────────────────────────
            y_pred = X @ w + b
            mse    = float(np.mean((y - y_pred) ** 2))
            l1     = self.alpha * np.sum(np.abs(w))
            self.loss_history.append(mse + l1)

            # ── Convergence check ──────────────────────────────────────────
            if np.max(np.abs(w - w_old)) < self.tol:
                break

        self.coef_      = w
        self.intercept_ = b
        self.n_nonzero_ = int(np.sum(np.abs(w) > 1e-10))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """ŷ = Xw + b"""
        self._check_fitted()
        return X @ self.coef_ + self.intercept_

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """R² on given data."""
        y_pred = self.predict(X)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2)
        return float(1.0 - ss_res / ss_tot)

    def sparsity_report(self, feature_names: list) -> None:
        """Print which features were zeroed out by Lasso."""
        self._check_fitted()
        print(f"\n  Lasso Sparsity Report (α={self.alpha})")
        print(f"  {'─'*40}")
        print(f"  Non-zero features : {self.n_nonzero_} / {len(self.coef_)}")
        print(f"  {'─'*40}")
        for name, w in zip(feature_names, self.coef_):
            status = f"{w:+.6f}" if abs(w) > 1e-10 else "  0 (eliminated)"
            print(f"  {name:<30s}: {status}")
        print()

    # ── private ───────────────────────────────────────────────────────────────

    @staticmethod
    def _soft_threshold(rho: float, alpha: float) -> float:
        """
        Soft Threshold Operator:  S(ρ, λ) = sign(ρ) · max(|ρ| − λ, 0)

        This is the exact closed-form solution to:
            min_w  (1/2)(w − ρ)²  +  λ|w|

        Visual intuition:
           ρ ──────────────────────────────────────────►
           │        ╱    (values shrunk toward 0)
         w │   0___╱
           │      ↑
           │      λ (dead zone where w = 0)
        """
        if rho > alpha:
            return rho - alpha
        elif rho < -alpha:
            return rho + alpha
        else:
            return 0.0

    def _check_fitted(self) -> None:
        if self.coef_ is None:
            raise RuntimeError("Model not fitted. Call fit() first.")

    def __repr__(self) -> str:
        return f"LassoRegression(alpha={self.alpha}, max_iter={self.max_iter})"
