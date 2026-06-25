"""
feature_engineer.py
===================
SportIQ — NBA Score Prediction Project

Responsibility
--------------
Transforms raw cleaned feature arrays into model-ready inputs.

What this module does
---------------------
1. StandardScaler (from scratch)  — zero-mean, unit-variance normalisation.
   Why?  Ridge/Lasso regularisation penalises large coefficients, so features
   on wildly different scales would be unfairly penalised. Linear/Ridge/Lasso
   all benefit from scaling; our Decision Tree does not, but we scale anyway
   for a fair apples-to-apples comparison.

2. Domain cross-features           — NBA-informed interaction terms.
   Why?  Raw percentages don't tell the whole story. The *differential*
   between home and away efficiency is often more predictive than either alone.

3. Polynomial features (degree 2)  — captures non-linear relationships without
   switching to a non-linear model.  Used as an optional bonus layer.

Design: fit() on training data ONLY → transform() on both.
This is the critical pattern that prevents data leakage.
"""

import numpy as np
from typing import Optional


# ──────────────────────────────────────────────────────────────────────────────
# StandardScaler (NumPy — no sklearn)
# ──────────────────────────────────────────────────────────────────────────────

class StandardScaler:
    """
    Standardises features to zero mean and unit variance.

    Mathematics
    -----------
    For each feature j:
        z = (x - μ_j) / σ_j

    where μ_j and σ_j are computed ONLY from the training set.

    Attributes (post-fit)
    ---------------------
    mean_   : np.ndarray shape (n_features,)
    scale_  : np.ndarray shape (n_features,)  — std dev, clipped at 1e-8
    """

    def __init__(self) -> None:
        self.mean_: Optional[np.ndarray]  = None
        self.scale_: Optional[np.ndarray] = None
        self._fitted: bool = False

    def fit(self, X: np.ndarray) -> "StandardScaler":
        """Compute mean and std from training data."""
        self.mean_  = X.mean(axis=0)
        self.scale_ = X.std(axis=0)
        # Clip to avoid division-by-zero for constant features
        self.scale_ = np.where(self.scale_ < 1e-8, 1.0, self.scale_)
        self._fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Apply learned scaling to any split."""
        self._check_fitted()
        return (X - self.mean_) / self.scale_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """Convenience: fit on X, then transform X."""
        return self.fit(X).transform(X)

    def inverse_transform(self, X_scaled: np.ndarray) -> np.ndarray:
        """Reverse scaling — useful for interpretability."""
        self._check_fitted()
        return X_scaled * self.scale_ + self.mean_

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("Call fit() before transform().")


# ──────────────────────────────────────────────────────────────────────────────
# FeatureEngineer
# ──────────────────────────────────────────────────────────────────────────────

class FeatureEngineer:
    """
    Orchestrates domain feature creation and scaling.

    Parameters
    ----------
    add_interactions : bool — Add NBA-domain cross-features (default True).
    add_polynomial   : bool — Add degree-2 polynomial features (default False).
                              Enable for the bonus polynomial regression demo.

    Usage
    -----
        fe = FeatureEngineer(add_interactions=True)
        X_train_proc = fe.fit_transform(X_train)
        X_test_proc  = fe.transform(X_test)
        print(fe.feature_names)   # list of all feature names after engineering
    """

    def __init__(
        self,
        add_interactions: bool = True,
        add_polynomial: bool = False,
    ) -> None:
        self.add_interactions = add_interactions
        self.add_polynomial   = add_polynomial
        self.scaler = StandardScaler()
        self.feature_names: list = []
        self._base_names: list = []

    def fit_transform(self, X: np.ndarray, base_names: list) -> np.ndarray:
        """
        Fit on training data and return transformed array.

        Parameters
        ----------
        X          : raw feature matrix (n_samples, n_raw_features)
        base_names : list of column names matching X's columns
        """
        self._base_names = base_names
        X_eng, names = self._engineer(X, base_names)
        self.feature_names = names
        X_scaled = self.scaler.fit_transform(X_eng)
        return X_scaled

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Apply the same engineering + scaling learned from training data."""
        X_eng, _ = self._engineer(X, self._base_names)
        return self.scaler.transform(X_eng)

    # ── private ───────────────────────────────────────────────────────────────

    def _engineer(self, X: np.ndarray, names: list):
        """
        Build engineered features.

        NBA Domain Cross-Features
        -------------------------
        Assuming column order from data_loader.RAW_FEATURE_COLS:
          [0] FG_PCT_home   [1] FT_PCT_home   [2] FG3_PCT_home
          [3] AST_home      [4] REB_home
          [5] FG_PCT_away   [6] FT_PCT_away   [7] FG3_PCT_away
          [8] AST_away      [9] REB_away

        Interaction rationale:
        - FG differential: home shooting efficiency vs. away defence proxy
        - REB differential: rebounding margin is a strong game-flow indicator
        - AST ratio: team ball movement quality
        - Combined shooting: 2PT + 3PT + FT composite efficiency
        """
        cols = []
        col_names = list(names)

        # Always start with original columns
        cols.append(X)

        if self.add_interactions and X.shape[1] >= 10:
            fg_diff  = X[:, 0] - X[:, 5]          # Home FG% − Away FG%
            reb_diff = X[:, 4] - X[:, 9]           # Home REB − Away REB
            ast_diff = X[:, 3] - X[:, 8]           # Home AST − Away AST
            fg3_diff = X[:, 2] - X[:, 7]           # Home 3P% − Away 3P%

            # Home composite shooting efficiency
            home_shooting = (X[:, 0] + X[:, 1] + X[:, 2]) / 3.0
            away_shooting = (X[:, 5] + X[:, 6] + X[:, 7]) / 3.0
            shooting_gap  = home_shooting - away_shooting

            interaction_block = np.column_stack([
                fg_diff, reb_diff, ast_diff, fg3_diff,
                home_shooting, away_shooting, shooting_gap,
            ])
            cols.append(interaction_block)
            col_names += [
                "fg_pct_diff", "reb_diff", "ast_diff", "fg3_pct_diff",
                "home_shooting_composite", "away_shooting_composite",
                "shooting_gap",
            ]

        X_out = np.hstack(cols)

        if self.add_polynomial:
            X_out, col_names = self._polynomial_features(X_out, col_names, degree=2)

        return X_out, col_names

    @staticmethod
    def _polynomial_features(
        X: np.ndarray, names: list, degree: int = 2
    ):
        """
        Generate degree-2 polynomial features: x_i² and x_i * x_j.

        Note: Only applied to the first 6 features to prevent combinatorial
        explosion (with 17 features, full degree-2 gives 153 additional cols).
        We cap at 6 base features → 6 square + 15 cross = 21 extra columns.
        """
        n_base = min(6, X.shape[1])
        X_base = X[:, :n_base]
        poly_cols = [X]
        poly_names = list(names)

        # Squared terms
        for i in range(n_base):
            poly_cols.append(X_base[:, i:i+1] ** 2)
            poly_names.append(f"{names[i]}^2")

        # Cross terms
        for i in range(n_base):
            for j in range(i + 1, n_base):
                poly_cols.append((X_base[:, i] * X_base[:, j]).reshape(-1, 1))
                poly_names.append(f"{names[i]}×{names[j]}")

        return np.hstack(poly_cols), poly_names
