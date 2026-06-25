"""
decision_tree_regressor.py
==========================
SportIQ — NBA Score Prediction Project

Decision Tree Regressor implemented from scratch using NumPy.

Mathematical Foundation
-----------------------
A Decision Tree partitions the feature space into rectangular regions,
predicting the mean target value within each region.

This is fundamentally different from our linear models:
  • Linear models: global function ŷ = wᵀx  (one rule everywhere)
  • Decision Tree: piecewise constant function (different rule per region)

Split Criterion — Variance Reduction
-------------------------------------
At each node we find the (feature, threshold) pair that best reduces
the weighted variance of the target in the child nodes:

    Gain = Var(parent) − [n_L/n · Var(left) + n_R/n · Var(right)]

where Var(S) = (1/|S|) Σᵢ (yᵢ − ȳ)²

We choose the split that MAXIMISES gain — i.e. the split that makes
the children as "pure" (low variance) as possible.

Why Variance Reduction?
------------------------
In regression, "purity" means the target values in a node are similar
to each other (low spread). A pure leaf predicts its mean value
accurately for all samples that reach it.

Recursive Algorithm
-------------------
    build(X, y):
        if stopping condition: return Leaf(mean(y))
        for each feature j:
            for each threshold t (= each unique value of x_j):
                compute Gain(j, t)
        pick best (j*, t*)
        split X into left (X[:, j*] ≤ t*) and right
        node.left  = build(X_left,  y_left)
        node.right = build(X_right, y_right)
        return node

Stopping Conditions (prevent overfitting)
-----------------------------------------
  • max_depth     : tree too deep → memorises training noise
  • min_samples_split : node too small → unreliable statistics
  • min_variance  : variance already near zero → no benefit in splitting

Prediction
----------
For a new sample x, traverse from root:
  at each node: if x[feature] ≤ threshold → go left, else → go right
  at leaf: return mean(y_train at this leaf)
"""

import numpy as np
from typing import Optional


# ──────────────────────────────────────────────────────────────────────────────
# Internal node/leaf representation
# ──────────────────────────────────────────────────────────────────────────────

class _Node:
    """A single node in the decision tree (either internal or leaf)."""
    __slots__ = [
        "feature_index", "threshold", "value",
        "left", "right", "is_leaf",
        "n_samples", "variance", "gain",
    ]

    def __init__(
        self,
        feature_index: Optional[int] = None,
        threshold: Optional[float]   = None,
        value: Optional[float]       = None,
        left:  Optional["_Node"]     = None,
        right: Optional["_Node"]     = None,
        n_samples: int               = 0,
        variance: float              = 0.0,
        gain: float                  = 0.0,
    ) -> None:
        self.feature_index = feature_index
        self.threshold     = threshold
        self.value         = value
        self.left          = left
        self.right         = right
        self.is_leaf       = (value is not None)
        self.n_samples     = n_samples
        self.variance      = variance
        self.gain          = gain


# ──────────────────────────────────────────────────────────────────────────────
# DecisionTreeRegressor
# ──────────────────────────────────────────────────────────────────────────────

class DecisionTreeRegressor:
    """
    Decision Tree Regressor — recursive binary splitting on variance reduction.

    Parameters
    ----------
    max_depth         : int   — Maximum tree depth. Deeper = more overfit.
                                Typical values: 3–8 for regression.
    min_samples_split : int   — Minimum samples required to attempt a split.
    min_samples_leaf  : int   — Minimum samples required in a leaf.
    min_variance      : float — Stop splitting if node variance < this.
    n_thresholds      : int   — Number of threshold candidates per feature.
                                Lower = faster (approximate); None = exact.

    Attributes (post-fit)
    ---------------------
    root_            : _Node  — Root of the built tree
    n_leaves_        : int    — Total number of leaf nodes
    feature_importances_ : np.ndarray — Variance reduction per feature (normalised)
    """

    def __init__(
        self,
        max_depth: int         = 5,
        min_samples_split: int = 10,
        min_samples_leaf: int  = 5,
        min_variance: float    = 1e-4,
        n_thresholds: int      = 50,
    ) -> None:
        self.max_depth         = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf  = min_samples_leaf
        self.min_variance      = min_variance
        self.n_thresholds      = n_thresholds

        self.root_: Optional[_Node]              = None
        self.n_leaves_: int                      = 0
        self.feature_importances_: Optional[np.ndarray] = None
        self._n_features: int                    = 0
        self._importance_accumulator: Optional[np.ndarray] = None

    # ── public API ────────────────────────────────────────────────────────────

    def fit(self, X: np.ndarray, y: np.ndarray) -> "DecisionTreeRegressor":
        """Build the decision tree from training data."""
        self._n_features = X.shape[1]
        self._importance_accumulator = np.zeros(self._n_features)
        self.n_leaves_ = 0

        self.root_ = self._build(X, y, depth=0)

        # Normalise feature importances to sum to 1
        total = self._importance_accumulator.sum()
        if total > 0:
            self.feature_importances_ = self._importance_accumulator / total
        else:
            self.feature_importances_ = np.zeros(self._n_features)

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict by traversing the tree for each sample."""
        self._check_fitted()
        return np.array([self._traverse(x, self.root_) for x in X])

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """R² on given data."""
        y_pred = self.predict(X)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2)
        return float(1.0 - ss_res / ss_tot)

    def print_tree(self, feature_names: Optional[list] = None, depth: int = 0) -> None:
        """Recursively print a text representation of the tree (first 3 levels)."""
        self._check_fitted()
        self._print_node(self.root_, feature_names, depth=0, max_display=3)

    # ── tree building ─────────────────────────────────────────────────────────

    def _build(self, X: np.ndarray, y: np.ndarray, depth: int) -> _Node:
        """
        Recursively build the tree.
        Returns a leaf if stopping condition is met, otherwise an internal node.
        """
        n_samples = len(y)
        node_variance = float(np.var(y)) if n_samples > 1 else 0.0

        # ── Stopping conditions → make a leaf ──────────────────────────────
        if (
            depth >= self.max_depth
            or n_samples < self.min_samples_split
            or node_variance < self.min_variance
        ):
            self.n_leaves_ += 1
            return _Node(value=float(np.mean(y)), n_samples=n_samples, variance=node_variance)

        # ── Find best split ─────────────────────────────────────────────────
        best_gain, best_feat, best_thresh = -np.inf, None, None
        best_left_mask = None

        for j in range(X.shape[1]):
            thresholds = self._candidate_thresholds(X[:, j])
            for t in thresholds:
                left_mask  = X[:, j] <= t
                right_mask = ~left_mask

                n_l = left_mask.sum()
                n_r = right_mask.sum()

                # Enforce minimum leaf size
                if n_l < self.min_samples_leaf or n_r < self.min_samples_leaf:
                    continue

                var_l = float(np.var(y[left_mask]))  if n_l > 1 else 0.0
                var_r = float(np.var(y[right_mask])) if n_r > 1 else 0.0

                # Weighted variance reduction
                gain = node_variance - (n_l / n_samples * var_l + n_r / n_samples * var_r)

                if gain > best_gain:
                    best_gain      = gain
                    best_feat      = j
                    best_thresh    = t
                    best_left_mask = left_mask

        # If no valid split found → make a leaf
        if best_feat is None or best_gain <= 0:
            self.n_leaves_ += 1
            return _Node(value=float(np.mean(y)), n_samples=n_samples, variance=node_variance)

        # Accumulate feature importance (weighted gain × n_samples)
        self._importance_accumulator[best_feat] += best_gain * n_samples

        # ── Recurse ──────────────────────────────────────────────────────────
        right_mask = ~best_left_mask
        left_child  = self._build(X[best_left_mask],  y[best_left_mask],  depth + 1)
        right_child = self._build(X[right_mask], y[right_mask], depth + 1)

        return _Node(
            feature_index = best_feat,
            threshold     = best_thresh,
            left          = left_child,
            right         = right_child,
            n_samples     = n_samples,
            variance      = node_variance,
            gain          = best_gain,
        )

    # ── prediction ────────────────────────────────────────────────────────────

    def _traverse(self, x: np.ndarray, node: _Node) -> float:
        """Traverse tree for a single sample x, return leaf value."""
        if node.is_leaf:
            return node.value
        if x[node.feature_index] <= node.threshold:
            return self._traverse(x, node.left)
        return self._traverse(x, node.right)

    # ── helpers ───────────────────────────────────────────────────────────────

    def _candidate_thresholds(self, feature_col: np.ndarray) -> np.ndarray:
        """
        Generate threshold candidates.
        Using percentile-based candidates (rather than all unique values)
        makes the tree build O(n_thresholds × p) instead of O(n × p) per node.
        """
        unique = np.unique(feature_col)
        if len(unique) <= self.n_thresholds:
            # Use midpoints between consecutive unique values
            return (unique[:-1] + unique[1:]) / 2.0
        # Sample n_thresholds quantile-based thresholds
        quantiles = np.linspace(0, 100, self.n_thresholds + 2)[1:-1]
        return np.percentile(feature_col, quantiles)

    def _print_node(self, node: _Node, names, depth: int, max_display: int) -> None:
        indent = "    " * depth
        if depth > max_display:
            return
        if node.is_leaf:
            print(f"{indent}└── LEAF: predict {node.value:.2f}  (n={node.n_samples})")
        else:
            fname = names[node.feature_index] if names else f"X[{node.feature_index}]"
            print(f"{indent}├── [{fname} ≤ {node.threshold:.4f}]  "
                  f"gain={node.gain:.4f}  n={node.n_samples}")
            self._print_node(node.left,  names, depth + 1, max_display)
            self._print_node(node.right, names, depth + 1, max_display)

    def _check_fitted(self) -> None:
        if self.root_ is None:
            raise RuntimeError("Model not fitted. Call fit() first.")

    def __repr__(self) -> str:
        return (f"DecisionTreeRegressor("
                f"max_depth={self.max_depth}, "
                f"min_samples_split={self.min_samples_split})")
