"""
cross_validation.py
===================
SportIQ — NBA Score Prediction Project

K-Fold Cross-Validation implemented from scratch using NumPy only.

Why Cross-Validation?
---------------------
A single train/test split gives ONE estimate of model performance.
If we got lucky (or unlucky) with that particular split, our estimate
is unreliable. Cross-validation gives k independent estimates and
reports the mean ± std — a statistically robust comparison.

K-Fold Algorithm
----------------
1. Shuffle dataset randomly (once, with fixed seed).
2. Split into k equal-sized "folds".
3. For i = 1..k:
       train on all folds EXCEPT fold i
       evaluate on fold i
4. Return mean and std of the k metric scores.
"""

import numpy as np
from typing import Dict, List, Tuple
from src.evaluation.metrics import mse, rmse, r_squared


class KFoldCV:
    """
    K-Fold Cross-Validation runner.

    Parameters
    ----------
    k           : int  — Number of folds (default 5).
    shuffle     : bool — Shuffle data before splitting (default True).
    random_seed : int  — Reproducibility seed.
    """

    def __init__(self, k: int = 5, shuffle: bool = True, random_seed: int = 42) -> None:
        self.k           = k
        self.shuffle     = shuffle
        self.random_seed = random_seed

    def get_folds(self, n: int) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Generate (train_indices, val_indices) for each fold."""
        indices = np.arange(n)
        if self.shuffle:
            rng = np.random.default_rng(self.random_seed)
            rng.shuffle(indices)

        fold_sizes = np.full(self.k, n // self.k)
        fold_sizes[: n % self.k] += 1
        fold_boundaries = np.concatenate([[0], np.cumsum(fold_sizes)])

        folds = []
        for i in range(self.k):
            val_idx   = indices[fold_boundaries[i] : fold_boundaries[i + 1]]
            train_idx = np.concatenate([
                indices[:fold_boundaries[i]],
                indices[fold_boundaries[i + 1]:]
            ])
            folds.append((train_idx, val_idx))
        return folds

    def evaluate(self, model_class, model_kwargs: dict,
                 X: np.ndarray, y: np.ndarray) -> Dict:
        """Run k-fold CV for a model class. Returns dict of scores."""
        folds = self.get_folds(len(X))
        rmse_scores, r2_scores, mse_scores = [], [], []

        for train_idx, val_idx in folds:
            X_tr,  y_tr  = X[train_idx], y[train_idx]
            X_val, y_val = X[val_idx],   y[val_idx]

            model = model_class(**model_kwargs)
            model.fit(X_tr, y_tr)
            y_pred = model.predict(X_val)

            rmse_scores.append(rmse(y_val, y_pred))
            r2_scores.append(r_squared(y_val, y_pred))
            mse_scores.append(mse(y_val, y_pred))

        return {
            "rmse_scores" : np.array(rmse_scores),
            "r2_scores"   : np.array(r2_scores),
            "mse_scores"  : np.array(mse_scores),
            "mean_rmse"   : float(np.mean(rmse_scores)),
            "std_rmse"    : float(np.std(rmse_scores)),
            "mean_r2"     : float(np.mean(r2_scores)),
            "std_r2"      : float(np.std(r2_scores)),
            "mean_mse"    : float(np.mean(mse_scores)),
        }

    def compare_models(self, models: List[Tuple], X: np.ndarray, y: np.ndarray) -> List[Dict]:
        """Run CV for multiple (name, class, kwargs) tuples."""
        all_results = []
        for name, model_class, model_kwargs in models:
            print(f"  Cross-validating: {name} ...", end="", flush=True)
            result = self.evaluate(model_class, model_kwargs, X, y)
            result["model_name"] = name
            all_results.append(result)
            print(f"  RMSE = {result['mean_rmse']:.4f} ± {result['std_rmse']:.4f}")
        return all_results

    @staticmethod
    def print_report(results: List[Dict]) -> None:
        """Print formatted CV comparison table."""
        ranked = sorted(results, key=lambda d: d["mean_rmse"])
        print("\n" + "═" * 70)
        print(f"  {'MODEL':<26} {'RMSE (mean±std)':>20} {'R² (mean±std)':>20}")
        print("═" * 70)
        medals = ["🥇", "🥈", "🥉"] + ["  "] * 10
        for i, r in enumerate(ranked):
            print(
                f"  {medals[i]} {r['model_name']:<24} "
                f"{r['mean_rmse']:>8.4f} ± {r['std_rmse']:.4f}   "
                f"{r['mean_r2']:>8.4f} ± {r['std_r2']:.4f}"
            )
        print("═" * 70 + "\n")
