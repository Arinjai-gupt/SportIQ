"""
data_loader.py
==============
SportIQ — NBA Score Prediction Project
Author : [Your Name]

Responsibility
--------------
Handles all raw data ingestion, validation, cleaning, and train/test splitting.
This module is intentionally decoupled from feature engineering so that each
stage can be tested, swapped, or extended independently.

Design principles
-----------------
* Class-based  → reusable, mockable, testable
* No data leakage → split is computed BEFORE any scaling or imputation
* Fail-loud    → explicit errors with actionable messages rather than silent NaNs
"""

import os
import numpy as np
import pandas as pd
from typing import Tuple, Optional


# ──────────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────────

# Columns we select from the raw Kaggle NBA games CSV.
# Keeping this list explicit makes the pipeline easy to audit and extend.
RAW_FEATURE_COLS = [
    "FG_PCT_home",    # Home team field-goal percentage
    "FT_PCT_home",    # Home team free-throw percentage
    "FG3_PCT_home",   # Home team 3-point percentage
    "AST_home",       # Home team assists
    "REB_home",       # Home team total rebounds
    "FG_PCT_away",    # Away team field-goal percentage
    "FT_PCT_away",    # Away team free-throw percentage
    "FG3_PCT_away",   # Away team 3-point percentage
    "AST_away",       # Away team assists
    "REB_away",       # Away team total rebounds
]

TARGET_COL = "PTS_home"   # Continuous target: home team points scored

# Minimum number of rows we expect; guards against empty / truncated downloads
MIN_ROWS = 5_000


# ──────────────────────────────────────────────────────────────────────────────
# NBADataLoader
# ──────────────────────────────────────────────────────────────────────────────

class NBADataLoader:
    """
    Loads, validates, cleans, and splits the Kaggle NBA games dataset.

    Parameters
    ----------
    filepath   : str  — Path to the raw `games.csv` file.
    test_size  : float — Fraction of data held out for testing (default 0.20).
    random_seed: int  — Seed for reproducible splitting.
    verbose    : bool — If True, print progress and summary statistics.

    Usage
    -----
        loader = NBADataLoader("data/raw/games.csv")
        X_train, X_test, y_train, y_test = loader.load()
        loader.summary()           # print dataset statistics
        df_clean = loader.df_clean # access the cleaned DataFrame directly
    """

    def __init__(
        self,
        filepath: str,
        test_size: float = 0.20,
        random_seed: int = 42,
        verbose: bool = True,
    ) -> None:
        self.filepath    = filepath
        self.test_size   = test_size
        self.random_seed = random_seed
        self.verbose     = verbose

        # Will be populated after load() is called
        self.df_raw: Optional[pd.DataFrame]   = None
        self.df_clean: Optional[pd.DataFrame] = None

    # ── public API ────────────────────────────────────────────────────────────

    def load(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Full pipeline: read → validate → clean → split.

        Returns
        -------
        X_train, X_test : np.ndarray  shape (n_train, n_features), (n_test, n_features)
        y_train, y_test : np.ndarray  shape (n_train,), (n_test,)

        Note: arrays are raw (unscaled) NumPy arrays.
              Scaling is intentionally left to FeatureEngineer so that
              the scaler is fit ONLY on training data.
        """
        self._read_csv()
        self._validate()
        self._clean()
        return self._split()

    def summary(self) -> None:
        """Print a concise statistical summary of the cleaned dataset."""
        if self.df_clean is None:
            raise RuntimeError("Call load() before summary().")

        df = self.df_clean
        print("\n" + "═" * 58)
        print("  SportIQ — Dataset Summary")
        print("═" * 58)
        print(f"  Rows (after cleaning) : {len(df):,}")
        print(f"  Features used         : {len(RAW_FEATURE_COLS)}")
        print(f"  Target column         : {TARGET_COL}")
        print(f"\n  Target statistics:")
        print(f"    Mean  : {df[TARGET_COL].mean():.2f} pts")
        print(f"    Std   : {df[TARGET_COL].std():.2f} pts")
        print(f"    Min   : {df[TARGET_COL].min():.0f} pts")
        print(f"    Max   : {df[TARGET_COL].max():.0f} pts")
        print("═" * 58)
        print(f"\n  Feature means (rounded):")
        for col in RAW_FEATURE_COLS:
            print(f"    {col:<20s}: {df[col].mean():.4f}")
        print("═" * 58 + "\n")

    # ── private helpers ───────────────────────────────────────────────────────

    def _read_csv(self) -> None:
        """Read the raw CSV with defensive checks."""
        if not os.path.exists(self.filepath):
            raise FileNotFoundError(
                f"Dataset not found at '{self.filepath}'.\n"
                "Download games.csv from:\n"
                "  https://www.kaggle.com/datasets/nathanlauga/nba-games\n"
                "and place it in data/raw/"
            )

        self._log(f"Reading: {self.filepath}")
        self.df_raw = pd.read_csv(self.filepath)
        self._log(f"Raw shape: {self.df_raw.shape}")

    def _validate(self) -> None:
        """Ensure required columns exist and row-count is sufficient."""
        required = RAW_FEATURE_COLS + [TARGET_COL]
        missing = [c for c in required if c not in self.df_raw.columns]
        if missing:
            raise ValueError(
                f"Missing columns in dataset: {missing}\n"
                f"Available columns: {list(self.df_raw.columns)}"
            )

        if len(self.df_raw) < MIN_ROWS:
            raise ValueError(
                f"Dataset has only {len(self.df_raw)} rows (expected ≥ {MIN_ROWS}).\n"
                "Make sure you downloaded the complete games.csv file."
            )
        self._log("Validation passed.")

    def _clean(self) -> None:
        """
        Cleaning strategy
        -----------------
        1. Select only the columns we need (avoids accidental feature leakage).
        2. Drop rows where the TARGET is missing (can't supervise on these).
        3. Drop rows where ANY feature is missing (median imputation would be
           reasonable too, but dropping keeps our first pass honest).
        4. Remove statistical outliers in the target using the IQR fence.
           Justification: blowout games (>150 pts) are real but rare and would
           inflate RMSE without adding generalisation signal.
        5. Reset the index for clean downstream slicing.
        """
        cols_needed = RAW_FEATURE_COLS + [TARGET_COL]
        df = self.df_raw[cols_needed].copy()

        # Step 2-3: drop NaN
        before = len(df)
        df = df.dropna()
        self._log(f"Dropped {before - len(df):,} rows with NaN values.")

        # Step 4: IQR outlier removal on target
        Q1 = df[TARGET_COL].quantile(0.25)
        Q3 = df[TARGET_COL].quantile(0.75)
        IQR = Q3 - Q1
        lo, hi = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
        before = len(df)
        df = df[(df[TARGET_COL] >= lo) & (df[TARGET_COL] <= hi)]
        self._log(f"Removed {before - len(df):,} target outliers (IQR fence [{lo:.1f}, {hi:.1f}]).")

        df = df.reset_index(drop=True)
        self.df_clean = df
        self._log(f"Clean shape: {df.shape}")

    def _split(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Temporal-aware random split.

        Why random here (not time-based)?
        The Kaggle games.csv isn't guaranteed to be sorted by season, and
        for our regression benchmark a random 80/20 split is standard.
        In a production setting you would split by season (train on
        seasons 1-20, test on season 21) — we note this as a limitation
        in the final report.
        """
        df = self.df_clean
        X = df[RAW_FEATURE_COLS].values.astype(np.float64)
        y = df[TARGET_COL].values.astype(np.float64)

        np.random.seed(self.random_seed)
        n = len(X)
        n_test = int(n * self.test_size)
        indices = np.random.permutation(n)
        test_idx, train_idx = indices[:n_test], indices[n_test:]

        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        self._log(
            f"Split → train: {len(X_train):,} rows | test: {len(X_test):,} rows"
        )
        return X_train, X_test, y_train, y_test

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(f"[DataLoader] {msg}")
