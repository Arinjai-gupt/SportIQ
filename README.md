# 🏀 SportIQ — NBA Score Prediction Engine

> **LaunchED Global Internship · Machine Learning Major Capstone**  
> Four regression algorithms built from scratch using NumPy, predicting NBA home team scores with R² = 0.74

---

## 🎯 Project Overview

SportIQ predicts the **home team's final score** in an NBA game using pre-game and in-game statistics. All models are implemented entirely from scratch — **no sklearn for core algorithms**.

### Live Demo
> Deploy to Streamlit Cloud → `streamlit run app/streamlit_app.py`

---

## 🔧 Models Implemented (NumPy Only)

| Model | Solver | Key Math | Test RMSE | R² |
|---|---|---|---|---|
| **Linear Regression** | Normal Equation | `w* = (XᵀX)⁻¹Xᵀy` | 6.52 pts | 0.739 |
| **Ridge Regression (L2)** | Closed-form + GD | `w* = (XᵀX + λI)⁻¹Xᵀy` | 6.52 pts | 0.739 |
| **Lasso Regression (L1)** | Coord. Descent | `wⱼ ← S(ρⱼ, λ)` (soft threshold) | **6.51 pts** | **0.740** |
| **Decision Tree** | Variance Reduction | `Gain = Var(parent) − weighted Var(children)` | 8.41 pts | 0.566 |

### Bonus Features
- ✅ 5-Fold Cross-Validation (from scratch)
- ✅ Regularisation Path Analysis (Ridge + Lasso)
- ✅ Hyperparameter tuning via CV grid search
- ✅ Streamlit deployment with live prediction UI

---

## 📁 Project Structure

```
SportIQ/
├── data/
│   ├── raw/              # games.csv (Kaggle NBA dataset)
│   └── processed/        # Cleaned splits
├── src/
│   ├── models/
│   │   ├── linear_regression.py      # Normal Equation
│   │   ├── ridge_regression.py       # Closed-form + GD solver
│   │   ├── lasso_regression.py       # Coordinate Descent
│   │   └── decision_tree_regressor.py # Recursive splitting
│   ├── preprocessing/
│   │   ├── data_loader.py            # Ingestion, cleaning, splitting
│   │   └── feature_engineer.py      # Scaling + NBA domain features
│   ├── evaluation/
│   │   ├── metrics.py                # MSE, RMSE, MAE, R², Adj-R²
│   │   ├── cross_validation.py       # K-Fold CV from scratch
│   │   └── hyperparameter_tuning.py  # Alpha grid search + reg path
│   └── visualization/
│       └── plots.py                  # 10 publication-quality plot functions
├── notebooks/
│   └── SportIQ_Full_Analysis.ipynb   # Complete analysis notebook
├── app/
│   ├── streamlit_app.py              # 4-page Streamlit application
│   └── model_artifacts/              # Saved weights (.npy)
├── reports/
│   └── figures/                      # 10 generated plot images
├── .streamlit/config.toml            # Dark theme config
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/SportIQ.git
cd SportIQ

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add the dataset
# Download games.csv from https://www.kaggle.com/datasets/nathanlauga/nba-games
# Place at: data/raw/games.csv

# 4. Run the Streamlit app
streamlit run app/streamlit_app.py

# 5. Or open the notebook
jupyter notebook notebooks/SportIQ_Full_Analysis.ipynb
```

---

## 📊 Key Results

```
5-Fold Cross-Validation Results:
═══════════════════════════════════════════════════════════════════════
  MODEL                        RMSE (mean±std)        R² (mean±std)
═══════════════════════════════════════════════════════════════════════
  🥇 Ridge Regression         6.4992 ± 0.0590     0.7440 ± 0.0079
  🥈 Linear Regression        6.4992 ± 0.0590     0.7440 ± 0.0079
  🥉 Lasso Regression         6.5029 ± 0.0616     0.7438 ± 0.0080
     Decision Tree            8.5298 ± 0.0651     0.5592 ± 0.0079
═══════════════════════════════════════════════════════════════════════

Lasso eliminated 7 of 17 features automatically (L1 sparsity)
Predicting within ±6.5 pts on average (NBA avg margin of victory ≈ 9 pts)
```

---

## 🧠 Technical Highlights

### Why Lasso uses Coordinate Descent
The L1 penalty |w| is non-differentiable at w=0, making standard gradient descent inapplicable. Coordinate descent updates one weight at a time using the **soft threshold operator**:
```
S(ρ, λ) = sign(ρ) · max(|ρ| − λ, 0)
```
This has a closed-form solution per coordinate → guaranteed convergence.

### Why Ridge doesn't zero features
The L2 penalty creates a **circular** constraint region — the optimal solution can land anywhere on the boundary, never at a corner. Lasso's **diamond-shaped** L1 constraint has corners on the axes, making sparse solutions geometrically likely.

### Feature Engineering
Seven NBA-domain interaction features were added:
- `fg_pct_diff`, `reb_diff`, `ast_diff`, `fg3_pct_diff` — home vs away differentials
- `home_shooting_composite`, `away_shooting_composite` — mean of 3 efficiency metrics
- `shooting_gap` — composite home − composite away

---

## 📦 Dataset

**NBA Games Dataset** — [Kaggle: nathanlauga/nba-games](https://www.kaggle.com/datasets/nathanlauga/nba-games)

- 26,651 games → 26,345 after cleaning (99 NaN + 207 outliers removed via IQR)
- 80/20 train-test split (random, seed=42)
- Target: `PTS_home` — home team final points scored

---

## 📝 Submission Info

**Internship:** LaunchED Global · Machine Learning Domain  
**Deadline:** 30th June 2026  
**Capstone Option:** Option 1 — Custom Regression Models Using NumPy

---

*Built with ❤️ using NumPy · No sklearn for core models · LaunchED Global 2026*
