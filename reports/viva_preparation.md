# SportIQ — Viva & Interview Preparation
## 25 Questions with Full Model Answers

---

> **How to use this document:**
> Read the question. Cover the answer. Try to answer out loud.
> Then read the answer and note what you missed.
> Practise until you can answer Q1–10 without looking.

---

## 🔴 TIER 1 — Most Likely to Be Asked (Must Know)

---

**Q1. Why did you choose Lasso over Linear Regression as your final model?**

*Answer:* Both achieved nearly identical RMSE (~6.51 vs 6.52) and R² (~0.740 vs 0.739), so raw predictive performance is equivalent. However, Lasso automatically eliminated 7 of 17 features — including redundant engineered differentials and 3-point percentage variables. This makes the model simpler, more interpretable, and easier to maintain in production. When two models perform equally, always prefer the simpler one — this is Occam's Razor applied to ML. Lasso gives us the same accuracy with a cleaner, sparser representation.

---

**Q2. What is the Normal Equation and why is it the "exact" solution?**

*Answer:* The Normal Equation is `w* = (XᵀX)⁻¹Xᵀy`. It is derived by taking the derivative of the MSE cost function J(w) with respect to w and setting it to zero — finding the global minimum analytically. Because MSE is a convex quadratic function of w, it has exactly one minimum, and the Normal Equation finds it directly — no iteration, no learning rate, no risk of not converging. It is "exact" in the sense that it is the mathematically provable global optimum.

---

**Q3. Why does Lasso produce zero coefficients but Ridge does not?**

*Answer:* This is a geometric argument. The L2 penalty (Ridge) creates a circular constraint region in weight space. The loss function's elliptical contours can touch this circle at any point, and the contact point is almost never on a coordinate axis — so weights get small but never exactly zero. The L1 penalty (Lasso) creates a diamond-shaped constraint region. The corners of this diamond sit exactly on the coordinate axes, where one or more weights equal zero. The loss function's contours are far more likely to touch a corner than a smooth edge — so Lasso's optimal point is frequently at a corner, zeroing weights exactly.

---

**Q4. Explain the Soft Threshold operator for Lasso.**

*Answer:* The Soft Threshold operator S(ρ, λ) = sign(ρ) · max(|ρ| − λ, 0) is the closed-form solution to updating one weight at a time in Lasso's Coordinate Descent. ρⱼ is the correlation of feature j with the partial residual (what's left after all other features have explained their part). The operator says: if this correlation is strong enough (|ρⱼ| > λ), update the weight toward it but shrink by λ. If the correlation is weaker than λ, the feature contributes nothing useful — set its weight to exactly zero. The "dead zone" of width 2λ around zero is why Lasso zeroes features and Ridge does not.

---

**Q5. What is data leakage and how did you prevent it?**

*Answer:* Data leakage occurs when information from the test set "leaks" into the training process, giving optimistically biased performance estimates. In our project the main risk was in StandardScaler: if we computed mean and standard deviation on the full dataset before splitting, the test data's statistics would influence the scaler — the model would have implicitly "seen" the test set. I prevented this by fitting the scaler only on training data (`fit_transform(X_train)`) and only applying — never re-fitting — on test data (`transform(X_test)`). The `FeatureEngineer` class enforces this by design.

---

**Q6. Why did you use `np.linalg.lstsq` instead of directly computing `inv(XᵀX)`?**

*Answer:* Direct matrix inversion via `np.linalg.inv` is numerically unstable when XᵀX is ill-conditioned (nearly singular) — which happens when features are highly correlated. `np.linalg.lstsq` uses Singular Value Decomposition (SVD) internally, which is numerically stable even for ill-conditioned matrices. It effectively discards near-zero singular values rather than amplifying their inverse. For our p=17 features this difference is small, but it's the professionally correct choice and makes the code robust to any dataset we might use it with.

---

**Q7. What is R² and what does 0.74 mean for this project?**

*Answer:* R² = 1 − SS_res / SS_tot, where SS_res is the sum of squared residuals from our model and SS_tot is the total variance in the target. It measures how much of the target's variance our model explains. R² = 0.74 means our model explains 74% of the variance in home team scores — the remaining 26% is unexplained noise (random game events, individual player performance variance, momentum, officiating, etc.). In sports prediction, R² of 0.74 is genuinely strong — sports outcomes have inherent randomness that no model can fully capture.

---

**Q8. What is the difference between MSE, RMSE, and MAE? When would you use each?**

*Answer:* MSE (Mean Squared Error) penalises large errors quadratically — one prediction off by 10 points contributes 100 to the error, while 10 predictions each off by 1 point contribute only 10 total. Its unit is points², making it hard to interpret directly. RMSE is the square root of MSE — same unit as the target (points), directly interpretable as "average error." MAE (Mean Absolute Error) is the average of absolute errors — more robust to outliers since it doesn't square them. If RMSE >> MAE, a few large errors are dominating. Use RMSE as the primary metric when large errors are especially costly; use MAE for robustness; use MSE for mathematical derivations since it's differentiable everywhere.

---

**Q9. Why does your Decision Tree underperform compared to linear models?**

*Answer:* Decision Trees make piecewise constant predictions — each leaf predicts a single mean value regardless of where in that region the input falls. NBA scoring relationships are fundamentally continuous and approximately linear with shooting efficiency. The tree at max_depth=6 creates at most 64 leaf regions — a very coarse approximation of a continuous linear function. Linear models fit a smooth hyperplane through all the data simultaneously, which is a much better representation of this particular relationship. The tree would close the gap dramatically with an ensemble (Random Forest) but a single tree is inherently limited.

---

**Q10. What is Adjusted R² and why does it matter?**

*Answer:* Adjusted R² = 1 − (1 − R²)(n − 1)/(n − p − 1), where n is sample count and p is feature count. Plain R² increases whenever you add more features — even noise features — because they can always explain some additional variance by chance. Adjusted R² penalises this by correcting for the number of features used. A model with 17 features should be compared to one with 10 features using Adjusted R², not plain R². If Adj. R² drops when you add features, those features are likely noise. In our project, Adj. R² ≈ R² because p=17 is tiny relative to n=21,000 — the correction is negligible.

---

## 🟡 TIER 2 — Likely Follow-up Questions

---

**Q11. What is Coordinate Descent and why does it work for Lasso?**

*Answer:* Coordinate Descent optimises one variable at a time while holding all others fixed. For Lasso, updating weight wⱼ while keeping all other weights fixed reduces to a 1-dimensional optimisation problem with an exact closed-form solution (the Soft Threshold). Doing this cyclically over all features is guaranteed to converge because each sub-problem is convex and the full objective is convex. It works specifically for Lasso because the 1D sub-problem is solvable in closed form despite the non-differentiability at zero — the Soft Threshold handles it exactly.

---

**Q12. How did you choose α=0.1 for Ridge and α=0.05 for Lasso?**

*Answer:* Cross-validated grid search. I built an `AlphaGridSearch` class that evaluates 30 candidate values of α on a logarithmic scale from 10⁻³ to 10², using 5-fold CV to estimate RMSE for each. The α with the lowest mean CV RMSE was selected. This is the standard, statistically rigorous way to choose regularisation strength — it uses only training data and avoids overfitting the hyperparameter itself.

---

**Q13. What is the IQR method for outlier removal and why did you apply it to the target only?**

*Answer:* IQR (Interquartile Range) fence: values outside [Q1 − 1.5·IQR, Q3 + 1.5·IQR] are treated as outliers. Applied only to the target (`PTS_home`) because features like FG_PCT and AST cannot be "wrong" — they are what they are, and extreme games (12% FG or 40 assists) should be learnable if the model is general. The target however has blowout games (>139 pts after fencing) that represent unusual game conditions — hardware failures, flagrant foul-outs, etc. — that would inflate RMSE without improving model generalisation.

---

**Q14. Explain how your Decision Tree computes feature importance.**

*Answer:* At each internal node split, we record: (variance reduction gain at that node) × (number of samples at that node). This gives each split a weighted importance score — splits that reduce variance a lot for many samples matter more. All these scores are summed per feature across all nodes where that feature was used as the split criterion. Finally, the accumulated scores are normalised to sum to 1. Features never used in any split get importance 0. This is the standard "Mean Decrease in Impurity" (MDI) importance metric.

---

**Q15. Why did you add NBA-domain engineered features and did they help?**

*Answer:* I added them based on basketball intuition — a team's field goal percentage differential against their opponent should be more predictive than either percentage in isolation. The short answer is: Lasso said no. It eliminated all four differential features (fg_pct_diff, reb_diff, ast_diff, fg3_pct_diff) and the shooting_gap at relatively low α. This is actually a valuable finding — it tells us that for predicting absolute home score (not margin of victory), the raw home and away stats already contain all the information the differentials encode. The engineered features would likely be more valuable for predicting point differential rather than absolute score.

---

**Q16. What is the bias-variance tradeoff and how does it relate to your models?**

*Answer:* Bias is systematic error — a model that consistently underpredicts or overpredicts. Variance is sensitivity to training data — a model that changes its predictions dramatically with small changes in training set. Linear Regression has low variance (stable) but assumes a linear relationship (potential bias if the truth is non-linear). Our Decision Tree at depth 6 has lower bias (can fit non-linear patterns) but higher variance (individual trees are unstable). Ridge and Lasso reduce variance compared to plain Linear Regression by constraining the weights — this is the regularisation-as-variance-reduction interpretation. The CV standard deviation confirms: linear models (std 0.059) are more stable than the tree (std 0.065).

---

**Q17. How does regularisation prevent overfitting?**

*Answer:* Overfitting occurs when a model learns the noise in training data by assigning large weights to noisy features. Regularisation prevents this by penalising large weights in the cost function — the model is forced to find a compromise between fitting the training data and keeping weights small. A model with small weights cannot change its predictions dramatically in response to small input changes — it is smooth and generalises better. Ridge shrinks all weights proportionally. Lasso goes further by eliminating features entirely, giving a model with fewer degrees of freedom and less capacity to overfit.

---

**Q18. Why is 5-fold CV more reliable than a single train/test split?**

*Answer:* A single split gives one estimate of performance. If that particular split happened to put easy-to-predict games in the test set (or hard ones), our estimate is biased. 5-fold CV gives 5 independent estimates and averages them — the variance of this average is 1/5 of a single estimate's variance. The standard deviation we report (e.g., 0.059 pts) quantifies our uncertainty about the true generalisation error. If two models' CV RMSE differ by less than ~1 std, their performance difference is not statistically meaningful — which is exactly why we say Linear and Ridge are equivalent despite one being 0.0003 RMSE better.

---

**Q19. What would you do to improve this project further?**

*Answer:* Several directions with clear expected impact:
1. **Random Forest** — replacing the single Decision Tree with 500 trees would likely push R² to ~0.82–0.85
2. **Temporal split** — training on seasons 1–20 and testing on season 21 would give a more realistic out-of-sample evaluation
3. **Player-level features** — adding injury reports, star player availability, and top scorer's season PPG would capture the biggest source of unexplained variance
4. **Polynomial features** — testing degree-2 interactions on the top 4 features to capture non-linearity
5. **Confidence intervals** — bootstrapped prediction intervals would make the Streamlit app more practically useful

---

**Q20. How does the Streamlit app work under the hood?**

*Answer:* The app loads pre-saved model weights (`.npy` files) once at startup using `@st.cache_resource` — so subsequent interactions are instant. When a user adjusts sliders, the raw input vector is passed through the same feature engineering pipeline used during training (compute 7 interaction features, standardise using the saved scaler mean and std). This scaled vector is then multiplied by each model's saved coefficient vector and intercept — a simple dot product — giving predictions in milliseconds. The Decision Tree is retrained at app start (takes ~0.3 seconds) since serializing a tree is more complex than saving NumPy arrays.

---

## 🟢 TIER 3 — Advanced / Bonus Questions

---

**Q21. What is multicollinearity and why does Ridge handle it better than plain Linear Regression?**

*Answer:* Multicollinearity is when two or more features are highly correlated with each other. In XᵀX, this causes near-linear dependence between rows/columns — making XᵀX nearly singular and its inverse numerically unstable. Small perturbations in the data can cause huge swings in the estimated coefficients. Ridge adds λI to XᵀX, which "conditions" the matrix — the smallest eigenvalues are boosted by λ, preventing extreme coefficient values. Ridge distributes weight among correlated features rather than arbitrarily assigning large weight to one and negative weight to another.

---

**Q22. Derive why the Ridge closed-form solution is w* = (XᵀX + λI)⁻¹Xᵀy.**

*Answer:* Start with the Ridge objective: J(w) = (1/2n)||y − Xw||² + λ||w||². Take the gradient: ∂J/∂w = −(1/n)Xᵀ(y − Xw) + 2λw. Set to zero: (1/n)XᵀXw + 2λw = (1/n)Xᵀy. Factor: [(1/n)XᵀX + 2λI]w = (1/n)Xᵀy. Absorbing the 1/n constant into λ (since we're searching over λ anyway): (XᵀX + λI)w = Xᵀy. Therefore w* = (XᵀX + λI)⁻¹Xᵀy. The key step is that the regularisation term 2λw contributes a pure diagonal term to the system, shifting all eigenvalues of XᵀX upward by λ — guaranteeing positive definiteness and invertibility.

---

**Q23. What does the Q-Q plot in your residual analysis tell you?**

*Answer:* A Q-Q (Quantile-Quantile) plot compares the distribution of our residuals to a theoretical normal distribution. If the points fall approximately on the diagonal line, residuals are normally distributed. In our case, the central quantiles fit well (linear models have near-Gaussian errors in the centre), but the tails deviate slightly — the distribution is a little heavier-tailed than Gaussian. This is expected in sports data: most games are "normal," but occasionally there are unusual games (blowouts, unexpected events) that create larger errors than a Gaussian would predict. This tells us our RMSE estimates are reliable but 95% prediction intervals computed assuming normality will be slightly too narrow.

---

**Q24. Why did you not use train/validation/test (three-way split)?**

*Answer:* A three-way split is most valuable when you are doing extensive hyperparameter search and need a completely held-out test set to evaluate the final model without bias. In our project, hyperparameter search was done via cross-validation on the training set — 5-fold CV already gives an unbiased estimate of generalisation performance without touching the test set during tuning. The test set was then used once, at the very end, to report final performance. This is equivalent to train/val/test in terms of statistical rigour but uses data more efficiently (especially important with ~21k training samples). The CV fold used for evaluation served the role of the validation set.

---

**Q25. If you had to explain Ridge vs Lasso in one sentence each to a non-technical stakeholder, what would you say?**

*Answer:*  
**Ridge:** "Ridge keeps all features but makes their influence smaller — think of it as turning down the volume on everything."  
**Lasso:** "Lasso identifies which features actually matter and mutes the irrelevant ones completely — it does automatic feature selection for you."

In this project: Ridge kept all 17 features but made coefficients smaller. Lasso identified that 7 features — mostly the engineered differential terms — were contributing nothing meaningful and set them exactly to zero, giving us a simpler, equally accurate model.

---

## 📋 VIVA CHECKLIST

Before your evaluation, make sure you can:

- [ ] Draw the geometry of L1 vs L2 constraints on a whiteboard
- [ ] Write the Normal Equation from memory
- [ ] Write the Soft Threshold formula from memory
- [ ] Explain why Lasso zeroes features using the diamond geometry argument
- [ ] State your RMSE and R² numbers without looking
- [ ] Name which 7 features Lasso eliminated and why
- [ ] Explain what R²=0.74 means in plain English
- [ ] State one thing you would do differently / improve
- [ ] Explain data leakage and how your pipeline prevents it
- [ ] Describe your project in 60 seconds (elevator pitch)
