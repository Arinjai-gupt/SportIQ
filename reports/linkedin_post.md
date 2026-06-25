# LinkedIn Post — SportIQ Capstone

## ✅ INSTRUCTIONS BEFORE POSTING
1. Replace all [BRACKETED PLACEHOLDERS] with your real information
2. Upload your MP4 demo video directly to LinkedIn (not as a link — native video gets 5x more reach)
3. Tag @LaunchED Global using their LinkedIn handle: https://in.linkedin.com/company/launchedglobal
4. Tag your HOD by searching their LinkedIn profile
5. Add the hashtags exactly as written — they are optimised for ML recruiter visibility

---

## 📝 LINKEDIN POST TEXT (Copy everything below this line)

---

🏀 I just completed my Machine Learning Capstone at **@LaunchED Global** —
and I didn't just use models. I built them from scratch.

**Introducing SportIQ** — an NBA score prediction engine powered by four
custom-implemented regression algorithms, built using NumPy only, deployed
as a live Streamlit application.

---

**🔧 What I built (NO sklearn for core models):**

✅ **Linear Regression** — implemented the Normal Equation `w* = (XᵀX)⁻¹Xᵀy`
from scratch. One matrix operation. Globally optimal. No iteration needed.

✅ **Ridge Regression (L2)** — modified cost: `J(w) = MSE + λ‖w‖²`
Implemented both a closed-form solver AND gradient descent — with full
convergence tracking.

✅ **Lasso Regression (L1)** — the hardest one. Standard gradient descent
fails because |w| isn't differentiable at zero. Solution: **Coordinate Descent
with the Soft Threshold operator** — `S(ρ, λ) = sign(ρ)·max(|ρ|−λ, 0)`
Lasso automatically eliminated 7 of 17 features. L1 sparsity in action.

✅ **Decision Tree Regressor** — full recursive binary splitting using
**Variance Reduction** as the split criterion. Built the node structure,
traversal, and feature importance computation entirely from scratch.

---

**📊 Results on 26,345 NBA games:**

| Model | RMSE | R² |
|---|---|---|
| Lasso (L1) 🥇 | 6.51 pts | 0.740 |
| Linear | 6.52 pts | 0.739 |
| Ridge (L2) | 6.52 pts | 0.739 |
| Decision Tree | 8.41 pts | 0.566 |

Predicting within **~6.5 points** of the actual score.
(The average NBA margin of victory is ~9 points — so this is meaningful.)

---

**🏗️ Project architecture highlights:**

→ 5-Fold Cross-Validation from scratch (mean RMSE: 6.50 ± 0.06)
→ Regularisation path analysis showing coefficient shrinkage across λ values
→ NBA-domain feature engineering: shooting composites, efficiency differentials
→ Residual analysis confirming model assumptions
→ Streamlit app with live prediction slider UI + model comparison dashboard

---

**💡 Biggest learning from this project:**

Implementing these algorithms from scratch forced me to understand them
at a level that using sklearn never would have. When you derive the soft
threshold operator yourself, you don't just know that Lasso produces
sparse solutions — you know *exactly why* it does.

That's the difference between using a tool and understanding it.

---

**🙏 Thank you LaunchED Global** for an internship that genuinely pushed
me to think like an ML engineer, not just a model user.

Shoutout to my HOD **@[YOUR HOD NAME]** for the constant encouragement.

🔗 GitHub repo: [YOUR GITHUB LINK]
🚀 Live app: [YOUR STREAMLIT URL]

---

#MachineLearning #DataScience #Python #NumPy #Regression #NBA
#SportAnalytics #DeepDive #MLFromScratch #Internship #LaunchED
#CapstoneProject #Streamlit #FeatureEngineering #LinearAlgebra
#MLEngineering #BuildInPublic #StudentProject #ArtificialIntelligence

---

## 📋 POST CHECKLIST
- [ ] Replaced [YOUR FULL NAME]
- [ ] Replaced [YOUR COLLEGE]
- [ ] Replaced [YOUR HOD NAME] with actual LinkedIn tag
- [ ] Uploaded MP4 video natively (not as a link)
- [ ] Tagged @LaunchED Global in the post
- [ ] Added GitHub repo link
- [ ] Added Streamlit app URL
- [ ] Screenshot the posted LinkedIn URL for Google Form submission
