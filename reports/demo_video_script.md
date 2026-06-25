# 🎬 SportIQ — Demo Video Script
### LaunchED Global ML Internship · Capstone Project Submission
**Total Target Duration: 7–8 minutes**

---

> ## 📋 PRE-RECORDING CHECKLIST
> - [ ] Quiet room, no fan/AC noise, door closed
> - [ ] Browser open at Streamlit app (localhost:8501 or deployed URL)
> - [ ] VS Code or file explorer open showing project folder structure
> - [ ] Jupyter notebook open and all cells already run (outputs visible)
> - [ ] `reports/figures/` folder open with plots visible
> - [ ] Good lighting on your face if using webcam
> - [ ] Microphone tested — speak slowly and clearly
> - [ ] Screen recording software started (OBS / Loom / Zoom)

---

## ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
## PART 1 — INTRODUCTION (Mandatory in English)
## ⏱ Target: 1 minute 15 seconds
## ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

> 🎥 **Camera direction:** Face camera directly, professional background or blur,
> good lighting. Speak clearly. No slouching. Slight smile.

---

**[SCRIPT — READ WORD FOR WORD IN ENGLISH]**

*"Hello everyone. My name is **[YOUR FULL NAME]**, and I am currently pursuing
**[YOUR DEGREE — e.g., B.Tech in Computer Science]** from
**[YOUR COLLEGE NAME]**, and I am in my **[Year — e.g., third year]** of study.*

*I have recently completed my internship with **LaunchED Global** in the
**Machine Learning** domain — and it has been an incredibly enriching experience
that pushed me to go beyond textbook knowledge and build things from the ground up.*

*In this video, I will be presenting my Major Capstone Project titled:*

> *'**SportIQ — NBA Score Prediction Using Custom-Built Regression Engines**'*

*This project implements four machine learning regression algorithms —
Linear Regression, Ridge Regression, Lasso Regression, and a Decision Tree —
entirely from scratch using only NumPy, applied to predicting NBA basketball
game scores using real data from over 26,000 games.*

*Let me walk you through the complete project — from the problem statement,
to the data, to the math, to the live Streamlit application."*

---

## ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
## PART 2 — PROJECT WALKTHROUGH
## ⏱ Target: 5 minutes 45 seconds
## (English or Hindi — your comfort)
## ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

---

### 🔷 SECTION 2.1 — Problem Statement (45 seconds)

> 🖥️ **Screen:** Show the Streamlit Home page

**[SCRIPT]**

*"The problem I am solving is: **can we accurately predict how many points the
home team will score in an NBA game**, given team shooting efficiency, rebounds,
and assists?*

*This is a regression problem — our target is a continuous numerical value.
Predicting scores to within 6 or 7 points is genuinely useful — in sports
analytics, coaching decisions, and sports market modelling.*

*The dataset comes from Kaggle — the NBA Games dataset with 26,651 games
spanning multiple seasons. After cleaning — removing null values and outliers
using the IQR method — we worked with 26,345 games."*

---

### 🔷 SECTION 2.2 — Tools & Technologies (30 seconds)

> 🖥️ **Screen:** Show the project folder structure in VS Code or file explorer

**[SCRIPT]**

*"The tools I used:*
- *Python — primary language*
- *NumPy — for all mathematical implementations (no sklearn for core models)*
- *Pandas — for data loading and exploration*
- *Matplotlib and Seaborn — for visualisations*
- *Streamlit — for building the live prediction application*
- *Jupyter Notebook — for the analysis walkthrough*

*The project is structured professionally — separate modules for models,
preprocessing, evaluation, and visualisation — following real software
engineering principles."*

---

### 🔷 SECTION 2.3 — Architecture & Feature Engineering (45 seconds)

> 🖥️ **Screen:** Show the Jupyter notebook — Section 2 (Feature Engineering)

**[SCRIPT]**

*"Our raw dataset gave us 10 features — shooting percentages, rebounds,
assists for both home and away teams.*

*But I didn't stop there. I added 7 NBA-domain engineered features —
things like the field goal percentage differential between home and away,
a composite shooting efficiency index, and the rebound margin.*

*These capture relationships that raw stats miss — for example, a home team
shooting 48% means little in isolation, but shooting 48% against an away
team at 42% tells a much stronger story.*

*All features were then standardised using a StandardScaler I built from
scratch — zero mean, unit variance — which is critical for Ridge and Lasso
regularisation to work correctly."*

---

### 🔷 SECTION 2.4 — Model Implementations (2 minutes)

> 🖥️ **Screen:** Open `src/models/` in VS Code, show each file briefly,
> then switch to Jupyter notebook Sections 3–6

**[SCRIPT]**

*"Now, the core of the project — the four models.*

**Linear Regression:**
*I implemented the Normal Equation — w-star equals X-transpose-X inverse,
times X-transpose-y. This is the globally optimal closed-form solution.
No iteration, no hyperparameters. I used NumPy's lstsq function for
numerical stability instead of direct matrix inversion.*

**Ridge Regression:**
*Ridge adds an L2 penalty — lambda times the sum of squared weights — to
the cost function. The closed-form solution becomes: X-transpose-X plus
lambda-I, all inverse, times X-transpose-y. The key insight is that adding
lambda to the diagonal guarantees the matrix is always invertible, and
it shrinks all coefficients toward zero — preventing overfitting on
correlated features.*

*I also implemented a gradient descent solver for Ridge to generate
convergence curves — proving the algorithm is working iteratively.*

**Lasso Regression:**
*Lasso was the most mathematically interesting to implement. The L1 penalty
is not differentiable at zero, so gradient descent cannot be applied directly.
The solution is Coordinate Descent with the Soft Threshold operator —
S of rho-j and lambda equals sign of rho-j, times max of absolute rho-j
minus lambda, zero. This drives irrelevant feature weights to exactly zero —
automatic feature selection in action.*

**Decision Tree:**
*The tree recursively splits the feature space using Variance Reduction as
the split criterion. At each node, I search all features and thresholds for
the split that most reduces the weighted variance of the target in the child
nodes. Prediction is the mean of training targets at each leaf."*

---

### 🔷 SECTION 2.5 — Live Demonstration (1 minute)

> 🖥️ **Screen:** Switch to the running Streamlit app — Predict page

**[SCRIPT]**

*"Let me now show the live application.*

*This is the Predict page of SportIQ. I have sliders for all 10 game
statistics — home team field goal percentage, free throw percentage,
three-point percentage, assists, and rebounds — and the same five for
the away team.*

[Adjust sliders as you speak:]
*Watch what happens when I increase the home team's field goal percentage
to 0.52 — the prediction goes up. Now let me lower it to 0.38 — see how
it drops significantly. This directly reflects what the model learned.*

[Switch model in the dropdown:]
*All four models predict simultaneously. Notice how Linear and Lasso are
very close — around [X] points — while the Decision Tree gives a slightly
different value because it splits the space into discrete regions rather
than fitting a continuous line.*

[Click Explorer tab:]
*This is the Residual Explorer. The residual vs fitted plot shows no
systematic pattern — residuals are randomly scattered around zero — which
confirms our linear model assumptions hold. The histogram shows a
near-normal error distribution. This is exactly what we want to see."*

---

### 🔷 SECTION 2.6 — Results & Insights (45 seconds)

> 🖥️ **Screen:** Dashboard page, then Jupyter notebook Section 11

**[SCRIPT]**

*"The results. Our best model — Lasso — achieved an RMSE of 6.51 points
and R-squared of 0.74 on the test set.*

*What that means in plain English: on average, we predict NBA home scores
within 6.5 points. The average margin of victory in the NBA is about 9
points — so we are genuinely inside a meaningful prediction window.*

*Three key insights from the analysis:*

*First — field goal percentage dominates. The Decision Tree assigned 68%
of its feature importance to home FG percentage alone.*

*Second — Lasso automatically eliminated 7 of our 17 features — proving
that the engineered differential features were redundant given the base
stats. This is L1 sparsity working exactly as the theory predicts.*

*Third — linear models outperform the Decision Tree significantly. NBA
game-aggregate statistics have fundamentally linear relationships with
scoring. A single tree cannot compete without ensemble methods."*

---

### 🔷 SECTION 2.7 — Challenges & Solutions (30 seconds)

**[SCRIPT]**

*"Two major challenges I faced and solved:*

*First — implementing Lasso. Standard gradient descent fails because the
absolute value function is not differentiable at zero. The solution was
Coordinate Descent with the Soft Threshold operator, which I derived
from first principles and validated against sklearn's implementation.*

*Second — feature leakage prevention. I had to ensure the StandardScaler
was fit only on training data and applied — never re-fit — on test data.
I built the pipeline with explicit fit and transform methods to enforce this.*"

---

## ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
## PART 3 — CLOSING (30 seconds)
## ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

> 🎥 **Camera direction:** Back to face camera

**[SCRIPT — IN ENGLISH]**

*"To summarise — SportIQ is a complete, end-to-end machine learning project
that implements four regression algorithms from mathematical foundations,
applies them to real NBA data, and deploys them in a live interactive
application.*

*This internship at LaunchED taught me that understanding the math behind
the model is what separates a practitioner from someone who just calls
dot-fit. I now understand not just how to use these algorithms, but why
they work — and when to use one over another.*

*Thank you, LaunchED, for this opportunity. Thank you for watching."*

---

> ## 📋 POST-RECORDING CHECKLIST
> - [ ] Video is between 5–10 minutes (aim for 7–8)
> - [ ] Introduction was in English
> - [ ] Saved in MP4 format
> - [ ] Uploaded to Google Drive with "Anyone with link can view"
> - [ ] Drive link copied for Google Form submission
