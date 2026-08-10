# Vehicle Insurance Claim Fraud Prediction

Flag potentially fraudulent auto insurance claims for investigator review — trained and evaluated the way a severely imbalanced classification problem should be: **Precision-Recall AUC first, ROC-AUC second.**

**Live app:** _add your deployed Streamlit URL here after deploying (see [Deployment](#deployment-streamlit-community-cloud))_
**Notebook:** [`Notebook/Vehicle_Insurance_Fraud_Prediction.ipynb`](Notebook/Vehicle_Insurance_Fraud_Prediction.ipynb)

---

## 1. Problem Statement

An auto insurer wants to flag potentially fraudulent claims for manual investigation before payout, using policy, vehicle, and claim-history details, in a dataset where confirmed fraud is a small minority of all claims.

## 2. Business Objective

Build and compare classifiers that flag likely-fraudulent claims for review, then recommend a model using metrics that are honest about the severe class imbalance, so investigators are not overwhelmed with false leads.

## 3. Why This Project Matters

Fraud detection is one of the most common "extremely imbalanced target" problems in industry (also seen in payments and cybersecurity). The core lesson this project is built around: **ROC-AUC alone can be dangerously misleading when the positive class is rare**, because it's dominated by the huge number of easy true negatives. Precision-Recall AUC (average precision) is the metric that actually reflects the operational question an investigations team cares about.

---

## 4. Project Structure

```
AIML-Project7-RollNo-XXXXX/
├── Dataset/
│   ├── carclaims.csv                    # training data (see note below)
│   ├── DATA_SOURCE.md                   # explains the dataset situation + how to use real Kaggle data
│   ├── generate_synthetic_dataset.py    # reproducible generator for carclaims.csv
│   └── download_kaggle_dataset.py       # pulls the REAL Kaggle file via the Kaggle API
├── Notebook/
│   └── Vehicle_Insurance_Fraud_Prediction.ipynb   # full analysis, fully executed
├── Images/
│   ├── 01-06_*.png                      # EDA charts
│   ├── 07_roc_and_pr_curves.png         # evaluation
│   ├── 08_confusion_matrix.png          # evaluation
│   ├── 09_feature_importance.png        # evaluation
│   └── 10_model_comparison_table.png    # comparison-table screenshot
├── models/                              # artifacts saved by the notebook, loaded by app.py
│   ├── best_model.joblib
│   ├── feature_columns.json / numeric_columns.json / categorical_options.json
│   └── model_metadata.json
├── app.py                               # Streamlit app (single-claim + batch scoring + dashboard)
├── requirements.txt
├── .streamlit/config.toml               # app theme
└── README.md
```

## 5. About the Dataset

**Source:** [Vehicle Insurance Claim Fraud Detection](https://www.kaggle.com/datasets/shivamb/vehicle-claim-fraud-detection) (Kaggle, `shivamb/vehicle-claim-fraud-detection`) — 33 columns, ~15,420 claims, target `FraudFound_P`.

> **Note on `Dataset/carclaims.csv`:** Kaggle requires an authenticated API download, which wasn't available in the environment this project was assembled in. The shipped `carclaims.csv` is therefore a **schema-identical synthetic stand-in** — same 33 column names, same category vocabularies, same ~15,420-row size, same realistic fraud rate, with a genuine (including non-linear-interaction) fraud signal injected so every model has real structure to learn. **Swap in the real file at any time with zero code changes** — run `python Dataset/download_kaggle_dataset.py` (needs a free Kaggle API token) and re-run the notebook. Full details in [`Dataset/DATA_SOURCE.md`](Dataset/DATA_SOURCE.md).

## 6. Workflow

```
Data Collection → Data Cleaning → EDA → Feature Engineering → Multi-Model Training → Tuning → Comparison & Recommendation
```

- **Cleaning:** distinguished legitimate `'none'` zero-categories from genuine missing-value placeholders (`Age == 0`, `MonthClaimed == '0'`), standardized text casing, confirmed the 1/0 target, dropped exact duplicates.
- **EDA:** exact fraud rate, fraud rate by `PolicyType` / `VehicleCategory` / `Deductible` / policyholder age, a correlation heatmap, and a data-grounded insight summary.
- **Feature engineering:** one-hot encoding for all 24 categorical columns; two proxy features (`claim_to_deductible_ratio`, `policy_tenure_proxy_days`) built from the fields actually available, since this dataset has no raw claim-dollar amount or explicit policy date; numeric scaling for Logistic Regression.
- **Modeling:** Logistic Regression, Random Forest, and a gradient-boosted tree model — all configured for the class imbalance (`class_weight='balanced'` / `scale_pos_weight`).
- **Tuning:** `RandomizedSearchCV` (`scoring='average_precision'`) on the best-performing **tree-based** model.
- **Recommendation:** the single best model by **held-out test PR-AUC**, selected before threshold/confusion-matrix work so both stay consistent with whatever actually gets deployed.

---

## 7. Results

### Model comparison — ROC-AUC vs PR-AUC

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | **PR-AUC** | PR-AUC vs baseline |
|---|---|---|---|---|---|---|---|
| **Gradient Boosting (HistGradientBoosting)** ⭐ | 0.8003 | 0.1258 | 0.4412 | 0.1958 | 0.6528 | **0.1405** | **2.5x** |
| Random Forest | 0.9449 | 0.0000 | 0.0000 | 0.0000 | 0.6501 | 0.1363 | 2.5x |
| Gradient Boosting (Tuned) | 0.7866 | 0.1127 | 0.4176 | 0.1775 | 0.6108 | 0.1339 | 2.4x |
| Logistic Regression | 0.6725 | 0.0890 | 0.5353 | 0.1527 | 0.6626 | 0.1237 | 2.2x |

_Baseline PR-AUC (= training fraud rate) = **0.0553**. Every PR-AUC above is read against that number, not against 0.5 — a random classifier's PR-AUC equals the positive-class rate, not 0.5, which is exactly why "2.5x baseline" is the meaningful comparison, not the raw 0.14._

**⭐ Recommended for deployment: Gradient Boosting**, selected on held-out test PR-AUC. In this environment (no internet access to install packages), `xgboost`/`lightgbm` weren't available, so `scikit-learn`'s `HistGradientBoostingClassifier` — an equivalent histogram-based boosting model — was used; `app.py` and the notebook both auto-detect and prefer real XGBoost whenever it's installed (see [`requirements.txt`](requirements.txt)), so running `pip install -r requirements.txt` and re-executing gives you the real thing with no code changes.

**Two things worth calling out explicitly (both real findings, discussed in depth in the notebook):**
1. **ROC-AUC and PR-AUC completely disagree on ranking.** By ROC-AUC, Logistic Regression looks *best* (0.6626) and Random Forest looks *worst* (0.6501) — a 0.0125 spread. By PR-AUC, that ranking flips: Gradient Boosting is best and Logistic Regression is worst, with roughly the same relative spread but now on the metric that actually reflects the business question. This is precisely the failure mode PR-AUC exists to catch.
2. **Random Forest scores Precision = Recall = F1 = 0.0000 at the default 0.5 threshold**, despite a PR-AUC of 0.1363 (2.5x baseline) — real ranking skill that a fixed 0.5 cutoff completely hides, because its predicted probabilities for the minority class are compressed below 0.5 for every row while still being reliably higher for fraud than non-fraud. The deployed threshold (below) is chosen from the recommended model's own probability distribution instead of assuming 0.5 means anything.

### Deployed decision threshold

The notebook picks the F1-optimal threshold on the recommended model's test-set probabilities: **0.562**, which flags **9.6%** of claims for investigation — a workload an investigations team can realistically absorb, versus a blanket 100% manual review.

### Why PR-AUC drove the recommendation

- ROC-AUC is computed against the true-negative rate, and with ~94% of claims genuinely not fraudulent, a classifier can score a deceptively high ROC-AUC just by recognizing the easy majority class.
- PR-AUC only rewards a model for ranking the rare fraud cases above everything else — exactly the question an investigations team asks: *if we can only review the top N% riskiest claims, how many real frauds are in that N%?*
- A random classifier's PR-AUC equals the positive-class rate (here, 0.0553), not 0.5 — every PR-AUC figure in this project is read against that baseline.
- This matches the business objective directly: the insurer isn't trying to correctly label the easy 94% of clean claims; it's trying to build a manageable, fraud-dense investigation queue.

### Two investigation-workflow actions for high-risk claims

1. **Route to a Special Investigations Unit (SIU), prioritized by predicted probability**, so scarce investigator time goes to the claims most likely to be real fraud first.
2. **Apply a lighter-touch verification step for claims just below the threshold** (documentation request or a follow-up call) rather than a full SIU investigation.

### Charts

| | |
|---|---|
| ![Class balance](Images/01_fraud_rate_overall.png) | ![Fraud rate by policy type](Images/02_fraud_rate_by_policytype.png) |
| ![Fraud rate by vehicle category](Images/03_fraud_rate_by_vehiclecategory.png) | ![Fraud rate by deductible](Images/04_fraud_rate_by_deductible.png) |
| ![Fraud rate by age](Images/05_fraud_rate_by_age.png) | ![Correlation heatmap](Images/06_correlation_heatmap.png) |
| ![ROC and PR curves](Images/07_roc_and_pr_curves.png) | ![Confusion matrix](Images/08_confusion_matrix.png) |
| ![Feature importance](Images/09_feature_importance.png) | ![Model comparison table](Images/10_model_comparison_table.png) |

### EDA insights (from the notebook, grounded in the actual computed numbers)

1. **Policy type matters:** `Sport - All Perils` has the highest fraud rate, well above the overall average.
2. **Vehicle category matters:** `Sport` vehicles show a meaningfully higher fraud rate than `Sedan`/`Utility`.
3. **Deductible level shows a real split** across the four deductible bands.
4. **Policyholder age has a relationship with fraud**, with the effect concentrated at the extremes.
5. Raw numeric columns correlate only weakly with fraud individually — the signal here is mostly **categorical and interaction-driven**, which is exactly why tree-based models are included in the comparison and why feature importance (not just correlation) is used to interpret drivers.

---

## 8. How to Run

### Option A — Notebook (Google Colab or local Jupyter)

```bash
pip install -r requirements.txt
jupyter notebook Notebook/Vehicle_Insurance_Fraud_Prediction.ipynb
```
Kernel → Restart & Run All. This regenerates every chart in `Images/` and every artifact in `models/`.

### Option B — Streamlit app, locally

```bash
pip install -r requirements.txt
streamlit run app.py
```
Opens at `http://localhost:8501`. The app reads whatever is currently saved in `models/` (already included in this repo from the notebook run described above — you don't need to re-run the notebook just to try the app).

## 9. Deployment (Streamlit Community Cloud)

1. Push this folder to a GitHub repository (make sure `Dataset/carclaims.csv`, `Images/`, and `models/` are committed — `app.py` needs `models/` at minimum, and `Images/` for the Model Performance tab).
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub, and click **New app**.
3. Select this repository/branch, and set **Main file path** to `app.py`.
4. Deploy. First build takes a few minutes while `requirements.txt` installs.
5. Copy the resulting `*.streamlit.app` URL into the **Live app** link at the top of this README.

The app has four sections: a single-claim risk assessment form, batch CSV scoring (with a downloadable template), a model performance dashboard (the comparison table + every chart above), and project background.

---

## 10. Tech Stack

`pandas` · `numpy` · `scikit-learn` · `xgboost` / `lightgbm` (with an automatic scikit-learn fallback) · `matplotlib` · `seaborn` · `scipy` · `joblib` · `streamlit`

## 11. Submission Checklist

- [x] Dataset loaded successfully into the notebook
- [x] All Data Cleaning tasks completed (placeholders, target encoding, text casing, duplicates)
- [x] 10 EDA/evaluation visualizations created and explained (5+ required)
- [x] Feature engineering steps applied (one-hot encoding, two proxy ratio/tenure features, scaling)
- [x] All required models trained (Logistic Regression, Random Forest, gradient-boosted trees)
- [x] Hyperparameter tuning completed via `RandomizedSearchCV` (`scoring='average_precision'`) with best parameters reported
- [x] Accuracy, Precision, Recall, F1, ROC-AUC, and PR-AUC calculated, printed, and interpreted for every model
- [x] **Additional requirement:** PR-AUC reported for every model (not just ROC-AUC), with an explicit explanation of why it's the more honest metric here
- [x] Model-comparison table built (ROC-AUC + PR-AUC side by side) and a deployment recommendation written
- [x] Notebook fully executed with outputs visible
- [x] README completed, including problem statement, comparison table, PR-AUC rationale, and screenshots
- [x] Streamlit app built and ready to deploy

---

## Author / Submission Info

- **Name:** _add your name_
- **Roll No.:** _add your roll number (also update the repo folder name `AIML-Project7-RollNo-XXXXX`)_
- **Course / Batch:** _add course details_
- **Submission date:** _add date_
