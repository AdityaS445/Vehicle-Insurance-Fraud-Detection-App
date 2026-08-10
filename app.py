"""
Vehicle Insurance Claim Fraud Prediction -- Streamlit App
===========================================================
Loads the model artifacts saved by Notebook/Vehicle_Insurance_Fraud_Prediction.ipynb
(models/best_model.joblib + supporting JSON/scaler files) and serves:

  1. Single-claim fraud risk assessment (interactive form)
  2. Batch scoring of an uploaded CSV of claims
  3. A model performance dashboard (metrics + the notebook's saved charts)
  4. Project / methodology background

Run locally with:   streamlit run app.py
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
IMAGES_DIR = BASE_DIR / "Images"
DATASET_PATH = BASE_DIR / "Dataset" / "carclaims.csv"

# ---------------------------------------------------------------------------
# Page config + styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Vehicle Insurance Fraud Prediction",
    page_icon="\U0001F50D",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=IBM+Plex+Mono:wght@500;600&display=swap');

:root {
  --ink: #1A2332;
  --navy: #14304D;
  --slate: #EEF1F5;
  --risk-red: #C1272D;
  --caution-amber: #C77700;
  --safe-green: #1E7B34;
  --teal: #0F7173;
}

html, body, [class*="css"]  { font-family: 'Inter', sans-serif; }
h1, h2, h3 { font-family: 'Inter', sans-serif; font-weight: 800; color: var(--navy); letter-spacing: -0.01em; }

.block-container { padding-top: 2rem; }

.app-hero {
  background: linear-gradient(135deg, var(--navy) 0%, #1D4E6E 100%);
  color: white;
  padding: 1.75rem 2rem;
  border-radius: 14px;
  margin-bottom: 1.5rem;
}
.app-hero h1 { color: white; font-size: 1.7rem; margin-bottom: 0.3rem; }
.app-hero p { color: #D6E4EE; font-size: 0.98rem; margin: 0; }

.metric-chip {
  background: white; border: 1px solid #E1E6ED; border-radius: 12px;
  padding: 0.9rem 1.1rem; text-align: left;
}
.metric-chip .label { font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em; color: #5A6B80; font-weight: 600; }
.metric-chip .value { font-family: 'IBM Plex Mono', monospace; font-size: 1.5rem; font-weight: 600; color: var(--navy); margin-top: 0.15rem; }
.metric-chip .sub { font-size: 0.78rem; color: #8593A6; margin-top: 0.1rem; }

.risk-card {
  border-radius: 16px; padding: 1.6rem 1.8rem; margin-top: 0.5rem;
  border: 1px solid #E1E6ED;
}
.risk-card.high { background: #FDEEEE; border-color: #F3B9BB; }
.risk-card.medium { background: #FFF6E8; border-color: #F2D08A; }
.risk-card.low { background: #EAF6EC; border-color: #B7DDBE; }
.risk-label { font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.08em; font-weight: 700; }
.risk-label.high { color: var(--risk-red); }
.risk-label.medium { color: var(--caution-amber); }
.risk-label.low { color: var(--safe-green); }
.risk-prob { font-family: 'IBM Plex Mono', monospace; font-size: 2.6rem; font-weight: 600; color: var(--ink); margin: 0.2rem 0; }

.gauge-track { background: #E4E9EF; border-radius: 999px; height: 12px; width: 100%; overflow: hidden; margin-top: 0.4rem; }
.gauge-fill { height: 100%; border-radius: 999px; }

.section-note { background: var(--slate); border-left: 4px solid var(--teal); padding: 0.8rem 1rem; border-radius: 6px; font-size: 0.92rem; color: var(--ink); }

.stTabs [data-baseweb="tab-list"] { gap: 4px; }
.stTabs [data-baseweb="tab"] { font-weight: 600; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Artifact loading (cached)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    missing = [p.name for p in [
        MODELS_DIR / "best_model.joblib",
        MODELS_DIR / "feature_columns.json",
        MODELS_DIR / "numeric_columns.json",
        MODELS_DIR / "categorical_options.json",
        MODELS_DIR / "model_metadata.json",
    ] if not p.exists()]
    if missing:
        return None, missing

    model = joblib.load(MODELS_DIR / "best_model.joblib")
    feature_columns = json.loads((MODELS_DIR / "feature_columns.json").read_text())
    numeric_columns = json.loads((MODELS_DIR / "numeric_columns.json").read_text())
    categorical_options = json.loads((MODELS_DIR / "categorical_options.json").read_text())
    metadata = json.loads((MODELS_DIR / "model_metadata.json").read_text())

    scaler = None
    scaler_path = MODELS_DIR / "scaler.joblib"
    if metadata.get("needs_scaling") and scaler_path.exists():
        scaler = joblib.load(scaler_path)

    artifacts = {
        "model": model,
        "feature_columns": feature_columns,
        "numeric_columns": numeric_columns,
        "categorical_options": categorical_options,
        "metadata": metadata,
        "scaler": scaler,
    }
    return artifacts, []


def clean_model_label(raw_name: str, gbm_library: str) -> str:
    """Turn the notebook's verbose/technical model name into something
    presentable in the app's UI."""
    base = raw_name.split(" (Tuned)")[0]
    tuned_suffix = " (Tuned)" if "(Tuned)" in raw_name else ""
    if base.startswith("HistGradientBoosting"):
        friendly = "Gradient Boosting"
    elif base == "XGBoost":
        friendly = "XGBoost"
    elif base == "LightGBM":
        friendly = "LightGBM"
    else:
        friendly = base
    return f"{friendly}{tuned_suffix}"


# ---------------------------------------------------------------------------
# Feature-vector construction (mirrors the notebook's Feature Engineering
# section exactly, using the artifacts saved from that same run)
# ---------------------------------------------------------------------------
def build_feature_vector(raw_inputs: dict, artifacts: dict) -> pd.DataFrame:
    feature_columns = artifacts["feature_columns"]
    metadata = artifacts["metadata"]
    categorical_options = artifacts["categorical_options"]

    row = {col: 0 for col in feature_columns}

    for col in metadata["raw_numeric_columns"]:
        if col in row:
            row[col] = raw_inputs[col]

    vp_mid = metadata["vehicle_price_mid_map"][raw_inputs["VehiclePrice"]]
    deductible = raw_inputs["Deductible"]
    row["vehicle_price_mid"] = vp_mid
    row["claim_to_deductible_ratio"] = vp_mid / deductible
    row["policy_tenure_proxy_days"] = metadata["days_policy_accident_mid_map"][raw_inputs["Days_Policy_Accident"]]

    for col in categorical_options:
        val = raw_inputs.get(col)
        dummy_col = f"{col}_{val}"
        if dummy_col in row:
            row[dummy_col] = 1

    X_row = pd.DataFrame([row], columns=feature_columns)

    if metadata.get("needs_scaling") and artifacts.get("scaler") is not None and artifacts["numeric_columns"]:
        num_cols = artifacts["numeric_columns"]
        X_row[num_cols] = artifacts["scaler"].transform(X_row[num_cols])

    return X_row


def predict_one(raw_inputs: dict, artifacts: dict) -> float:
    X_row = build_feature_vector(raw_inputs, artifacts)
    return float(artifacts["model"].predict_proba(X_row)[:, 1][0])


def risk_bucket(prob: float, threshold: float) -> str:
    if prob >= threshold:
        return "high"
    if prob >= threshold * 0.5:
        return "medium"
    return "low"


REQUIRED_RAW_COLUMNS = [
    "Month", "WeekOfMonth", "DayOfWeek", "Make", "AccidentArea", "DayOfWeekClaimed",
    "MonthClaimed", "WeekOfMonthClaimed", "Sex", "MaritalStatus", "Age", "Fault",
    "PolicyType", "VehicleCategory", "VehiclePrice", "RepNumber", "Deductible",
    "DriverRating", "Days_Policy_Accident", "Days_Policy_Claim", "PastNumberOfClaims",
    "AgeOfVehicle", "AgeOfPolicyHolder", "PoliceReportFiled", "WitnessPresent",
    "AgentType", "NumberOfSuppliments", "AddressChange_Claim", "NumberOfCars",
    "Year", "BasePolicy",
]


# ---------------------------------------------------------------------------
# Load artifacts up front
# ---------------------------------------------------------------------------
artifacts, missing_files = load_artifacts()

st.markdown(
    """
    <div class="app-hero">
      <h1>\U0001F50D Vehicle Insurance Claim Fraud Prediction</h1>
      <p>Flag likely-fraudulent claims for investigator review &mdash; trained and evaluated with
      Precision-Recall AUC as the primary metric, since confirmed fraud is a small minority of all claims.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if artifacts is None:
    st.error(
        "**Model artifacts not found.** This app expects files that the training notebook "
        "produces on its own -- they aren't committed as a starting point.\n\n"
        f"Missing: `{'`, `'.join(missing_files)}`\n\n"
        "Run `Notebook/Vehicle_Insurance_Fraud_Prediction.ipynb` top to bottom first "
        "(Kernel -> Restart & Run All). Its final cells save everything this app needs into "
        "the `models/` folder. Then reload this app."
    )
    st.stop()

metadata = artifacts["metadata"]
model_label = clean_model_label(metadata["recommended_model_name"], metadata.get("gbm_library", ""))
threshold = metadata["decision_threshold"]
baseline_pr_auc = metadata["baseline_pr_auc"]
best_metrics = metadata["metrics_by_model"][metadata["recommended_model_name"]]

# ---------------------------------------------------------------------------
# Top metric chips
# ---------------------------------------------------------------------------
chip_cols = st.columns(4)
chips = [
    ("Deployed Model", model_label, "selected by PR-AUC"),
    ("PR-AUC (test set)", f"{best_metrics['PR_AUC']:.3f}", f"{best_metrics['PR_AUC']/baseline_pr_auc:.1f}x random baseline"),
    ("ROC-AUC (test set)", f"{best_metrics['ROC_AUC']:.3f}", "context only -- see Model Performance tab"),
    ("Investigation Threshold", f"{threshold:.2f}", f"flags ~{metadata['flagged_rate_at_threshold']:.1%} of claims"),
]
for col, (label, value, sub) in zip(chip_cols, chips):
    col.markdown(
        f"""<div class="metric-chip"><div class="label">{label}</div>
        <div class="value">{value}</div><div class="sub">{sub}</div></div>""",
        unsafe_allow_html=True,
    )

st.write("")

tab_predict, tab_batch, tab_performance, tab_about = st.tabs(
    ["\U0001F3AF Predict a Claim", "\U0001F4CB Batch Scoring", "\U0001F4CA Model Performance", "\U00002139\U0000FE0F About"]
)

# ===========================================================================
# TAB 1 -- Single claim prediction
# ===========================================================================
with tab_predict:
    st.subheader("Assess a single claim")
    st.caption(
        "Fill in the claim's policy, vehicle, accident, and history details, then assess. "
        "Dropdown options are the exact categories the model was trained on."
    )

    opts = artifacts["categorical_options"]

    with st.form("claim_form"):
        st.markdown("**Policy & Coverage**")
        c1, c2, c3 = st.columns(3)
        policy_type = c1.selectbox("Policy Type", opts.get("PolicyType", []),
                                    help="Vehicle category and coverage level together, as recorded on the policy.")
        deductible = c2.selectbox("Deductible ($)", [300, 400, 500, 700])
        agent_type = c3.selectbox("Agent Type", opts.get("AgentType", ["External", "Internal"]))

        st.markdown("**Vehicle**")
        c1, c2, c3, c4 = st.columns(4)
        make = c1.selectbox("Make", opts.get("Make", []))
        vehicle_price = c2.selectbox("Vehicle Price Band", opts.get("VehiclePrice", []))
        age_of_vehicle = c3.selectbox("Age of Vehicle", opts.get("AgeOfVehicle", []))
        number_of_cars = c4.selectbox("Cars on Policy", opts.get("NumberOfCars", []))

        st.markdown("**Accident & Claim Details**")
        c1, c2, c3, c4 = st.columns(4)
        month = c1.selectbox("Accident Month", opts.get("Month", []))
        week_of_month = c1.slider("Accident Week of Month", 1, 5, 2)
        day_of_week = c2.selectbox("Accident Day", opts.get("DayOfWeek", []))
        accident_area = c2.selectbox("Accident Area", opts.get("AccidentArea", ["Urban", "Rural"]))
        month_claimed = c3.selectbox("Claim-Filed Month", opts.get("MonthClaimed", []))
        week_of_month_claimed = c3.slider("Claim-Filed Week of Month", 1, 5, 2)
        day_of_week_claimed = c4.selectbox("Claim-Filed Day", opts.get("DayOfWeekClaimed", []))
        fault = c4.selectbox("Fault", opts.get("Fault", ["Policy Holder", "Third Party"]))

        c1, c2, c3, c4 = st.columns(4)
        days_policy_accident = c1.selectbox("Policy Age at Accident", opts.get("Days_Policy_Accident", []),
                                             help="Time between policy inception and the accident.")
        days_policy_claim = c2.selectbox("Policy Age at Claim Filing", opts.get("Days_Policy_Claim", []))
        police_report = c3.selectbox("Police Report Filed", opts.get("PoliceReportFiled", ["Yes", "No"]))
        witness_present = c4.selectbox("Witness Present", opts.get("WitnessPresent", ["Yes", "No"]))
        address_change = st.selectbox("Address Change Around Claim", opts.get("AddressChange_Claim", []),
                                       help="How recently the policyholder changed address relative to the claim.")

        st.markdown("**Policyholder & Claim History**")
        c1, c2, c3, c4 = st.columns(4)
        sex = c1.selectbox("Sex", opts.get("Sex", ["Male", "Female"]))
        marital_status = c2.selectbox("Marital Status", opts.get("MaritalStatus", []))
        age = c3.number_input("Policyholder Age", min_value=16, max_value=90, value=35)
        age_of_policyholder = c4.selectbox("Policyholder Age Band", opts.get("AgeOfPolicyHolder", []))

        c1, c2, c3, c4 = st.columns(4)
        past_claims = c1.selectbox("Past Number of Claims", opts.get("PastNumberOfClaims", []))
        num_supplements = c2.selectbox("Number of Supplements", opts.get("NumberOfSuppliments", []))
        driver_rating = c3.selectbox("Driver Rating (1=best)", [1, 2, 3, 4])
        rep_number = c4.number_input("Claims Rep #", min_value=1, max_value=16, value=8)

        year = st.selectbox(
            "Policy Year", [1994, 1995, 1996],
            help="This dataset's historical schema uses 1994-1996; kept as-is so the app matches the training data exactly.",
        )

        submitted = st.form_submit_button("Assess Claim", use_container_width=True, type="primary")

    if submitted:
        vehicle_category, base_policy = policy_type.split(" - ")
        raw_inputs = {
            "Month": month, "WeekOfMonth": week_of_month, "DayOfWeek": day_of_week, "Make": make,
            "AccidentArea": accident_area, "DayOfWeekClaimed": day_of_week_claimed,
            "MonthClaimed": month_claimed, "WeekOfMonthClaimed": week_of_month_claimed, "Sex": sex,
            "MaritalStatus": marital_status, "Age": int(age), "Fault": fault, "PolicyType": policy_type,
            "VehicleCategory": vehicle_category, "VehiclePrice": vehicle_price, "RepNumber": int(rep_number),
            "Deductible": int(deductible), "DriverRating": int(driver_rating),
            "Days_Policy_Accident": days_policy_accident, "Days_Policy_Claim": days_policy_claim,
            "PastNumberOfClaims": past_claims, "AgeOfVehicle": age_of_vehicle,
            "AgeOfPolicyHolder": age_of_policyholder, "PoliceReportFiled": police_report,
            "WitnessPresent": witness_present, "AgentType": agent_type,
            "NumberOfSuppliments": num_supplements, "AddressChange_Claim": address_change,
            "NumberOfCars": number_of_cars, "Year": int(year), "BasePolicy": base_policy,
        }

        prob = predict_one(raw_inputs, artifacts)
        bucket = risk_bucket(prob, threshold)
        bucket_label = {"high": "High Risk \u2014 recommend SIU review", "medium": "Medium Risk \u2014 verify before payout",
                         "low": "Low Risk \u2014 standard processing"}[bucket]
        bar_color = {"high": "var(--risk-red)", "medium": "var(--caution-amber)", "low": "var(--safe-green)"}[bucket]

        st.markdown(
            f"""
            <div class="risk-card {bucket}">
              <div class="risk-label {bucket}">{bucket_label}</div>
              <div class="risk-prob">{prob:.1%}</div>
              <div style="color:#5A6B80; font-size:0.85rem;">predicted probability of fraud
              &middot; investigation threshold is {threshold:.1%}</div>
              <div class="gauge-track"><div class="gauge-fill" style="width:{min(prob*100,100):.1f}%; background:{bar_color};"></div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if bucket == "high":
            st.markdown(
                '<div class="section-note">Recommended action: route to the Special Investigations '
                'Unit (SIU) before payout, prioritized by probability against other flagged claims.</div>',
                unsafe_allow_html=True,
            )
        elif bucket == "medium":
            st.markdown(
                '<div class="section-note">Recommended action: request supporting documentation '
                '(police report, repair estimate, photos) or a follow-up call before approving payout.</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="section-note">Recommended action: proceed with standard claims processing.</div>',
                unsafe_allow_html=True,
            )

# ===========================================================================
# TAB 2 -- Batch scoring
# ===========================================================================
with tab_batch:
    st.subheader("Score a batch of claims")
    st.caption(
        "Upload a CSV with the same raw columns as the training data (FraudFound_P and PolicyNumber "
        "are optional and ignored if present). Use the template below to get the exact column layout."
    )

    numeric_example_defaults = {
        "WeekOfMonth": 2, "WeekOfMonthClaimed": 2, "Age": 35, "RepNumber": 8,
        "Deductible": 400, "DriverRating": 1, "Year": 1995,
    }
    template_row = {
        col: (artifacts["categorical_options"][col][0] if col in artifacts["categorical_options"]
              else numeric_example_defaults.get(col, 1))
        for col in REQUIRED_RAW_COLUMNS
    }
    template_df = pd.DataFrame([template_row])
    st.download_button(
        "\U0001F4E5 Download CSV template",
        data=template_df.to_csv(index=False),
        file_name="claim_batch_template.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader("Upload claims CSV", type=["csv"])
    if uploaded is not None:
        try:
            batch_df = pd.read_csv(uploaded)
        except Exception as e:
            st.error(f"Could not read that file as CSV: {e}")
            batch_df = None

        if batch_df is not None:
            missing_cols = [c for c in REQUIRED_RAW_COLUMNS if c not in batch_df.columns]
            if missing_cols:
                st.error(f"The uploaded file is missing required column(s): {', '.join(missing_cols)}")
            else:
                with st.spinner(f"Scoring {len(batch_df):,} claims..."):
                    probs = []
                    errors = 0
                    for _, r in batch_df.iterrows():
                        try:
                            probs.append(predict_one(r[REQUIRED_RAW_COLUMNS].to_dict(), artifacts))
                        except Exception:
                            probs.append(np.nan)
                            errors += 1
                    batch_df = batch_df.copy()
                    batch_df["fraud_probability"] = probs
                    batch_df["risk_flag"] = [
                        risk_bucket(p, threshold).upper() if pd.notna(p) else "ERROR" for p in probs
                    ]

                if errors:
                    st.warning(f"{errors} row(s) could not be scored (likely a category value unseen in training).")

                n_high = int((batch_df["risk_flag"] == "HIGH").sum())
                st.success(f"Scored {len(batch_df):,} claims &mdash; {n_high:,} flagged HIGH risk "
                           f"({n_high/len(batch_df):.1%}).")

                sort_df = batch_df.sort_values("fraud_probability", ascending=False)
                st.dataframe(sort_df, use_container_width=True, height=420)

                st.download_button(
                    "\U0001F4E5 Download scored results",
                    data=sort_df.to_csv(index=False),
                    file_name="scored_claims.csv",
                    mime="text/csv",
                )

# ===========================================================================
# TAB 3 -- Model performance
# ===========================================================================
with tab_performance:
    st.subheader("Model comparison")
    st.markdown(
        f'<div class="section-note">A random / no-skill classifier\'s PR-AUC equals the training '
        f'fraud rate &mdash; <strong>{baseline_pr_auc:.4f}</strong> here, not 0.5. Every PR-AUC below '
        f"should be read against that baseline, which is why the final model was selected on PR-AUC "
        f"rather than ROC-AUC or accuracy.</div>",
        unsafe_allow_html=True,
    )
    st.write("")

    metrics_df = pd.DataFrame(metadata["metrics_by_model"]).T
    metrics_df.index.name = "Model"
    metrics_df["PR_AUC_vs_baseline"] = (metrics_df["PR_AUC"] / baseline_pr_auc).round(2).astype(str) + "x"
    metrics_df = metrics_df.sort_values("PR_AUC", ascending=False).round(4)
    st.dataframe(metrics_df, use_container_width=True)
    st.caption(f"Recommended for deployment: **{model_label}** (highlighted implicitly as the top PR-AUC row above).")

    st.write("")
    st.subheader("Charts from the training notebook")
    image_specs = [
        ("01_fraud_rate_overall.png", "Class balance"),
        ("02_fraud_rate_by_policytype.png", "Fraud rate by policy type"),
        ("03_fraud_rate_by_vehiclecategory.png", "Fraud rate by vehicle category"),
        ("04_fraud_rate_by_deductible.png", "Fraud rate by deductible"),
        ("05_fraud_rate_by_age.png", "Fraud rate by policyholder age"),
        ("06_correlation_heatmap.png", "Numeric feature correlation"),
        ("07_roc_and_pr_curves.png", "ROC and Precision-Recall curves"),
        ("08_confusion_matrix.png", "Confusion matrix (deployed threshold)"),
        ("09_feature_importance.png", "Feature importance"),
    ]
    available = [(f, c) for f, c in image_specs if (IMAGES_DIR / f).exists()]
    if not available:
        st.info("No chart images found in `Images/` -- run the notebook first to generate them.")
    else:
        cols = st.columns(2)
        for i, (fname, caption) in enumerate(available):
            with cols[i % 2]:
                st.image(str(IMAGES_DIR / fname), caption=caption, use_container_width=True)

# ===========================================================================
# TAB 4 -- About
# ===========================================================================
with tab_about:
    st.subheader("About this project")
    st.markdown(
        """
**Problem statement.** An auto insurer wants to flag potentially fraudulent claims for manual
investigation before payout, using policy, vehicle, and claim-history details, in a dataset where
confirmed fraud is a small minority of all claims.

**Business objective.** Compare classifiers that flag likely-fraudulent claims for review, and
recommend one using metrics that are honest about the severe class imbalance -- so investigators
aren't overwhelmed with false leads.

**Why Precision-Recall AUC.** ROC-AUC is computed against the (huge) true-negative rate, so it can
look deceptively strong even for a mediocre model when fraud is rare. PR-AUC only credits a model
for ranking the rare fraud cases above everything else, which is the actual operational question:
*if investigators can only review the top N% riskiest claims, how many real frauds land inside that N%?*
A random classifier's PR-AUC equals the fraud rate, not 0.5 -- every PR-AUC figure here is read
against that baseline.
        """
    )

    st.markdown("**Dataset.**")
    st.markdown(
        "Schema-matched to Kaggle's "
        "[Vehicle Insurance Claim Fraud Detection](https://www.kaggle.com/datasets/shivamb/vehicle-claim-fraud-detection) "
        "dataset (33 columns, ~15,420 rows, ~5-7% fraud rate). The copy shipped in `Dataset/` is a "
        "synthetic, schema-identical stand-in generated offline (see `Dataset/DATA_SOURCE.md`); drop "
        "in the real Kaggle CSV at any time with no code changes."
    )

    if DATASET_PATH.exists():
        try:
            n_rows = sum(1 for _ in open(DATASET_PATH)) - 1
            st.caption(f"Currently loaded dataset file: `{DATASET_PATH.name}` ({n_rows:,} rows).")
        except Exception:
            pass

    st.markdown("**Models compared.** Logistic Regression &middot; Random Forest &middot; a gradient-boosted "
                f"tree model (library in use for the currently-loaded model: `{metadata.get('gbm_library', 'n/a')}`).")

    st.markdown(
        "**Full analysis.** See `Notebook/Vehicle_Insurance_Fraud_Prediction.ipynb` for data cleaning, "
        "EDA, feature engineering, hyperparameter tuning (RandomizedSearchCV optimizing "
        "`average_precision`), and the full evaluation writeup this app's numbers are drawn from."
    )
