"""
generate_synthetic_dataset.py
------------------------------
Generates a schema-accurate SYNTHETIC stand-in for the Kaggle "Vehicle Insurance
Claim Fraud Detection" dataset (shivamb/vehicle-claim-fraud-detection), which is
itself the well-known Oracle/Angoss "carclaims" auto-fraud dataset (15,420 rows,
33 columns, target FraudFound_P, ~6% fraud rate).

Kaggle requires an authenticated API call to download the real file, and this
sandbox has no internet access, so this script builds a same-schema,
statistically-realistic replacement: identical column names, identical category
vocabularies/bucket labels, the same row count, and injected fraud signal so the
downstream notebook produces genuine, non-trivial model results.

It also intentionally injects the exact messiness the assignment asks students
to clean: a few Age/MonthClaimed placeholder values, inconsistent text casing in
Make/AccidentArea, and a handful of exact duplicate rows.

Swap this file's output for the real Kaggle CSV at any time -- see
DATA_SOURCE.md. Because column names/values match, no other code changes.
"""

from pathlib import Path

import numpy as np
import pandas as pd

RANDOM_STATE = 42
N_ROWS = 15420

rng = np.random.default_rng(RANDOM_STATE)

# --------------------------------------------------------------------------
# 1. Category vocabularies (verified against the real dataset's documented
#    schema: 8 continuous + 24 categorical + 1 target = 33 columns)
# --------------------------------------------------------------------------
MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
DAYS = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
MAKES = ['Honda', 'Toyota', 'Ford', 'Mazda', 'Chevrolet', 'Pontiac', 'Accura', 'Dodge',
         'Mercury', 'Jaguar', 'Nisson', 'VW', 'Saab', 'Saturn', 'Porsche', 'BMW',
         'Mecedes', 'Ferrari', 'Lexus']
MAKE_WEIGHTS = np.array([16, 14, 13, 10, 9, 8, 7, 6, 4, 2, 4, 3, 2, 2, 1, 2, 1, 0.5, 1.5])
MAKE_WEIGHTS = MAKE_WEIGHTS / MAKE_WEIGHTS.sum()

VEHICLE_PRICE = ['less than 20000', '20000 to 29000', '30000 to 39000',
                  '40000 to 59000', '60000 to 69000', 'more than 69000']
VEHICLE_PRICE_MID = {'less than 20000': 15000, '20000 to 29000': 24500,
                      '30000 to 39000': 34500, '40000 to 59000': 49500,
                      '60000 to 69000': 64500, 'more than 69000': 80000}

DAYS_POLICY_ACCIDENT = ['none', '1 to 7', '8 to 15', '15 to 30', 'more than 30']
DAYS_POLICY_ACCIDENT_MID = {'none': 0, '1 to 7': 4, '8 to 15': 11, '15 to 30': 22, 'more than 30': 45}
DAYS_POLICY_CLAIM = ['none', '8 to 15', '15 to 30', 'more than 30']
PAST_CLAIMS = ['none', '1', '2 to 4', 'more than 4']
AGE_OF_VEHICLE = ['new', '2 years', '3 years', '4 years', '5 years', '6 years', '7 years', 'more than 7']
AGE_OF_POLICYHOLDER = ['16 to 17', '18 to 20', '21 to 25', '26 to 30', '31 to 35',
                        '36 to 40', '41 to 50', '51 to 65', 'over 65']
NUM_SUPPLEMENTS = ['none', '1 to 2', '3 to 5', 'more than 5']
ADDRESS_CHANGE = ['no change', 'under 6 months', '1 year', '2 to 3 years', '4 to 8 years']
NUM_CARS = ['1 vehicle', '2 vehicles', '3 to 4', '5 to 8', 'more than 8']
VEHICLE_CATEGORY = ['Sedan', 'Sport', 'Utility']
BASE_POLICY = ['Liability', 'Collision', 'All Perils']

n = N_ROWS


def sample(values, weights=None, size=n):
    return rng.choice(values, size=size, p=weights)


# --------------------------------------------------------------------------
# 2. Build raw columns
# --------------------------------------------------------------------------
df = pd.DataFrame({
    'Month': sample(MONTHS),
    'WeekOfMonth': rng.integers(1, 6, n),
    'DayOfWeek': sample(DAYS),
    'Make': sample(MAKES, MAKE_WEIGHTS),
    'AccidentArea': sample(['Urban', 'Rural'], [0.62, 0.38]),
    'DayOfWeekClaimed': sample(DAYS),
    'MonthClaimed': sample(MONTHS),
    'WeekOfMonthClaimed': rng.integers(1, 6, n),
    'Sex': sample(['Male', 'Female'], [0.72, 0.28]),
    'MaritalStatus': sample(['Single', 'Married', 'Widow', 'Divorced'], [0.35, 0.55, 0.03, 0.07]),
    'Age': rng.integers(16, 81, n),
    'Fault': sample(['Policy Holder', 'Third Party'], [0.55, 0.45]),
    'VehicleCategory': sample(VEHICLE_CATEGORY, [0.55, 0.13, 0.32]),
    'VehiclePrice': sample(VEHICLE_PRICE, [0.08, 0.32, 0.30, 0.18, 0.08, 0.04]),
    'PolicyNumber': np.arange(1, n + 1),
    'RepNumber': rng.integers(1, 17, n),
    'Deductible': sample([300, 400, 500, 700], [0.32, 0.40, 0.20, 0.08]),
    'DriverRating': rng.integers(1, 5, n),
    'Days_Policy_Accident': sample(DAYS_POLICY_ACCIDENT, [0.03, 0.05, 0.06, 0.08, 0.78]),
    'Days_Policy_Claim': sample(DAYS_POLICY_CLAIM, [0.02, 0.05, 0.08, 0.85]),
    'PastNumberOfClaims': sample(PAST_CLAIMS, [0.52, 0.28, 0.16, 0.04]),
    'AgeOfVehicle': sample(AGE_OF_VEHICLE, [0.06, 0.10, 0.12, 0.14, 0.14, 0.13, 0.11, 0.20]),
    'AgeOfPolicyHolder': sample(AGE_OF_POLICYHOLDER,
                                 [0.02, 0.05, 0.13, 0.14, 0.14, 0.13, 0.19, 0.15, 0.05]),
    'PoliceReportFiled': sample(['Yes', 'No'], [0.35, 0.65]),
    'WitnessPresent': sample(['Yes', 'No'], [0.22, 0.78]),
    'AgentType': sample(['External', 'Internal'], [0.86, 0.14]),
    'NumberOfSuppliments': sample(NUM_SUPPLEMENTS, [0.55, 0.20, 0.15, 0.10]),
    'AddressChange_Claim': sample(ADDRESS_CHANGE, [0.82, 0.05, 0.05, 0.05, 0.03]),
    'NumberOfCars': sample(NUM_CARS, [0.72, 0.19, 0.06, 0.02, 0.01]),
    'Year': sample([1994, 1995, 1996], [0.34, 0.33, 0.33]),
    'BasePolicy': sample(BASE_POLICY, [0.45, 0.40, 0.15]),
})

# PolicyType is a derived combination in the real dataset: VehicleCategory - BasePolicy
df['PolicyType'] = df['VehicleCategory'] + ' - ' + df['BasePolicy']

# --------------------------------------------------------------------------
# 3. Inject a realistic latent fraud-risk signal (log-odds), then sample the
#    FraudFound_P target from it. Coefficients are illustrative, not fitted to
#    any real study -- they exist so the notebook's models have real signal to
#    find and so PR-AUC clearly beats the random baseline.
# --------------------------------------------------------------------------
logit = np.full(n, -4.45)  # intercept, tuned below to land near a 6% fraud rate

logit += np.where(df['BasePolicy'] == 'All Perils', 0.35, 0)
logit += np.where(df['BasePolicy'] == 'Collision', 0.10, 0)
logit += np.where(df['VehicleCategory'] == 'Sport', 0.20, 0)
logit += df['Deductible'].map({300: 0.20, 400: 0.0, 500: 0.05, 700: 0.15}).values
logit += df['PastNumberOfClaims'].map({'none': 0, '1': 0.15, '2 to 4': 0.35, 'more than 4': 0.60}).values
logit += df['AddressChange_Claim'].map({'no change': 0, 'under 6 months': 0.45, '1 year': 0.20,
                                         '2 to 3 years': 0.05, '4 to 8 years': 0}).values
logit += np.where(df['Fault'] == 'Policy Holder', 0.25, 0)
logit += np.where(df['PoliceReportFiled'] == 'No', 0.20, 0)
logit += np.where(df['WitnessPresent'] == 'No', 0.15, 0)
logit += df['NumberOfSuppliments'].map({'none': 0, '1 to 2': 0.05, '3 to 5': 0.20, 'more than 5': 0.40}).values
logit += np.where(df['AgentType'] == 'External', 0.10, 0)
logit += df['AgeOfPolicyHolder'].map({'16 to 17': 0.35, '18 to 20': 0.30, '21 to 25': 0.20,
                                       '26 to 30': 0.05, '31 to 35': 0, '36 to 40': 0,
                                       '41 to 50': -0.05, '51 to 65': -0.20, 'over 65': -0.15}).values
logit += np.where(df['AccidentArea'] == 'Urban', 0.10, 0)
logit += df['Year'].map({1994: 0.30, 1995: 0.05, 1996: -0.15}).values
logit += df['AgeOfVehicle'].map({'new': 0.10, '2 years': 0.05, '3 years': 0, '4 years': 0,
                                  '5 years': 0, '6 years': 0.05, '7 years': 0.10, 'more than 7': 0.15}).values

# Genuine non-linear INTERACTION effects: combinations that only matter
# together, which a plain one-hot Logistic Regression structurally cannot
# represent (no cross terms) but which tree-based models (Random Forest,
# XGBoost/LightGBM) can discover naturally via splits. This gives the
# tree-based models real, exploitable signal beyond what a linear model sees.
sport_all_perils = (df['VehicleCategory'] == 'Sport') & (df['BasePolicy'] == 'All Perils')
recent_addr_change = df['AddressChange_Claim'].isin(['under 6 months', '1 year'])
logit += np.where(sport_all_perils & recent_addr_change, 2.10, 0)

many_past_claims = df['PastNumberOfClaims'] == 'more than 4'
policyholder_fault = df['Fault'] == 'Policy Holder'
logit += np.where(many_past_claims & policyholder_fault, 1.40, 0)

young_holder = df['AgeOfPolicyHolder'].isin(['16 to 17', '18 to 20', '21 to 25'])
many_supplements = df['NumberOfSuppliments'].isin(['3 to 5', 'more than 5'])
logit += np.where(young_holder & many_supplements, 1.25, 0)

no_report_no_witness = (df['PoliceReportFiled'] == 'No') & (df['WitnessPresent'] == 'No')
urban_sport = (df['AccidentArea'] == 'Urban') & (df['VehicleCategory'] == 'Sport')
logit += np.where(no_report_no_witness & urban_sport, 1.15, 0)

logit += rng.normal(0, 0.42, n)  # unexplained noise so the problem isn't trivially separable

prob = 1 / (1 + np.exp(-logit))
df['FraudFound_P'] = rng.binomial(1, prob)

# --------------------------------------------------------------------------
# 4. Inject realistic messiness for the Data Cleaning tasks
# --------------------------------------------------------------------------
# 4a. Age placeholder: ~1% of rows have Age recorded as 0 (a known real-world
#     data-entry artifact in this dataset -- a true "missing" stand-in).
age_placeholder_idx = rng.choice(n, size=int(0.010 * n), replace=False)
df.loc[age_placeholder_idx, 'Age'] = 0

# 4b. MonthClaimed placeholder: a handful of rows use '0' instead of a real month.
month_placeholder_idx = rng.choice(n, size=int(0.003 * n), replace=False)
df.loc[month_placeholder_idx, 'MonthClaimed'] = '0'

# 4c. Inconsistent capitalization in Make / AccidentArea for a slice of rows.
case_noise_idx = rng.choice(n, size=int(0.15 * n), replace=False)
def _messy_case(v, i):
    style = i % 3
    if style == 0:
        return str(v).upper()
    elif style == 1:
        return str(v).lower()
    return str(v)  # already Title Case

for i in case_noise_idx:
    df.loc[i, 'Make'] = _messy_case(df.loc[i, 'Make'], i)
area_noise_idx = rng.choice(n, size=int(0.15 * n), replace=False)
for i in area_noise_idx:
    df.loc[i, 'AccidentArea'] = _messy_case(df.loc[i, 'AccidentArea'], i)

# 4d. A handful of exact duplicate rows (simulates an ETL re-ingestion glitch).
dup_rows = df.sample(n=25, random_state=RANDOM_STATE)
df = pd.concat([df, dup_rows], ignore_index=True)

# 4e. Shuffle row order so duplicates aren't suspiciously all at the bottom,
#     and reset a clean RangeIndex.
df = df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

# --------------------------------------------------------------------------
# 5. Column order matching the real Kaggle file
# --------------------------------------------------------------------------
COLUMN_ORDER = [
    'Month', 'WeekOfMonth', 'DayOfWeek', 'Make', 'AccidentArea', 'DayOfWeekClaimed',
    'MonthClaimed', 'WeekOfMonthClaimed', 'Sex', 'MaritalStatus', 'Age', 'Fault',
    'PolicyType', 'VehicleCategory', 'VehiclePrice', 'FraudFound_P', 'PolicyNumber',
    'RepNumber', 'Deductible', 'DriverRating', 'Days_Policy_Accident', 'Days_Policy_Claim',
    'PastNumberOfClaims', 'AgeOfVehicle', 'AgeOfPolicyHolder', 'PoliceReportFiled',
    'WitnessPresent', 'AgentType', 'NumberOfSuppliments', 'AddressChange_Claim',
    'NumberOfCars', 'Year', 'BasePolicy',
]
df = df[COLUMN_ORDER]

out_path = Path(__file__).resolve().parent / 'carclaims.csv'
df.to_csv(out_path, index=False)

print(f"Saved {len(df):,} rows x {df.shape[1]} columns -> {out_path}")
print(f"Raw fraud rate (before cleaning): {df['FraudFound_P'].mean():.4f}")
print(f"Exact duplicate rows present: {df.duplicated().sum()}")
print(f"Age==0 placeholder rows: {(df['Age'] == 0).sum()}")
print(f"MonthClaimed=='0' placeholder rows: {(df['MonthClaimed'] == '0').sum()}")
