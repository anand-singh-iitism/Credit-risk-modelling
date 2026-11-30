"""
Reusable functions for the Credit Risk Modelling project (PD, LGD, EAD, Expected Loss).

The same functions are used for the training and test sets, so both always go
through identical preparation steps.
"""

import numpy as np
import pandas as pd
import scipy.stats as stat
from sklearn import linear_model

REFERENCE_DATE = pd.Timestamp("2017-12-01")

# Loan statuses treated as "bad" (default). Everything else is "good".
BAD_STATUSES = [
    "Charged Off",
    "Default",
    "Does not meet the credit policy. Status:Charged Off",
    "Late (31-120 days)",
]

# Defaulted loans used for the LGD and EAD models (recoveries are only known for these).
DEFAULT_STATUSES = [
    "Charged Off",
    "Does not meet the credit policy. Status:Charged Off",
]


# ---------------------------------------------------------------------------
# 1. Cleaning
# ---------------------------------------------------------------------------

def _months_since(date_series, reference=REFERENCE_DATE):
    """Whole months between each date and the reference date."""
    return (reference.year - date_series.dt.year) * 12 + (reference.month - date_series.dt.month)


def clean_loan_data(raw):
    """Clean the raw LendingClub file and create the good/bad target."""
    df = raw.copy()

    # Employment length: "10+ years" -> 10, "< 1 year" -> 0, missing -> 0
    emp = (
        df["emp_length"].astype(str)
        .str.replace("+ years", "", regex=False)
        .str.replace("< 1 year", "0", regex=False)
        .str.replace(" years", "", regex=False)
        .str.replace(" year", "", regex=False)
    )
    df["emp_length_int"] = pd.to_numeric(emp, errors="coerce").fillna(0)

    # Loan term: " 36 months" -> 36
    df["term_int"] = pd.to_numeric(df["term"].astype(str).str.extract(r"(\d+)")[0])

    # Credit history age. Two-digit years like "Jan-62" are read as 2062,
    # so dates after the data period are moved back 100 years.
    cr_date = pd.to_datetime(df["earliest_cr_line"], format="%b-%y", errors="coerce")
    future = cr_date.dt.year > 2014
    cr_date[future] = cr_date[future] - pd.DateOffset(years=100)
    df["mths_since_earliest_cr_line"] = _months_since(cr_date)

    # Months since the loan was issued
    issue_date = pd.to_datetime(df["issue_d"], format="%b-%y", errors="coerce")
    df["mths_since_issue_d"] = _months_since(issue_date)

    # Missing values
    df["total_rev_hi_lim"] = df["total_rev_hi_lim"].fillna(df["funded_amnt"])
    df["annual_inc"] = df["annual_inc"].fillna(df["annual_inc"].mean())
    for col in ["mths_since_earliest_cr_line", "acc_now_delinq", "total_acc", "pub_rec",
                "open_acc", "inq_last_6mths", "delinq_2yrs"]:
        df[col] = df[col].fillna(0)

    # Target: 1 = good, 0 = bad (default)
    df["good_bad"] = np.where(df["loan_status"].isin(BAD_STATUSES), 0, 1)
    return df


# ---------------------------------------------------------------------------
# 2. Weight of Evidence and Information Value
# ---------------------------------------------------------------------------

def woe_table(x, y):
    """WoE and IV for one variable. x: categorical or binned series, y: good_bad (1 = good)."""
    df = pd.DataFrame({"category": x.astype(str), "good_bad": y.values})
    t = df.groupby("category")["good_bad"].agg(n_obs="count", prop_good="mean").reset_index()
    t["n_good"] = t["prop_good"] * t["n_obs"]
    t["n_bad"] = (1 - t["prop_good"]) * t["n_obs"]
    t["prop_n_good"] = t["n_good"] / t["n_good"].sum()
    t["prop_n_bad"] = t["n_bad"] / t["n_bad"].sum()
    t["WoE"] = np.log(t["prop_n_good"] / t["prop_n_bad"])
    t = t.sort_values("WoE").reset_index(drop=True)
    t["IV"] = ((t["prop_n_good"] - t["prop_n_bad"]) * t["WoE"]).replace([np.inf, -np.inf], np.nan).sum()
    return t


def information_value(df, y, variables):
    """IV ranking for several variables (continuous ones are cut into 10 quantile bins)."""
    rows = []
    for v in variables:
        x = df[v]
        if pd.api.types.is_numeric_dtype(x) and x.nunique() > 20:
            x = pd.qcut(x, 10, duplicates="drop")
        rows.append({"variable": v, "IV": woe_table(x, y)["IV"].iloc[0]})
    return pd.DataFrame(rows).sort_values("IV", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 3. Feature engineering for the PD model (coarse classing into dummy variables)
# ---------------------------------------------------------------------------

DISCRETE_GROUPS = {
    "grade": {g: [g] for g in "ABCDEFG"},
    "home_ownership": {
        "RENT_OTHER_NONE_ANY": ["RENT", "OTHER", "NONE", "ANY"],
        "OWN": ["OWN"],
        "MORTGAGE": ["MORTGAGE"],
    },
    "addr_state": {
        "ND_NE_IA_NV_FL_HI_AL": ["ND", "NE", "IA", "NV", "FL", "HI", "AL"],
        "NM_VA": ["NM", "VA"],
        "NY": ["NY"],
        "OK_TN_MO_LA_MD_NC": ["OK", "TN", "MO", "LA", "MD", "NC"],
        "CA": ["CA"],
        "UT_KY_AZ_NJ": ["UT", "KY", "AZ", "NJ"],
        "AR_MI_PA_OH_MN": ["AR", "MI", "PA", "OH", "MN"],
        "RI_MA_DE_SD_IN": ["RI", "MA", "DE", "SD", "IN"],
        "GA_WA_OR": ["GA", "WA", "OR"],
        "WI_MT": ["WI", "MT"],
        "TX": ["TX"],
        "IL_CT": ["IL", "CT"],
        "KS_SC_CO_VT_AK_MS": ["KS", "SC", "CO", "VT", "AK", "MS"],
        "WV_NH_WY_DC_ME_ID": ["WV", "NH", "WY", "DC", "ME", "ID"],
    },
    "verification_status": {v: [v] for v in ["Not Verified", "Source Verified", "Verified"]},
    "purpose": {
        "educ__sm_b__wedd__ren_en__mov__house": ["educational", "small_business", "wedding",
                                                 "renewable_energy", "moving", "house"],
        "credit_card": ["credit_card"],
        "debt_consolidation": ["debt_consolidation"],
        "oth__med__vacation": ["other", "medical", "vacation"],
        "major_purch__car__home_impr": ["major_purchase", "car", "home_improvement"],
    },
    "initial_list_status": {"f": ["f"], "w": ["w"]},
}

# Continuous variables: (label, lower bound, upper bound) -> lower < x <= upper
INF = np.inf
CONTINUOUS_BINS = {
    "term_int": ("term", [("36", -INF, 36), ("60", 36, INF)]),
    "emp_length_int": ("emp_length", [("0", -INF, 0), ("1", 0, 1), ("2-4", 1, 4),
                                      ("5-6", 4, 6), ("7-9", 6, 9), ("10", 9, INF)]),
    "mths_since_issue_d": ("mths_since_issue_d", [("<38", -INF, 37), ("38-39", 37, 39), ("40-41", 39, 41),
                                                  ("42-48", 41, 48), ("49-52", 48, 52), ("53-64", 52, 64),
                                                  ("65-84", 64, 84), (">84", 84, INF)]),
    "int_rate": ("int_rate", [("<9.548", -INF, 9.548), ("9.548-12.025", 9.548, 12.025),
                              ("12.025-15.74", 12.025, 15.74), ("15.74-20.281", 15.74, 20.281),
                              (">20.281", 20.281, INF)]),
    "mths_since_earliest_cr_line": ("mths_since_earliest_cr_line",
                                    [("<140", -INF, 140), ("141-164", 140, 164), ("165-247", 164, 247),
                                     ("248-270", 247, 270), ("271-352", 270, 352), (">352", 352, INF)]),
    "delinq_2yrs": ("delinq_2yrs", [("0", -INF, 0), ("1-3", 0, 3), (">=4", 3, INF)]),
    "inq_last_6mths": ("inq_last_6mths", [("0", -INF, 0), ("1-2", 0, 2), ("3-6", 2, 6), (">6", 6, INF)]),
    "open_acc": ("open_acc", [("0", -INF, 0), ("1-3", 0, 3), ("4-12", 3, 12), ("13-17", 12, 17),
                              ("18-22", 17, 22), ("23-25", 22, 25), ("26-30", 25, 30), (">=31", 30, INF)]),
    "pub_rec": ("pub_rec", [("0-2", -INF, 2), ("3-4", 2, 4), (">=5", 4, INF)]),
    "total_acc": ("total_acc", [("<=27", -INF, 27), ("28-51", 27, 51), (">=52", 51, INF)]),
    "acc_now_delinq": ("acc_now_delinq", [("0", -INF, 0), (">=1", 0, INF)]),
    "total_rev_hi_lim": ("total_rev_hi_lim", [("<=5K", -INF, 5000), ("5K-10K", 5000, 10000),
                                              ("10K-20K", 10000, 20000), ("20K-30K", 20000, 30000),
                                              ("30K-40K", 30000, 40000), ("40K-55K", 40000, 55000),
                                              ("55K-95K", 55000, 95000), (">95K", 95000, INF)]),
    "annual_inc": ("annual_inc", [("<20K", -INF, 20000), ("20K-30K", 20000, 30000), ("30K-40K", 30000, 40000),
                                  ("40K-50K", 40000, 50000), ("50K-60K", 50000, 60000),
                                  ("60K-70K", 60000, 70000), ("70K-80K", 70000, 80000),
                                  ("80K-90K", 80000, 90000), ("90K-100K", 90000, 100000),
                                  ("100K-120K", 100000, 120000), ("120K-140K", 120000, 140000),
                                  (">140K", 140000, INF)]),
    "dti": ("dti", [("<=1.4", -INF, 1.4), ("1.4-3.5", 1.4, 3.5), ("3.5-7.7", 3.5, 7.7),
                    ("7.7-10.5", 7.7, 10.5), ("10.5-16.1", 10.5, 16.1), ("16.1-20.3", 16.1, 20.3),
                    ("20.3-21.7", 20.3, 21.7), ("21.7-22.4", 21.7, 22.4), ("22.4-35", 22.4, 35),
                    (">35", 35, INF)]),
}

# Variables where "missing" carries meaning (no delinquency / no public record)
MISSING_AWARE_BINS = {
    "mths_since_last_delinq": [("0-3", -INF, 3), ("4-30", 3, 30), ("31-56", 30, 56), (">=57", 56, INF)],
    "mths_since_last_record": [("0-2", -INF, 2), ("3-20", 2, 20), ("21-31", 20, 31), ("32-80", 31, 80),
                               ("81-86", 80, 86), (">86", 86, INF)],
}

# Reference category for each original variable (dropped from the regression)
REFERENCE_CATEGORIES = [
    "grade:G", "home_ownership:RENT_OTHER_NONE_ANY", "addr_state:ND_NE_IA_NV_FL_HI_AL",
    "verification_status:Verified", "purpose:educ__sm_b__wedd__ren_en__mov__house",
    "initial_list_status:f", "term:60", "emp_length:0", "mths_since_issue_d:>84",
    "int_rate:>20.281", "mths_since_earliest_cr_line:<140", "delinq_2yrs:>=4", "inq_last_6mths:>6",
    "open_acc:0", "pub_rec:0-2", "total_acc:<=27", "acc_now_delinq:0", "total_rev_hi_lim:<=5K",
    "annual_inc:<20K", "dti:>35", "mths_since_last_delinq:0-3", "mths_since_last_record:0-2",
]


def build_pd_features(df):
    """Turn cleaned loan data into 0/1 dummy features. Works identically on any dataset."""
    out = {}
    for var, groups in DISCRETE_GROUPS.items():
        for label, values in groups.items():
            out[f"{var}:{label}"] = df[var].isin(values).astype(int)

    for col, (name, bins) in CONTINUOUS_BINS.items():
        x = df[col]
        for label, lo, hi in bins:
            out[f"{name}:{label}"] = ((x > lo) & (x <= hi)).astype(int)

    for col, bins in MISSING_AWARE_BINS.items():
        x = df[col]
        out[f"{col}:Missing"] = x.isna().astype(int)
        for label, lo, hi in bins:
            out[f"{col}:{label}"] = ((x > lo) & (x <= hi)).astype(int)

    return pd.DataFrame(out, index=df.index)


def original_feature(name):
    return name.split(":")[0]


# ---------------------------------------------------------------------------
# 4. Logistic regression with p-values
# ---------------------------------------------------------------------------

class LogisticRegressionWithPValues:
    """sklearn logistic regression (no regularisation) plus Wald p-values for each coefficient."""

    def __init__(self, max_iter=1000):
        self.model = linear_model.LogisticRegression(penalty=None, max_iter=max_iter)

    def fit(self, X, y):
        self.model.fit(X, y)
        X_arr = np.asarray(X, dtype=float)
        denom = 2.0 * (1.0 + np.cosh(self.model.decision_function(X)))
        fisher = np.dot((X_arr / denom[:, None]).T, X_arr)
        sigma = np.sqrt(np.diagonal(np.linalg.pinv(fisher)))
        z = self.model.coef_[0] / sigma
        self.coef_ = self.model.coef_
        self.intercept_ = self.model.intercept_
        self.p_values = [stat.norm.sf(abs(v)) * 2 for v in z]
        self.feature_names = list(X.columns)
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(X)

    def summary(self):
        t = pd.DataFrame({"Feature name": ["Intercept"] + self.feature_names,
                          "Coefficients": np.r_[self.intercept_, self.coef_[0]],
                          "p_values": np.r_[np.nan, self.p_values]})
        return t


# ---------------------------------------------------------------------------
# 5. Validation metrics
# ---------------------------------------------------------------------------

def ks_statistic(y_true, proba_good):
    """Max distance between cumulative distributions of goods and bads."""
    d = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(proba_good)}).sort_values("p")
    cum_bad = (1 - d["y"]).cumsum() / (1 - d["y"]).sum()
    cum_good = d["y"].cumsum() / d["y"].sum()
    return float((cum_bad - cum_good).max())


# ---------------------------------------------------------------------------
# 6. Scorecard (300-850)
# ---------------------------------------------------------------------------

def build_scorecard(summary, reference_categories, min_score=300, max_score=850):
    """Convert PD model coefficients into scorecard points."""
    ref = pd.DataFrame({"Feature name": reference_categories, "Coefficients": 0.0, "p_values": np.nan})
    sc = pd.concat([summary, ref], ignore_index=True)
    sc["Original feature name"] = sc["Feature name"].map(original_feature)

    is_int = sc["Feature name"] == "Intercept"
    grouped = sc[~is_int].groupby("Original feature name")["Coefficients"]
    min_sum = grouped.min().sum()
    max_sum = grouped.max().sum()
    scale = (max_score - min_score) / (max_sum - min_sum)

    # Feature points scale with the coefficients. The intercept gets the points
    # that make the worst possible borrower score exactly min_score.
    sc["Score - Calculation"] = sc["Coefficients"] * scale
    sc.loc[is_int, "Score - Calculation"] = min_score - min_sum * scale
    sc["Score - Final"] = sc["Score - Calculation"].round()

    # Rounding can push the maximum possible score to 851; fix the single
    # category with the largest rounding error so the range stays 300-850.
    g = sc[~is_int].groupby("Original feature name")["Score - Final"]
    max_possible = sc.loc[is_int, "Score - Final"].iloc[0] + g.max().sum()
    excess = max_possible - max_score
    if excess != 0:
        diff = sc["Score - Final"] - sc["Score - Calculation"]
        group_max = sc[~is_int].groupby("Original feature name")["Score - Final"].transform("max")
        candidates = diff[~is_int][sc.loc[~is_int, "Score - Final"] == group_max]
        idx = candidates.idxmax() if excess > 0 else candidates.idxmin()
        sc.loc[idx, "Score - Final"] -= excess
    return sc


def credit_scores(features, scorecard):
    """Score every loan: intercept points plus the points of each category it falls into."""
    pts = scorecard.set_index("Feature name")["Score - Final"]
    cols = [c for c in pts.index if c != "Intercept"]
    return features[cols].dot(pts[cols]) + pts["Intercept"]


def score_to_pd(score, scorecard, min_score=300, max_score=850):
    """Convert a credit score back into a probability of being good."""
    sc = scorecard
    is_int = sc["Feature name"] == "Intercept"
    g = sc[~is_int].groupby("Original feature name")["Coefficients"]
    min_sum, max_sum = g.min().sum(), g.max().sum()
    intercept = sc.loc[is_int, "Coefficients"].iloc[0]
    log_odds = intercept + min_sum + (score - min_score) / (max_score - min_score) * (max_sum - min_sum)
    return np.exp(log_odds) / (1 + np.exp(log_odds))
