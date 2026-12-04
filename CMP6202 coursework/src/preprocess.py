import pandas as pd
from sklearn.model_selection import train_test_split

from config import RAW_CSV, PROCESSED_DIR, TARGET, RANDOM_STATE, TEST_SIZE


def load_raw() -> pd.DataFrame:
    """Read the original Kaggle CSV (Teertha, 2020) without changing it."""
    return pd.read_csv(RAW_CSV)


def audit(df: pd.DataFrame) -> dict:
    """Data-quality checks reported in Section 3.3 of the report."""
    return {
        "rows": len(df),
        "columns": df.shape[1],
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_ids": int(df["ID"].duplicated().sum()),
        "negative_experience_rows": int((df["Experience"] < 0).sum()),
        "invalid_zip_rows": int((df["ZIP Code"] < 10000).sum()),   # US ZIPs have 5 digits
        "unique_zip_codes": int(df["ZIP Code"].nunique()),
        "age_experience_corr": round(df["Age"].corr(df["Experience"]), 4),
        "positive_class_share": round(df[TARGET].mean(), 4),
    }


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """
    Stateless cleaning decisions (justified in report Section 3.3):
      1. ID         -> dropped: a row counter, no meaning (would only add noise).
      2. ZIP Code   -> dropped: 467 levels for 5,000 rows, one invalid 4-digit
                       value, and no relationship with the target in EDA.
      3. Experience -> dropped: r = 0.994 with Age (redundant) AND holds 52
                       impossible negative values. Dropping it fixes both.
    Outliers in Income / CCAvg / Mortgage are KEPT: they are real, high-value
    customers - exactly the group most likely to take a loan.
    """
    out = df.copy()  # never modify the original DataFrame
    out = out.drop(columns=["ID", "ZIP Code", "Experience"])
    # Readable 0/1 integer types for the binary flags
    for c in ["Personal Loan", "Securities Account", "CD Account", "Online", "CreditCard"]:
        out[c] = out[c].astype(int)
    return out


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Feature-engineering experiment (report Section 5).
    Both features are row-wise ratios, so they cannot leak information
    across rows and are safe to compute before or after the split.
      * SpendToIncome  = annual card spend / annual income  (CCAvg is $000/month)
      * IncomePerMember = income shared across the household
    """
    out = df.copy()
    out["SpendToIncome"] = (out["CCAvg"] * 12) / out["Income"]
    out["IncomePerMember"] = out["Income"] / out["Family"]
    return out


def split(df: pd.DataFrame):
    """Stratified 80/20 split so both sets keep the 9.6% acceptance rate."""
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return train_test_split(X, y, test_size=TEST_SIZE,
                            random_state=RANDOM_STATE, stratify=y)


def save_processed(X_train, X_test, y_train, y_test):
    """Save the pre-processed stages so the marker can inspect them."""
    X_train.assign(**{TARGET: y_train}).to_csv(PROCESSED_DIR / "train.csv", index=False)
    X_test.assign(**{TARGET: y_test}).to_csv(PROCESSED_DIR / "test.csv", index=False)
