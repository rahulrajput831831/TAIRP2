"""
preprocessing.py
----------------
Customer Segmentation Project - Data Preprocessing Module
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
import warnings
warnings.filterwarnings("ignore")


def load_data(filepath: str, sep: str = "\t") -> pd.DataFrame:
    """Load raw dataset from a CSV/TSV file."""
    df = pd.read_csv(filepath, sep=sep)
    print(f"[INFO] Dataset loaded: {df.shape[0]:,} rows x {df.shape[1]} columns")
    return df


def drop_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows with missing values."""
    before = len(df)
    df = df.dropna()
    print(f"[INFO] Removed {before - len(df)} rows with missing values. Remaining: {len(df):,}")
    return df


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Remove exact duplicate rows."""
    before = len(df)
    df = df.drop_duplicates()
    print(f"[INFO] Removed {before - len(df)} duplicate rows.")
    return df


def remove_outliers(df: pd.DataFrame, col: str, upper_quantile: float = 0.99) -> pd.DataFrame:
    """Remove extreme outliers beyond a given quantile threshold."""
    upper = df[col].quantile(upper_quantile)
    before = len(df)
    df = df[df[col] <= upper]
    print(f"[INFO] Outlier removal on '{col}': {before - len(df)} rows removed.")
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create meaningful derived features from raw columns."""
    df = df.copy()

    # Age from birth year
    df["Age"] = 2024 - df["Year_Birth"]

    # Customer tenure
    df["Dt_Customer"] = pd.to_datetime(df["Dt_Customer"], dayfirst=True)
    max_date = df["Dt_Customer"].max()
    df["Customer_Tenure_Days"] = (max_date - df["Dt_Customer"]).dt.days

    # Spending aggregates
    spend_cols = ["MntWines", "MntFruits", "MntMeatProducts",
                  "MntFishProducts", "MntSweetProducts", "MntGoldProds"]
    df["Total_Spending"] = df[spend_cols].sum(axis=1)

    # Purchase channel aggregates
    purchase_cols = ["NumDealsPurchases", "NumWebPurchases",
                     "NumCatalogPurchases", "NumStorePurchases"]
    df["Total_Purchases"] = df[purchase_cols].sum(axis=1)

    # Family structure
    df["Total_Children"] = df["Kidhome"] + df["Teenhome"]

    # Campaign engagement
    cmp_cols = ["AcceptedCmp1", "AcceptedCmp2", "AcceptedCmp3",
                "AcceptedCmp4", "AcceptedCmp5", "Response"]
    df["Campaigns_Accepted"] = df[cmp_cols].sum(axis=1)

    # Lifestyle flags
    df["Has_Partner"] = df["Marital_Status"].isin(["Married", "Together"]).astype(int)
    df["Is_Parent"] = (df["Total_Children"] > 0).astype(int)

    print("[INFO] Feature engineering complete.")
    return df


def simplify_education(df: pd.DataFrame) -> pd.DataFrame:
    """Map education levels to three broad tiers."""
    mapping = {"Basic": "Low", "2n Cycle": "Mid", "Graduation": "Mid",
               "Master": "High", "PhD": "High"}
    df = df.copy()
    df["Education"] = df["Education"].map(mapping)
    return df


def encode_categoricals(df: pd.DataFrame, cols: list = None) -> pd.DataFrame:
    """Label-encode categorical columns."""
    df = df.copy()
    if cols is None:
        cols = df.select_dtypes(include="object").columns.tolist()
    le = LabelEncoder()
    for col in cols:
        df[col] = le.fit_transform(df[col].astype(str))
    return df


def select_features(df: pd.DataFrame) -> pd.DataFrame:
    """Select final feature set for clustering."""
    drop_cols = ["ID", "Year_Birth", "Dt_Customer", "Z_CostContact", "Z_Revenue",
                 "AcceptedCmp1", "AcceptedCmp2", "AcceptedCmp3", "AcceptedCmp4",
                 "AcceptedCmp5", "Response", "Complain"]
    existing_drops = [c for c in drop_cols if c in df.columns]
    df = df.drop(columns=existing_drops)
    print(f"[INFO] Feature selection done. Final features: {df.shape[1]}")
    return df


def scale_features(df: pd.DataFrame) -> tuple:
    """Standard-scale all numeric features. Returns (df_scaled, scaler)."""
    scaler = StandardScaler()
    scaled_array = scaler.fit_transform(df)
    df_scaled = pd.DataFrame(scaled_array, columns=df.columns, index=df.index)
    print(f"[INFO] Standard scaling applied to {df.shape[1]} features.")
    return df_scaled, scaler


def full_pipeline(filepath: str) -> tuple:
    """End-to-end preprocessing pipeline. Returns (df_raw, df_scaled, scaler)."""
    df = load_data(filepath)
    df = drop_missing(df)
    df = remove_duplicates(df)
    df = remove_outliers(df, col="Income", upper_quantile=0.99)
    df = engineer_features(df)
    df = simplify_education(df)
    df = encode_categoricals(df, cols=["Education", "Marital_Status"])
    df = select_features(df)
    df_scaled, scaler = scale_features(df)
    return df, df_scaled, scaler
