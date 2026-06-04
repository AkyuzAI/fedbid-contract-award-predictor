# src/features/build_features.py
"""
Assembles the full feature matrix from raw joined data.

Steps:
  1. Apply all feature engineering functions
  2. Generate negative samples (non-winning vendors per opportunity)
  3. Select and encode final feature columns
  4. Split into train/test sets
  5. Save feature matrix to data/processed/
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from src.features.entity_features import (
    add_agency_relationship_features,
    add_entity_profile_features,
    add_vendor_win_rate_features,
)
from src.features.opportunity_features import (
    add_competition_features,
    add_contract_value_features,
    add_naics_psc_features,
    add_temporal_features,
)

# Final numeric features fed to the model
NUMERIC_FEATURES = [
    "vendor_cert_count",
    "vendor_has_cage",
    "vendor_country_us",
    "vendor_reg_age_days",
    "employee_count_log",
    "annual_revenue_log",
    "vendor_total_wins",
    "vendor_wins_in_window",
    "vendor_win_rate",
    "vendor_award_value_log",
    "vendor_agency_prior_wins",
    "vendor_agency_win_share",
    "vendor_is_incumbent",
    "vendor_is_small",
    "vendor_is_veteran",
    "vendor_is_woman",
    "vendor_is_8a",
    "vendor_is_hubzone",
    "contract_value_log",
    "contract_obligated_log",
    "contract_option_ratio",
    "competition_score",
    "is_sole_source",
    "num_offers_log",
    "set_aside_is_small_biz",
    "award_month",
    "award_quarter",
    "award_fiscal_quarter",
    "award_is_q4",
    "award_day_of_week",
    "contract_duration_days",
    "agency_award_frequency",
]

# Categorical features to label-encode
CATEGORICAL_FEATURES = [
    "contract_size_bucket",
    "set_aside_type",
    "naics_2digit",
    "naics_3digit",
    "psc_group",
]

TARGET = "award_won"


def generate_negative_samples(
    df: pd.DataFrame,
    neg_ratio: float = 3.0,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    FPDS only contains winners. We create synthetic non-winners by:
      - Taking each solicitation's winner record
      - Sampling vendors from *other* solicitations in the same NAICS
        as synthetic losers for that opportunity

    This is a simplified negative sampling approach. A more rigorous
    method would use actual bid data from SAM.gov opportunity history.

    Args:
        df: DataFrame with award_won=1 for all rows
        neg_ratio: number of negatives to generate per positive
        random_state: reproducibility seed
    """
    rng = np.random.default_rng(random_state)
    positives = df.copy()
    positives["award_won"] = 1

    negatives_list = []
    vendor_pool = df[["vendorUEINumber", "employee_count_log",
                       "annual_revenue_log", "vendor_cert_count",
                       "vendor_is_small", "vendor_has_cage",
                       "vendor_country_us"]].drop_duplicates("vendorUEINumber")

    n_neg = int(len(positives) * neg_ratio)
    logger.info(f"Generating {n_neg} negative samples...")

    # Sample random vendor profiles and pair with opportunity features
    sampled_vendors = vendor_pool.sample(
        n=min(n_neg, len(vendor_pool)),
        replace=True,
        random_state=random_state,
    ).reset_index(drop=True)

    # Sample opportunity contexts for negatives
    sampled_opps = positives.sample(
        n=min(n_neg, len(positives)),
        replace=True,
        random_state=random_state + 1,
    ).reset_index(drop=True)

    neg_df = sampled_opps.copy()
    # Overwrite vendor columns with sampled "losing" vendors
    for col in sampled_vendors.columns:
        if col in neg_df.columns:
            neg_df[col] = sampled_vendors[col].values

    neg_df["award_won"] = 0
    neg_df["vendor_wins_in_window"] = 0
    neg_df["vendor_win_rate"] = 0.0
    neg_df["vendor_is_incumbent"] = 0
    neg_df["vendor_agency_prior_wins"] = 0
    neg_df["vendor_agency_win_share"] = 0.0

    combined = pd.concat([positives, neg_df], ignore_index=True)
    combined = combined.sample(frac=1, random_state=random_state).reset_index(drop=True)
    logger.info(
        f"Dataset: {positives.shape[0]} positives + {neg_df.shape[0]} negatives "
        f"= {combined.shape[0]} total"
    )
    return combined


def encode_categoricals(
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, LabelEncoder]]:
    """Label-encode categorical columns. Fit on train, transform both."""
    encoders: dict[str, LabelEncoder] = {}
    for col in CATEGORICAL_FEATURES:
        if col not in train.columns:
            continue
        le = LabelEncoder()
        train[col] = le.fit_transform(train[col].astype(str).fillna("unknown"))
        test[col] = test[col].astype(str).fillna("unknown").map(
            lambda x, le=le: le.transform([x])[0]
            if x in le.classes_ else -1
        )
        encoders[col] = le
    return train, test, encoders


def build_feature_matrix(
    joined_path: str = "data/processed/joined.parquet",
    output_dir: str = "data/processed",
    test_size: float = 0.2,
    neg_ratio: float = 3.0,
    win_rate_window_days: int = 730,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Full feature pipeline. Returns X_train, X_test, y_train, y_test.

    Also saves:
        data/processed/X_train.parquet
        data/processed/X_test.parquet
        data/processed/y_train.parquet
        data/processed/y_test.parquet
    """
    logger.info(f"Loading joined data from {joined_path}...")
    df = pd.read_parquet(joined_path)
    logger.info(f"Loaded {df.shape[0]} rows × {df.shape[1]} columns.")

    # --- Feature engineering ---
    logger.info("Engineering features...")
    df = add_entity_profile_features(df)
    df = add_vendor_win_rate_features(df, window_days=win_rate_window_days)
    df = add_agency_relationship_features(df)
    df = add_contract_value_features(df)
    df = add_competition_features(df)
    df = add_temporal_features(df)
    df = add_naics_psc_features(df)

    # --- Negative sample generation ---
    df = generate_negative_samples(df, neg_ratio=neg_ratio, random_state=random_state)

    # --- Select feature columns ---
    all_features = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    available = [c for c in all_features if c in df.columns]
    missing = set(all_features) - set(available)
    if missing:
        logger.warning(f"Missing feature columns (will be skipped): {missing}")

    X = df[available].copy()
    y = df[TARGET].copy()

    # Impute remaining NaNs with median for numerics
    for col in NUMERIC_FEATURES:
        if col in X.columns:
            X[col] = X[col].fillna(X[col].median())

    # --- Train/test split (time-aware if possible) ---
    if "awardDate" in df.columns:
        df["awardDate"] = pd.to_datetime(df["awardDate"], errors="coerce")
        cutoff = df["awardDate"].quantile(1 - test_size)
        train_mask = df["awardDate"] <= cutoff
        X_train, X_test = X[train_mask], X[~train_mask]
        y_train, y_test = y[train_mask], y[~train_mask]
        logger.info(f"Time-based split at {cutoff.date()}")
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )

    # --- Encode categoricals ---
    X_train, X_test, _ = encode_categoricals(X_train.copy(), X_test.copy())

    # --- Save ---
    out = Path(output_dir)
    X_train.to_parquet(out / "X_train.parquet", index=False)
    X_test.to_parquet(out / "X_test.parquet", index=False)
    y_train.to_frame().to_parquet(out / "y_train.parquet", index=False)
    y_test.to_frame().to_parquet(out / "y_test.parquet", index=False)

    logger.info(
        f"Feature matrix saved. "
        f"Train: {X_train.shape}, Test: {X_test.shape}"
    )
    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    build_feature_matrix()
