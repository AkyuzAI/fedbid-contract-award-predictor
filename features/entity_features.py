# src/features/entity_features.py
"""
Vendor/entity-level features derived from SAM entity data and
historical FPDS award history.

Features fall into three groups:
  1. Static profile features  — from SAM registration (size, certifications, age)
  2. Win-rate features        — computed from historical FPDS awards
  3. Agency relationship      — vendor's prior work with the awarding agency
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from loguru import logger


def add_entity_profile_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Derives static vendor profile features from SAM entity columns.
    Expects columns produced by pipeline.py's build_raw_joined().

    New columns added:
        vendor_is_small       bool
        vendor_is_veteran     bool
        vendor_is_woman       bool
        vendor_is_8a          bool
        vendor_is_hubzone     bool
        vendor_cert_count     int    (total socioeconomic certifications held)
        vendor_has_cage       bool
        vendor_country_us     bool
        vendor_reg_age_days   float  (days since SAM registration at award date)
        employee_count_log    float  (log1p of employee count)
        annual_revenue_log    float  (log1p of annual revenue in USD)
    """
    out = df.copy()

    # Boolean certification flags — coerce to int for ML
    bool_flags = {
        "vendor_is_small": "is_small_business",
        "vendor_is_veteran": "is_veteran_owned",
        "vendor_is_woman": "is_woman_owned",
        "vendor_is_8a": "is_8a",
        "vendor_is_hubzone": "is_hubzone",
    }
    for new_col, src_col in bool_flags.items():
        if src_col in out.columns:
            out[new_col] = (
                out[src_col]
                .map({"Y": 1, "Yes": 1, True: 1, "true": 1, "1": 1})
                .fillna(0)
                .astype(int)
            )
        else:
            out[new_col] = 0

    # Total certifications held (signals experience navigating gov contracting)
    cert_cols = [
        "vendor_is_small", "vendor_is_veteran",
        "vendor_is_woman", "vendor_is_8a", "vendor_is_hubzone"
    ]
    out["vendor_cert_count"] = out[cert_cols].sum(axis=1)

    # CAGE code presence — prerequisite for most awards
    if "cage_code" in out.columns:
        out["vendor_has_cage"] = out["cage_code"].notna().astype(int)
    else:
        out["vendor_has_cage"] = 0

    # US-based vendor
    if "country" in out.columns:
        out["vendor_country_us"] = (out["country"] == "USA").astype(int)
    else:
        out["vendor_country_us"] = 0

    # Registration age at time of award (proxy for market experience)
    if "registration_date" in out.columns and "awardDate" in out.columns:
        reg_date = pd.to_datetime(out["registration_date"], errors="coerce")
        award_date = pd.to_datetime(out["awardDate"], errors="coerce")
        out["vendor_reg_age_days"] = (award_date - reg_date).dt.days.clip(lower=0)
    else:
        out["vendor_reg_age_days"] = np.nan

    # Log-scaled numeric fields — reduce skew from extreme outliers
    if "employee_count" in out.columns:
        out["employee_count_log"] = np.log1p(
            pd.to_numeric(out["employee_count"], errors="coerce").fillna(0)
        )
    else:
        out["employee_count_log"] = np.nan

    if "annual_revenue" in out.columns:
        out["annual_revenue_log"] = np.log1p(
            pd.to_numeric(out["annual_revenue"], errors="coerce").fillna(0)
        )
    else:
        out["annual_revenue_log"] = np.nan

    logger.info("Entity profile features added.")
    return out


def add_vendor_win_rate_features(
    df: pd.DataFrame,
    window_days: int = 730,
) -> pd.DataFrame:
    """
    Computes rolling historical win-rate features per vendor.

    Because every FPDS row is a won award (label=1), we compute
    win-rate as:
        wins_in_window / total_bids_in_window

    Since we only have wins in FPDS, total_bids is approximated as
    the count of distinct solicitations a vendor appears in across
    all records. In a real deployment, pair with SAM opportunity data
    to get true bid counts.

    New columns added:
        vendor_total_wins         int    (lifetime wins in training data)
        vendor_wins_in_window     int    (wins in rolling window)
        vendor_win_rate           float  (wins_in_window / total_awards_in_window)
        vendor_avg_award_value    float  (mean baseAndAllOptionsValue)
        vendor_award_value_log    float  (log1p of above)
    """
    out = df.copy()

    uei_col = "vendorUEINumber"
    date_col = "awardDate"
    value_col = "baseAndAllOptionsValue"

    if uei_col not in out.columns or date_col not in out.columns:
        logger.warning("Missing UEI or awardDate — skipping win-rate features.")
        out["vendor_total_wins"] = np.nan
        out["vendor_wins_in_window"] = np.nan
        out["vendor_win_rate"] = np.nan
        out["vendor_avg_award_value"] = np.nan
        out["vendor_award_value_log"] = np.nan
        return out

    out = out.sort_values(date_col).reset_index(drop=True)

    # Lifetime win counts per vendor
    out["vendor_total_wins"] = out.groupby(uei_col)[uei_col].transform("count")

    # Rolling window wins (exclude current row — avoid leakage)
    cutoff_days = pd.Timedelta(days=window_days)

    wins_in_window = []
    dates = out[date_col].values
    ueis = out[uei_col].values

    for i, (uei, d) in enumerate(zip(ueis, dates)):
        if pd.isnull(d):
            wins_in_window.append(np.nan)
            continue
        mask = (
            (ueis == uei) &
            (dates < d) &
            (dates >= (d - cutoff_days))
        )
        wins_in_window.append(int(mask.sum()))

    out["vendor_wins_in_window"] = wins_in_window

    # Win rate proxy: wins_in_window / (wins_in_window + 1) — Laplace smoothed
    out["vendor_win_rate"] = out["vendor_wins_in_window"] / (
        out["vendor_wins_in_window"] + 1
    )

    # Average award value per vendor
    if value_col in out.columns:
        out["vendor_avg_award_value"] = out.groupby(uei_col)[value_col].transform("mean")
        out["vendor_award_value_log"] = np.log1p(
            out["vendor_avg_award_value"].clip(lower=0)
        )
    else:
        out["vendor_avg_award_value"] = np.nan
        out["vendor_award_value_log"] = np.nan

    logger.info(f"Vendor win-rate features added (window={window_days} days).")
    return out


def add_agency_relationship_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Captures the strength of a vendor's prior relationship with an agency.

    Prior relationship is a strong predictor of award likelihood —
    incumbents win far more often than new entrants.

    New columns added:
        vendor_agency_prior_wins   int    (times vendor won with this agency)
        vendor_agency_win_share    float  (vendor's share of agency awards)
        vendor_is_incumbent        bool   (won with agency in last 365 days)
    """
    out = df.copy()

    uei_col = "vendorUEINumber"
    agency_col = "agencyID"
    date_col = "awardDate"

    if not all(c in out.columns for c in [uei_col, agency_col, date_col]):
        logger.warning("Missing columns for agency relationship features.")
        out["vendor_agency_prior_wins"] = np.nan
        out["vendor_agency_win_share"] = np.nan
        out["vendor_is_incumbent"] = 0
        return out

    out = out.sort_values(date_col).reset_index(drop=True)

    # Prior wins with this specific agency (excluding current row)
    out["vendor_agency_prior_wins"] = (
        out.groupby([uei_col, agency_col]).cumcount()
    )

    # Vendor's share of this agency's total awards
    agency_total = out.groupby(agency_col)[agency_col].transform("count")
    out["vendor_agency_win_share"] = out["vendor_agency_prior_wins"] / agency_total.clip(lower=1)

    # Incumbent flag: won with this agency in past 365 days
    incumbent_flags = []
    dates = out[date_col].values
    ueis = out[uei_col].values
    agencies = out[agency_col].values
    window = pd.Timedelta(days=365)

    for i, (uei, agency, d) in enumerate(zip(ueis, agencies, dates)):
        if pd.isnull(d):
            incumbent_flags.append(0)
            continue
        mask = (
            (ueis == uei) &
            (agencies == agency) &
            (dates < d) &
            (dates >= (d - window))
        )
        incumbent_flags.append(1 if mask.sum() > 0 else 0)

    out["vendor_is_incumbent"] = incumbent_flags

    logger.info("Agency relationship features added.")
    return out
