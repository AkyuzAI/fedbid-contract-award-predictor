# src/features/opportunity_features.py
"""
Solicitation/opportunity-level features derived from FPDS award data.

These features describe the *opportunity itself*, not the vendor —
things like contract size, set-aside type, competition level, and
temporal signals.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from loguru import logger


# FPDS extent-competed codes and their competition level (0=sole source, 1=full)
COMPETITION_MAP = {
    "A": 1.0,   # Full and Open Competition
    "B": 0.8,   # Not Available for Competition
    "C": 0.5,   # Not Competed under SAP
    "D": 0.3,   # Full and Open Competition after exclusion of sources
    "E": 0.2,   # Follow On to Competed Action
    "F": 0.1,   # Competed under SAP
    "G": 0.0,   # Not Competed
    "CDO": 0.0, # Competitive Delivery Order
}

SET_ASIDE_MAP = {
    "SBA": "small_business",
    "8A": "8a",
    "HZC": "hubzone",
    "SDVOSBC": "sdvosb",
    "WOSB": "wosb",
    "EDWOSB": "edwosb",
    "VSB": "veteran",
    "NONE": "none",
}

CONTRACT_TYPE_MAP = {
    "A": "fixed_price",
    "B": "fixed_price",
    "C": "fixed_price",
    "J": "indefinite_delivery",
    "K": "indefinite_delivery",
    "L": "indefinite_delivery",
    "M": "order",
    "S": "service",
    "T": "time_and_materials",
    "U": "labor_hours",
    "V": "cost_plus",
    "W": "cost_plus",
    "X": "cost_plus",
    "Y": "cost_plus",
    "Z": "cost_plus",
}


def add_contract_value_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Derives features from contract dollar values.

    New columns:
        contract_value_log         float  (log1p of baseAndAllOptionsValue)
        contract_obligated_log     float  (log1p of totalObligatedAmount)
        contract_option_ratio      float  (obligated / all_options — utilization rate)
        contract_size_bucket       str    (micro/small/medium/large/mega)
    """
    out = df.copy()

    val_col = "baseAndAllOptionsValue"
    obl_col = "totalObligatedAmount"

    for col in [val_col, obl_col]:
        out[col] = pd.to_numeric(out.get(col), errors="coerce")

    out["contract_value_log"] = np.log1p(out[val_col].clip(lower=0))
    out["contract_obligated_log"] = np.log1p(out[obl_col].clip(lower=0))

    # Option utilization ratio
    out["contract_option_ratio"] = (
        out[obl_col] / out[val_col].replace(0, np.nan)
    ).clip(0, 1)

    # Size buckets for categorical embedding
    def bucket(v):
        if pd.isnull(v):
            return "unknown"
        if v < 10_000:
            return "micro"
        if v < 250_000:
            return "small"
        if v < 2_000_000:
            return "medium"
        if v < 25_000_000:
            return "large"
        return "mega"

    out["contract_size_bucket"] = out[val_col].apply(bucket)

    logger.info("Contract value features added.")
    return out


def add_competition_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encodes competition level and set-aside type.

    New columns:
        competition_score          float  (0=sole source, 1=full & open)
        num_offers_received        int    (clipped at 50)
        num_offers_log             float
        is_sole_source             bool
        set_aside_type             str    (standardized category)
        set_aside_is_small_biz     bool   (any small business set-aside)
    """
    out = df.copy()

    # Competition score
    if "extentCompeted" in out.columns:
        out["competition_score"] = (
            out["extentCompeted"].map(COMPETITION_MAP).fillna(0.5)
        )
        out["is_sole_source"] = (out["competition_score"] == 0.0).astype(int)
    else:
        out["competition_score"] = np.nan
        out["is_sole_source"] = 0

    # Number of offers
    if "numberOfOffersReceived" in out.columns:
        out["num_offers_received"] = (
            pd.to_numeric(out["numberOfOffersReceived"], errors="coerce")
            .clip(upper=50)
            .fillna(0)
            .astype(int)
        )
        out["num_offers_log"] = np.log1p(out["num_offers_received"])
    else:
        out["num_offers_received"] = 0
        out["num_offers_log"] = 0.0

    # Set-aside type
    if "typeOfSetAside" in out.columns:
        out["set_aside_type"] = (
            out["typeOfSetAside"]
            .map(SET_ASIDE_MAP)
            .fillna("other")
        )
    else:
        out["set_aside_type"] = "unknown"

    small_biz_types = {"small_business", "8a", "hubzone", "sdvosb", "wosb", "edwosb", "veteran"}
    out["set_aside_is_small_biz"] = out["set_aside_type"].isin(small_biz_types).astype(int)

    logger.info("Competition features added.")
    return out


def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extracts time-based signals from award and solicitation dates.

    New columns:
        award_month                int    (1–12, fiscal seasonality)
        award_quarter              int    (1–4)
        award_fiscal_quarter       int    (Q1=Oct–Dec in US federal FY)
        award_is_q4                bool   (Jul–Sep, year-end spending surge)
        award_day_of_week          int    (0=Mon, 4=Fri)
        contract_duration_days     float  (effectiveDate → completionDate)
    """
    out = df.copy()

    date_col = "awardDate"
    if date_col in out.columns:
        dt = pd.to_datetime(out[date_col], errors="coerce")
        out["award_month"] = dt.dt.month
        out["award_quarter"] = dt.dt.quarter
        # Federal fiscal year: Oct=Q1, Jan=Q2, Apr=Q3, Jul=Q4
        out["award_fiscal_quarter"] = ((dt.dt.month - 10) % 12 // 3 + 1)
        out["award_is_q4"] = ((dt.dt.month >= 7) & (dt.dt.month <= 9)).astype(int)
        out["award_day_of_week"] = dt.dt.dayofweek
    else:
        for col in ["award_month", "award_quarter", "award_fiscal_quarter",
                    "award_day_of_week"]:
            out[col] = np.nan
        out["award_is_q4"] = 0

    # Contract duration
    if "effectiveDate" in out.columns and "completionDate" in out.columns:
        eff = pd.to_datetime(out["effectiveDate"], errors="coerce")
        comp = pd.to_datetime(out["completionDate"], errors="coerce")
        out["contract_duration_days"] = (comp - eff).dt.days.clip(lower=0)
    else:
        out["contract_duration_days"] = np.nan

    logger.info("Temporal features added.")
    return out


def add_naics_psc_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encodes NAICS and PSC codes as categorical features and
    adds agency-level award frequency as a numeric signal.

    New columns:
        naics_2digit               str    (sector-level rollup)
        naics_3digit               str    (subsector-level rollup)
        psc_group                  str    (first character of PSC code)
        agency_award_frequency     int    (total awards from this agency in dataset)
    """
    out = df.copy()

    if "NAICS" in out.columns:
        naics_str = out["NAICS"].astype(str).str.zfill(6)
        out["naics_2digit"] = naics_str.str[:2]
        out["naics_3digit"] = naics_str.str[:3]
    else:
        out["naics_2digit"] = "unknown"
        out["naics_3digit"] = "unknown"

    if "PSCCode" in out.columns:
        out["psc_group"] = out["PSCCode"].astype(str).str[:1].str.upper()
    else:
        out["psc_group"] = "unknown"

    if "agencyID" in out.columns:
        freq = out.groupby("agencyID")["agencyID"].transform("count")
        out["agency_award_frequency"] = freq
    else:
        out["agency_award_frequency"] = np.nan

    logger.info("NAICS/PSC/agency features added.")
    return out
