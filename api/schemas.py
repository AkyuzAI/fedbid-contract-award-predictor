# src/api/schemas.py
"""
Pydantic request/response models for the FastAPI prediction endpoint.
"""

from __future__ import annotations

from typing import Any, Optional
from pydantic import BaseModel, Field


class VendorProfile(BaseModel):
    """SAM.gov entity data for the vendor being scored."""
    uei: Optional[str] = Field(None, description="Unique Entity Identifier (UEI)")
    is_small_business: Optional[str] = Field(None, description="Y/N")
    is_veteran_owned: Optional[str] = Field(None, description="Y/N")
    is_woman_owned: Optional[str] = Field(None, description="Y/N")
    is_8a: Optional[str] = Field(None, description="Y/N")
    is_hubzone: Optional[str] = Field(None, description="Y/N")
    cage_code: Optional[str] = None
    country: Optional[str] = Field(None, description="ISO 3-letter country code, e.g. USA")
    registration_date: Optional[str] = Field(None, description="ISO date: YYYY-MM-DD")
    employee_count: Optional[float] = None
    annual_revenue: Optional[float] = None


class OpportunityContext(BaseModel):
    """Details about the contract opportunity being evaluated."""
    naics_code: Optional[str] = Field(None, description="6-digit NAICS code")
    psc_code: Optional[str] = Field(None, description="Product/Service Code")
    agency_id: Optional[str] = None
    award_date: Optional[str] = Field(None, description="ISO date: YYYY-MM-DD")
    base_and_all_options_value: Optional[float] = Field(None, description="Total contract ceiling ($)")
    total_obligated_amount: Optional[float] = None
    extent_competed: Optional[str] = Field(None, description="FPDS extent competed code, e.g. A, B, G")
    type_of_set_aside: Optional[str] = Field(None, description="e.g. SBA, 8A, HZC, NONE")
    number_of_offers_received: Optional[int] = None
    effective_date: Optional[str] = Field(None, description="ISO date: YYYY-MM-DD")
    completion_date: Optional[str] = Field(None, description="ISO date: YYYY-MM-DD")


class HistoricalContext(BaseModel):
    """Optional pre-computed historical signals (speeds up inference)."""
    vendor_total_wins: Optional[int] = Field(None, description="Total prior wins in training data")
    vendor_wins_in_window: Optional[int] = Field(None, description="Wins in last 2-year window")
    vendor_agency_prior_wins: Optional[int] = Field(None, description="Wins with this specific agency")
    vendor_is_incumbent: Optional[int] = Field(0, description="1 if vendor won with this agency in last year")


class PredictRequest(BaseModel):
    vendor: VendorProfile
    opportunity: OpportunityContext
    history: Optional[HistoricalContext] = None

    model_config = {
        "json_schema_extra": {
            "example": {
                "vendor": {
                    "uei": "ABC123XYZ456",
                    "is_small_business": "Y",
                    "is_8a": "N",
                    "cage_code": "1A2B3",
                    "country": "USA",
                    "registration_date": "2015-06-01",
                    "employee_count": 45,
                    "annual_revenue": 8500000,
                },
                "opportunity": {
                    "naics_code": "541511",
                    "agency_id": "9700",
                    "award_date": "2025-09-15",
                    "base_and_all_options_value": 2400000,
                    "extent_competed": "A",
                    "type_of_set_aside": "SBA",
                    "number_of_offers_received": 6,
                },
                "history": {
                    "vendor_total_wins": 12,
                    "vendor_wins_in_window": 3,
                    "vendor_agency_prior_wins": 2,
                    "vendor_is_incumbent": 1,
                },
            }
        }
    }


class FeatureImpact(BaseModel):
    feature: str
    value: float
    shap_impact: float


class PredictResponse(BaseModel):
    award_probability: float = Field(..., description="Predicted probability of award (0–1)")
    prediction: int = Field(..., description="1 = likely win, 0 = unlikely")
    confidence: str = Field(..., description="high | medium | low")
    top_features: list[FeatureImpact] = Field(..., description="Top SHAP-ranked feature drivers")


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    version: str = "1.0.0"
