# src/api/app.py
"""
FastAPI application — exposes /predict and /health endpoints.
Mount with: uvicorn src.api.app:app --reload
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from src.api.schemas import (
    HealthResponse,
    PredictRequest,
    PredictResponse,
)
from src.models.predict import AwardPredictor

# Global predictor — loaded once at startup
_predictor: AwardPredictor | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model on startup; release on shutdown."""
    global _predictor
    try:
        _predictor = AwardPredictor()
        logger.info("Model loaded successfully at startup.")
    except FileNotFoundError as e:
        logger.warning(f"Model not found at startup: {e}. /predict will return 503.")
    yield
    _predictor = None
    logger.info("Application shutdown.")


app = FastAPI(
    title="Contract Award Predictor",
    description=(
        "Predicts the likelihood of a vendor winning a federal contract award "
        "given vendor profile and opportunity context. Powered by XGBoost + SHAP."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ------------------------------------------------------------------
# Routes
# ------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        model_loaded=_predictor is not None,
    )


@app.post("/predict", response_model=PredictResponse, tags=["Prediction"])
async def predict(request: PredictRequest) -> PredictResponse:
    """
    Score a vendor-opportunity pair.

    Returns an award probability, a binary prediction, a confidence tier,
    and the top SHAP feature drivers explaining the score.
    """
    if _predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded. Run training first.",
        )

    # Flatten nested Pydantic models into a flat dict for feature functions
    raw: dict = {}

    v = request.vendor
    raw["vendorUEINumber"] = v.uei
    raw["is_small_business"] = v.is_small_business
    raw["is_veteran_owned"] = v.is_veteran_owned
    raw["is_woman_owned"] = v.is_woman_owned
    raw["is_8a"] = v.is_8a
    raw["is_hubzone"] = v.is_hubzone
    raw["cage_code"] = v.cage_code
    raw["country"] = v.country
    raw["registration_date"] = v.registration_date
    raw["employee_count"] = v.employee_count
    raw["annual_revenue"] = v.annual_revenue

    o = request.opportunity
    raw["NAICS"] = o.naics_code
    raw["PSCCode"] = o.psc_code
    raw["agencyID"] = o.agency_id
    raw["awardDate"] = o.award_date
    raw["baseAndAllOptionsValue"] = o.base_and_all_options_value
    raw["totalObligatedAmount"] = o.total_obligated_amount
    raw["extentCompeted"] = o.extent_competed
    raw["typeOfSetAside"] = o.type_of_set_aside
    raw["numberOfOffersReceived"] = o.number_of_offers_received
    raw["effectiveDate"] = o.effective_date
    raw["completionDate"] = o.completion_date

    if request.history:
        h = request.history
        raw["vendor_total_wins"] = h.vendor_total_wins or 0
        raw["vendor_wins_in_window"] = h.vendor_wins_in_window or 0
        raw["vendor_agency_prior_wins"] = h.vendor_agency_prior_wins or 0
        raw["vendor_is_incumbent"] = h.vendor_is_incumbent or 0

    try:
        result = _predictor.predict(raw)
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

    return PredictResponse(**result)
