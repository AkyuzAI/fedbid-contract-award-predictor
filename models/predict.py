# src/models/predict.py
"""
Inference module — loads the trained model and SHAP explainer,
runs predictions on new input, and returns a scored result with
the top contributing features.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from loguru import logger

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
from src.features.build_features import (
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
)

MODEL_PATH = Path("models/award_predictor.json")
SHAP_PATH = Path("models/shap_explainer.pkl")


class AwardPredictor:
    """
    Singleton-style wrapper around the trained model.
    Instantiate once at API startup; call .predict() per request.
    """

    def __init__(
        self,
        model_path: str | Path = MODEL_PATH,
        shap_path: str | Path = SHAP_PATH,
    ):
        model_path = Path(model_path)
        shap_path = Path(shap_path)

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found at {model_path}. Run src/models/train.py first."
            )

        logger.info(f"Loading model from {model_path}...")
        self.model = xgb.XGBClassifier()
        self.model.load_model(model_path)

        logger.info(f"Loading SHAP explainer from {shap_path}...")
        with open(shap_path, "rb") as f:
            shap_data = pickle.load(f)
        self.explainer: shap.TreeExplainer = shap_data["explainer"]
        self.feature_names: list[str] = shap_data["feature_names"]

        logger.info("AwardPredictor ready.")

    def _build_feature_row(self, raw_input: dict[str, Any]) -> pd.DataFrame:
        """
        Converts a raw API payload dict into a single-row feature DataFrame.
        Applies the same transformations as build_features.py, but for one row.
        """
        df = pd.DataFrame([raw_input])

        df = add_entity_profile_features(df)
        df = add_vendor_win_rate_features(df)
        df = add_agency_relationship_features(df)
        df = add_contract_value_features(df)
        df = add_competition_features(df)
        df = add_temporal_features(df)
        df = add_naics_psc_features(df)

        # Keep only model features, fill missing with 0
        all_features = NUMERIC_FEATURES + CATEGORICAL_FEATURES
        available = [f for f in all_features if f in self.feature_names]
        row = pd.DataFrame(columns=self.feature_names)

        for col in self.feature_names:
            if col in df.columns:
                row.at[0, col] = df[col].iloc[0]
            else:
                row.at[0, col] = 0

        return row.fillna(0)

    def predict(
        self,
        raw_input: dict[str, Any],
        top_n_features: int = 10,
    ) -> dict[str, Any]:
        """
        Run inference on a single opportunity-vendor pair.

        Args:
            raw_input:       Dict matching the fields expected by feature functions.
            top_n_features:  How many SHAP-ranked features to return.

        Returns:
            {
                "award_probability": float,      # 0.0–1.0
                "prediction": int,               # 1=likely win, 0=unlikely
                "confidence": str,               # "high" | "medium" | "low"
                "top_features": [                # SHAP-ranked drivers
                    {"feature": str, "value": float, "shap_impact": float},
                    ...
                ]
            }
        """
        X = self._build_feature_row(raw_input)
        X_arr = X.values.astype(np.float32)

        prob = float(self.model.predict_proba(X_arr)[0, 1])
        pred = int(prob >= 0.5)

        if prob >= 0.75:
            confidence = "high"
        elif prob >= 0.5:
            confidence = "medium"
        else:
            confidence = "low"

        # SHAP explanation
        shap_vals = self.explainer.shap_values(X_arr)[0]
        top_idx = np.argsort(np.abs(shap_vals))[::-1][:top_n_features]
        top_features = [
            {
                "feature": self.feature_names[i],
                "value": float(X_arr[0, i]),
                "shap_impact": float(shap_vals[i]),
            }
            for i in top_idx
        ]

        return {
            "award_probability": round(prob, 4),
            "prediction": pred,
            "confidence": confidence,
            "top_features": top_features,
        }
