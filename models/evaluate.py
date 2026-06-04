# src/models/evaluate.py
"""
Model evaluation: metrics, calibration, SHAP plots, and a
classification report — all printed and optionally saved to disk.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from loguru import logger
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
)

MODEL_PATH = Path("models/award_predictor.json")
SHAP_PATH = Path("models/shap_explainer.pkl")


def load_model_and_explainer():
    model = xgb.XGBClassifier()
    model.load_model(MODEL_PATH)
    with open(SHAP_PATH, "rb") as f:
        shap_data = pickle.load(f)
    return model, shap_data


def evaluate(
    data_dir: str = "data/processed",
    output_dir: str = "models/eval",
    threshold: float = 0.5,
) -> dict:
    """
    Full evaluation suite. Returns a dict of scalar metrics.

    Saves to output_dir:
        roc_curve.png
        pr_curve.png
        calibration.png
        shap_summary.png
        shap_bar.png
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    data_dir = Path(data_dir)
    X_test = pd.read_parquet(data_dir / "X_test.parquet")
    y_test = pd.read_parquet(data_dir / "y_test.parquet").values.ravel()

    model, shap_data = load_model_and_explainer()
    feature_names = shap_data["feature_names"]

    y_prob = model.predict_proba(X_test.values.astype(np.float32))[:, 1]
    y_pred = (y_prob >= threshold).astype(int)

    # ------------------------------------------------------------------
    # Scalar metrics
    # ------------------------------------------------------------------
    auc = roc_auc_score(y_test, y_prob)
    ap = average_precision_score(y_test, y_prob)
    report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)

    logger.info(f"ROC-AUC:           {auc:.4f}")
    logger.info(f"Average Precision: {ap:.4f}")
    logger.info(f"Confusion Matrix:\n{cm}")
    logger.info(f"\n{classification_report(y_test, y_pred)}")

    metrics = {
        "roc_auc": auc,
        "average_precision": ap,
        "precision_1": report["1"]["precision"],
        "recall_1": report["1"]["recall"],
        "f1_1": report["1"]["f1-score"],
    }

    # ------------------------------------------------------------------
    # ROC Curve
    # ------------------------------------------------------------------
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, label=f"XGBoost (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve — Contract Award Predictor")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "roc_curve.png", dpi=150)
    plt.close()

    # ------------------------------------------------------------------
    # Precision-Recall Curve
    # ------------------------------------------------------------------
    prec, rec, _ = precision_recall_curve(y_test, y_prob)
    plt.figure(figsize=(7, 5))
    plt.plot(rec, prec, label=f"XGBoost (AP={ap:.3f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "pr_curve.png", dpi=150)
    plt.close()

    # ------------------------------------------------------------------
    # Calibration
    # ------------------------------------------------------------------
    fraction_of_positives, mean_predicted = calibration_curve(
        y_test, y_prob, n_bins=10
    )
    plt.figure(figsize=(7, 5))
    plt.plot(mean_predicted, fraction_of_positives, "s-", label="XGBoost")
    plt.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    plt.xlabel("Mean Predicted Probability")
    plt.ylabel("Fraction of Positives")
    plt.title("Calibration Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "calibration.png", dpi=150)
    plt.close()

    # ------------------------------------------------------------------
    # SHAP
    # ------------------------------------------------------------------
    explainer = shap_data["explainer"]
    shap_values = explainer.shap_values(X_test.values.astype(np.float32))

    # Summary (beeswarm)
    plt.figure()
    shap.summary_plot(
        shap_values, X_test.values,
        feature_names=feature_names,
        show=False,
        max_display=20,
    )
    plt.tight_layout()
    plt.savefig(out / "shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Bar (mean |SHAP|)
    plt.figure()
    shap.summary_plot(
        shap_values, X_test.values,
        feature_names=feature_names,
        plot_type="bar",
        show=False,
        max_display=20,
    )
    plt.tight_layout()
    plt.savefig(out / "shap_bar.png", dpi=150, bbox_inches="tight")
    plt.close()

    logger.info(f"Evaluation artifacts saved to {out}/")
    return metrics


if __name__ == "__main__":
    evaluate()
