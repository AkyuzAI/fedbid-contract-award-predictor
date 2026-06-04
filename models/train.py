# src/models/train.py
"""
Training loop with Optuna hyperparameter tuning.
Supports XGBoost, LightGBM, and Logistic Regression.
Saves the best model and a SHAP explainer.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import shap
import xgboost as xgb
import lightgbm as lgb
from loguru import logger
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

optuna.logging.set_verbosity(optuna.logging.WARNING)

MODEL_OUTPUT_PATH = Path("models/award_predictor.json")
SHAP_OUTPUT_PATH = Path("models/shap_explainer.pkl")
LOGISTIC_OUTPUT_PATH = Path("models/logistic_baseline.pkl")


# ------------------------------------------------------------------
# Objective functions for Optuna
# ------------------------------------------------------------------

def _xgb_objective(trial, X: np.ndarray, y: np.ndarray, cv: StratifiedKFold, scale_pos_weight: float) -> float:
    params = {
        "verbosity": 0,
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "scale_pos_weight": scale_pos_weight,
        "n_estimators": trial.suggest_int("n_estimators", 100, 800),
        "max_depth": trial.suggest_int("max_depth", 3, 9),
        "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        "tree_method": "hist",
    }
    scores = []
    for train_idx, val_idx in cv.split(X, y):
        model = xgb.XGBClassifier(**params)
        model.fit(
            X[train_idx], y[train_idx],
            eval_set=[(X[val_idx], y[val_idx])],
            verbose=False,
        )
        preds = model.predict_proba(X[val_idx])[:, 1]
        scores.append(roc_auc_score(y[val_idx], preds))
    return float(np.mean(scores))


def _lgb_objective(trial, X: np.ndarray, y: np.ndarray, cv: StratifiedKFold, scale_pos_weight: float) -> float:
    params = {
        "verbosity": -1,
        "objective": "binary",
        "metric": "auc",
        "is_unbalance": False,
        "scale_pos_weight": scale_pos_weight,
        "n_estimators": trial.suggest_int("n_estimators", 100, 800),
        "max_depth": trial.suggest_int("max_depth", 3, 9),
        "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 20, 200),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
    }
    scores = []
    for train_idx, val_idx in cv.split(X, y):
        model = lgb.LGBMClassifier(**params)
        model.fit(X[train_idx], y[train_idx])
        preds = model.predict_proba(X[val_idx])[:, 1]
        scores.append(roc_auc_score(y[val_idx], preds))
    return float(np.mean(scores))


# ------------------------------------------------------------------
# Main training function
# ------------------------------------------------------------------

def train(
    data_dir: str = "data/processed",
    model_type: str = "xgboost",   # "xgboost" | "lightgbm" | "logistic"
    n_trials: int = 50,
    cv_folds: int = 5,
    random_state: int = 42,
    scale_pos_weight: float | None = None,
) -> None:
    """
    Trains and saves the best model found via Optuna tuning.

    Args:
        data_dir:          Directory containing X_train/y_train parquets.
        model_type:        Which model family to tune.
        n_trials:          Number of Optuna trials.
        cv_folds:          Stratified K-Fold splits.
        random_state:      Reproducibility seed.
        scale_pos_weight:  Class imbalance weight. Auto-computed if None.
    """
    data_dir = Path(data_dir)
    Path("models").mkdir(exist_ok=True)

    logger.info("Loading training data...")
    X_train = pd.read_parquet(data_dir / "X_train.parquet").values.astype(np.float32)
    y_train = pd.read_parquet(data_dir / "y_train.parquet").values.ravel().astype(int)
    feature_names = pd.read_parquet(data_dir / "X_train.parquet").columns.tolist()

    if scale_pos_weight is None:
        neg = (y_train == 0).sum()
        pos = (y_train == 1).sum()
        scale_pos_weight = round(neg / max(pos, 1), 2)
        logger.info(f"Auto scale_pos_weight: {scale_pos_weight} ({neg} neg / {pos} pos)")

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    # ------------------------------------------------------------------
    # Logistic Regression baseline (no tuning needed)
    # ------------------------------------------------------------------
    logger.info("Training logistic regression baseline...")
    lr = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=random_state,
        solver="lbfgs",
    )
    lr_scores = []
    for train_idx, val_idx in cv.split(X_train, y_train):
        lr.fit(X_train[train_idx], y_train[train_idx])
        preds = lr.predict_proba(X_train[val_idx])[:, 1]
        lr_scores.append(roc_auc_score(y_train[val_idx], preds))
    logger.info(f"Logistic Regression CV AUC: {np.mean(lr_scores):.4f} ± {np.std(lr_scores):.4f}")

    lr.fit(X_train, y_train)
    with open(LOGISTIC_OUTPUT_PATH, "wb") as f:
        pickle.dump(lr, f)

    # ------------------------------------------------------------------
    # Primary model tuning with Optuna
    # ------------------------------------------------------------------
    logger.info(f"Tuning {model_type} with {n_trials} Optuna trials...")

    if model_type == "xgboost":
        study = optuna.create_study(direction="maximize")
        study.optimize(
            lambda trial: _xgb_objective(trial, X_train, y_train, cv, scale_pos_weight),
            n_trials=n_trials,
            show_progress_bar=True,
        )
        best_params = study.best_params
        best_params.update({
            "verbosity": 0,
            "objective": "binary:logistic",
            "scale_pos_weight": scale_pos_weight,
            "tree_method": "hist",
            "random_state": random_state,
        })
        logger.info(f"Best XGBoost CV AUC: {study.best_value:.4f}")
        final_model = xgb.XGBClassifier(**best_params)
        final_model.fit(X_train, y_train)
        final_model.save_model(MODEL_OUTPUT_PATH)

    elif model_type == "lightgbm":
        study = optuna.create_study(direction="maximize")
        study.optimize(
            lambda trial: _lgb_objective(trial, X_train, y_train, cv, scale_pos_weight),
            n_trials=n_trials,
            show_progress_bar=True,
        )
        best_params = study.best_params
        best_params.update({
            "verbosity": -1,
            "objective": "binary",
            "scale_pos_weight": scale_pos_weight,
            "random_state": random_state,
        })
        logger.info(f"Best LightGBM CV AUC: {study.best_value:.4f}")
        final_model = lgb.LGBMClassifier(**best_params)
        final_model.fit(X_train, y_train)
        with open(MODEL_OUTPUT_PATH.with_suffix(".pkl"), "wb") as f:
            pickle.dump(final_model, f)

    else:
        raise ValueError(f"Unknown model_type: {model_type}. Choose xgboost|lightgbm|logistic.")

    # ------------------------------------------------------------------
    # SHAP explainer
    # ------------------------------------------------------------------
    logger.info("Building SHAP TreeExplainer...")
    explainer = shap.TreeExplainer(final_model)
    shap_sample = X_train[:500]   # Background sample for speed
    explainer_data = {
        "explainer": explainer,
        "feature_names": feature_names,
        "background_sample": shap_sample,
    }
    with open(SHAP_OUTPUT_PATH, "wb") as f:
        pickle.dump(explainer_data, f)

    logger.info(f"Model saved → {MODEL_OUTPUT_PATH}")
    logger.info(f"SHAP explainer saved → {SHAP_OUTPUT_PATH}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--model-type", default="xgboost", choices=["xgboost", "lightgbm", "logistic"])
    parser.add_argument("--n-trials", type=int, default=50)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--data-dir", default="data/processed")
    args = parser.parse_args()

    train(
        data_dir=args.data_dir,
        model_type=args.model_type,
        n_trials=args.n_trials,
        cv_folds=args.cv_folds,
    )
