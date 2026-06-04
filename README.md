#Federal Govt SAM.gov Contract Award Predictor

Predicts the likelihood of a federal contractor winning a SAM.gov
contract award, using historical FPDS award data, SAM entity profiles,
and an XGBoost classifier with SHAP explanations.


---

## Architecture

```
FPDS ATOM Feed ──┐
                 ├──▶ ETL Pipeline ──▶ Feature Matrix ──▶ XGBoost ──▶ FastAPI
SAM.gov API ─────┘                                          └──▶ SHAP Explainer
```

**Model:** XGBoost (primary) + LightGBM + Logistic Regression baseline  
**Evaluation:** ROC-AUC, Average Precision, SHAP summary plots  
**Serving:** FastAPI `/predict` endpoint returning probability + top feature drivers

---

## Quickstart

### 1. Install dependencies

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env — add your SAM_API_KEY
```

### 3. Run the ETL pipeline

Fetches FPDS awards and SAM entity data for IT services NAICS codes
from 2020–2025:

```bash
python -m src.data.pipeline \
  --naics 541511 541512 541519 \
  --start 2020-01-01 \
  --end 2025-12-31 \
  --max-per-naics 5000
```

### 4. Build the feature matrix

```bash
python -m src.features.build_features
```

### 5. Train the model

```bash
python -m src.models.train --model-type xgboost --n-trials 50
```

### 6. Evaluate

```bash
python -m src.models.evaluate
# Outputs: models/eval/roc_curve.png, shap_summary.png, etc.
```

### 7. Start the API

```bash
uvicorn src.api.app:app --reload --host 0.0.0.0 --port 8000
```

API docs available at: [http://localhost:8000/docs](http://localhost:8000/docs)

---

## Example API Call

```bash
curl -X POST [localhost](http://localhost:8000/predict) \
  -H "Content-Type: application/json" \
  -d '{
    "vendor": {
      "uei": "ABC123XYZ456",
      "is_small_business": "Y",
      "is_8a": "N",
      "cage_code": "1A2B3",
      "country": "USA",
      "registration_date": "2015-06-01",
      "employee_count": 45,
      "annual_revenue": 8500000
    },
    "opportunity": {
      "naics_code": "541511",
      "agency_id": "9700",
      "award_date": "2025-09-15",
      "base_and_all_options_value": 2400000,
      "extent_competed": "A",
      "type_of_set_aside": "SBA",
      "number_of_offers_received": 6
    },
    "history": {
      "vendor_total_wins": 12,
      "vendor_wins_in_window": 3,
      "vendor_agency_prior_wins": 2,
      "vendor_is_incumbent": 1
    }
  }'
```

**Response:**

```json
{
  "award_probability": 0.7842,
  "prediction": 1,
  "confidence": "high",
  "top_features": [
    {"feature": "vendor_is_incumbent",      "value": 1.0,  "shap_impact":  0.412},
    {"feature": "vendor_agency_prior_wins", "value": 2.0,  "shap_impact":  0.287},
    {"feature": "vendor_win_rate",          "value": 0.75, "shap_impact":  0.201},
    {"feature": "competition_score",        "value": 1.0,  "shap_impact": -0.134},
    {"feature": "num_offers_log",           "value": 1.79, "shap_impact": -0.098}
  ]
}
```

---

## Docker

```bash
docker build -t award-predictor .
docker run -p 8000:8000 \
  -e SAM_API_KEY=your_key_here \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/models:/app/models \
  award-predictor
```

---

## Feature Inventory

| Group | Features |
|---|---|
| **Vendor profile** | certifications, CAGE code, country, registration age, employee count, revenue |
| **Win history** | total wins, rolling 2-year wins, win rate, avg award value |
| **Agency relationship** | prior wins with agency, win share, incumbent flag |
| **Contract value** | log-scaled ceiling, obligated amount, option utilization ratio, size bucket |
| **Competition** | extent competed score, number of offers, set-aside type |
| **Temporal** | award month, fiscal quarter, Q4 flag, contract duration |
| **Domain** | NAICS 2/3-digit rollups, PSC group, agency award frequency |

---

## Key Design Decisions

- **Time-aware train/test split** — test set uses the most recent 20% of awards by date, preventing data leakage from future information.
- **Negative sample generation** — FPDS only contains winners; synthetic non-winners are created by pairing opportunity contexts with vendor profiles from other awards.
- **SHAP explanations** — every prediction includes feature-level attribution, critical for any use near procurement decisions.
- **Scale-pos-weight auto-tuning** — class imbalance is computed from data rather than hard-coded.
- **Optuna hyperparameter search** — 50-trial Bayesian optimization over tree depth, learning rate, regularization, and subsampling.

---

## Extending This Project

- **True bid data:** Pair with SAM.gov opportunity history to replace synthetic negatives with real non-award records.
- **NLP features:** Embed solicitation description text (sentence-transformers) and measure cosine similarity to vendor past performance.
- **Calibration:** Wrap the XGBoost output in `sklearn.calibration.CalibratedClassifierCV` for better-calibrated probabilities.
- **MCP tool:** Expose `/predict` as an MCP tool so an LLM agent can score opportunities autonomously.
