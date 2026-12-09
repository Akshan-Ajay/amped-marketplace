Markdown# AMPED — Adaptive Markdown & Pricing Engine

Local FastAPI inference and dynamic markdown optimization service for perishable inventory. It combines demand forecasting, batch spoilage risk scoring, margin-floor guardrails, and online price-elasticity updates from realized sales/waste feedback.

---

## Architecture Overview

1. **Demand Forecasting (`predict_demand`)**
   - Blends LightGBM L1 and LightGBM Tweedie models (`forecast_lgb_l1.txt`, `forecast_lgb_tweedie.txt`).
   - Optionally blends PyTorch `DemandNet` sequence models (`mlp`, `lstm`, `bilstm` from `*.pt`) when 28-day sequence history (`history_sales_28`) is supplied; falls back cleanly to tabular lag/rolling features when omitted.

2. **Spoilage Risk Scoring (`predict_spoilage_prob`)**
   - Computes batch cover and excess-stock features (`exp_window`, `stock_to_forecast`, `stock_to_rm7`, `cover_days`, `cover_over_shelf`, `cv7`) and scores batches using the exported spoilage model/MLP (`spoilage_model.pkl`, `spoilage_mlp.pt`) with optional isotonic calibration and threshold `SP_THR`.

3. **Markdown Optimization & Price Floor Guardrail (`optimize_discount_v2`)**
   - Evaluates candidate discounts over `GRID` (`0%` to `50%`).
   - Enforces a strict price floor:
     `price_floor = cogs * (1 + min_margin)`
     and caps feasible discount at `dmax = max(0, 1 - price_floor / base_price)`.
   - Balances expected margin gain against waste penalty scaled by spoilage risk and remaining shelf-life urgency (`w0`, `gamma`, `urgency_w`).

4. **Feedback Persistence & Online Elasticity (`POST /feedback`, `GET /feedback/summary`)**
   - Appends realized outcomes to `feedback_log.jsonl` (thread-safe).
   - Infers implied elasticity from discounted sales vs. baseline expected units when `0 < discount_applied < 1`, updates running per-series (`store_nbr:item_nbr:FAMILY`) elasticity clipped to `[0.2, 3.5]`, reloads historical entries on startup, and supplies `elasticity_used` to `/recommend` when `elasticity` is omitted.

---

## Project Layout

```text
D:\check_amped\
├── main.py                  # FastAPI application, models, optimizer, feedback loop
├── test_edges.py            # Automated HTTP test suite against running API
├── requirements.txt         # Frozen Python environment dependencies
├── README.md                # Project documentation
└── amped-api\
    ├── artifacts_amped\     # Trained models, scalers, metadata, config JSON
    └── feedback_log.jsonl   # Persisted feedback events (created on first write)
Environment VariablesVariablePurposeDefault / ExampleAMPED_ARTIFACT_DIRDirectory containing model artifacts and config filesD:\check_amped\amped-api\artifacts_ampedAMPED_FEEDBACK_LOGPath to JSONL feedback log file<ARTIFACT_DIR_PARENT>\feedback_log.jsonlRunning Locally (Windows PowerShell)1. Start the API ServerPowerShellcd D:\check_amped
$env:AMPED_ARTIFACT_DIR = "D:\check_amped\amped-api\artifacts_amped"
$env:AMPED_FEEDBACK_LOG = "D:\check_amped\amped-api\feedback_log.jsonl"
.\.venv\Scripts\uvicorn.exe main:app --host 127.0.0.1 --port 8000 --reload
Interactive OpenAPI docs are available at http://127.0.0.1:8000/docs.2. Run Automated TestsIn a second PowerShell terminal while Uvicorn is running:PowerShellcd D:\check_amped
.\.venv\Scripts\python.exe .\test_edges.py
API EndpointsMethod & PathDescriptionGET /healthService status, loaded models, device, policy parameters, tracked series countPOST /forecastDaily unit demand forecasts for one or more items (items: [...])POST /spoilageSpoilage probability and high_risk flag per inventory batch (batches: [...])POST /recommendRecommended discount, price, floor check, expected sold/unsold units, and elasticity_usedPOST /feedbackRecords realized sales/waste and updates per-series elasticityGET /feedback/summaryReturns log path, tracked series count, and current n + elasticity per series