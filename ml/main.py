import os
import json
import pickle
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, List, Dict, Any

import numpy as np
import pandas as pd
import lightgbm as lgb
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, ConfigDict

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


# ------------------------------------------------------------------------------
# 1. ARTIFACT DIRECTORY RESOLUTION
# ------------------------------------------------------------------------------
def resolve_artifact_dir() -> Path:
    env_dir = os.environ.get("AMPED_ARTIFACT_DIR")
    candidates = [
        Path(env_dir) if env_dir else None,
        Path("/content/drive/MyDrive/artifacts_amped"),
        Path("/content/artifacts_amped"),
        Path("artifacts_amped"),
    ]
    for p in candidates:
        if p is not None and p.exists() and (p / "forecast_lgb_l1.txt").exists():
            return p
    raise FileNotFoundError(
        "Could not locate AMPED artifacts directory. Set AMPED_ARTIFACT_DIR or place artifacts in ./artifacts_amped."
    )


ARTIFACT_DIR = resolve_artifact_dir()
DEVICE = torch.device("cuda" if (HAS_TORCH and torch.cuda.is_available()) else "cpu") if HAS_TORCH else None


# ------------------------------------------------------------------------------
# 2. PYTORCH ARCHITECTURES (MATCHING TRAINING SCRIPT)
# ------------------------------------------------------------------------------
if HAS_TORCH:
    class DemandNet(nn.Module):
        def __init__(self, kind: str, n_stores: int, n_items: int, n_fam: int,
                     seq_len: int = 28, c_seq: int = 4, d_dyn: int = 15, hidden: int = 64, drop: float = 0.2):
            super().__init__()
            self.kind = kind
            self.seq_len = seq_len
            self.e_st = nn.Embedding(max(1, n_stores), 4)
            self.e_it = nn.Embedding(max(1, n_items), 8)
            self.e_fm = nn.Embedding(max(1, n_fam), 4)
            if kind == "mlp":
                self.enc = nn.Sequential(
                    nn.Linear(seq_len * c_seq, hidden * 2),
                    nn.ReLU(),
                    nn.Dropout(drop),
                    nn.Linear(hidden * 2, hidden),
                    nn.ReLU(),
                )
                enc_out = hidden
            else:
                self.rnn = nn.LSTM(c_seq, hidden, batch_first=True, bidirectional=(kind == "bilstm"))
                enc_out = hidden * (2 if kind == "bilstm" else 1)
            self.head = nn.Sequential(
                nn.Linear(enc_out + d_dyn + 16, 64),
                nn.ReLU(),
                nn.Dropout(drop),
                nn.Linear(64, 1),
            )

        def forward(self, seq, dyn, st, it, fm, scale):
            if self.kind == "mlp":
                h = self.enc(seq.flatten(1))
            else:
                _, (hn, _) = self.rnn(seq)
                h = torch.cat([hn[-2], hn[-1]], 1) if self.kind == "bilstm" else hn[-1]
            z = torch.cat([h, dyn, self.e_st(st), self.e_it(it), self.e_fm(fm)], 1)
            return F.softplus(self.head(z).squeeze(-1)) * scale


# ------------------------------------------------------------------------------
# 3. LOAD ARTIFACTS AT STARTUP
# ------------------------------------------------------------------------------
lgb_l1 = lgb.Booster(model_file=str(ARTIFACT_DIR / "forecast_lgb_l1.txt"))
lgb_tw = lgb.Booster(model_file=str(ARTIFACT_DIR / "forecast_lgb_tweedie.txt"))

with open(ARTIFACT_DIR / "spoilage_model.pkl", "rb") as fh:
    spoil_bundle = pickle.load(fh)

fmeta_path = ARTIFACT_DIR / "forecast_metadata.pkl"
if fmeta_path.exists():
    with open(fmeta_path, "rb") as fh:
        fmeta = pickle.load(fh)
else:
    fmeta = {}

cfg_path = ARTIFACT_DIR / "assumptions_and_config.json"
if cfg_path.exists():
    with open(cfg_path, "r") as fh:
        assumptions_cfg = json.load(fh)
else:
    assumptions_cfg = {}

NUM_FEATS = fmeta.get("num_feats", [
    "onpromotion", "promo_lag1", "promo_lag7", "promo_rate_14",
    "lag_1", "lag_7", "lag_14", "lag_21", "lag_28",
    "same_dow_mean_4", "rm3", "rm7", "rm14", "rm28", "rs7", "rs28",
    "rmax7", "zero_rate_14", "days_since_pos", "momentum_7_28", "momentum_3_14",
    "dow", "dom", "month", "is_weekend", "is_payday", "is_holiday", "hol_next",
])
CAT_FEATS = fmeta.get("cat_feats", ["store_nbr", "item_nbr", "family"])
FEATURES = fmeta.get("features", NUM_FEATS + CAT_FEATS)

STORE_CAT: Dict[int, int] = fmeta.get("store_cat", {})
ITEM_CAT: Dict[int, int] = fmeta.get("item_cat", {})
FAM_CAT: Dict[str, int] = fmeta.get("fam_cat", spoil_bundle.get("fam_cat", {}))

GBDT_BLEND_W = float(fmeta.get("gbdt_blend_w", 0.60))
HYBRID_GB_W = float(fmeta.get("hybrid_gb_w", 0.40))
SEQ_LEN = int(fmeta.get("seq_len", 28))
DL_HIDDEN = int(fmeta.get("dl_hidden", 64))

SP_NAME = spoil_bundle.get("name", "Deep learning: MLP")
SP_SCALER = spoil_bundle.get("scaler", None)
SP_ISO = spoil_bundle.get("isotonic", None)
SP_THR = float(spoil_bundle.get("threshold", 0.5))
SP_FEATURES = spoil_bundle.get("features", [
    "stock", "L", "pred", "exp_window", "stock_to_forecast", "stock_to_rm7",
    "cover_days", "cover_over_shelf", "rm7", "rm14", "rm28", "rs7", "cv7",
    "zero_rate_14", "same_dow_mean_4", "lag_1", "momentum_7_28",
    "onpromotion", "dow", "fam_code",
])
SP_SKLEARN_MODEL = spoil_bundle.get("model", None)
N_FAM = int(spoil_bundle.get("n_fam", max(1, len(FAM_CAT))))

spoil_mlp = None
if HAS_TORCH and SP_NAME == "Deep learning: MLP" and (ARTIFACT_DIR / "spoilage_mlp.pt").exists():
    in_dim = len(SP_FEATURES) - 1 + N_FAM
    spoil_mlp = nn.Sequential(
        nn.Linear(in_dim, 64),
        nn.ReLU(),
        nn.Dropout(0.1),
        nn.Linear(64, 32),
        nn.ReLU(),
        nn.Linear(32, 1),
    ).to(DEVICE)
    state = torch.load(ARTIFACT_DIR / "spoilage_mlp.pt", map_location=DEVICE)
    spoil_mlp.load_state_dict(state)
    spoil_mlp.eval()

dl_forecasters: Dict[str, Any] = {}
if HAS_TORCH:
    dl_files = {
        "mlp": ("DL_MLP__embeddings.pt", "mlp"),
        "lstm": ("DL_LSTM_(seq=28).pt", "lstm"),
        "bilstm": ("DL_BiLSTM_(seq=28).pt", "bilstm"),
    }
    for key, (fname, kind) in dl_files.items():
        fpath = ARTIFACT_DIR / fname
        if fpath.exists():
            m_dl = DemandNet(
                kind=kind,
                n_stores=max(1, len(STORE_CAT)),
                n_items=max(1, len(ITEM_CAT)),
                n_fam=max(1, len(FAM_CAT)),
                seq_len=SEQ_LEN,
                c_seq=4,
                d_dyn=15,
                hidden=DL_HIDDEN,
            ).to(DEVICE)
            m_dl.load_state_dict(torch.load(fpath, map_location=DEVICE))
            m_dl.eval()
            dl_forecasters[key] = m_dl

W0 = float(assumptions_cfg.get("amped_v2", {}).get("w0", assumptions_cfg.get("chosen_w0", 5.0)))
GAMMA = float(assumptions_cfg.get("amped_v2", {}).get("gamma", assumptions_cfg.get("chosen_gamma", 2.0)))
URGENCY_W = float(assumptions_cfg.get("amped_v2", {}).get("urgency_w", 3.0))
DEFAULT_ELASTICITY = float(assumptions_cfg.get("default_elasticity", 1.5))
GRID = np.array([0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50])


# ------------------------------------------------------------------------------
# 4. INFERENCE, OPTIMIZATION & FEEDBACK HELPERS
# ------------------------------------------------------------------------------
def _prepare_forecast_df(records: List[Dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(records)
    for col in NUM_FEATS:
        if col not in df.columns:
            df[col] = 0.0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0).astype("float32")

    if "store_nbr" not in df.columns:
        df["store_nbr"] = 0
    if "item_nbr" not in df.columns:
        df["item_nbr"] = 0
    if "family" not in df.columns:
        df["family"] = "UNKNOWN"

    store_cats = sorted(STORE_CAT.keys()) if STORE_CAT else sorted(df["store_nbr"].unique().tolist())
    item_cats = sorted(ITEM_CAT.keys()) if ITEM_CAT else sorted(df["item_nbr"].unique().tolist())
    fam_cats = sorted(FAM_CAT.keys()) if FAM_CAT else sorted(df["family"].astype(str).unique().tolist())

    df["store_nbr"] = pd.Categorical(df["store_nbr"], categories=store_cats)
    df["item_nbr"] = pd.Categorical(df["item_nbr"], categories=item_cats)
    df["family"] = pd.Categorical(df["family"].astype(str), categories=fam_cats)
    return df[FEATURES]


def _predict_dl_from_history(df_full: pd.DataFrame) -> Optional[np.ndarray]:
    if not HAS_TORCH or not dl_forecasters:
        return None
    if "history_sales_28" not in df_full.columns:
        return None

    n = len(df_full)
    seqs = np.zeros((n, SEQ_LEN, 4), dtype=np.float32)
    dyns = np.zeros((n, 15), dtype=np.float32)
    scales = np.ones((n,), dtype=np.float32)
    st_idx = np.zeros((n,), dtype=np.int64)
    it_idx = np.zeros((n,), dtype=np.int64)
    fm_idx = np.zeros((n,), dtype=np.int64)

    for i, row in df_full.iterrows():
        hist = row.get("history_sales_28")
        if hist is None or len(hist) == 0:
            y_win = np.full(SEQ_LEN, float(row.get("rm7", 1.0)), dtype=np.float32)
        else:
            arr = np.asarray(hist, dtype=np.float32)
            if len(arr) >= SEQ_LEN:
                y_win = arr[-SEQ_LEN:]
            else:
                y_win = np.pad(arr, (SEQ_LEN - len(arr), 0), mode="edge")

        promo_hist = row.get("history_promo_28")
        if promo_hist is None or len(promo_hist) == 0:
            p_win = np.full(SEQ_LEN, float(row.get("onpromotion", 0.0)), dtype=np.float32)
        else:
            parr = np.asarray(promo_hist, dtype=np.float32)
            p_win = parr[-SEQ_LEN:] if len(parr) >= SEQ_LEN else np.pad(parr, (SEQ_LEN - len(parr), 0), mode="edge")

        sc = float(y_win.mean() + 0.5)
        scales[i] = sc
        dow_val = int(row.get("dow", 0)) % 7
        offs = np.arange(-SEQ_LEN, 0)
        seq_dows = (dow_val + offs) % 7
        seqs[i, :, 0] = np.clip(y_win / sc, 0.0, 15.0)
        seqs[i, :, 1] = p_win
        seqs[i, :, 2] = np.sin(2.0 * np.pi * seq_dows / 7.0)
        seqs[i, :, 3] = np.cos(2.0 * np.pi * seq_dows / 7.0)

        dow_oh = np.zeros(7, dtype=np.float32)
        dow_oh[dow_val] = 1.0
        dom_norm = float(row.get("dom", 15)) / 31.0
        month_val = float(row.get("month", 6))
        m_sin = float(np.sin(2.0 * np.pi * month_val / 12.0))
        m_cos = float(np.cos(2.0 * np.pi * month_val / 12.0))
        extra = np.array([
            float(row.get("is_weekend", 0.0)),
            float(row.get("is_payday", 0.0)),
            float(row.get("is_holiday", 0.0)),
            float(row.get("hol_next", 0.0)),
            float(row.get("onpromotion", 0.0)),
        ], dtype=np.float32)
        dyns[i] = np.concatenate([dow_oh, [dom_norm, m_sin, m_cos], extra])

        st_idx[i] = min(STORE_CAT.get(int(row.get("store_nbr", 0)), 0), max(0, len(STORE_CAT) - 1))
        it_idx[i] = min(ITEM_CAT.get(int(row.get("item_nbr", 0)), 0), max(0, len(ITEM_CAT) - 1))
        fm_idx[i] = min(FAM_CAT.get(str(row.get("family", "")), 0), max(0, len(FAM_CAT) - 1))

    with torch.no_grad():
        t_seq = torch.tensor(seqs, device=DEVICE)
        t_dyn = torch.tensor(dyns, device=DEVICE)
        t_st = torch.tensor(st_idx, device=DEVICE)
        t_it = torch.tensor(it_idx, device=DEVICE)
        t_fm = torch.tensor(fm_idx, device=DEVICE)
        t_sc = torch.tensor(scales, device=DEVICE)
        preds = [m(t_seq, t_dyn, t_st, t_it, t_fm, t_sc).cpu().numpy() for m in dl_forecasters.values()]
    return np.clip(np.mean(preds, axis=0), 0.0, None)


def predict_demand(records: List[Dict[str, Any]]) -> np.ndarray:
    df_x = _prepare_forecast_df(records)
    p_l1 = np.clip(lgb_l1.predict(df_x), 0.0, None)
    p_tw = np.clip(lgb_tw.predict(df_x), 0.0, None)
    p_gb = GBDT_BLEND_W * p_l1 + (1.0 - GBDT_BLEND_W) * p_tw

    df_full = pd.DataFrame(records)
    p_dl = _predict_dl_from_history(df_full)
    if p_dl is not None:
        return np.clip(HYBRID_GB_W * p_gb + (1.0 - HYBRID_GB_W) * p_dl, 0.0, None)
    return np.clip(p_gb, 0.0, None)


def _build_spoilage_design(df_b: pd.DataFrame, onehot: bool = True) -> np.ndarray:
    d = df_b.copy()
    d["exp_window"] = d["pred"] * d["L"]
    d["stock_to_forecast"] = np.clip(d["stock"] / (d["exp_window"] + 1e-3), 0.0, 30.0)
    d["stock_to_rm7"] = np.clip(d["stock"] / (d["rm7"] * d["L"] + 0.5), 0.0, 30.0)
    d["cover_days"] = np.clip(d["stock"] / (d["pred"] + 0.1), 0.0, 200.0)
    d["cover_over_shelf"] = d["cover_days"] / np.maximum(d["L"], 1.0)
    d["cv7"] = d["rs7"] / (d["rm7"] + 0.1)

    if "fam_code" not in d.columns:
        fam_str = d["family"].astype(str) if "family" in d.columns else pd.Series(["UNKNOWN"] * len(d))
        d["fam_code"] = fam_str.map(FAM_CAT).fillna(0).astype(int)

    for col in SP_FEATURES:
        if col not in d.columns:
            d[col] = 0.0

    X = d[SP_FEATURES].astype(float).copy()
    if onehot:
        f_codes = X["fam_code"].astype(int).values
        X = X.drop(columns=["fam_code"])
        for f in range(N_FAM):
            X[f"fam_{f}"] = (f_codes == f).astype(float)
    return X.fillna(0.0).values


def predict_spoilage_prob(records: List[Dict[str, Any]]) -> np.ndarray:
    df_b = pd.DataFrame(records)
    if "pred" not in df_b.columns or df_b["pred"].isna().any():
        auto_pred = predict_demand(records)
        if "pred" not in df_b.columns:
            df_b["pred"] = auto_pred
        else:
            df_b["pred"] = pd.to_numeric(df_b["pred"], errors="coerce").fillna(pd.Series(auto_pred))

    if SP_NAME == "Deep learning: MLP" and spoil_mlp is not None and SP_SCALER is not None:
        X_scaled = SP_SCALER.transform(_build_spoilage_design(df_b, onehot=True))
        with torch.no_grad():
            t_x = torch.tensor(X_scaled, dtype=torch.float32, device=DEVICE)
            raw_p = torch.sigmoid(spoil_mlp(t_x).squeeze(-1)).cpu().numpy()
    elif SP_SKLEARN_MODEL is not None:
        if isinstance(SP_SKLEARN_MODEL, tuple):
            scaler_obj, est_obj = SP_SKLEARN_MODEL
            X_in = scaler_obj.transform(_build_spoilage_design(df_b, onehot=True))
            raw_p = est_obj.predict_proba(X_in)[:, 1]
        else:
            X_in = _build_spoilage_design(df_b, onehot=False)
            raw_p = SP_SKLEARN_MODEL.predict_proba(X_in)[:, 1]
    else:
        stock = np.maximum(df_b["stock"].astype(float).values, 1.0)
        win = np.maximum(df_b["pred"].astype(float).values * np.maximum(df_b["L"].astype(float).values, 1.0), 1e-6)
        days_left = np.maximum(df_b["L"].astype(float).values, 1.0)
        excess = np.maximum(0.0, (stock - win) / stock)
        raw_p = np.clip(0.75 * excess + 0.25 * excess / days_left, 0.0, 1.0)

    raw_p = np.atleast_1d(np.asarray(raw_p, dtype=float))
    if SP_ISO is not None:
        cal_p = SP_ISO.predict(raw_p)
    else:
        cal_p = np.clip(raw_p, 0.0, 1.0)
    return np.clip(cal_p, 0.0, 1.0)


def optimize_discount_v2(
    s_rem: float,
    d_left: float,
    l_init: float,
    lam: float,
    p_spoil_init: float,
    p0: float,
    cogs: float,
    margin: float,
    elasticity: float,
    w0: float = W0,
    gamma: float = GAMMA,
    urgency_w: float = URGENCY_W,
) -> Dict[str, Any]:
    floor_price = cogs * (1.0 + margin)
    if p0 <= 0.0:
        raise ValueError("base_price (P0) must be positive.")
    dmax = max(0.0, 1.0 - floor_price / p0)

    dc = GRID
    feasible = dc <= (dmax + 1e-12)
    prices = p0 * (1.0 - dc)

    base_dem_rem = max(lam, 0.1) * max(d_left, 1.0)
    e_clipped = float(np.clip(elasticity, 0.2, 3.5))
    q_hat = np.minimum(s_rem, base_dem_rem * ((1.0 - dc) ** (-e_clipped)))

    proj_excess = float(np.clip((s_rem - base_dem_rem) / max(s_rem, 1.0), 0.0, 1.0))
    time_decay = float(np.clip(d_left / max(l_init, 1.0), 0.0, 1.0))
    p_spoil_dyn = time_decay * p_spoil_init + (1.0 - time_decay) * proj_excess
    last_days_urgency = urgency_w * (proj_excess / max(d_left, 1.0)) if d_left <= 2.0 else 0.0
    w_eff = w0 + gamma * p_spoil_dyn + last_days_urgency

    scores = q_hat * (prices - cogs) - w_eff * (s_rem - q_hat) * cogs
    scores = np.where(feasible, scores, -np.inf)

    best_idx = int(np.argmax(scores))
    best_d = float(dc[best_idx])
    rec_price = float(p0 * (1.0 - best_d))
    exp_sold = float(min(s_rem, base_dem_rem * ((1.0 - best_d) ** (-e_clipped))))
    exp_unsold = float(max(0.0, s_rem - exp_sold))

    return {
        "recommended_discount": round(best_d, 4),
        "recommended_discount_pct": round(best_d * 100.0, 2),
        "recommended_price": round(rec_price, 4),
        "price_floor": round(floor_price, 4),
        "max_feasible_discount_pct": round(dmax * 100.0, 2),
        "guardrail_ok": bool(rec_price >= floor_price - 1e-9),
        "dynamic_spoilage_risk": round(p_spoil_dyn, 4),
        "expected_units_sold_remaining": round(exp_sold, 2),
        "expected_unsold_units": round(exp_unsold, 2),
    }


FEEDBACK_LOG_PATH = Path(
    os.environ.get("AMPED_FEEDBACK_LOG", str(ARTIFACT_DIR.parent / "feedback_log.jsonl"))
)
_FEEDBACK_LOCK = threading.Lock()
ELASTICITY_STATE: Dict[str, Dict[str, float]] = {}


def _feedback_key(store_nbr: int, item_nbr: int, family: str) -> str:
    return f"{int(store_nbr)}:{int(item_nbr)}:{str(family).strip().upper()}"


def _apply_elasticity_update(key: str, observed_e: float, prior_e: float = DEFAULT_ELASTICITY) -> float:
    entry = ELASTICITY_STATE.get(key, {"n": 0.0, "elasticity": prior_e})
    n_prev = float(entry["n"])
    e_prev = float(entry["elasticity"])
    lr = max(0.1, 1.0 / (n_prev + 1.0))
    obs_clipped = float(np.clip(observed_e, 0.2, 3.5))
    e_new = float(np.clip((1.0 - lr) * e_prev + lr * obs_clipped, 0.2, 3.5))
    ELASTICITY_STATE[key] = {"n": n_prev + 1.0, "elasticity": round(e_new, 4)}
    return ELASTICITY_STATE[key]["elasticity"]


def _compute_implied_elasticity(
    discount_applied: float,
    actual_units_sold: float,
    baseline_units_expected: float,
    fallback_elasticity: float,
) -> float:
    if 0.0 < discount_applied < 1.0 and baseline_units_expected > 0.0 and actual_units_sold > 0.0:
        price_ratio = 1.0 - discount_applied
        qty_ratio = actual_units_sold / baseline_units_expected
        if price_ratio > 0.0 and qty_ratio > 0.0:
            denom = np.log(price_ratio)
            if abs(denom) > 1e-6:
                raw_e = -float(np.log(qty_ratio) / denom)
                return float(np.clip(raw_e, 0.2, 3.5))
    return float(np.clip(fallback_elasticity, 0.2, 3.5))


def _load_existing_feedback() -> None:
    if not FEEDBACK_LOG_PATH.exists():
        return
    try:
        with open(FEEDBACK_LOG_PATH, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if "implied_elasticity" in rec and rec["implied_elasticity"] is not None:
                    k = _feedback_key(
                        rec.get("store_nbr", 0),
                        rec.get("item_nbr", 0),
                        rec.get("family", "UNKNOWN"),
                    )
                    _apply_elasticity_update(
                        k,
                        float(rec["implied_elasticity"]),
                        prior_e=float(rec.get("prior_elasticity", DEFAULT_ELASTICITY)),
                    )
    except Exception:
        pass


_load_existing_feedback()


# ------------------------------------------------------------------------------
# 5. FASTAPI SCHEMAS & ENDPOINTS
# ------------------------------------------------------------------------------
app = FastAPI(
    title="AMPED Pricing & Perishable Inventory API",
    version="1.1.0",
    description="Demand forecasting, spoilage risk scoring, floor-constrained dynamic markdown optimization, and live feedback.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ForecastItem(BaseModel):
    model_config = ConfigDict(extra="allow")
    store_nbr: int = 1
    item_nbr: int = 1000
    family: str = "PRODUCE"
    onpromotion: float = 0.0
    promo_lag1: float = 0.0
    promo_lag7: float = 0.0
    promo_rate_14: float = 0.0
    lag_1: float = 0.0
    lag_7: float = 0.0
    lag_14: float = 0.0
    lag_21: float = 0.0
    lag_28: float = 0.0
    same_dow_mean_4: float = 0.0
    rm3: float = 0.0
    rm7: float = 0.0
    rm14: float = 0.0
    rm28: float = 0.0
    rs7: float = 0.0
    rs28: float = 0.0
    rmax7: float = 0.0
    zero_rate_14: float = 0.0
    days_since_pos: float = 0.0
    momentum_7_28: float = 1.0
    momentum_3_14: float = 1.0
    dow: int = 0
    dom: int = 15
    month: int = 8
    is_weekend: int = 0
    is_payday: int = 0
    is_holiday: int = 0
    hol_next: int = 0
    history_sales_28: Optional[List[float]] = None
    history_promo_28: Optional[List[float]] = None


class ForecastRequest(BaseModel):
    items: List[ForecastItem] = Field(..., min_length=1)


class SpoilageItem(ForecastItem):
    stock: float = Field(..., gt=0)
    shelf_life_days: int = Field(..., ge=1, le=30)
    daily_forecast: Optional[float] = Field(default=None, ge=0.0)


class SpoilageRequest(BaseModel):
    batches: List[SpoilageItem] = Field(..., min_length=1)


class RecommendRequest(SpoilageItem):
    base_price: float = Field(..., gt=0.0)
    cogs: float = Field(..., ge=0.0)
    min_margin: float = Field(default=0.0, ge=0.0, le=0.95)
    elasticity: Optional[float] = Field(default=None, ge=0.1, le=5.0)
    days_remaining: Optional[float] = Field(default=None, gt=0.0)


class FeedbackRequest(BaseModel):
    store_nbr: int = Field(..., ge=0)
    item_nbr: int = Field(..., ge=0)
    family: str = Field(default="PRODUCE", min_length=1)
    discount_applied: float = Field(default=0.0, ge=0.0, lt=1.0)
    actual_units_sold: float = Field(..., ge=0.0)
    unsold_spoiled_units: float = Field(default=0.0, ge=0.0)
    baseline_expected_units: Optional[float] = Field(default=None, gt=0.0)
    prior_elasticity: Optional[float] = Field(default=None, ge=0.1, le=5.0)
    notes: Optional[str] = None


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "artifact_dir": str(ARTIFACT_DIR),
        "spoilage_model": SP_NAME,
        "dl_forecasters_loaded": sorted(list(dl_forecasters.keys())),
        "device": str(DEVICE) if DEVICE else "cpu",
        "policy_params": {"w0": W0, "gamma": GAMMA, "urgency_w": URGENCY_W},
        "feedback_tracked_series": len(ELASTICITY_STATE),
    }


@app.post("/forecast")
def forecast_endpoint(req: ForecastRequest) -> Dict[str, Any]:
    try:
        raw_dicts = [it.model_dump() for it in req.items]
        preds = predict_demand(raw_dicts)
        return {
            "forecasts": [
                {
                    "store_nbr": it.store_nbr,
                    "item_nbr": it.item_nbr,
                    "family": it.family,
                    "predicted_daily_units": round(float(p), 4),
                }
                for it, p in zip(req.items, preds)
            ]
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/spoilage")
def spoilage_endpoint(req: SpoilageRequest) -> Dict[str, Any]:
    try:
        raw_dicts = []
        for b in req.batches:
            d = b.model_dump()
            d["L"] = int(b.shelf_life_days)
            if b.daily_forecast is not None:
                d["pred"] = float(b.daily_forecast)
            raw_dicts.append(d)

        probs = predict_spoilage_prob(raw_dicts)
        return {
            "threshold": SP_THR,
            "assessments": [
                {
                    "store_nbr": b.store_nbr,
                    "item_nbr": b.item_nbr,
                    "family": b.family,
                    "stock": b.stock,
                    "shelf_life_days": b.shelf_life_days,
                    "spoilage_probability": round(float(p), 4),
                    "high_risk": bool(float(p) >= SP_THR),
                }
                for b, p in zip(req.batches, probs)
            ],
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/recommend")
def recommend_endpoint(req: RecommendRequest) -> Dict[str, Any]:
    try:
        d = req.model_dump()
        d["L"] = int(req.shelf_life_days)
        lam = float(req.daily_forecast) if req.daily_forecast is not None else float(predict_demand([d])[0])
        d["pred"] = lam

        p_spoil = float(predict_spoilage_prob([d])[0])
        d_left = float(req.days_remaining) if req.days_remaining is not None else float(req.shelf_life_days)

        key = _feedback_key(req.store_nbr, req.item_nbr, req.family)
        learned_e = ELASTICITY_STATE[key]["elasticity"] if key in ELASTICITY_STATE else DEFAULT_ELASTICITY
        eff_elasticity = float(req.elasticity) if req.elasticity is not None else float(learned_e)

        opt = optimize_discount_v2(
            s_rem=float(req.stock),
            d_left=d_left,
            l_init=float(req.shelf_life_days),
            lam=lam,
            p_spoil_init=p_spoil,
            p0=float(req.base_price),
            cogs=float(req.cogs),
            margin=float(req.min_margin),
            elasticity=eff_elasticity,
        )
        return {
            "store_nbr": req.store_nbr,
            "item_nbr": req.item_nbr,
            "family": req.family,
            "daily_demand_forecast": round(lam, 4),
            "spoilage_probability": round(p_spoil, 4),
            "high_spoilage_risk": bool(p_spoil >= SP_THR),
            "elasticity_used": round(eff_elasticity, 4),
            **opt,
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/feedback")
def feedback_endpoint(req: FeedbackRequest) -> Dict[str, Any]:
    try:
        key = _feedback_key(req.store_nbr, req.item_nbr, req.family)
        current_entry = ELASTICITY_STATE.get(key)
        prior_e = (
            float(req.prior_elasticity)
            if req.prior_elasticity is not None
            else (float(current_entry["elasticity"]) if current_entry else DEFAULT_ELASTICITY)
        )
        base_units = (
            float(req.baseline_expected_units)
            if req.baseline_expected_units is not None
            else max(float(req.actual_units_sold), 0.1)
        )

        implied_e = _compute_implied_elasticity(
            discount_applied=float(req.discount_applied),
            actual_units_sold=float(req.actual_units_sold),
            baseline_units_expected=base_units,
            fallback_elasticity=prior_e,
        )

        with _FEEDBACK_LOCK:
            updated_e = _apply_elasticity_update(key, implied_e, prior_e=prior_e)
            FEEDBACK_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            event = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "store_nbr": req.store_nbr,
                "item_nbr": req.item_nbr,
                "family": req.family.strip().upper(),
                "discount_applied": float(req.discount_applied),
                "actual_units_sold": float(req.actual_units_sold),
                "unsold_spoiled_units": float(req.unsold_spoiled_units),
                "baseline_expected_units": base_units,
                "prior_elasticity": round(prior_e, 4),
                "implied_elasticity": round(implied_e, 4),
                "updated_elasticity": updated_e,
                "notes": req.notes,
            }
            with open(FEEDBACK_LOG_PATH, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(event) + "\n")

        return {
            "status": "recorded",
            "log_path": str(FEEDBACK_LOG_PATH),
            "series_key": key,
            "observations_count": int(ELASTICITY_STATE[key]["n"]),
            "implied_elasticity": round(implied_e, 4),
            "updated_elasticity": updated_e,
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/feedback/summary")
def feedback_summary() -> Dict[str, Any]:
    return {
        "log_path": str(FEEDBACK_LOG_PATH),
        "tracked_series_count": len(ELASTICITY_STATE),
        "elasticities": ELASTICITY_STATE,
    }