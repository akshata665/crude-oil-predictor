"""
predictor.py — TimesFM 2.5 Crude Oil Prediction Engine
Compatible with VS Code + local Python environment
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
import warnings
warnings.filterwarnings("ignore")

_model  = None
_series = None
_dates  = None
_data   = None

CONTEXT_LEN = 512
DATA_PATH   = "data/DCOILBRENTEU.csv"


# ── 1. MODEL LOADING ──────────────────────────────────
def load_model():
    global _model
    if _model is not None:
        return _model

    import torch
    import timesfm

    torch.set_float32_matmul_precision("high")
    print("⏳ Loading TimesFM 2.5...")

    _model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
        "google/timesfm-2.5-200m-pytorch",
        torch_compile=False,
    )
    _model.compile(
        timesfm.ForecastConfig(
            max_context=1024,
            max_horizon=256,
            normalize_inputs=True,
            use_continuous_quantile_head=True,
            force_flip_invariance=True,
            infer_is_positive=True,
            fix_quantile_crossing=True,
        )
    )
    print("✅ TimesFM 2.5 loaded!")
    return _model


# ── 2. DATA LOADING ───────────────────────────────────
# ── NEW load_data() — Auto-fetches latest prices ──────────────
def load_data():
    global _series, _dates, _data

    if _series is not None:
        return _series, _dates, _data

    print("📡 Fetching latest Brent crude oil data...")

    # ── Step 1: Load your FRED CSV as historical base ──
    df_csv = pd.read_csv(DATA_PATH)
    df_csv["DCOILBRENTEU"] = pd.to_numeric(
        df_csv["DCOILBRENTEU"], errors="coerce"
    )
    df_csv = df_csv.dropna(subset=["DCOILBRENTEU"])
    df_csv["observation_date"] = pd.to_datetime(df_csv["observation_date"])
    df_csv = df_csv.rename(columns={
        "observation_date": "date",
        "DCOILBRENTEU":     "price"
    })

    # ── Step 2: Fetch missing recent days via yfinance ──
    try:
        import yfinance as yf

        last_csv_date = df_csv["date"].max()
        today         = pd.Timestamp.today().normalize()

        if last_csv_date < today - pd.Timedelta(days=1):
            print(f"   CSV ends at {last_csv_date.date()} — fetching newer data...")

            # BZ=F is Brent Crude futures on Yahoo Finance
            ticker  = yf.Ticker("BZ=F")
            hist    = ticker.history(
                start=last_csv_date + pd.Timedelta(days=1),
                end=today + pd.Timedelta(days=1),
                interval="1d"
            )

            if not hist.empty:
                df_new = pd.DataFrame({
                    "date" : hist.index.normalize(),
                    "price": hist["Close"].values.round(2),
                })
                df_new = df_new.dropna(subset=["price"])
                df_new = df_new[df_new["price"] > 0]

                # Merge with CSV
                df_all = pd.concat([df_csv, df_new], ignore_index=True)
                df_all = df_all.drop_duplicates(
                    subset="date", keep="last"
                ).sort_values("date").reset_index(drop=True)

                print(f"   ✅ Added {len(df_new)} new rows from yfinance")
                print(f"   Latest: ${df_all['price'].iloc[-1]:.2f} "
                      f"on {df_all['date'].iloc[-1].date()}")
            else:
                print("   ⚠️  yfinance returned no new data — using CSV only")
                df_all = df_csv.copy()
        else:
            print("   ✅ CSV is up to date")
            df_all = df_csv.copy()

    except Exception as e:
        print(f"   ⚠️  yfinance fetch failed ({e}) — using CSV only")
        df_all = df_csv.copy()

    # ── Step 3: Final clean + filter ──
    df_all = df_all[df_all["date"] >= "2021-01-01"].reset_index(drop=True)
    df_all = df_all.sort_values("date").reset_index(drop=True)

    # Rename back to match rest of predictor
    df_all = df_all.rename(columns={
        "date":  "observation_date",
        "price": "DCOILBRENTEU"
    })

    _data   = df_all
    _series = df_all["DCOILBRENTEU"].astype("float32").values
    _dates  = df_all["observation_date"].values

    print(f"✅ Final dataset: {len(_series)} rows | "
          f"{str(_dates[0])[:10]} → {str(_dates[-1])[:10]} | "
          f"Latest: ${_series[-1]:.2f}")

    return _series, _dates, _data


# ── SAFE FORECAST HELPER (fixes NaN) ─────────────────
def _safe_forecast(model, context: np.ndarray, horizon: int):
    """
    Normalise → forecast → denormalise.
    Handles edge cases that cause NaN (zero std, short context, etc.)
    """
    context = np.array(context, dtype=np.float32)

    # Remove any NaN/inf inside context
    context = context[np.isfinite(context)]
    if len(context) < 10:
        raise ValueError("Context too short after cleaning.")

    ctx_mean = float(np.mean(context))
    ctx_std  = float(np.std(context))
    if ctx_std < 1e-6:
        ctx_std = 1.0          # avoid division by zero

    ctx_norm = ((context - ctx_mean) / ctx_std).tolist()

    point_fc, quantile_fc = model.forecast(
        horizon=horizon,
        inputs=[np.array(ctx_norm, dtype=np.float32)],
    )

    # Denormalise
    pred_norm = np.array(point_fc[0][:horizon], dtype=np.float64)
    pred_raw  = (pred_norm * ctx_std) + ctx_mean

    q_norm_lo = np.array(quantile_fc[0][:horizon, 0],  dtype=np.float64)
    q_norm_hi = np.array(quantile_fc[0][:horizon, -1], dtype=np.float64)
    lower_raw = (q_norm_lo * ctx_std) + ctx_mean
    upper_raw = (q_norm_hi * ctx_std) + ctx_mean

    # Replace any remaining NaN with the last known price
    last_price = float(context[-1])
    pred_raw  = np.where(np.isfinite(pred_raw),  pred_raw,  last_price)
    lower_raw = np.where(np.isfinite(lower_raw), lower_raw, last_price * 0.95)
    upper_raw = np.where(np.isfinite(upper_raw), upper_raw, last_price * 1.05)

    return pred_raw, lower_raw, upper_raw


# ── 3. WALK-FORWARD BACKTEST ──────────────────────────
def run_walkforward(test_days: int = 60):
    model          = load_model()
    series, dates, data = load_data()

    test_start = len(series) - test_days
    actual_raw = series[test_start:]
    test_dates = dates[test_start:]
    walk_preds = []

    print(f"🔄 Walk-forward ({test_days} steps)...")

    for i in range(test_days):
        ctx_end   = test_start + i
        ctx_start = max(0, ctx_end - CONTEXT_LEN)
        context   = series[ctx_start:ctx_end]

        try:
            pred_raw, _, _ = _safe_forecast(model, context, horizon=1)
            pred_price = float(pred_raw[0])
        except Exception as e:
            # Fallback: use last known price (naive)
            pred_price = float(series[ctx_end - 1]) if ctx_end > 0 else float(series[0])
            print(f"  ⚠️  Step {i} fallback: {e}")

        walk_preds.append(pred_price)

    walk_preds = np.array(walk_preds, dtype=np.float64)
    min_len    = min(len(actual_raw), len(walk_preds))
    actual_raw = actual_raw[:min_len].astype(np.float64)
    walk_preds = walk_preds[:min_len]
    test_dates = test_dates[:min_len]

    # Metrics
    mae   = float(mean_absolute_error(actual_raw, walk_preds))
    rmse  = float(np.sqrt(np.mean((actual_raw - walk_preds) ** 2)))
    mape  = float(np.mean(np.abs((actual_raw - walk_preds) /
                                  np.where(actual_raw != 0, actual_raw, 1))) * 100)
    smape = float(np.mean(2 * np.abs(actual_raw - walk_preds) /
                          (np.abs(actual_raw) + np.abs(walk_preds) + 1e-8)) * 100)
    diffs      = np.diff(actual_raw)
    naive_mae  = float(np.mean(np.abs(diffs))) if len(diffs) > 0 else 1.0
    mase       = mae / naive_mae if naive_mae > 0 else 999.0
    actual_dir = np.sign(diffs)
    pred_dir   = np.sign(np.diff(walk_preds))
    dir_acc    = float(np.mean(actual_dir == pred_dir) * 100)

    print(f"✅ MAE=${mae:.2f} | DirAcc={dir_acc:.1f}%")

    return {
        "dates"    : [str(d)[:10] for d in test_dates],
        "actual"   : [round(float(v), 2) for v in actual_raw],
        "predicted": [round(float(v), 2) for v in walk_preds],
        "residuals": [round(float(a - p), 2)
                      for a, p in zip(actual_raw, walk_preds)],
        "metrics"  : {
            "mae"    : round(mae, 4),
            "rmse"   : round(rmse, 4),
            "mape"   : round(mape, 2),
            "smape"  : round(smape, 2),
            "mase"   : round(mase, 4),
            "dir_acc": round(dir_acc, 2),
        },
    }


# ── 4. FUTURE FORECAST ────────────────────────────────
def forecast_future(horizon: int = 60):
    model          = load_model()
    series, dates, data = load_data()

    context          = series[-CONTEXT_LEN:]
    pred_raw, lower_raw, upper_raw = _safe_forecast(model, context, horizon)

    last_date    = pd.to_datetime(dates[-1])
    future_dates = pd.bdate_range(
        start=last_date + pd.Timedelta(days=1), periods=horizon
    )

    return {
        "dates"      : [str(d.date()) for d in future_dates],
        "predicted"  : [round(float(v), 2) for v in pred_raw],
        "lower_10pct": [round(float(v), 2) for v in lower_raw],
        "upper_90pct": [round(float(v), 2) for v in upper_raw],
        "last_known" : {
            "date" : str(dates[-1])[:10],
            "price": round(float(series[-1]), 2),
        },
    }


# ── 5. SINGLE DATE PREDICTION ─────────────────────────
def predict_date(target_date_str: str):
    model          = load_model()
    series, dates, data = load_data()

    target_date = pd.to_datetime(target_date_str)
    last_date   = pd.to_datetime(dates[-1])

    if target_date <= last_date:
        return {"error": f"'{target_date_str}' is in the past. "
                         f"Last data: {str(last_date)[:10]}"}

    biz_days = len(pd.bdate_range(start=last_date, end=target_date)) - 1

    if biz_days < 1:
        return {"error": "Date is too close or falls on a weekend. Try a weekday."}
    if biz_days > 500:
        return {"error": (
            f"'{target_date_str}' is {biz_days} business days ahead. "
            "TimesFM 2.5 is reliable only up to ~60 business days for crude oil."
        )}

    if biz_days <= 5:    confidence, conf_color = "HIGH",     "green"
    elif biz_days <= 20: confidence, conf_color = "MEDIUM",   "yellow"
    elif biz_days <= 60: confidence, conf_color = "LOW",      "orange"
    else:                confidence, conf_color = "VERY LOW", "red"

    context = series[-CONTEXT_LEN:]

    try:
        preds_raw, lower_raw, upper_raw = _safe_forecast(
            model, context, horizon=biz_days
        )
    except Exception as e:
        return {"error": f"Forecast failed: {str(e)}"}

    target_price = float(preds_raw[-1])
    target_lower = float(lower_raw[-1])
    target_upper = float(upper_raw[-1])
    change       = target_price - float(series[-1])
    change_pct   = change / float(series[-1]) * 100

    return {
        "date"        : target_date_str,
        "predicted"   : round(target_price, 2),
        "lower_10pct" : round(target_lower, 2),
        "upper_90pct" : round(target_upper, 2),
        "uncertainty" : round(target_upper - target_lower, 2),
        "change_usd"  : round(change, 2),
        "change_pct"  : round(change_pct, 2),
        "days_ahead"  : biz_days,
        "confidence"  : confidence,
        "conf_color"  : conf_color,
        "last_known"  : {
            "date" : str(last_date)[:10],
            "price": round(float(series[-1]), 2),
        },
    }


# ── 6. HISTORICAL DATA ────────────────────────────────
def get_historical():
    series, dates, _ = load_data()
    tail = min(300, len(series))
    return {
        "dates" : [str(d)[:10] for d in dates[-tail:]],
        "prices": [round(float(v), 2) for v in series[-tail:]],
    }