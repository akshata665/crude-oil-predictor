# 🛢️ Crude Oil Price Predictor — TimesFM 2.5

A production-ready web application for predicting Brent Crude Oil prices
using **Google's TimesFM 2.5** foundation model with **Walk-Forward Validation**.

---

## 📊 Model Performance (Same as Colab)
- **Walk-Forward MAE:** ~$3.66/barrel
- **Method:** Walk-Forward Validation (predicts each day using only past data)
- **Model:** TimesFM 2.5 (200M params, latest checkpoint)
- **Data:** FRED Brent Crude Oil (DCOILBRENTEU)

---

## 🚀 Setup & Run

### Step 1 — Prerequisites
- Python 3.10 or 3.11 (NOT 3.12)
- Git installed
- Internet connection (to download TimesFM model from HuggingFace)

### Step 2 — Copy your data file
```
Copy DCOILBRENTEU.csv  →  data/DCOILBRENTEU.csv
```

### Step 3 — Install (run once)
```bash
bash install.sh
```
This will:
- Create a virtual environment
- Install all Python packages
- Clone and install TimesFM 2.5 from GitHub

### Step 4 — Run
```bash
bash run.sh
```

### Step 5 — Open browser
```
http://localhost:8000
```

---

## 🪟 Windows Users

Open PowerShell in the project folder:

```powershell
# Create virtual environment
python -m venv venv
venv\Scripts\activate

# Install requirements
pip install -r requirements.txt

# Install TimesFM
git clone https://github.com/google-research/timesfm.git
cd timesfm
pip install -e .
cd ..

# Run
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

---

## 📁 Project Structure
```
crude_oil_predictor/
├── app.py           ← FastAPI backend (all API routes)
├── predictor.py     ← TimesFM model logic (walk-forward, forecast)
├── requirements.txt ← Python dependencies
├── install.sh       ← One-click install (Mac/Linux)
├── run.sh           ← Start the server (Mac/Linux)
├── README.md        ← This file
├── data/
│   └── DCOILBRENTEU.csv   ← ⚠️ YOU MUST COPY THIS HERE
└── frontend/
    └── index.html   ← Complete web UI (charts + chat)
```

---

## 🌐 API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Web dashboard |
| `/api/health` | GET | Health check |
| `/api/historical` | GET | Last 300 days of prices |
| `/api/backtest?days=60` | GET | Walk-forward validation |
| `/api/forecast?horizon=60` | GET | Future price forecast |
| `/api/predict` | POST | Single date prediction |
| `/api/chat` | POST | Natural language query |

---

## 💬 Chat Examples

| You type | System does |
|---|---|
| "What is the current price?" | Returns latest known price |
| "Predict price for next month" | Forecasts ~30 days ahead |
| "What will oil cost on 2026-06-15?" | Predicts that specific date |
| "Price for May 2026" | Predicts May 15, 2026 |
| "Forecast for next week" | Predicts 7 days ahead |

---

## ⚠️ Prediction Reliability

| Horizon | Confidence | Use case |
|---|---|---|
| 1–5 days | 🟢 HIGH | Short-term trading |
| 5–20 days | 🟡 MEDIUM | Supply planning |
| 20–60 days | 🟠 LOW | Budget estimates |
| 60–90 days | 🔴 VERY LOW | Rough guidance |
| >90 days | ⛔ REFUSED | Not supported |

---

## 🔬 Validation Method

This app uses **Walk-Forward Validation** — the gold standard for time-series backtesting:

1. For each test day, feed the model all data **up to that day only**
2. Predict 1 step ahead
3. Move forward 1 day and repeat
4. Compare all predictions vs actual prices
5. Compute MAE, RMSE, MAPE, Directional Accuracy

This is **honest** — the model never sees future data when making predictions.

---

## 📝 Notes

- **First startup** downloads TimesFM 2.5 weights from HuggingFace (~400MB). This takes 2-5 minutes.
- Subsequent startups load from cache and take ~20 seconds.
- The backtest (60 days) takes ~2-3 minutes on CPU.
- On GPU it would be ~10x faster.
