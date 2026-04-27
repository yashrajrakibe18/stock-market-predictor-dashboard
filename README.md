# 📈 AlphaSignal — AI Stock Market Prediction System

LSTM-powered stock price predictor with a Flask backend and rich HTML dashboard.
Deploy-ready for **Render.com** in minutes.

---

## 📁 Project Structure

```
stock_predictor/
├── train_model.py        ← Step 1: Train LSTM & save .pkl files
├── app.py                ← Step 2: Flask API (serves dashboard + JSON)
├── templates/
│   └── index.html        ← Beautiful dashboard UI
├── models/               ← Generated after training (git-ignored)
│   ├── predictions.pkl   ← Pre-computed results (loaded by Flask)
│   └── *_model.pkl       ← Individual model + scaler per stock
├── requirements.txt
├── render.yaml           ← Render deployment config
└── README.md
```

---

## 🚀 Quick Start (Local)

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the models  *(~10–30 min, one-time)*
```bash
python train_model.py
```
This downloads 5 years of data for all 10 stocks, trains LSTM models, and saves:
- `models/predictions.pkl` — used by Flask at runtime
- `models/<TICKER>_model.pkl` — individual model + scaler

> **No GPU?** Training still works on CPU; expect ~20–30 min.  
> **No internet?** Synthetic demo data is used automatically.

### 3. Run Flask locally
```bash
flask run
# or
python app.py
```
Open → http://127.0.0.1:5000

---

## ☁️ Deploy to Render

### Pre-requisite: commit your `models/` folder
Because Render's free tier doesn't persist the disk between builds,
**you should commit `models/predictions.pkl`** to your repository so
Flask can load it at startup without re-training.

```bash
# After training locally:
git add models/predictions.pkl
git commit -m "Add pre-trained prediction data"
git push
```

### Steps on Render

1. **Create a new Web Service** on [render.com](https://render.com)
2. Connect your GitHub repo
3. Use these settings:

| Field | Value |
|-------|-------|
| Runtime | Python 3 |
| Build Command | `pip install -r requirements.txt` |
| Start Command | `gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --timeout 120` |

4. Click **Deploy** — done! 🎉

> The `render.yaml` in this repo auto-configures all of the above.

---

## 🔌 API Endpoints

| Endpoint | Description |
|----------|-------------|
| `GET /` | Dashboard HTML |
| `GET /api/stocks` | All 10 stocks — summary cards |
| `GET /api/stock/<TICKER>` | Full detail + chart history |
| `GET /api/signals` | BUY / SELL / HOLD grouped tickers |
| `GET /api/compare?tickers=AAPL,MSFT` | Multi-stock comparison |
| `GET /health` | Health check |

---

## 📊 Stocks Covered

| Ticker | Company |
|--------|---------|
| RELIANCE.NS | Reliance Industries |
| TCS.NS | Tata Consultancy Services |
| INFY.NS | Infosys |
| HDFCBANK.NS | HDFC Bank |
| ICICIBANK.NS | ICICI Bank |
| WIPRO.NS | Wipro |
| AAPL | Apple Inc. |
| GOOGL | Alphabet (Google) |
| MSFT | Microsoft |
| TSLA | Tesla |

---

## 🧠 Model Details

- **Architecture**: 2-layer LSTM (128 → 64 units) + Dense head
- **Input features**: Open, High, Low, Close, Volume, MA7, MA21, RSI, Bollinger Band Width, Daily Return
- **Sequence length**: 60 trading days
- **Train/test split**: 80 / 20
- **Metrics**: RMSE, MAE
- **Signals**: BUY (>+1.5%), SELL (<−1.5%), HOLD (otherwise)

---

## ⚠️ Disclaimer

This project is for **educational purposes only**.  
Do NOT use AI predictions for real financial decisions.
Stock markets are inherently unpredictable.
