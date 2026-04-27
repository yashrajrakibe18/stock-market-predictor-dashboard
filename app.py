"""
Stock Market Prediction - Flask API
Deploy on Render with: gunicorn app:app
"""

import os
import pickle
import json
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

from flask import Flask, render_template, jsonify, request
from datetime import datetime

app = Flask(__name__)

# ── Load pre-trained predictions ─────────────────────────────────────────────

MODEL_DIR      = "models"
PREDICTIONS_PK = os.path.join(MODEL_DIR, "predictions.pkl")

def load_predictions() -> dict:
    if os.path.exists(PREDICTIONS_PK):
        with open(PREDICTIONS_PK, "rb") as f:
            return pickle.load(f)
    # Fallback: generate demo data so the app works without training first
    return generate_demo_data()


def generate_demo_data() -> dict:
    """Generate realistic-looking demo data when no model is trained yet."""
    stocks_info = {
        "RELIANCE.NS": ("Reliance Industries",    2850.00, "NSE"),
        "TCS.NS":      ("Tata Consultancy Svcs",  3920.00, "NSE"),
        "INFY.NS":     ("Infosys",                1780.00, "NSE"),
        "HDFCBANK.NS": ("HDFC Bank",              1620.00, "NSE"),
        "ICICIBANK.NS":("ICICI Bank",             1050.00, "NSE"),
        "WIPRO.NS":    ("Wipro",                   480.00, "NSE"),
        "AAPL":        ("Apple Inc.",              189.00, "NASDAQ"),
        "GOOGL":       ("Alphabet (Google)",       175.00, "NASDAQ"),
        "MSFT":        ("Microsoft",              415.00, "NASDAQ"),
        "TSLA":        ("Tesla",                  248.00, "NASDAQ"),
    }
    demo = {}
    np.random.seed(42)
    for ticker, (name, base, exchange) in stocks_info.items():
        n = 90
        dates = pd.bdate_range(end=pd.Timestamp.today(), periods=n)
        actual  = base + np.cumsum(np.random.randn(n) * base * 0.01)
        actual  = np.abs(actual)
        pred    = actual + np.random.randn(n) * base * 0.005
        current = float(actual[-1])
        nxt     = float(pred[-1] * np.random.uniform(0.995, 1.015))
        pct     = (nxt - current) / current * 100
        signal  = "BUY" if pct > 1.5 else ("SELL" if pct < -1.5 else "HOLD")
        demo[ticker] = {
            "ticker":         ticker,
            "name":           name,
            "exchange":       exchange,
            "current_price":  round(current, 2),
            "predicted_price":round(nxt, 2),
            "pct_change":     round(pct, 2),
            "signal":         signal,
            "rmse":           round(base * np.random.uniform(0.01, 0.03), 2),
            "mae":            round(base * np.random.uniform(0.005, 0.015), 2),
            "history_dates":  dates.strftime("%Y-%m-%d").tolist(),
            "history_actual": [round(float(v), 2) for v in actual],
            "history_pred":   [round(float(v), 2) for v in pred],
            "last_updated":   datetime.now().strftime("%Y-%m-%d %H:%M"),
        }
    return demo


# Load once at startup
PREDICTIONS = load_predictions()


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/stocks")
def api_stocks():
    """Return summary cards for all stocks."""
    summary = []
    for ticker, d in PREDICTIONS.items():
        summary.append({
            "ticker":         d["ticker"],
            "name":           d["name"],
            "current_price":  d["current_price"],
            "predicted_price":d["predicted_price"],
            "pct_change":     d["pct_change"],
            "signal":         d["signal"],
            "rmse":           d["rmse"],
            "mae":            d["mae"],
            "last_updated":   d.get("last_updated", "—"),
        })
    return jsonify({"stocks": summary, "count": len(summary)})


@app.route("/api/stock/<ticker>")
def api_stock_detail(ticker: str):
    """Return full data including chart history for one stock."""
    ticker = ticker.upper()
    if ticker not in PREDICTIONS:
        return jsonify({"error": "Ticker not found"}), 404
    d = PREDICTIONS[ticker]
    return jsonify(d)


@app.route("/api/compare")
def api_compare():
    """Compare multiple tickers: ?tickers=AAPL,MSFT,TSLA"""
    raw     = request.args.get("tickers", "")
    tickers = [t.strip().upper() for t in raw.split(",") if t.strip()]
    result  = {}
    for t in tickers:
        if t in PREDICTIONS:
            result[t] = PREDICTIONS[t]
    return jsonify(result)


@app.route("/api/signals")
def api_signals():
    """Return aggregated BUY/SELL/HOLD counts."""
    counts = {"BUY": [], "SELL": [], "HOLD": []}
    for ticker, d in PREDICTIONS.items():
        counts[d["signal"]].append(ticker)
    return jsonify(counts)


@app.route("/health")
def health():
    return jsonify({"status": "ok", "stocks_loaded": len(PREDICTIONS)})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
