"""
Stock Market Prediction - LSTM Model Trainer
Trains LSTM models for 10 stocks and saves as .pkl files
Run this locally before deploying to Render
"""

import numpy as np
import pandas as pd
import pickle
import os
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

# Try importing yfinance; fallback to synthetic data if unavailable
try:
    import yfinance as yf
    USE_YFINANCE = True
except ImportError:
    USE_YFINANCE = False
    print("yfinance not installed. Using synthetic data for demo.")

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.callbacks import EarlyStopping
    USE_KERAS = True
except ImportError:
    USE_KERAS = False
    print("TensorFlow not installed. Using simple linear model as fallback.")

# ── Configuration ────────────────────────────────────────────────────────────

STOCKS = {
    "RELIANCE.NS": "Reliance Industries",
    "TCS.NS":      "Tata Consultancy Services",
    "INFY.NS":     "Infosys",
    "HDFCBANK.NS": "HDFC Bank",
    "ICICIBANK.NS":"ICICI Bank",
    "WIPRO.NS":    "Wipro",
    "AAPL":        "Apple Inc.",
    "GOOGL":       "Alphabet (Google)",
    "MSFT":        "Microsoft",
    "TSLA":        "Tesla",
}

SEQUENCE_LENGTH = 60   # days of history used to predict next day
EPOCHS         = 50
BATCH_SIZE     = 32
TEST_SPLIT     = 0.2
MODEL_DIR      = "models"

os.makedirs(MODEL_DIR, exist_ok=True)


# ── Data helpers ─────────────────────────────────────────────────────────────

def fetch_data(ticker: str, period: str = "5y") -> pd.DataFrame:
    """Download historical OHLCV data via yfinance or generate synthetic data."""
    if USE_YFINANCE:
        df = yf.download(ticker, period=period, progress=False)
        if df.empty:
            raise ValueError(f"No data returned for {ticker}")
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
        return df
    else:
        # Synthetic data for demo / CI environments
        n = 1260  # ~5 years of trading days
        np.random.seed(hash(ticker) % (2**31))
        base = 1000 if ".NS" in ticker else 150
        price = base + np.cumsum(np.random.randn(n) * base * 0.01)
        price = np.abs(price)
        dates = pd.bdate_range(end=pd.Timestamp.today(), periods=n)
        df = pd.DataFrame({
            "Open":   price * np.random.uniform(0.99, 1.00, n),
            "High":   price * np.random.uniform(1.00, 1.02, n),
            "Low":    price * np.random.uniform(0.98, 1.00, n),
            "Close":  price,
            "Volume": np.random.randint(1_000_000, 50_000_000, n).astype(float),
        }, index=dates)
        return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add technical indicators as extra features."""
    df = df.copy()
    # Moving averages
    df["MA_7"]  = df["Close"].rolling(7).mean()
    df["MA_21"] = df["Close"].rolling(21).mean()
    # RSI (14-day)
    delta = df["Close"].diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    rs    = gain / (loss + 1e-9)
    df["RSI"] = 100 - (100 / (1 + rs))
    # Bollinger Band width
    std20         = df["Close"].rolling(20).std()
    df["BB_Width"] = (2 * std20) / df["Close"].rolling(20).mean()
    # Daily return
    df["Return"] = df["Close"].pct_change()
    df.dropna(inplace=True)
    return df


def create_sequences(data: np.ndarray, seq_len: int):
    """Convert 2-D array to (X, y) sequences for LSTM."""
    X, y = [], []
    for i in range(seq_len, len(data)):
        X.append(data[i - seq_len:i])
        y.append(data[i, 3])   # index 3 = Close (after scaling)
    return np.array(X), np.array(y)


# ── Model builders ───────────────────────────────────────────────────────────

def build_lstm(input_shape):
    model = Sequential([
        LSTM(128, return_sequences=True, input_shape=input_shape),
        Dropout(0.2),
        LSTM(64, return_sequences=False),
        Dropout(0.2),
        Dense(32, activation="relu"),
        Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse")
    return model


def build_simple_model():
    """Very lightweight fallback when TensorFlow is not available."""
    from sklearn.linear_model import Ridge
    return Ridge(alpha=1.0)


# ── Training pipeline ────────────────────────────────────────────────────────

def train_stock(ticker: str, name: str) -> dict:
    print(f"\n{'='*60}")
    print(f"  Training: {name} ({ticker})")
    print(f"{'='*60}")

    # 1. Data
    df  = fetch_data(ticker)
    df  = add_features(df)

    feature_cols = ["Open", "High", "Low", "Close", "Volume",
                    "MA_7", "MA_21", "RSI", "BB_Width", "Return"]
    data = df[feature_cols].values

    # 2. Scale
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(data)

    # 3. Sequences
    X, y = create_sequences(scaled, SEQUENCE_LENGTH)
    split = int(len(X) * (1 - TEST_SPLIT))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    # 4. Train
    if USE_KERAS:
        model = build_lstm((X_train.shape[1], X_train.shape[2]))
        es    = EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)
        history = model.fit(
            X_train, y_train,
            validation_split=0.1,
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            callbacks=[es],
            verbose=0,
        )
        y_pred_scaled = model.predict(X_test, verbose=0).flatten()
    else:
        # Flatten sequences for sklearn
        X_tr_flat = X_train.reshape(len(X_train), -1)
        X_te_flat = X_test.reshape(len(X_test), -1)
        model = build_simple_model()
        model.fit(X_tr_flat, y_train)
        y_pred_scaled = model.predict(X_te_flat)

    # 5. Inverse-transform predictions (only Close column)
    def inverse_close(vals_scaled):
        dummy = np.zeros((len(vals_scaled), len(feature_cols)))
        dummy[:, 3] = vals_scaled          # column 3 = Close
        return scaler.inverse_transform(dummy)[:, 3]

    y_pred_real = inverse_close(y_pred_scaled)
    y_test_real = inverse_close(y_test)

    # 6. Metrics
    rmse = np.sqrt(mean_squared_error(y_test_real, y_pred_real))
    mae  = mean_absolute_error(y_test_real, y_pred_real)
    print(f"  RMSE: {rmse:.2f}   MAE: {mae:.2f}")

    # 7. Predict NEXT DAY
    last_seq      = scaled[-SEQUENCE_LENGTH:]
    if USE_KERAS:
        next_scaled   = model.predict(last_seq[np.newaxis, ...], verbose=0).flatten()[0]
    else:
        next_scaled   = model.predict(last_seq.reshape(1, -1))[0]
    next_price    = inverse_close(np.array([next_scaled]))[0]
    current_price = df["Close"].iloc[-1]

    # 8. Signal
    pct_change = (next_price - current_price) / current_price * 100
    if pct_change > 1.5:
        signal = "BUY"
    elif pct_change < -1.5:
        signal = "SELL"
    else:
        signal = "HOLD"

    print(f"  Current: {current_price:.2f}  →  Predicted: {next_price:.2f}  ({pct_change:+.2f}%)  Signal: {signal}")

    # 9. Historical predictions for chart (last 90 test points)
    chart_n = min(90, len(y_test_real))
    chart_dates = df.index[-(chart_n):].strftime("%Y-%m-%d").tolist()

    result = {
        "ticker":         ticker,
        "name":           name,
        "current_price":  round(float(current_price), 2),
        "predicted_price":round(float(next_price), 2),
        "pct_change":     round(float(pct_change), 2),
        "signal":         signal,
        "rmse":           round(float(rmse), 2),
        "mae":            round(float(mae), 2),
        "history_dates":  chart_dates,
        "history_actual": [round(float(v), 2) for v in y_test_real[-chart_n:]],
        "history_pred":   [round(float(v), 2) for v in y_pred_real[-chart_n:]],
        "last_updated":   pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
        "scaler":         scaler,
        "model":          model,
        "feature_cols":   feature_cols,
        "seq_len":        SEQUENCE_LENGTH,
    }
    return result


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    all_results = {}

    for ticker, name in STOCKS.items():
        try:
            res = train_stock(ticker, name)
            all_results[ticker] = res
        except Exception as e:
            print(f"  ⚠️  Skipping {ticker}: {e}")

    # Save combined predictions (no heavy model objects) for Flask
    predictions = {}
    for ticker, res in all_results.items():
        predictions[ticker] = {k: v for k, v in res.items()
                               if k not in ("scaler", "model")}

    pred_path = os.path.join(MODEL_DIR, "predictions.pkl")
    with open(pred_path, "wb") as f:
        pickle.dump(predictions, f)
    print(f"\n✅ Predictions saved → {pred_path}")

    # Optionally save individual models (large files)
    for ticker, res in all_results.items():
        model_data = {
            "scaler":       res["scaler"],
            "model":        res["model"],
            "feature_cols": res["feature_cols"],
            "seq_len":      res["seq_len"],
        }
        safe = ticker.replace(".", "_")
        mp = os.path.join(MODEL_DIR, f"{safe}_model.pkl")
        with open(mp, "wb") as f:
            pickle.dump(model_data, f)
        print(f"  Model saved → {mp}")

    print("\n🎉 Training complete! Run `flask run` or deploy to Render.")


if __name__ == "__main__":
    main()
