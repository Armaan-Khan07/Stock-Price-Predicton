"""
Streamlit App - Stock Price Prediction (LSTM/GRU)
-----------------------------------------------------
Run:
    streamlit run app.py
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from keras.models import load_model

from preprocessing import load_and_clean, scale_data, create_sequences
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(page_title="Stock Price Predictor", layout="wide")

st.title("📈 Stock Price Prediction using LSTM/GRU")
st.caption("Deep Learning hackathon project — trained on historical AAPL data")

MODEL_CHOICE = st.sidebar.selectbox("Choose Model", ["lstm", "gru"])
WINDOW_SIZE = 60

@st.cache_resource
def get_model(model_type):
    return load_model(str(BASE_DIR / "models" / f"{model_type}_model.keras"))

@st.cache_data
def get_data():
    return load_and_clean(str(BASE_DIR / "dataset" / "AAPL.csv"))

df = get_data()
model = get_model(MODEL_CHOICE)

st.subheader("Historical Closing Price")
st.line_chart(df.set_index("Date")["Close"])

scaled_data, scaler = scale_data(df, feature_col="Close")
X, y = create_sequences(scaled_data, window_size=WINDOW_SIZE)

split_idx = int(len(X) * 0.8)
X_test, y_test = X[split_idx:], y[split_idx:]

predictions = scaler.inverse_transform(model.predict(X_test))
actual = scaler.inverse_transform(y_test.reshape(-1, 1))
test_dates = df["Date"].values[-len(actual):]

st.subheader(f"Actual vs Predicted ({MODEL_CHOICE.upper()})")
fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(test_dates, actual, label="Actual", color="#2563eb")
ax.plot(test_dates, predictions, label="Predicted", color="#f97316", linestyle="--")
ax.legend()
ax.set_xlabel("Date")
ax.set_ylabel("Price (USD)")
plt.xticks(rotation=45)
st.pyplot(fig)

st.subheader("Predict Next Day")
if st.button("Predict Tomorrow's Price"):
    last_window = scaled_data[-WINDOW_SIZE:].reshape(1, WINDOW_SIZE, 1)
    next_price_scaled = model.predict(last_window)
    next_price = scaler.inverse_transform(next_price_scaled)[0][0]
    st.success(f"Predicted next closing price: **${next_price:.2f}**")

st.info("⚠️ Disclaimer: This is a hackathon prototype for educational purposes. "
        "Stock prices are influenced by news and market events, so predictions are not guaranteed.")
