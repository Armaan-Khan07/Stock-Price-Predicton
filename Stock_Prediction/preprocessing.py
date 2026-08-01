"""
Preprocessing Module
---------------------
Handles data cleaning, normalization, and sequence generation
for time-series LSTM/GRU training.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


def load_and_clean(csv_path="dataset/AAPL.csv"):
    """Load CSV, parse dates, sort chronologically, drop any missing rows."""
    df = pd.read_csv(csv_path)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    df = df.dropna()
    return df


def scale_data(df, feature_col="Close"):
    """Scale the target column to [0, 1] using MinMaxScaler."""
    scaler = MinMaxScaler(feature_range=(0, 1))
    values = df[[feature_col]].values
    scaled = scaler.fit_transform(values)
    return scaled, scaler


def create_sequences(scaled_data, window_size=60):
    """
    Convert a scaled 1D series into (X, y) supervised sequences.

    Example (window_size=3):
        series = [10, 11, 12, 13, 14]
        X = [[10,11,12], [11,12,13]]
        y = [13, 14]
    """
    X, y = [], []
    for i in range(window_size, len(scaled_data)):
        X.append(scaled_data[i - window_size:i, 0])
        y.append(scaled_data[i, 0])
    X, y = np.array(X), np.array(y)
    X = np.reshape(X, (X.shape[0], X.shape[1], 1))  # [samples, timesteps, features]
    return X, y


def train_test_split_sequences(X, y, train_ratio=0.8):
    """Chronological split -- NEVER shuffle time series data."""
    split_idx = int(len(X) * train_ratio)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    return X_train, X_test, y_train, y_test
