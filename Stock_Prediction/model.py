"""
Model Definitions
------------------
LSTM and GRU architectures for stock price prediction.

Architecture:
    Input -> LSTM(50) -> Dropout(0.2) -> LSTM(50) -> Dropout(0.2) -> Dense(1)
"""

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, GRU, Dense, Dropout, Input


def build_lstm_model(window_size, units=50, dropout=0.2):
    model = Sequential([
        Input(shape=(window_size, 1)),
        LSTM(units, return_sequences=True),
        Dropout(dropout),
        LSTM(units, return_sequences=False),
        Dropout(dropout),
        Dense(25, activation="relu"),
        Dense(1)
    ])
    model.compile(optimizer="adam", loss="mean_squared_error")
    return model


def build_gru_model(window_size, units=50, dropout=0.2):
    model = Sequential([
        Input(shape=(window_size, 1)),
        GRU(units, return_sequences=True),
        Dropout(dropout),
        GRU(units, return_sequences=False),
        Dropout(dropout),
        Dense(25, activation="relu"),
        Dense(1)
    ])
    model.compile(optimizer="adam", loss="mean_squared_error")
    return model
