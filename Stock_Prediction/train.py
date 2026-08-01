"""
Training Script
-----------------
End-to-end pipeline: load data -> preprocess -> train LSTM (and GRU for
comparison) -> evaluate -> plot -> save model.

Run:
    python train.py
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from preprocessing import load_and_clean, scale_data, create_sequences, train_test_split_sequences
from model import build_lstm_model, build_gru_model

WINDOW_SIZE = 60
EPOCHS = 25
BATCH_SIZE = 32
TICKER = "AAPL"


def evaluate(y_true, y_pred, label=""):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    print(f"\n--- {label} Evaluation ---")
    print(f"MSE  : {mse:.4f}")
    print(f"RMSE : {rmse:.4f}")
    print(f"MAE  : {mae:.4f}")
    print(f"R2   : {r2:.4f}")
    return {"MSE": mse, "RMSE": rmse, "MAE": mae, "R2": r2}


def run_pipeline(model_type="lstm"):
    print(f"\n{'='*50}\nTraining {model_type.upper()} model for {TICKER}\n{'='*50}")

    # 1. Load & clean
    df = load_and_clean("dataset/AAPL.csv")
    print(f"Loaded {len(df)} rows from {df['Date'].min().date()} to {df['Date'].max().date()}")

    # 2. Scale
    scaled_data, scaler = scale_data(df, feature_col="Close")

    # 3. Create sequences
    X, y = create_sequences(scaled_data, window_size=WINDOW_SIZE)

    # 4. Chronological train/test split
    X_train, X_test, y_train, y_test = train_test_split_sequences(X, y, train_ratio=0.8)
    print(f"Train sequences: {X_train.shape[0]} | Test sequences: {X_test.shape[0]}")

    # 5. Build model
    if model_type == "lstm":
        model = build_lstm_model(WINDOW_SIZE)
    else:
        model = build_gru_model(WINDOW_SIZE)
    model.summary()

    # 6. Train
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=1
    )

    # 7. Predict
    predictions_scaled = model.predict(X_test)
    predictions = scaler.inverse_transform(predictions_scaled)
    y_test_actual = scaler.inverse_transform(y_test.reshape(-1, 1))

    # 8. Evaluate
    metrics = evaluate(y_test_actual, predictions, label=model_type.upper())

    # 9. Plot training loss
    plt.figure(figsize=(10, 5))
    plt.plot(history.history["loss"], label="Training Loss")
    plt.plot(history.history["val_loss"], label="Validation Loss")
    plt.title(f"{model_type.upper()} Training Loss - {TICKER}")
    plt.xlabel("Epoch")
    plt.ylabel("Loss (MSE)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(f"images/{model_type}_loss.png", dpi=120, bbox_inches="tight")
    plt.close()

    # 10. Plot actual vs predicted
    test_dates = load_and_clean("dataset/AAPL.csv")["Date"].values[-len(y_test_actual):]
    plt.figure(figsize=(12, 6))
    plt.plot(test_dates, y_test_actual, label="Actual Price", color="#2563eb", linewidth=2)
    plt.plot(test_dates, predictions, label="Predicted Price", color="#f97316", linewidth=2, linestyle="--")
    plt.title(f"{TICKER} - Actual vs Predicted Price ({model_type.upper()})")
    plt.xlabel("Date")
    plt.ylabel("Price (USD)")
    plt.xticks(rotation=45)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"images/{model_type}_prediction.png", dpi=120, bbox_inches="tight")
    plt.close()

    # 11. Save model
    os.makedirs("models", exist_ok=True)
    model.save(f"models/{model_type}_model.keras")
    print(f"\nModel saved to models/{model_type}_model.keras")
    print(f"Plots saved to images/{model_type}_loss.png and images/{model_type}_prediction.png")

    return metrics


if __name__ == "__main__":
    lstm_metrics = run_pipeline("lstm")
    gru_metrics = run_pipeline("gru")

    print(f"\n{'='*50}\nLSTM vs GRU Comparison\n{'='*50}")
    print(f"{'Metric':<8}{'LSTM':<12}{'GRU':<12}")
    for k in lstm_metrics:
        print(f"{k:<8}{lstm_metrics[k]:<12.4f}{gru_metrics[k]:<12.4f}")
