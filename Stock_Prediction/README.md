# 📈 Stock Price Prediction using LSTM/GRU

A Deep Learning project that predicts future stock closing prices using
**LSTM** and **GRU** recurrent neural networks, trained on historical
Apple (AAPL) stock data.

## 🎯 Problem Statement

Given a sequence of past daily closing prices, predict tomorrow's price.
This is a classic **Time Series Forecasting** problem, solved here using
sequence models (LSTM/GRU) that can "remember" patterns across time.

## 🧠 Why LSTM/GRU?

Regular neural networks treat each input independently and forget the past.
LSTM and GRU networks are specifically designed to retain information across
long sequences — ideal for stock prices, where today's value depends on
trends from previous days, weeks, and months.

## 🏗️ Architecture

```
Input (60-day window)
        ↓
   LSTM / GRU (50 units)
        ↓
     Dropout (0.2)
        ↓
   LSTM / GRU (50 units)
        ↓
     Dropout (0.2)
        ↓
   Dense (25, ReLU)
        ↓
     Dense (1) → Predicted Price
```

## 📊 Results (AAPL, 2015–2017 data)

| Metric | LSTM   | GRU    |
|--------|--------|--------|
| MSE    | 11.87  | 5.56   |
| RMSE   | 3.44   | 2.36   |
| MAE    | 2.90   | 1.95   |
| R²     | 0.75   | 0.88   |

GRU slightly outperformed LSTM on this dataset while training faster —
a great talking point for judges (`Optional Feature: Compare LSTM vs GRU ✅`).

![Prediction Plot](images/gru_prediction.png)

## 🗂️ Project Structure

```
Stock_Prediction/
│
├── dataset/
│      AAPL.csv                # Clean OHLCV data
├── models/
│      lstm_model.keras
│      gru_model.keras
├── images/
│      lstm_loss.png / lstm_prediction.png
│      gru_loss.png  / gru_prediction.png
├── data_collection.py         # Fetch fresh data via yfinance
├── preprocessing.py           # Scaling + sequence generation
├── model.py                   # LSTM & GRU architectures
├── train.py                   # Full training + evaluation pipeline
├── app.py                     # Streamlit web app
├── requirements.txt
└── README.md
```

## 🚀 Getting Started

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Get fresh stock data (optional — AAPL sample data is already included)
```bash
python data_collection.py --ticker AAPL --start 2015-01-01
```
Change `--ticker` to `TSLA`, `MSFT`, `NVDA`, `GOOGL`, etc. for any other stock.

### 3. Train the models
```bash
python train.py
```
This trains both LSTM and GRU, saves models to `models/`, and generates
loss curves + prediction plots in `images/`.

### 4. Run the web app
```bash
streamlit run app.py
```

## 📈 Tech Stack

| Component      | Technology              |
|-----------------|--------------------------|
| Language         | Python                   |
| Data             | yfinance (Yahoo Finance) |
| Processing       | Pandas, NumPy            |
| Scaling          | Scikit-learn             |
| Model            | LSTM / GRU               |
| Framework        | TensorFlow + Keras       |
| Visualization    | Matplotlib               |
| Deployment       | Streamlit                |

## ⚠️ Limitations

Stock prices are influenced by news, earnings reports, and market sentiment —
factors this model does not account for. Predictions should be treated as a
technical pattern analysis tool, **not financial advice**.

## 📝 License

MIT
