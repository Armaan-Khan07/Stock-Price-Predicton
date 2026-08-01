"""
Data Collection Script
------------------------
Downloads historical stock data using yfinance.

Run this on your own machine (with internet access) to fetch the
LATEST data for any stock. It saves a clean OHLCV CSV to dataset/AAPL.csv

Usage:
    python data_collection.py --ticker AAPL --start 2015-01-01 --end 2024-12-31
"""

import argparse
import os

def download_stock_data(ticker="AAPL", start="2015-01-01", end=None, save_path="dataset/AAPL.csv"):
    import yfinance as yf
    import pandas as pd

    print(f"Downloading {ticker} data from {start} to {end or 'today'}...")
    data = yf.download(ticker, start=start, end=end)

    if data.empty:
        raise ValueError(f"No data found for ticker '{ticker}'. Check the symbol and your internet connection.")

    data = data.reset_index()
    # yfinance sometimes returns MultiIndex columns when downloading a single ticker
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = [c[0] for c in data.columns]

    data = data[["Date", "Open", "High", "Low", "Close", "Volume"]]

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    data.to_csv(save_path, index=False)
    print(f"Saved {len(data)} rows to {save_path}")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download stock data using yfinance")
    parser.add_argument("--ticker", type=str, default="AAPL", help="Stock ticker symbol (e.g. AAPL, TSLA, MSFT)")
    parser.add_argument("--start", type=str, default="2015-01-01", help="Start date YYYY-MM-DD")
    parser.add_argument("--end", type=str, default=None, help="End date YYYY-MM-DD (default: today)")
    parser.add_argument("--out", type=str, default="dataset/AAPL.csv", help="Output CSV path")
    args = parser.parse_args()

    download_stock_data(args.ticker, args.start, args.end, args.out)
