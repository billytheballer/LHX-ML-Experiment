"""Download daily closing prices for LHX, its peers, and macro series.

Saves data/prices.csv so the notebook runs on a fixed snapshot (reproducible).
Run:  python src/get_data.py
"""
from datetime import date
from pathlib import Path

import yfinance as yf

TICKERS = {
    "LHX": "L3Harris (our pitch)",
    "LMT": "Lockheed Martin (peer)",
    "NOC": "Northrop Grumman (peer)",
    "RTX": "RTX (peer)",
    "GD": "General Dynamics (peer)",
    "ITA": "iShares U.S. Aerospace & Defense ETF",
    "SPY": "S&P 500 ETF",
    "^VIX": "VIX volatility index",
    "^TNX": "10-year Treasury yield",
    "CL=F": "WTI crude oil futures",
}

START = "2012-01-01"
END = date.today().isoformat()  # exclusive -> stops at the last *completed* trading day

if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "data" / "prices.csv"
    out.parent.mkdir(exist_ok=True)
    px = yf.download(list(TICKERS), start=START, end=END, auto_adjust=True, progress=False)["Close"]
    px = px.rename(columns={"^VIX": "VIX", "^TNX": "TNX", "CL=F": "OIL"}).dropna(how="all")
    px.to_csv(out)
    print(f"saved {out}  rows={len(px)}  {px.index.min().date()} -> {px.index.max().date()}")
