"""Daily NSE data from eod2_data (split/bonus adjusted, not dividend adjusted)."""
import io
import sys
import urllib.parse
import urllib.request
from pathlib import Path
import pandas as pd
from universe import INDEX, SYMBOLS

BASE = "https://raw.githubusercontent.com/BennyThadikaran/eod2_data/main/daily/"

def clean(text):
    df = pd.read_csv(io.StringIO(text), parse_dates=["Date"])
    required = ["Date", "Open", "High", "Low", "Close", "Volume"]
    missing = set(required).difference(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    df = df[required].copy()
    for column in required[1:]:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df = df.replace([float("inf"), float("-inf")], pd.NA)
    df = df.dropna(subset=["Date", "Open", "High", "Low", "Close"])
    df = df.drop_duplicates("Date", keep="last").sort_values("Date")
    if (df[["Open", "High", "Low", "Close"]] <= 0).any().any():
        raise ValueError("OHLC prices must be positive")
    invalid_ohlc = (
        (df["High"] < df[["Open", "Low", "Close"]].max(axis=1))
        | (df["Low"] > df[["Open", "High", "Close"]].min(axis=1))
    )
    if invalid_ohlc.any():
        last_invalid_date = df.loc[invalid_ohlc, "Date"].max()
        retained = df["Date"] > last_invalid_date
        if not retained.any():
            raise ValueError(
                f"Invalid OHLC through final observation ({last_invalid_date.date()})"
            )
        print(
            f"discarding {int((~retained).sum())} rows through "
            f"{last_invalid_date.date()} after invalid OHLC",
            file=sys.stderr,
        )
        df = df.loc[retained]
    if (df["Volume"].dropna() < 0).any():
        raise ValueError("Volume cannot be negative")
    return df.set_index("Date")

def load(symbol, folder=None):
    if folder and (Path(folder) / f"{symbol}.csv").exists():
        return clean((Path(folder) / f"{symbol}.csv").read_text())
    url = BASE + urllib.parse.quote(symbol + ".csv")
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "FractalEdge/1.0 (research data fetch)"},
    )
    with urllib.request.urlopen(request, timeout=30) as r:
        return clean(r.read().decode())

def load_all(folder=None):
    out = {}
    for s in SYMBOLS:
        try:
            out[s] = load(s, folder)
        except Exception as e:
            print(f"skip {s}: {e}", file=sys.stderr)
    if INDEX not in out:
        raise RuntimeError("The required NIFTY 50 index data could not be loaded")
    if len(out) < 40:
        raise RuntimeError(f"only {len(out)} symbols loaded; refusing to continue")
    return out
