"""Features at day t use data up to the close of day t only."""
import numpy as np
import pandas as pd
if __package__:
    from .fractal import rolling_hurst
else:
    from fractal import rolling_hurst

BASE = ["r1", "r5", "r20", "r60", "vol20", "vol_ratio", "rsi14", "d_sma20", "d_sma50", "d_sma200",
        "volume_z", "range", "frac_high", "frac_low", "mkt_r5", "mkt_r20", "mkt_vol20"]
HURST = ["h128", "h256", "h_change", "h_vol", "h_trend", "mkt_h256"]

def log_returns(close):
    r = np.log(close).diff()
    return r.mask(r.abs() > 0.25, 0.0)   # unadjusted demergers/corporate actions, not real moves

def stock_features(df, additional_hurst_windows=()):
    additional_hurst_windows = tuple(dict.fromkeys(additional_hurst_windows))
    if any(window <= 0 or window in (128, 256) for window in additional_hurst_windows):
        raise ValueError("Additional Hurst windows must be positive and distinct from 128 and 256.")
    f = pd.DataFrame(index=df.index)
    r = log_returns(df.Close)
    px = np.exp(r.fillna(0).cumsum())
    f["r1"] = r
    for n in (5, 20, 60):
        f[f"r{n}"] = r.rolling(n).sum()
    f["vol20"] = r.rolling(20).std()
    f["vol_ratio"] = f.vol20 / r.rolling(120).std()
    up = r.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-r.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    f["rsi14"] = up / (up + dn)
    for n in (20, 50, 200):
        f[f"d_sma{n}"] = px / px.rolling(n).mean() - 1
    lv = np.log1p(df.Volume.fillna(0))
    f["volume_z"] = (lv - lv.rolling(60).mean()) / (lv.rolling(60).std() + 1e-9)
    f["range"] = (df.High - df.Low) / df.Close
    # Williams fractal: a pivot two days ago is only KNOWN today, so compare around t-2.
    for col, name, sign in (("High", "frac_high", 1), ("Low", "frac_low", -1)):
        s = df[col] * sign
        mid = s.shift(2)
        f[name] = ((mid > s) & (mid > s.shift(1)) & (mid > s.shift(3)) & (mid > s.shift(4))).astype(float)
    x = r.to_numpy()
    f["h128"] = rolling_hurst(x, 128)
    f["h256"] = rolling_hurst(x, 256)
    f["h_change"] = f.h128 - f.h128.shift(20)
    f["h_vol"] = rolling_hurst(r.abs().to_numpy(), 256)
    f["h_trend"] = (f.h128 - 0.5) * np.sign(f.r20)
    for window in additional_hurst_windows:
        hurst = rolling_hurst(x, window)
        f[f"h{window}"] = hurst
        f[f"h{window}_change"] = f[f"h{window}"] - f[f"h{window}"].shift(20)
        f[f"h{window}_vol"] = rolling_hurst(r.abs().to_numpy(), window)
        f[f"h{window}_trend"] = (f[f"h{window}"] - 0.5) * np.sign(f.r20)
    return f

def labels(df):
    r = log_returns(df.Close)
    y = pd.DataFrame(index=df.index)
    for h in (5, 20):
        fwd = r.rolling(h).sum().shift(-h)
        y[f"up{h}"] = (fwd > 0).astype(float).where(fwd.notna())
        y[f"fwd{h}"] = fwd
    fv = r.rolling(10).std().shift(-10)
    y["volup"] = (fv > r.rolling(60).std()).astype(float).where(fv.notna())
    return y

def panel(data, additional_hurst_windows=()):
    additional_hurst_windows = tuple(dict.fromkeys(additional_hurst_windows))
    if any(window <= 0 or window in (128, 256) for window in additional_hurst_windows):
        raise ValueError("Additional Hurst windows must be positive and distinct from 128 and 256.")
    mkt = stock_features(data["nifty 50"], additional_hurst_windows)
    frames = []
    for s, df in data.items():
        f = mkt.copy() if s == "nifty 50" else stock_features(df, additional_hurst_windows)
        for a, b in (("mkt_r5", "r5"), ("mkt_r20", "r20"), ("mkt_vol20", "vol20"), ("mkt_h256", "h256")):
            f[a] = mkt[b].reindex(f.index)
        for window in additional_hurst_windows:
            f[f"mkt_h{window}"] = mkt[f"h{window}"].reindex(f.index)
        if s == "nifty 50":
            f["volume_z"] = f.volume_z.fillna(0)
        out = f.join(labels(df))
        out["symbol"] = s
        frames.append(out)
    p = pd.concat(frames).rename_axis("date").reset_index()
    extra_cols = [
        column
        for window in additional_hurst_windows
        for column in (f"h{window}", f"h{window}_change", f"h{window}_vol",
                       f"h{window}_trend", f"mkt_h{window}")
    ]
    return p.replace([np.inf, -np.inf], np.nan).dropna(subset=BASE + HURST + extra_cols)
