"""
Task 2 - Data preprocessing
===========================
Steps:
  1. Load and quality check (NaN, negative values)
  2. Aggregation per minute (60 one-second samples -> 1 point), mean
  3. Chronological 70%-30% train/test split without shuffling
  4. Min-Max normalization to [0, 1], fitted only on the train set (no data leakage)
  5. Inverse transform helper for model outputs
  6. Rolling (sliding) window construction for the models
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler

URL = ("https://raw.githubusercontent.com/0913ktg/5G-Traffic-Generator/"
       "main/data/amazon_dataset.csv")
AGG = 60            # seconds per minute
TRAIN_RATIO = 0.70
LOOKBACK = 60       # input window length (minutes) - tunable
HORIZON = 1         # forecast steps - tunable
COLS = ["UL_bitrate", "DL_bitrate"]


# --------------------------------- 1. Loading ---------------------------------
def load_raw(path_or_url: str = URL, verbose: bool = True) -> pd.DataFrame:
    df = pd.read_csv(path_or_url)
    assert set(COLS) <= set(df.columns), f"Expected columns {COLS}"
    if verbose:
        print("\n--- Loading and Quality check ---")
        print(f"Raw: {len(df)} samples (~ {len(df)/3600:.2f} hours if 1 sample = 1 s)")
        print("NaN per column:")
        for col, count in df[COLS].isna().sum().items():
            print(f" {col:<12} {count}")
        print("Negative values:", int((df[COLS] < 0).sum().sum()))
    # Interpolate in case of missing values
    df = df[COLS].interpolate(limit_direction="both")
    return df


# --------------------------------- 2. Aggregation / minute ---------------------------------
def aggregate_per_minute(df: pd.DataFrame, k: int = AGG, verbose: bool = True) -> pd.DataFrame:
    """Mean over k seconds. The last incomplete bin is dropped so that every
    point is computed from exactly k samples."""
    n_full = (len(df) // k) * k
    dropped = len(df) - n_full
    df = df.iloc[:n_full]
    out = df.groupby(np.arange(n_full) // k).mean()
    out.index.name = "minute"
    if verbose:
        print(f"\n--- Aggregation and Split ---")
        print(f"Aggregation: {n_full} -> {len(out)} points "
              f"(dropped {dropped} samples of the incomplete last minute)")
    return out


# --------------------------------- 3. Train / test ---------------------------------
def chrono_split(df: pd.DataFrame, ratio: float = TRAIN_RATIO, verbose: bool = True):
    cut = int(len(df) * ratio)
    train, test = df.iloc[:cut].copy(), df.iloc[cut:].copy()
    if verbose:
        print(f"Split (no shuffle): train={len(train)}, test={len(test)}")
    return train, test


# --------------------------------- 4/5. Normalization [0,1] ---------------------------------
def fit_scalers(train: pd.DataFrame):
    """One scaler per series (univariate) + one joint scaler (multivariate).
    Fitted on the train set only."""
    per_series = {c: MinMaxScaler((0, 1)).fit(train[[c]]) for c in COLS}
    joint = MinMaxScaler((0, 1)).fit(train[COLS])
    return per_series, joint


def inverse(scaler: MinMaxScaler, y_scaled: np.ndarray) -> np.ndarray:
    """Back to the original scale (for RMSE/MAPE and plots)."""
    y_scaled = np.asarray(y_scaled).reshape(-1, scaler.n_features_in_)
    return scaler.inverse_transform(y_scaled)


# --------------------------------- 6. Rolling windows ---------------------------------
def make_windows(series_scaled: np.ndarray, lookback: int = LOOKBACK,
                 horizon: int = HORIZON, context: np.ndarray | None = None):
    """
    series_scaled : (T, F) normalized series (F=1 univariate, F=2 multivariate)
    context       : (>=lookback, F) last train points preceding the test set, so the
                    first test window has a full history and already predicts the
                    first test point (no leakage, no lost test samples).
    Returns X:(N, lookback, F), y:(N, horizon, F)
    """
    s = series_scaled if context is None else np.vstack([context[-lookback:], series_scaled])
    X, y = [], []
    for i in range(len(s) - lookback - horizon + 1):
        X.append(s[i:i + lookback])
        y.append(s[i + lookback:i + lookback + horizon])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


# --------------------------------- main ---------------------------------
def preprocess(path_or_url: str = URL, lookback: int = LOOKBACK, horizon: int = HORIZON, verbose: bool = True):
    raw = load_raw(path_or_url, verbose=verbose)
    mins = aggregate_per_minute(raw, verbose=verbose)
    train, test = chrono_split(mins, verbose=verbose)
    per_series, joint = fit_scalers(train)

    data = {"minutely": mins, "train": train, "test": test,
            "scaler_joint": joint, "scalers": per_series}

    # Univariate: separate sets per series
    for c in COLS:
        tr = per_series[c].transform(train[[c]])
        te = per_series[c].transform(test[[c]])
        Xtr, ytr = make_windows(tr, lookback, horizon)
        Xte, yte = make_windows(te, lookback, horizon, context=tr)
        data[f"uni_{c}"] = dict(Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte)

    # Multivariate: both series together (F=2)
    tr = joint.transform(train[COLS])
    te = joint.transform(test[COLS])
    Xtr, ytr = make_windows(tr, lookback, horizon)
    Xte, yte = make_windows(te, lookback, horizon, context=tr)
    data["multi"] = dict(Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte)

    if verbose:
        print("\n--- Rolling Windows ---")
        for k in [f"uni_{c}" for c in COLS] + ["multi"]:
            d = data[k]
            print(f"{k:15s} Xtr{d['Xtr'].shape} ytr{d['ytr'].shape} "
                  f"Xte{d['Xte'].shape} yte{d['yte'].shape}")
    return data


def plot_overview(data, fname="preprocessing_overview.png"):
    mins, cut = data["minutely"], len(data["train"])
    fig, ax = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    for a, c in zip(ax, COLS):
        a.plot(mins.index, mins[c], lw=0.8)
        a.axvline(cut, color="r", ls="--", label="train | test")
        a.set_ylabel(c); a.legend()
    ax[-1].set_xlabel("minute")
    fig.suptitle("Per-minute data and train/test split (70/30)")
    fig.tight_layout(); fig.savefig(fname, dpi=130)


if __name__ == "__main__":
    import sys
    data = preprocess(sys.argv[1] if len(sys.argv) > 1 else URL)
    plot_overview(data)

    # Sanity checks
    tr, te = data["train"], data["test"]
    assert tr.index.max() < te.index.min(), "Test must follow train chronologically"
    s = data["scalers"]["UL_bitrate"]
    x = data["uni_UL_bitrate"]
    assert x["Xtr"].min() >= 0 and x["Xtr"].max() <= 1 + 1e-6
    back = inverse(s, x["ytr"][:, 0, :])
    assert np.allclose(back.ravel(), tr["UL_bitrate"].values[LOOKBACK:], rtol=1e-4)
    print("\n--- Sanity Checks ---")
    print("Test values may fall outside [0,1] (scaler fitted on train): "
          f"max UL={x['Xte'].max():.2f}")
    print("OK: all checks passed.\n")