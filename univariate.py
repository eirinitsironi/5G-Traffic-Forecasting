"""
Task 3 - Univariate forecasting (UL and DL trained separately)
==============================================================
Harmonized with Task 4 (multivariate_forecasting.py) for fair Task 5 comparison:
- Same framework (PyTorch), seed, purge-gap chronological validation split (10%),
  optimizer (AdamW), LR scheduler (ReduceLROnPlateau), gradient clipping,
  batch size (64), epochs (60), patience (8), and shared metrics (metrics_utils).
- Compact 3-layer strided 1D-CNN (~21.8k params/model) alongside LSTM & GRU.

Diagnostics & Experiments:
0. Periodicity diagnostic (ACF & FFT power spectrum on train set only).
1. Main run (Raw target, H=1) -> directly comparable with Task 4 raw models.
2. Ablation study (H=1):
   - Centered 1st-order differencing (local detrending: X - x_{t-1}, y - x_{t-1})
   - Fourier harmonic deseasonalization + restoration (fitted strictly on train)
3. Multi-step horizon evaluation (H=5 mins) for proactive 5G resource planning.
"""
import os
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from preprocessing import preprocess, make_windows, COLS, LOOKBACK, URL
from metrics_utils import (
    metrics, clip_non_negative, inverse_3d, split_train_val,
    count_params, predict_and_time,
)

SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS = 60
BATCH = 64
LR = 1e-3
PATIENCE = 8
VAL_RATIO = 0.10
HORIZONS = [1, 5]     # Primary 1-step (1 min) + Multi-step (5 mins)
FOURIER_K = 3         # Top-K dominant train harmonics for deseasonalization ablation


def set_seed(s: int = SEED):
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


# ------------------------- Periodicity Diagnostic (ACF & FFT) -------------------------
def compute_acf(x: np.ndarray, max_lag: int = 120) -> np.ndarray:
    """Sample autocorrelation up to max_lag (pure NumPy)."""
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean()
    denom = np.dot(x, x)
    if denom == 0.0:
        return np.zeros(max_lag + 1)
    acf = np.empty(max_lag + 1)
    acf[0] = 1.0
    for k in range(1, max_lag + 1):
        acf[k] = np.dot(x[:-k], x[k:]) / denom
    return acf


def check_periodicity(train_df: pd.DataFrame, out_dir: str, max_lag: int = 120):
    """Inspect ACF & FFT power spectrum on the train set to evaluate seasonality."""
    n = len(train_df)
    max_lag = min(max_lag, n - 2)
    conf = 1.96 / np.sqrt(n)  # 95% white-noise confidence band
    fig, axes = plt.subplots(2, 2, figsize=(13, 6.5))

    print(f"\n--- Periodicity Check (Train length = {n} mins = {n / 60:.2f} hours) ---")
    for r, col in enumerate(COLS):
        sig = train_df[col].values.astype(np.float64)
        acf = compute_acf(sig, max_lag=max_lag)

        lags = np.arange(max_lag + 1)
        ax_acf = axes[r, 0]
        ax_acf.stem(lags, acf, basefmt=" ")
        ax_acf.axhline(conf, color="r", ls="--", lw=0.9, label="95% CI")
        ax_acf.axhline(-conf, color="r", ls="--", lw=0.9)
        ax_acf.set_title(f"{col} - Autocorrelation (ACF, lags 0-{max_lag} min)")
        ax_acf.set_xlabel("Lag (minutes)")
        ax_acf.set_ylabel("ACF")
        ax_acf.grid(True, alpha=0.3)
        if r == 0:
            ax_acf.legend()

        freqs = np.fft.rfftfreq(n, d=1.0)
        power = (np.abs(np.fft.rfft(sig - sig.mean())) ** 2) / n
        dom_idx = int(np.argmax(power[1:])) + 1
        dom_period = 1.0 / freqs[dom_idx]
        snr_ratio = float(power[dom_idx] / (np.median(power[1:]) + 1e-12))

        ax_fft = axes[r, 1]
        ax_fft.plot(freqs[1:], power[1:], lw=0.9, color="tab:purple")
        ax_fft.axvline(
            freqs[dom_idx], color="r", ls="--", lw=0.9,
            label=f"Peak period ~ {dom_period:.1f} min (Peak/Med={snr_ratio:.1f}x)",
        )
        ax_fft.set_title(f"{col} - FFT Power Spectrum")
        ax_fft.set_xlabel("Frequency (cycles / minute)")
        ax_fft.set_ylabel("Power")
        ax_fft.legend(fontsize=8.5)
        ax_fft.grid(True, alpha=0.3)

        lag60 = acf[60] if max_lag >= 60 else np.nan
        print(f"  {col}: ACF(lag=1)={acf[1]:.3f}, ACF(lag=5)={acf[5]:.3f}, "
              f"ACF(lag=60)={lag60:.3f}, dominant FFT period={dom_period:.1f} min "
              f"(Peak/Median power={snr_ratio:.1f}x)")

    fig.suptitle(f"Stationarity & Periodicity Diagnostic on Train Set ({n / 60:.2f}h)",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{out_dir}/periodicity_check.png", dpi=140)
    plt.close(fig)


# ------------------------- Fourier Deseasonalization (Train-Only Fit) -------------------------
def fit_fourier_seasonal(train_vals: np.ndarray, test_vals: np.ndarray, k_harmonics: int = FOURIER_K):
    """Fit top-K dominant Fourier harmonics strictly on train (OLS) and extrapolate
    deterministically to test timestamps (zero data leakage)."""
    y_tr = np.asarray(train_vals, dtype=np.float64)
    n_tr, n_te = len(y_tr), len(test_vals)
    t_tr = np.arange(n_tr, dtype=np.float64)
    t_te = np.arange(n_tr, n_tr + n_te, dtype=np.float64)

    freqs = np.fft.rfftfreq(n_tr, d=1.0)
    power = np.abs(np.fft.rfft(y_tr - y_tr.mean())) ** 2
    top_idx = np.argsort(power[1:])[-k_harmonics:][::-1] + 1
    top_freqs = freqs[top_idx]

    def design(t):
        cols = [np.ones_like(t)]
        for f in top_freqs:
            ang = 2.0 * np.pi * f * t
            cols.append(np.cos(ang))
            cols.append(np.sin(ang))
        return np.column_stack(cols)

    phi_tr = design(t_tr)
    phi_te = design(t_te)
    beta, _, _, _ = np.linalg.lstsq(phi_tr, y_tr, rcond=None)
    return phi_tr @ beta, phi_te @ beta, [1.0 / f for f in top_freqs]


# ------------------------------------ Models ------------------------------------
class LSTMForecaster(nn.Module):
    """Identical architecture to Task 4 LSTMForecaster, with n_feat=1."""
    def __init__(self, n_feat=1, horizon=1, hidden=64, layers=2, dropout=0.2):
        super().__init__()
        self.h, self.f = horizon, n_feat
        self.lstm = nn.LSTM(n_feat, hidden, layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Linear(hidden, horizon * n_feat)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1]).view(-1, self.h, self.f)


class GRUForecaster(nn.Module):
    def __init__(self, n_feat=1, horizon=1, hidden=64, layers=2, dropout=0.2):
        super().__init__()
        self.h, self.f = horizon, n_feat
        self.gru = nn.GRU(n_feat, hidden, layers, batch_first=True,
                          dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Linear(hidden, horizon * n_feat)

    def forward(self, x):
        out, _ = self.gru(x)
        return self.head(out[:, -1]).view(-1, self.h, self.f)


class CNN1DForecaster(nn.Module):
    """Compact 3-layer strided 1D-CNN (~21.8k params for L=60, H=1) preserving
    temporal ordering and recency without over-parameterizing a single dense layer."""
    def __init__(self, n_feat=1, lookback=LOOKBACK, horizon=1,
                 channels=32, kernel_size=3, dropout=0.2):
        super().__init__()
        self.h, self.f = horizon, n_feat
        pad = kernel_size // 2
        self.conv = nn.Sequential(
            nn.Conv1d(n_feat, channels, kernel_size=kernel_size, padding=pad),
            nn.ReLU(),
            nn.Conv1d(channels, channels, kernel_size=kernel_size, stride=2, padding=pad),
            nn.ReLU(),
            nn.Conv1d(channels, channels, kernel_size=kernel_size, stride=2, padding=pad),
            nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            flat_dim = self.conv(torch.zeros(1, n_feat, lookback)).shape[1]
        self.head = nn.Sequential(
            nn.Linear(flat_dim, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, horizon * n_feat),
        )

    def forward(self, x):
        z = self.conv(x.permute(0, 2, 1))
        return self.head(z).view(-1, self.h, self.f)


def build_models(lookback: int, horizon: int):
    return {
        "LSTM":   LSTMForecaster(n_feat=1, horizon=horizon),
        "GRU":    GRUForecaster(n_feat=1, horizon=horizon),
        "1D-CNN": CNN1DForecaster(n_feat=1, lookback=lookback, horizon=horizon),
    }


# ------------------------------------ Training ------------------------------------
def train_model(model, Xtr, ytr, name, horizon: int):
    model.to(DEVICE)
    Xa, ya, Xv, yv = split_train_val(Xtr, ytr, VAL_RATIO, horizon=horizon)
    dl = DataLoader(TensorDataset(torch.from_numpy(Xa), torch.from_numpy(ya)),
                    batch_size=BATCH, shuffle=True)
    Xv_t, yv_t = torch.from_numpy(Xv).to(DEVICE), torch.from_numpy(yv).to(DEVICE)

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    loss_fn = nn.MSELoss()

    best, best_state, bad = np.inf, None, 0
    hist = []
    t0 = time.perf_counter()

    for ep in range(1, EPOCHS + 1):
        model.train()
        tl = 0.0
        for xb, yb in dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tl += loss.item() * len(xb)

        model.eval()
        with torch.no_grad():
            vl = loss_fn(model(Xv_t), yv_t).item()
        sched.step(vl)
        hist.append((tl / len(Xa), vl))

        if vl < best - 1e-7:
            best, bad = vl, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break

    train_time = time.perf_counter() - t0
    model.load_state_dict(best_state)
    print(f"[{name}] {ep} epochs, best val MSE={best:.5f}, "
          f"params={count_params(model):,}, train={train_time:.2f}s")
    return model, hist, float(train_time)


# ------------------------------------ Experiment runner ------------------------------------
def run_suite(data, mode: str = "raw", horizon: int = 1):
    """
    mode in {"raw", "diff", "fourier"}:
      - "raw"     : direct forecasting on [0, 1] Min-Max series
      - "diff"    : centered 1st-order differencing (X - x_{t-1}, y - x_{t-1})
      - "fourier" : train-fitted Fourier harmonic deseasonalization + restoration
    Supports arbitrary horizon >= 1.
    """
    mode_map = {
        "raw":     ("Raw", "Univariate"),
        "diff":    ("Diff", "Univariate (Diff)"),
        "fourier": ("Fourier", "Univariate (Fourier)"),
    }
    tag, paradigm = mode_map[mode]
    rows, preds_out, truth_out, histories = [], {}, {}, {}

    for col in COLS:
        d = data[f"uni_{col}"]
        scaler = data["scalers"][col]
        Xtr, ytr, Xte, yte = d["Xtr"], d["ytr"], d["Xte"], d["yte"]
        lookback = Xtr.shape[1]
        assert ytr.shape[1] == horizon

        y_true_real = inverse_3d(scaler, yte)[:, :, 0]  # (N_te, H)
        truth_out[col] = y_true_real[:, 0] if horizon == 1 else y_true_real
        preds_out[col] = {}
        histories[col] = {}

        if mode == "raw":
            Xtr_in, ytr_target, Xte_in = Xtr, ytr, Xte
            scaler_used = scaler
            seas_yte = None
        elif mode == "diff":
            last_tr = Xtr[:, -1:, :]
            last_te = Xte[:, -1:, :]
            Xtr_in = Xtr - last_tr
            ytr_target = ytr - last_tr
            Xte_in = Xte - last_te
            scaler_used = scaler
            seas_yte = None
        elif mode == "fourier":
            tr_vals = data["train"][col].values.astype(np.float64)
            te_vals = data["test"][col].values.astype(np.float64)
            seas_tr, seas_te, periods = fit_fourier_seasonal(tr_vals, te_vals, FOURIER_K)
            res_tr = (tr_vals - seas_tr).reshape(-1, 1)
            res_te = (te_vals - seas_te).reshape(-1, 1)
            scaler_used = MinMaxScaler((0, 1)).fit(res_tr)
            res_tr_s = scaler_used.transform(res_tr)
            res_te_s = scaler_used.transform(res_te)
            Xtr_in, ytr_target = make_windows(res_tr_s, lookback, horizon)
            Xte_in, _ = make_windows(res_te_s, lookback, horizon, context=res_tr_s)
            seas_yte = np.stack([seas_te[i:i + horizon] for i in range(len(Xte_in))], axis=0)
            p_str = ", ".join(f"{p:.1f}m" for p in periods)
            print(f"  [Fourier {col}] Top-{FOURIER_K} train periods removed: [{p_str}]")
        else:
            raise ValueError(f"Unknown mode: {mode}")

        print(f"\n--- [{tag} | H={horizon}] Series: {col} ---")
        for name, model in build_models(lookback, horizon).items():
            set_seed()
            model, hist, train_time = train_model(
                model, Xtr_in, ytr_target, f"{name}-{col}-{tag}-H{horizon}", horizon=horizon
            )
            pred_raw, infer_time = predict_and_time(model, Xte_in, DEVICE)

            if mode == "diff":
                pred_scaled = pred_raw + Xte[:, -1:, :]
                pred_real = inverse_3d(scaler_used, pred_scaled)[:, :, 0]
            elif mode == "fourier":
                pred_res_real = inverse_3d(scaler_used, pred_raw)[:, :, 0]
                pred_real = pred_res_real + seas_yte
            else:
                pred_real = inverse_3d(scaler_used, pred_raw)[:, :, 0]

            y_pred_real = clip_non_negative(pred_real)
            m = metrics(y_true_real, y_pred_real)
            preds_out[col][name] = y_pred_real[:, 0] if horizon == 1 else y_pred_real
            histories[col][name] = hist

            rows.append({
                "Horizon": horizon,
                "Paradigm": paradigm,
                "Model": name,
                "Series": col,
                **m,
                "Params": count_params(model),
                "Train_Time_s": train_time,
                "Infer_Time_s": infer_time,
            })

    return pd.DataFrame(rows), preds_out, truth_out, histories


# ------------------------------------ Plots & IO ------------------------------------
def plot_comparative_results(y_true, preds_dict, title, filename, zoom_limit=200):
    colors = {"LSTM": "tab:orange", "GRU": "tab:blue", "1D-CNN": "tab:green"}
    for suffix, sl, ext in [
        ("", slice(None), ""),
        ("_zoom", slice(0, zoom_limit), f" (Zoom: First {zoom_limit} mins)"),
    ]:
        plt.figure(figsize=(14, 5.5))
        plt.plot(y_true[sl], label="Actual", linewidth=1.2, color="black", alpha=0.85)
        for model_name, y_pred in preds_dict.items():
            plt.plot(y_pred[sl], label=model_name, linewidth=0.95, alpha=0.82,
                     color=colors.get(model_name, "tab:red"))
        plt.title(f"{title}{ext}")
        plt.xlabel("Test minute")
        plt.ylabel("Bitrate (kbps)")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(filename.replace(".png", f"{suffix}.png"), dpi=130)
        plt.close()


def plot_val_curves(histories, filename):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for j, col in enumerate(COLS):
        for name, h in histories[col].items():
            ax[j].plot([v for _, v in h], label=f"{name} val")
        ax[j].set_title(f"Univariate Val MSE - {col}")
        ax[j].set_xlabel("epoch")
        ax[j].set_ylabel("val MSE (scaled)")
        ax[j].legend()
        ax[j].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(filename, dpi=130)
    plt.close()


def save_npz(path, truth_out, preds_out):
    payload = {}
    for col in COLS:
        payload[f"truth__{col}"] = truth_out[col]
        for model_name, arr in preds_out[col].items():
            payload[f"pred__{model_name}__{col}"] = arr
    np.savez_compressed(path, **payload)


# ------------------------------------ Main ------------------------------------
def main(path: str = URL):
    set_seed()
    out_dir = "univariate_results"
    os.makedirs(out_dir, exist_ok=True)
    print(f"\nRunning Task 3: Univariate Forecasting (Device: {DEVICE})")

    # 1. Primary horizon H=1
    data_h1 = preprocess(path, LOOKBACK, horizon=1, verbose=False)
    check_periodicity(data_h1["train"], out_dir)

    df_raw, preds_raw, truth, hist_raw = run_suite(data_h1, mode="raw", horizon=1)
    print("\n=== Univariate Results - Main (Raw, H=1, original scale) ===")
    print(df_raw.round(3).to_string(index=False))
    df_raw.to_csv(f"{out_dir}/results.csv", index=False)
    save_npz(f"{out_dir}/predictions.npz", truth, preds_raw)

    for col in COLS:
        plot_comparative_results(
            truth[col], preds_raw[col],
            f"Univariate Forecasting (Raw, H=1) - {col}",
            f"{out_dir}/plot_compare_{col}.png",
        )
    plot_val_curves(hist_raw, f"{out_dir}/val_curves.png")

    # 2. Task 3 Ablations (H=1): Centered 1st-Order Diff + Fourier Deseasonalization
    df_diff, preds_diff, _, _ = run_suite(data_h1, mode="diff", horizon=1)
    df_four, preds_four, _, _ = run_suite(data_h1, mode="fourier", horizon=1)
    df_ablation = pd.concat([df_raw, df_diff, df_four], ignore_index=True)
    print("\n=== Task 3 Ablation: Raw vs Centered Diff vs Fourier Deseasonalization ===")
    print(df_ablation[["Paradigm", "Model", "Series", "RMSE", "MAE", "sMAPE(%)", "WAPE(%)"]]
          .round(3).to_string(index=False))
    df_ablation.to_csv(f"{out_dir}/ablation_study.csv", index=False)
    save_npz(f"{out_dir}/predictions_diff.npz", truth, preds_diff)
    save_npz(f"{out_dir}/predictions_fourier.npz", truth, preds_four)

    # 3. Multi-step horizon experiments (e.g., H=5)
    for h in HORIZONS:
        if h == 1:
            continue
        data_h = preprocess(path, LOOKBACK, horizon=h, verbose=False)
        df_h, preds_h, truth_h, _ = run_suite(data_h, mode="raw", horizon=h)
        print(f"\n=== Univariate Results (Raw, H={h}, overall across {h} steps) ===")
        print(df_h.round(3).to_string(index=False))
        df_h.to_csv(f"{out_dir}/results_h{h}.csv", index=False)
        save_npz(f"{out_dir}/predictions_h{h}.npz", truth_h, preds_h)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else URL)