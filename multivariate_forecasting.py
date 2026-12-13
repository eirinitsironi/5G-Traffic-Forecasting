"""
Task 4 - Multivariate forecasting (UL + DL together)
====================================================
Models:
- Naive            : persistence baseline (repeats last observed value across H steps)
- Ridge            : linear L2 regression baseline
- LSTM (multi)     : input (L, 2) -> output (H, 2)
- PatchTST         : channel-independent patch Transformer + RevIN (Nie et al., 2023)
- PatchTST-CM      : channel-mixing patch Transformer + RevIN + learnable channel embedding

Methodology & Diagnostics:
- End-replication padding in PatchTST variants for arbitrary LOOKBACK values
- Multi-step horizon evaluation (HORIZONS = [1, 5]) with purge-gap train/val split
- Lagged UL-DL cross-correlation diagnostic (CCF, lags -5..+5) on train set
"""
import os
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.linear_model import Ridge
from preprocessing import preprocess, COLS, LOOKBACK, URL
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


def set_seed(s: int = SEED):
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


# ------------------------- Cross-Correlation Diagnostic -------------------------
def compute_cross_correlation(train_df: pd.DataFrame, max_lag: int = 5):
    """Pearson cross-correlation between UL(t) and DL(t + lag) on the train set."""
    u = train_df[COLS[0]].values.astype(np.float64)
    d = train_df[COLS[1]].values.astype(np.float64)
    u = (u - u.mean()) / (u.std() + 1e-12)
    d = (d - d.mean()) / (d.std() + 1e-12)
    ccf = {}
    for lag in range(-max_lag, max_lag + 1):
        if lag == 0:
            ccf[lag] = float(np.mean(u * d))
        elif lag > 0:
            ccf[lag] = float(np.mean(u[:-lag] * d[lag:]))
        else:
            ccf[lag] = float(np.mean(u[-lag:] * d[:lag]))
    print("\n--- Cross-Correlation corr(UL_t, DL_{t+lag}) on Train ---")
    print("  " + ", ".join(f"lag={k:+d}: {v:.3f}" for k, v in ccf.items()))
    return ccf


# ------------------------------------ Models ------------------------------------
class RevIN(nn.Module):
    """Reversible Instance Normalization (Kim et al., 2022)."""
    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = True):
        super().__init__()
        self.eps = eps
        self.affine = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(1, 1, num_features))
            self.bias = nn.Parameter(torch.zeros(1, 1, num_features))

    def normalize(self, x: torch.Tensor):
        mean = x.mean(dim=1, keepdim=True).detach()
        var = x.var(dim=1, keepdim=True, unbiased=False).detach()
        stdev = torch.sqrt(var + self.eps)
        x_norm = (x - mean) / stdev
        if self.affine:
            x_norm = x_norm * self.weight + self.bias
        return x_norm, mean, stdev

    def denormalize(self, y: torch.Tensor, mean: torch.Tensor, stdev: torch.Tensor):
        if self.affine:
            y = (y - self.bias) / (self.weight + self.eps * self.eps)
        return y * stdev + mean


class LSTMForecaster(nn.Module):
    def __init__(self, n_feat=2, horizon=1, hidden=64, layers=2, dropout=0.2):
        super().__init__()
        self.h, self.f = horizon, n_feat
        self.lstm = nn.LSTM(n_feat, hidden, layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Linear(hidden, horizon * n_feat)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1]).view(-1, self.h, self.f)


class PatchTST(nn.Module):
    """channel_mix=False : original PatchTST (channel-independent) + RevIN
       channel_mix=True  : all patches of all channels form one attention sequence + RevIN
       Includes end-replication padding (Nie et al., 2023) so no trailing timesteps are dropped."""
    def __init__(self, n_feat=2, lookback=LOOKBACK, horizon=1, patch_len=12, stride=6,
                 d_model=64, n_heads=4, n_layers=2, d_ff=128, dropout=0.2,
                 channel_mix=False, use_revin=True):
        super().__init__()
        self.f, self.h, self.mix = n_feat, horizon, channel_mix
        self.use_revin = use_revin
        if use_revin:
            self.revin = RevIN(n_feat, affine=True)
        self.patch_len, self.stride = patch_len, stride

        rem = (lookback - patch_len) % stride
        self.pad_len = 0 if (lookback >= patch_len and rem == 0) else (
            (patch_len - lookback) if lookback < patch_len else (stride - rem)
        )
        padded_len = lookback + self.pad_len
        self.n_patches = (padded_len - patch_len) // stride + 1

        self.embed = nn.Linear(patch_len, d_model)
        self.pos = nn.Parameter(torch.zeros(1, self.n_patches, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)
        if channel_mix:
            self.chan = nn.Parameter(torch.zeros(1, n_feat, 1, d_model))
            nn.init.trunc_normal_(self.chan, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, d_ff, dropout,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.drop = nn.Dropout(dropout)
        if channel_mix:
            self.head = nn.Linear(n_feat * self.n_patches * d_model, horizon * n_feat)
        else:
            self.head = nn.Linear(self.n_patches * d_model, horizon)

    def forward(self, x):
        B = x.size(0)
        if self.use_revin:
            x, mean, stdev = self.revin.normalize(x)
        x = x.permute(0, 2, 1)                                   # (B, F, L)
        if self.pad_len > 0:
            x = F.pad(x, (0, self.pad_len), mode="replicate")
        x = x.unfold(-1, self.patch_len, self.stride)            # (B, F, n_patches, P)
        z = self.embed(x) + self.pos.unsqueeze(1)                # (B, F, n_patches, d)
        if self.mix:
            z = z + self.chan
            z = z.reshape(B, self.f * self.n_patches, -1)
            z = self.encoder(self.drop(z))
            out = self.head(z.reshape(B, -1)).view(B, self.h, self.f)
        else:
            z = z.reshape(B * self.f, self.n_patches, -1)
            z = self.encoder(self.drop(z))
            out = self.head(z.reshape(B * self.f, -1))
            out = out.view(B, self.f, self.h).permute(0, 2, 1)
        if self.use_revin:
            out = self.revin.denormalize(out, mean, stdev)
        return out


# ------------------------------------ Training & Evaluation ------------------------------------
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


def evaluate(pred_scaled, yte, scaler):
    """Evaluate across ALL horizon steps on original scale with non-negativity clipping."""
    p = clip_non_negative(inverse_3d(scaler, pred_scaled))   # (N, H, 2)
    t = inverse_3d(scaler, yte)                              # (N, H, 2)
    rows = {c: metrics(t[:, :, j], p[:, :, j]) for j, c in enumerate(COLS)}
    return rows, p, t


def save_npz(path, truth_nhf, preds_nhf, horizon: int):
    payload = {}
    for j, c in enumerate(COLS):
        payload[f"truth__{c}"] = truth_nhf[:, 0, j] if horizon == 1 else truth_nhf[:, :, j]
        for model_name, arr in preds_nhf.items():
            payload[f"pred__{model_name}__{c}"] = arr[:, 0, j] if horizon == 1 else arr[:, :, j]
    np.savez_compressed(path, **payload)


def run_horizon(path: str, horizon: int, out_dir: str):
    data = preprocess(path, LOOKBACK, horizon=horizon, verbose=False)
    if horizon == 1:
        compute_cross_correlation(data["train"], max_lag=5)

    d, scaler = data["multi"], data["scaler_joint"]
    Xtr, ytr, Xte, yte = d["Xtr"], d["ytr"], d["Xte"], d["yte"]

    results, preds, histories, meta = {}, {}, {}, {}

    # Naive persistence baseline: repeats last observed value across all H steps
    t0 = time.perf_counter()
    naive = np.repeat(Xte[:, -1:, :], horizon, axis=1)
    naive_infer = time.perf_counter() - t0
    results["Naive"], preds["Naive"], truth = evaluate(naive, yte, scaler)
    meta["Naive"] = ("Baseline", 0, 0.0, float(naive_infer))

    # Linear Regression baseline (Ridge) on flattened lookback windows
    Xtr_flat = Xtr.reshape(len(Xtr), -1)
    ytr_flat = ytr.reshape(len(ytr), -1)
    Xte_flat = Xte.reshape(len(Xte), -1)

    t0 = time.perf_counter()
    ridge = Ridge(alpha=1.0).fit(Xtr_flat, ytr_flat)
    ridge_train = time.perf_counter() - t0

    t0 = time.perf_counter()
    ridge_pred = ridge.predict(Xte_flat).reshape(-1, horizon, len(COLS))
    ridge_infer = time.perf_counter() - t0

    ridge_params = int(ridge.coef_.size + ridge.intercept_.size)
    results["Ridge"], preds["Ridge"], _ = evaluate(ridge_pred, yte, scaler)
    meta["Ridge"] = ("Baseline", ridge_params, float(ridge_train), float(ridge_infer))
    print(f"[Ridge-H{horizon}] closed-form OLS/L2, params={ridge_params:,}, train={ridge_train:.4f}s")

    models = {
        "LSTM":        LSTMForecaster(2, horizon),
        "PatchTST":    PatchTST(2, LOOKBACK, horizon, channel_mix=False, use_revin=True),
        "PatchTST-CM": PatchTST(2, LOOKBACK, horizon, channel_mix=True,  use_revin=True),
    }
    for name, m in models.items():
        set_seed()
        m, histories[name], train_time = train_model(m, Xtr, ytr, f"{name}-H{horizon}", horizon=horizon)
        pred_scaled, infer_time = predict_and_time(m, Xte, DEVICE)
        results[name], preds[name], _ = evaluate(pred_scaled, yte, scaler)
        meta[name] = ("Multivariate", count_params(m), train_time, infer_time)

    rows = []
    for mod, r in results.items():
        paradigm, params, tr_t, inf_t = meta[mod]
        for c in COLS:
            rows.append({
                "Horizon": horizon,
                "Paradigm": paradigm,
                "Model": mod,
                "Series": c,
                **r[c],
                "Params": params,
                "Train_Time_s": tr_t,
                "Infer_Time_s": inf_t,
            })

    df = pd.DataFrame(rows)
    print(f"\n=== Multivariate results (H={horizon}, test set, original scale) ===")
    print(df.round(3).to_string(index=False))
    suffix = "" if horizon == 1 else f"_h{horizon}"
    df.to_csv(f"{out_dir}/results{suffix}.csv", index=False)
    save_npz(f"{out_dir}/predictions{suffix}.npz", truth, preds, horizon=horizon)

    if horizon == 1:
        t_axis = np.arange(len(truth))
        for ext, sl, title in [
            ("", slice(None), "Multivariate forecasting (PatchTST w/ RevIN, H=1) - predictions vs actual"),
            ("_zoom", slice(0, min(200, len(truth))), "Zoom: first 200 test minutes (H=1)"),
        ]:
            fig, ax = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
            for j, c in enumerate(COLS):
                ax[j].plot(t_axis[sl], truth[sl, 0, j], "k", lw=1.1, label="actual")
                for name in models:
                    ax[j].plot(t_axis[sl], preds[name][sl, 0, j], lw=0.9, alpha=0.85, label=name)
                ax[j].set_ylabel(f"{c} (kbps)")
                ax[j].legend(ncol=4, fontsize=8)
                ax[j].grid(True, alpha=0.3)
            ax[-1].set_xlabel("test minute")
            fig.suptitle(title)
            fig.tight_layout()
            fig.savefig(f"{out_dir}/predictions{ext}.png", dpi=130)
            plt.close()

        fig, ax = plt.subplots(figsize=(7, 4))
        for name, h_curve in histories.items():
            ax.plot([v for _, v in h_curve], label=f"{name} val")
        ax.set_xlabel("epoch")
        ax.set_ylabel("val MSE (scaled)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(f"{out_dir}/val_curves.png", dpi=130)
        plt.close()


def main(path: str = URL):
    set_seed()
    out_dir = "multivariate_results"
    os.makedirs(out_dir, exist_ok=True)
    print(f"\nRunning Task 4: Multivariate Forecasting (Device: {DEVICE})")
    for h in HORIZONS:
        run_horizon(path, horizon=h, out_dir=out_dir)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else URL)