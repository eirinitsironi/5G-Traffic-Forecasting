"""
Task 4 - Multivariate forecasting (UL + DL together)
====================================================
Models:
  - Naive            : repeats the last observed value (baseline)
  - LSTM (multi)     : input (L, 2) -> output (H, 2)
  - PatchTST         : channel-independent patch Transformer (Nie et al., 2023)
  - PatchTST-CM      : channel-mixing variant - patches of BOTH series are tokens in the
                       same attention sequence (+ channel embedding), so the model can
                       attend across UL/DL and exploit their correlation.
"""
import os
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from preprocessing import preprocess, inverse, COLS, LOOKBACK, HORIZON, URL

SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS = 60
BATCH = 64
LR = 1e-3
PATIENCE = 8
VAL_RATIO = 0.10      # last 10% of train windows (chronological) -> early stopping


def set_seed(s=SEED):
    np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


# ------------------------------------ Models ------------------------------------
class LSTMForecaster(nn.Module):
    def __init__(self, n_feat=2, horizon=1, hidden=64, layers=2, dropout=0.2):
        super().__init__()
        self.h, self.f = horizon, n_feat
        self.lstm = nn.LSTM(n_feat, hidden, layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Linear(hidden, horizon * n_feat)

    def forward(self, x):                       # x: (B, L, F)
        out, _ = self.lstm(x)
        return self.head(out[:, -1]).view(-1, self.h, self.f)


class PatchTST(nn.Module):
    """channel_mix=False : original PatchTST (shared weights, channels independent)
       channel_mix=True  : all patches of all channels form one token sequence"""
    def __init__(self, n_feat=2, lookback=LOOKBACK, horizon=1, patch_len=12, stride=6,
                 d_model=64, n_heads=4, n_layers=2, d_ff=128, dropout=0.2,
                 channel_mix=False):
        super().__init__()
        self.f, self.h, self.mix = n_feat, horizon, channel_mix
        self.patch_len, self.stride = patch_len, stride
        self.n_patches = (lookback - patch_len) // stride + 1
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
        # head: flattened representation of all tokens -> horizon*F outputs (mix)
        #       or of one channel's tokens -> horizon (independent)
        if channel_mix:
            self.head = nn.Linear(n_feat * self.n_patches * d_model, horizon * n_feat)
        else:
            self.head = nn.Linear(self.n_patches * d_model, horizon)

    def forward(self, x):                                    # x: (B, L, F)
        B = x.size(0)
        x = x.permute(0, 2, 1)                               # (B, F, L)
        x = x.unfold(-1, self.patch_len, self.stride)        # (B, F, n_patches, P)
        z = self.embed(x) + self.pos.unsqueeze(1)            # (B, F, n_patches, d)
        if self.mix:
            z = z + self.chan
            z = z.reshape(B, self.f * self.n_patches, -1)    # one sequence, all channels
            z = self.encoder(self.drop(z))
            return self.head(z.reshape(B, -1)).view(B, self.h, self.f)
        z = z.reshape(B * self.f, self.n_patches, -1)        # channels as batch
        z = self.encoder(self.drop(z))
        out = self.head(z.reshape(B * self.f, -1))           # (B*F, H)
        return out.view(B, self.f, self.h).permute(0, 2, 1)  # (B, H, F)


# ------------------------------------ Training ------------------------------------
def train_model(model, Xtr, ytr, name):
    model.to(DEVICE)
    n_val = int(len(Xtr) * VAL_RATIO)
    Xa, ya, Xv, yv = Xtr[:-n_val], ytr[:-n_val], Xtr[-n_val:], ytr[-n_val:]
    dl = DataLoader(TensorDataset(torch.from_numpy(Xa), torch.from_numpy(ya)),
                    batch_size=BATCH, shuffle=True)    # shuffling WINDOWS is fine
    Xv_t, yv_t = torch.from_numpy(Xv).to(DEVICE), torch.from_numpy(yv).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    loss_fn = nn.MSELoss()
    best, best_state, bad = np.inf, None, 0
    hist = []
    t0 = time.time()
    for ep in range(1, EPOCHS + 1):
        model.train(); tl = 0
        for xb, yb in dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); tl += loss.item() * len(xb)
        model.eval()
        with torch.no_grad():
            vl = loss_fn(model(Xv_t), yv_t).item()
        sched.step(vl); hist.append((tl / len(Xa), vl))
        if vl < best - 1e-7:
            best, bad = vl, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best_state)
    print(f"[{name}] {ep} epochs, best val MSE={best:.5f}, "
          f"params={sum(p.numel() for p in model.parameters()):,}, {time.time()-t0:.0f}s")
    return model, hist


@torch.no_grad()
def predict(model, X):
    model.eval()
    out = [model(torch.from_numpy(X[i:i + 512]).to(DEVICE)).cpu().numpy()
           for i in range(0, len(X), 512)]
    return np.concatenate(out)


# ------------------------------------ Metrics ------------------------------------
METRICS = ["RMSE", "MAE", "MAPE(%)", "sMAPE(%)", "WAPE(%)"]

def metrics(y_true, y_pred, eps=1e-8):
    """y arrays in ORIGINAL scale, shape (N,)."""
    err = y_true - y_pred
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    m = np.abs(y_true) > eps                           # MAPE undefined for y=0
    mape = float(np.mean(np.abs(err[m] / y_true[m])) * 100) if m.any() else np.nan
    smape = float(np.mean(2 * np.abs(err) / (np.abs(y_true) + np.abs(y_pred) + eps)) * 100)
    wape = float(np.sum(np.abs(err)) / (np.sum(np.abs(y_true)) + eps) * 100)
    return {"RMSE": rmse, "MAE": mae, "MAPE(%)": mape, "sMAPE(%)": smape, "WAPE(%)": wape}


def evaluate(name, pred_scaled, yte, scaler):
    """Uses step 1 of the horizon for the main table; inverse-transforms to original scale."""
    p = inverse(scaler, pred_scaled[:, 0, :])
    t = inverse(scaler, yte[:, 0, :])
    rows = {}
    for j, c in enumerate(COLS):
        rows[c] = metrics(t[:, j], p[:, j])
    return rows, p, t


# ------------------------------------ Main ------------------------------------
def main(path=URL):
    set_seed()
    data = preprocess(path, LOOKBACK, HORIZON)
    d, scaler = data["multi"], data["scaler_joint"]
    Xtr, ytr, Xte, yte = d["Xtr"], d["ytr"], d["Xte"], d["yte"]

    print("\nRunning Task 4: Multivariate Forecasting...")
    print(f"Device: {DEVICE}")

    results, preds, histories = {}, {}, {}

    out_dir = "multivariate_results"
    os.makedirs(out_dir, exist_ok=True)

    # Naive baseline: last value of the window
    naive = Xte[:, -1:, :].repeat(HORIZON, axis=1)
    results["Naive"], preds["Naive"], truth = evaluate("Naive", naive, yte, scaler)

    models = {
        "LSTM":        LSTMForecaster(2, HORIZON),
        "PatchTST":    PatchTST(2, LOOKBACK, HORIZON, channel_mix=False),
        "PatchTST-CM": PatchTST(2, LOOKBACK, HORIZON, channel_mix=True),
    }
    for name, m in models.items():
        set_seed()
        m, histories[name] = train_model(m, Xtr, ytr, name)
        results[name], preds[name], _ = evaluate(name, predict(m, Xte), yte, scaler)

    # ---- table ----
    rows = [(mod, c, *r[c].values()) for mod, r in results.items() for c in COLS]
    df = pd.DataFrame(rows, columns=["Model", "Series", "RMSE", "MAE", "MAPE(%)", "sMAPE(%)", "WAPE(%)"])
    print("\n=== Multivariate results (test set, original scale) ===")
    print(df.round(3).to_string(index=False))
    df.to_csv(f"{out_dir}/results.csv", index=False)

    # ---- plots ----
    t = np.arange(len(truth))
    fig, ax = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
    for j, c in enumerate(COLS):
        ax[j].plot(t, truth[:, j], "k", lw=1.0, label="actual")
        for name in models:
            ax[j].plot(t, preds[name][:, j], lw=0.8, alpha=0.85, label=name)
        ax[j].set_ylabel(c); ax[j].legend(ncol=4, fontsize=8)
    ax[-1].set_xlabel("test minute")
    fig.suptitle("Multivariate forecasting - predictions vs actual (test set)")
    fig.tight_layout(); fig.savefig(f"{out_dir}/predictions.png", dpi=130)

    zs = slice(0, min(200, len(truth)))                  # zoomed view
    fig, ax = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
    for j, c in enumerate(COLS):
        ax[j].plot(t[zs], truth[zs, j], "k", lw=1.2, label="actual")
        for name in models:
            ax[j].plot(t[zs], preds[name][zs, j], lw=1, label=name)
        ax[j].set_ylabel(c); ax[j].legend(ncol=4, fontsize=8)
    fig.suptitle("Zoom: first 200 test minutes")
    fig.tight_layout(); fig.savefig(f"{out_dir}/predictions_zoom.png", dpi=130)

    fig, ax = plt.subplots(figsize=(7, 4))
    for name, h in histories.items():
        ax.plot([v for _, v in h], label=f"{name} val")
    ax.set_xlabel("epoch"); ax.set_ylabel("val MSE (scaled)"); ax.legend()
    fig.tight_layout(); fig.savefig(f"{out_dir}/val_curves.png", dpi=130)

    # correlation between UL and DL (supports the multivariate motivation)
    corr = data["train"][COLS].corr().iloc[0, 1]
    print(f"\nPearson corr(UL, DL) on train = {corr:.3f}\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else URL)