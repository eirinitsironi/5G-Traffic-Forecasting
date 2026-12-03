"""
Common evaluation metrics, multi-step helpers, purge-gap train/val split,
non-negativity clipping, and timing helpers shared across Tasks 3, 4, and 5.
"""
import time
import numpy as np
import torch

METRICS = ["RMSE", "MAE", "MAPE(%)", "sMAPE(%)", "WAPE(%)"]


def clip_non_negative(y: np.ndarray) -> np.ndarray:
    """Bitrate cannot be physically negative."""
    return np.clip(np.asarray(y, dtype=np.float64), 0.0, None)


def inverse_3d(scaler, arr_3d: np.ndarray) -> np.ndarray:
    """Inverse-transform a 3D array of shape (N, H, F) back to original scale."""
    arr_3d = np.asarray(arr_3d, dtype=np.float64)
    n, h, f = arr_3d.shape
    return scaler.inverse_transform(arr_3d.reshape(-1, f)).reshape(n, h, f)


def split_train_val(Xtr: np.ndarray, ytr: np.ndarray, val_ratio: float, horizon: int = 1):
    """Chronological train/validation split with a purge gap of (horizon - 1) windows
    so that multi-step targets in train never overlap with targets in validation."""
    n_val = max(1, int(len(Xtr) * val_ratio))
    gap = max(0, int(horizon) - 1)
    cut_tr = len(Xtr) - n_val - gap
    assert cut_tr > 0, "Insufficient training windows for requested val_ratio and horizon."
    return Xtr[:cut_tr], ytr[:cut_tr], Xtr[-n_val:], ytr[-n_val:]


def metrics(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-8) -> dict:
    """Compute forecasting metrics on ORIGINAL scale arrays of shape (N,) or (N, H)."""
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    err = y_true - y_pred

    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    mask = np.abs(y_true) > eps  # MAPE undefined for y_true == 0
    mape = float(np.mean(np.abs(err[mask] / y_true[mask])) * 100.0) if mask.any() else np.nan
    smape = float(np.mean(2.0 * np.abs(err) / (np.abs(y_true) + np.abs(y_pred) + eps)) * 100.0)
    wape = float(np.sum(np.abs(err)) / (np.sum(np.abs(y_true)) + eps) * 100.0)

    return {
        "RMSE": rmse,
        "MAE": mae,
        "MAPE(%)": mape,
        "sMAPE(%)": smape,
        "WAPE(%)": wape,
    }


def metrics_per_step(y_true_nh: np.ndarray, y_pred_nh: np.ndarray) -> list[dict]:
    """Compute per-step metrics for multi-step predictions of shape (N, H)."""
    y_true_nh = np.asarray(y_true_nh, dtype=np.float64)
    y_pred_nh = np.asarray(y_pred_nh, dtype=np.float64)
    if y_true_nh.ndim == 1:
        y_true_nh = y_true_nh[:, None]
        y_pred_nh = y_pred_nh[:, None]
    out = []
    for h in range(y_true_nh.shape[1]):
        m = metrics(y_true_nh[:, h], y_pred_nh[:, h])
        m["Step"] = h + 1
        out.append(m)
    return out


def near_zero_summary(y_true: np.ndarray, rel_thresh: float = 0.01) -> dict:
    """Summarize near-zero samples (< rel_thresh * median) that inflate MAPE."""
    y = np.asarray(y_true, dtype=np.float64).ravel()
    med = float(np.median(y))
    thresh = rel_thresh * med
    n_low = int(np.sum(y < thresh))
    return {
        "median": med,
        "threshold": thresh,
        "n_near_zero": n_low,
        "pct_near_zero": 100.0 * n_low / max(1, len(y)),
        "min_val": float(np.min(y)),
    }


def count_params(model: torch.nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


@torch.no_grad()
def predict_and_time(
    model: torch.nn.Module,
    X: np.ndarray,
    device: str,
    batch_size: int = 512,
    repeats: int = 20,
):
    """Run batched inference and return (predictions_numpy, median_infer_time_seconds).
    Uses a warm-up pass and takes the median across `repeats` runs to suppress OS/CPU jitter."""
    repeats = max(1, int(repeats))
    is_cuda = device.startswith("cuda") and torch.cuda.is_available()
    model.eval()

    _ = model(torch.from_numpy(X[:min(32, len(X))]).to(device))
    if is_cuda:
        torch.cuda.synchronize()

    times = []
    out = None
    for _ in range(repeats):
        if is_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = [
            model(torch.from_numpy(X[i:i + batch_size]).to(device)).cpu().numpy()
            for i in range(0, len(X), batch_size)
        ]
        if is_cuda:
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)

    return np.concatenate(out, axis=0), float(np.median(times))