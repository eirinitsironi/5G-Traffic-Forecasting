"""
Task 5 - Evaluation, Visualization, and Comparative Analysis
============================================================
Loads the harmonized outputs from:
- univariate_results/results.csv, predictions.npz, ablation_study.csv (+ optional *_h5.*)
- multivariate_results/results.csv, predictions.npz (+ optional *_h5.*)

Produces (inside task5_results/):
1. master_comparison.csv        : Unified fair comparison (H=1: Baseline + Uni + Multi)
2. computational_cost.csv       : Total Params, Train Time, Inference Time for UL+DL together
3. fig1_metrics_comparison.png  : Grouped bar charts (RMSE, MAE, sMAPE, WAPE) for UL & DL
4. fig2_uni_vs_multi_full.png   : Overlay Actual vs Best Uni vs Uni-LSTM vs Multi-LSTM vs PatchTST-CM
5. fig2_uni_vs_multi_zoom.png   : Zoomed overlay (first 200 test minutes)
6. fig3_ablation_study.png      : Raw vs Centered 1st-Order Diff vs Fourier Deseasonalization
7. fig4_error_analysis.png      : Empirical CDF & boxplots across ALL models
8. fig5_accuracy_vs_latency.png : Inference time vs WAPE with hardware-safe label placement
9. fig6_horizon_comparison.png  : H=1 vs H=5 WAPE & per-step RMSE degradation (if H=5 available)
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from metrics_utils import metrics_per_step, near_zero_summary

UNI_DIR = "univariate_results"
MULTI_DIR = "multivariate_results"
OUT_DIR = "task5_results"
COLS = ["UL_bitrate", "DL_bitrate"]
UNIT = "kbps"  # Confirmed from dataset scale (UL ~1-15 Mbps, DL ~100-800 Mbps in kbps)


def load_all():
    df_uni = pd.read_csv(f"{UNI_DIR}/results.csv")
    df_multi = pd.read_csv(f"{MULTI_DIR}/results.csv")
    ablation_path = (
        f"{UNI_DIR}/ablation_study.csv"
        if os.path.exists(f"{UNI_DIR}/ablation_study.csv")
        else f"{UNI_DIR}/ablation_differencing.csv"
    )
    df_ablation = pd.read_csv(ablation_path)

    uni_npz = np.load(f"{UNI_DIR}/predictions.npz")
    multi_npz = np.load(f"{MULTI_DIR}/predictions.npz")

    for col in COLS:
        assert np.allclose(uni_npz[f"truth__{col}"], multi_npz[f"truth__{col}"], rtol=1e-5), (
            f"Ground truth mismatch between Task 3 and Task 4 for {col}!"
        )
    print("Alignment check PASSED: Task 3 and Task 4 evaluate on identical ground-truth test series.")

    print("\n--- Test-Set Near-Zero Diagnostic (Explains MAPE Behavior) ---")
    for col in COLS:
        s = near_zero_summary(multi_npz[f"truth__{col}"])
        print(f"  {col}: median={s['median']:.1f} {UNIT}, min={s['min_val']:.2f} {UNIT}, "
              f"samples < 1% median ({s['threshold']:.1f} {UNIT}): "
              f"{s['n_near_zero']} ({s['pct_near_zero']:.2f}%)")
    return df_uni, df_multi, df_ablation, uni_npz, multi_npz


def build_tables(df_uni, df_multi, n_test):
    df_all = pd.concat([df_multi, df_uni], ignore_index=True)
    df_all["Label"] = df_all.apply(
        lambda r: r["Model"] if r["Paradigm"] == "Baseline"
        else f"{'Uni' if r['Paradigm'] == 'Univariate' else 'Multi'}-{r['Model']}",
        axis=1,
    )

    imp_rmse, imp_mae = [], []
    naive_map = df_all[df_all["Model"] == "Naive"].set_index("Series")
    for _, r in df_all.iterrows():
        n = naive_map.loc[r["Series"]]
        imp_rmse.append((n["RMSE"] - r["RMSE"]) / n["RMSE"] * 100.0)
        imp_mae.append((n["MAE"] - r["MAE"]) / n["MAE"] * 100.0)
    df_all["RMSE_vs_Naive(%)"] = imp_rmse
    df_all["MAE_vs_Naive(%)"] = imp_mae

    order_cols = [
        "Paradigm", "Model", "Label", "Series",
        "RMSE", "RMSE_vs_Naive(%)", "MAE", "MAE_vs_Naive(%)",
        "MAPE(%)", "sMAPE(%)", "WAPE(%)",
        "Params", "Train_Time_s", "Infer_Time_s",
    ]
    df_all = df_all[order_cols]
    df_all.to_csv(f"{OUT_DIR}/master_comparison.csv", index=False)

    cost_rows = []
    for mod in df_uni["Model"].unique():
        sub = df_uni[df_uni["Model"] == mod]
        tot_inf = float(sub["Infer_Time_s"].sum())
        cost_rows.append({
            "Paradigm": "Univariate (2 models)",
            "Model": f"Uni-{mod}",
            "Total_Params": int(sub["Params"].sum()),
            "Total_Train_Time_s": float(sub["Train_Time_s"].sum()),
            "Total_Infer_Time_s": tot_inf,
            "Infer_ms_per_window": tot_inf / n_test * 1000.0,
            "Mean_WAPE(%)": float(sub["WAPE(%)"].mean()),
            "UL_WAPE(%)": float(sub[sub["Series"] == "UL_bitrate"]["WAPE(%)"].iloc[0]),
            "DL_WAPE(%)": float(sub[sub["Series"] == "DL_bitrate"]["WAPE(%)"].iloc[0]),
        })
    for mod in df_multi[df_multi["Paradigm"] == "Multivariate"]["Model"].unique():
        sub = df_multi[df_multi["Model"] == mod]
        first = sub.iloc[0]
        tot_inf = float(first["Infer_Time_s"])
        cost_rows.append({
            "Paradigm": "Multivariate (1 model)",
            "Model": f"Multi-{mod}",
            "Total_Params": int(first["Params"]),
            "Total_Train_Time_s": float(first["Train_Time_s"]),
            "Total_Infer_Time_s": tot_inf,
            "Infer_ms_per_window": tot_inf / n_test * 1000.0,
            "Mean_WAPE(%)": float(sub["WAPE(%)"].mean()),
            "UL_WAPE(%)": float(sub[sub["Series"] == "UL_bitrate"]["WAPE(%)"].iloc[0]),
            "DL_WAPE(%)": float(sub[sub["Series"] == "DL_bitrate"]["WAPE(%)"].iloc[0]),
        })
    df_cost = pd.DataFrame(cost_rows)
    df_cost.to_csv(f"{OUT_DIR}/computational_cost.csv", index=False)

    naive_mean_wape = float(naive_map["WAPE(%)"].mean())
    return df_all, df_cost, naive_mean_wape


def plot_metrics_bars(df_all):
    metrics_to_plot = ["RMSE", "MAE", "sMAPE(%)", "WAPE(%)"]
    palette = {"Baseline": "#7f7f7f", "Univariate": "#1f77b4", "Multivariate": "#d62728"}
    label_order = [
        "Naive",
        "Uni-LSTM", "Uni-GRU", "Uni-1D-CNN",
        "Multi-LSTM", "Multi-PatchTST", "Multi-PatchTST-CM",
    ]
    label_order = [l for l in label_order if l in set(df_all["Label"])]

    fig, axes = plt.subplots(2, 4, figsize=(18, 9.0))
    for row_i, series in enumerate(COLS):
        sub = df_all[df_all["Series"] == series].set_index("Label").reindex(label_order)
        colors = [palette[p] for p in sub["Paradigm"]]
        for col_j, met in enumerate(metrics_to_plot):
            ax = axes[row_i, col_j]
            vals = sub[met].values
            bars = ax.bar(range(len(sub)), vals, color=colors, edgecolor="black", alpha=0.88)
            ax.set_xticks(range(len(sub)))
            ax.set_xticklabels(sub.index, rotation=38, ha="right", fontsize=8.5)
            ax.set_title(f"{series} - {met}", fontsize=10, fontweight="bold")
            ax.set_ylim(0, float(np.max(vals)) * 1.14)
            ax.grid(axis="y", alpha=0.3)

            best_idx = int(np.argmin(vals))
            bars[best_idx].set_linewidth(2.0)
            ax.annotate("*", xy=(best_idx, vals[best_idx]), xytext=(0, 3),
                        textcoords="offset points", ha="center", va="bottom",
                        fontsize=14, fontweight="bold", color="black")

    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=c, edgecolor="black") for c in palette.values()]
    fig.suptitle("Task 5 - Fair Comparative Evaluation (H=1: Baseline vs Univariate vs Multivariate, * = Best)",
                 fontsize=13, fontweight="bold", y=0.985)
    fig.legend(handles, palette.keys(), loc="upper center", bbox_to_anchor=(0.5, 0.945),
               ncol=3, frameon=False, fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(f"{OUT_DIR}/fig1_metrics_comparison.png", dpi=150)
    plt.close(fig)


def plot_uni_vs_multi_overlays(df_uni, uni_npz, multi_npz, n_test, zoom_limit=200):
    best_uni = {
        col: df_uni[df_uni["Series"] == col].sort_values("RMSE").iloc[0]["Model"]
        for col in COLS
    }
    for suffix, sl, title_ext in [
        ("full", slice(None), f"Full Test Set ({n_test} mins)"),
        ("zoom", slice(0, zoom_limit), f"Zoom: First {min(zoom_limit, n_test)} Test Minutes"),
    ]:
        fig, axes = plt.subplots(2, 1, figsize=(14, 7.5), sharex=True)
        for j, col in enumerate(COLS):
            truth = multi_npz[f"truth__{col}"][sl]
            t = np.arange(len(truth))
            axes[j].plot(t, truth, color="black", lw=1.3 if suffix == "zoom" else 1.0,
                         alpha=0.85, label="Actual")

            b_name = best_uni[col]
            series_list = [
                (f"Uni-{b_name} (Best Uni)", uni_npz[f"pred__{b_name}__{col}"], "#2ca02c", "-", 1.05),
            ]
            if b_name != "LSTM":
                series_list.append(("Uni-LSTM", uni_npz[f"pred__LSTM__{col}"], "#1f77b4", "--", 0.95))
            series_list.extend([
                ("Multi-LSTM",        multi_npz[f"pred__LSTM__{col}"],        "#9467bd", ":", 1.10),
                ("Multi-PatchTST-CM", multi_npz[f"pred__PatchTST-CM__{col}"], "#d62728", "-", 1.05),
            ])
            for name, arr, color, ls, lw in series_list:
                axes[j].plot(t, arr[sl], color=color, ls=ls, lw=lw, alpha=0.85, label=name)
            axes[j].set_ylabel(f"{col} ({UNIT})")
            axes[j].legend(ncol=len(series_list) + 1, fontsize=8.5, loc="upper right")
            axes[j].grid(True, alpha=0.3)

        axes[-1].set_xlabel("Test minute")
        fig.suptitle(f"Univariate vs Multivariate Predictions - {title_ext}", fontsize=13, fontweight="bold")
        fig.tight_layout()
        fig.savefig(f"{OUT_DIR}/fig2_uni_vs_multi_{suffix}.png", dpi=150)
        plt.close(fig)


def plot_ablation_study(df_ablation):
    """Compare Raw vs Centered 1st-Order Diff vs Fourier Deseasonalization."""
    models = ["LSTM", "GRU", "1D-CNN"]
    paradigms = [
        p for p in ["Univariate", "Univariate (Diff)", "Univariate (Fourier)"]
        if p in set(df_ablation["Paradigm"])
    ]
    pretty = {
        "Univariate": "Raw target",
        "Univariate (Diff)": "Centered 1st-Order Diff",
        "Univariate (Fourier)": "Fourier Deseasonalized",
    }
    colors = {
        "Univariate": "#1f77b4",
        "Univariate (Diff)": "#ff7f0e",
        "Univariate (Fourier)": "#2ca02c",
    }

    x = np.arange(len(models))
    n_p = len(paradigms)
    w = 0.78 / n_p

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.0))
    for r, series in enumerate(COLS):
        sub = df_ablation[df_ablation["Series"] == series]
        for c, met in enumerate(["RMSE", "MAE"]):
            ax = axes[r, c]
            ymax = 0.0
            for idx, p in enumerate(paradigms):
                vals = sub[sub["Paradigm"] == p].set_index("Model").reindex(models)[met].values
                ymax = max(ymax, float(np.nanmax(vals)))
                shift = (idx - (n_p - 1) / 2.0) * w
                ax.bar(x + shift, vals, width=w, label=pretty[p],
                       color=colors[p], edgecolor="black", alpha=0.9)
            ax.set_xticks(x)
            ax.set_xticklabels(models)
            ax.set_ylim(0, ymax * 1.12)
            ax.set_title(f"{series} - {met}", fontweight="bold")
            ax.grid(axis="y", alpha=0.3)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle("Task 3 Ablation Study: Raw vs Differencing vs Fourier Deseasonalization",
                 fontsize=13, fontweight="bold", y=0.985)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.94),
               ncol=n_p, frameon=False, fontsize=10.5)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(f"{OUT_DIR}/fig3_ablation_study.png", dpi=150)
    plt.close(fig)


def plot_error_analysis(df_uni, df_multi, uni_npz, multi_npz):
    """Dynamic error CDF & boxplot across ALL evaluated models (no hardcoding)."""
    style_map = {
        "Naive":             ("#7f7f7f", ":"),
        "Uni-LSTM":          ("#1f77b4", "--"),
        "Uni-GRU":           ("#17becf", "-."),
        "Uni-1D-CNN":        ("#2ca02c", "-"),
        "Multi-LSTM":        ("#9467bd", "--"),
        "Multi-PatchTST":    ("#ff7f0e", "-."),
        "Multi-PatchTST-CM": ("#d62728", "-"),
    }

    candidates = [("Naive", lambda c: multi_npz[f"pred__Naive__{c}"])]
    for mod in df_uni["Model"].unique():
        candidates.append((f"Uni-{mod}", lambda c, m=mod: uni_npz[f"pred__{m}__{c}"]))
    for mod in df_multi[df_multi["Paradigm"] == "Multivariate"]["Model"].unique():
        candidates.append((f"Multi-{mod}", lambda c, m=mod: multi_npz[f"pred__{m}__{c}"]))

    fig, axes = plt.subplots(2, 2, figsize=(15, 8.5))
    for r, col in enumerate(COLS):
        truth = multi_npz[f"truth__{col}"]
        abs_errs, names, p98_vals = [], [], []
        ax_cdf = axes[r, 0]

        for name, getter in candidates:
            ae = np.abs(truth - getter(col))
            abs_errs.append(ae)
            names.append(name)
            p98_vals.append(np.percentile(ae, 98))
            s = np.sort(ae)
            cdf = np.arange(1, len(s) + 1) / len(s)
            color, ls = style_map.get(name, ("black", "-"))
            ax_cdf.plot(s, cdf, label=name, color=color, ls=ls, lw=1.4)

        ax_cdf.set_xlim(0, max(p98_vals))
        ax_cdf.set_title(f"{col} - Empirical CDF of |Error| (up to P98)", fontweight="bold")
        ax_cdf.set_xlabel(f"Absolute Error ({UNIT})")
        ax_cdf.set_ylabel("Cumulative Probability")
        ax_cdf.legend(fontsize=8, ncol=2)
        ax_cdf.grid(True, alpha=0.3)

        ax_box = axes[r, 1]
        ax_box.boxplot(abs_errs, showfliers=False, patch_artist=True,
                       boxprops=dict(facecolor="#dbe9f6", color="black"),
                       medianprops=dict(color="red", lw=1.6))
        ax_box.set_xticks(range(1, len(names) + 1))
        ax_box.set_xticklabels(names, rotation=28, ha="right", fontsize=8.5)
        ax_box.set_title(f"{col} - |Error| Distribution (Median & IQR, outliers hidden)", fontweight="bold")
        ax_box.set_ylabel(f"Absolute Error ({UNIT})")
        ax_box.grid(axis="y", alpha=0.3)

    fig.suptitle("Error Distribution Analysis across All Models (Task 5)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/fig4_error_analysis.png", dpi=150)
    plt.close(fig)


def plot_accuracy_vs_latency(df_cost, naive_mean_wape, n_test):
    """Accuracy vs inference latency with hardware-independent repulsive label placement."""
    fig, ax = plt.subplots(figsize=(9.6, 6.0))
    colors = {"Univariate (2 models)": "#1f77b4", "Multivariate (1 model)": "#d62728"}
    markers = {"Univariate (2 models)": "o", "Multivariate (1 model)": "s"}

    ax.axhline(naive_mean_wape, color="#7f7f7f", ls="--", lw=1.3, zorder=1)

    xs = df_cost["Total_Infer_Time_s"].values * 1000.0
    ys = df_cost["Mean_WAPE(%)"].values
    sizes = np.maximum(80.0, df_cost["Total_Params"].values / 400.0)

    for i, row in df_cost.iterrows():
        p = row["Paradigm"]
        ax.scatter(xs[i], ys[i], s=sizes[i], color=colors[p], marker=markers[p],
                   alpha=0.82, edgecolors="black", linewidths=1.0, zorder=3)

    # Repulsive placement in normalized space so labels stay clean on both CPU & GPU
    x_span = max(float(np.max(xs) - np.min(xs)), 1e-3)
    y_span = max(float(max(np.max(ys), naive_mean_wape) - np.min(ys)), 1e-3)
    lx = (xs - np.min(xs)) / x_span
    ly = (ys - np.min(ys)) / y_span

    tx = np.where(lx > 0.78, lx - 0.20, lx + 0.05)
    ty = ly + 0.04
    for _ in range(60):
        # 1. Repel labels from each other
        for i in range(len(tx)):
            for j in range(i + 1, len(tx)):
                dx, dy = tx[i] - tx[j], ty[i] - ty[j]
                if abs(dx) < 0.22 and abs(dy) < 0.12:
                    push = 0.02 if dy >= 0 else -0.02
                    ty[i] += push
                    ty[j] -= push
        # 2. Repel each label from other models' markers
        for i in range(len(tx)):
            for j in range(len(lx)):
                if i == j:
                    continue
                cx, cy = tx[i] + 0.09, ty[i] + 0.04
                dx, dy = cx - lx[j], cy - ly[j]
                if abs(dx) < 0.13 and abs(dy) < 0.08:
                    ty[i] += 0.02 if dy >= 0 else -0.02
                    if dx >= -0.05:
                        tx[i] += 0.02

    for i, row in df_cost.iterrows():
        ax.annotate(
            f"{row['Model']}\n({row['Total_Params'] / 1000:.1f}k params)",
            xy=(xs[i], ys[i]),
            xytext=(np.min(xs) + tx[i] * x_span, np.min(ys) + ty[i] * y_span),
            fontsize=8.5,
            arrowprops=dict(arrowstyle="-", color="gray", lw=0.7, shrinkA=0, shrinkB=6),
        )

    ax.margins(x=0.18, y=0.18)
    handles = [
        plt.Line2D([0], [0], marker=markers[k], color="w", label=k,
                   markerfacecolor=colors[k], markeredgecolor="black", markersize=9)
        for k in colors
    ]
    handles.append(
        plt.Line2D([0], [0], color="#7f7f7f", ls="--", lw=1.3,
                   label=f"Naive Baseline ({naive_mean_wape:.2f}%)")
    )
    ax.legend(handles=handles, loc="upper right")
    ax.set_xlabel(f"Total Inference Time for Full Test Set ({n_test} windows, UL+DL) [ms]")
    ax.set_ylabel("Average WAPE across UL & DL (%) - Lower is Better")
    ax.set_title("Accuracy vs Inference Latency & Parameter Count (Bubble Size = Params)", fontweight="bold")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/fig5_accuracy_vs_latency.png", dpi=150)
    plt.close(fig)


def plot_horizon_comparison(horizon: int = 5):
    """Compare H=1 vs H=horizon overall WAPE and per-step RMSE degradation."""
    u_csv, m_csv = f"{UNI_DIR}/results_h{horizon}.csv", f"{MULTI_DIR}/results_h{horizon}.csv"
    u_npz, m_npz = f"{UNI_DIR}/predictions_h{horizon}.npz", f"{MULTI_DIR}/predictions_h{horizon}.npz"
    if not (os.path.exists(u_csv) and os.path.exists(m_csv)):
        return

    df_h1 = pd.read_csv(f"{OUT_DIR}/master_comparison.csv")
    df_uh = pd.read_csv(u_csv)
    df_mh = pd.read_csv(m_csv)
    df_hh = pd.concat([df_mh, df_uh], ignore_index=True)
    df_hh["Label"] = df_hh.apply(
        lambda r: r["Model"] if r["Paradigm"] == "Baseline"
        else f"{'Uni' if r['Paradigm'] == 'Univariate' else 'Multi'}-{r['Model']}",
        axis=1,
    )

    comp = pd.merge(
        df_h1[["Label", "Series", "RMSE", "WAPE(%)"]],
        df_hh[["Label", "Series", "RMSE", "WAPE(%)"]],
        on=["Label", "Series"], suffixes=("_H1", f"_H{horizon}"),
    )
    comp.to_csv(f"{OUT_DIR}/horizon_comparison_h{horizon}.csv", index=False)

    uni_p = np.load(u_npz)
    multi_p = np.load(m_npz)
    key_models = [
        ("Naive",             lambda c: multi_p[f"pred__Naive__{c}"],       "#7f7f7f", ":"),
        ("Uni-LSTM",          lambda c: uni_p[f"pred__LSTM__{c}"],          "#1f77b4", "--"),
        ("Uni-GRU",           lambda c: uni_p[f"pred__GRU__{c}"],           "#17becf", "-."),
        ("Uni-1D-CNN",        lambda c: uni_p[f"pred__1D-CNN__{c}"],        "#2ca02c", "-"),
        ("Multi-LSTM",        lambda c: multi_p[f"pred__LSTM__{c}"],        "#9467bd", "--"),
        ("Multi-PatchTST",    lambda c: multi_p[f"pred__PatchTST__{c}"],    "#ff7f0e", "-."),
        ("Multi-PatchTST-CM", lambda c: multi_p[f"pred__PatchTST-CM__{c}"], "#d62728", "-"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(15, 8.2))
    labels = [l for l in ["Naive", "Uni-LSTM", "Uni-GRU", "Uni-1D-CNN",
                          "Multi-LSTM", "Multi-PatchTST", "Multi-PatchTST-CM"]
              if l in set(comp["Label"])]
    x = np.arange(len(labels))
    w = 0.36

    for r, col in enumerate(COLS):
        sub = comp[comp["Series"] == col].set_index("Label").reindex(labels)
        ax_bar = axes[r, 0]
        ax_bar.bar(x - w / 2, sub["WAPE(%)_H1"], width=w, label="H = 1 min", color="#1f77b4", edgecolor="black")
        ax_bar.bar(x + w / 2, sub[f"WAPE(%)_H{horizon}"], width=w, label=f"H = {horizon} mins", color="#d62728", edgecolor="black")
        ax_bar.set_xticks(x)
        ax_bar.set_xticklabels(labels, rotation=32, ha="right", fontsize=8.5)
        ax_bar.set_ylabel("WAPE (%)")
        ax_bar.set_title(f"{col} - WAPE: H=1 vs H={horizon}", fontweight="bold")
        ax_bar.legend(fontsize=8.5)
        ax_bar.grid(axis="y", alpha=0.3)

        ax_step = axes[r, 1]
        truth = multi_p[f"truth__{col}"]
        for name, getter, color, ls in key_models:
            per_step = metrics_per_step(truth, getter(col))
            steps = [d["Step"] for d in per_step]
            rmses = [d["RMSE"] for d in per_step]
            ax_step.plot(steps, rmses, marker="o", label=name, color=color, ls=ls, lw=1.5)
        ax_step.set_xticks(range(1, horizon + 1))
        ax_step.set_xlabel("Forecast step h (minutes ahead)")
        ax_step.set_ylabel(f"RMSE ({UNIT})")
        ax_step.set_title(f"{col} - Per-Step RMSE Degradation (H={horizon})", fontweight="bold")
        ax_step.legend(fontsize=8, ncol=2)
        ax_step.grid(True, alpha=0.3)

    fig.suptitle(f"Multi-Step Horizon Analysis: Short-Term (H=1) vs Proactive Window (H={horizon} min)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/fig6_horizon_comparison.png", dpi=150)
    plt.close(fig)
    print(f"Multi-step horizon comparison (H={horizon}) saved.")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df_uni, df_multi, df_ablation, uni_npz, multi_npz = load_all()
    n_test = len(multi_npz[f"truth__{COLS[0]}"])
    df_all, df_cost, naive_mean_wape = build_tables(df_uni, df_multi, n_test)

    print("\n=== TASK 5 MASTER COMPARISON TABLE (H=1) ===")
    for col in COLS:
        print(f"\n--- {col} (sorted by RMSE) ---")
        sub = df_all[df_all["Series"] == col].sort_values("RMSE")
        print(sub[["Label", "RMSE", "RMSE_vs_Naive(%)", "MAE", "MAE_vs_Naive(%)",
                   "MAPE(%)", "sMAPE(%)", "WAPE(%)"]].round(2).to_string(index=False))

    print("\n=== TOTAL COMPUTATIONAL COST (UL + DL TOGETHER, H=1) ===")
    print(df_cost.round(4).to_string(index=False))

    plot_metrics_bars(df_all)
    plot_uni_vs_multi_overlays(df_uni, uni_npz, multi_npz, n_test)
    plot_ablation_study(df_ablation)
    plot_error_analysis(df_uni, df_multi, uni_npz, multi_npz)
    plot_accuracy_vs_latency(df_cost, naive_mean_wape, n_test)
    plot_horizon_comparison(horizon=5)
    print(f"\nAll Task 5 tables and figures saved in: {OUT_DIR}/")


if __name__ == "__main__":
    main()