# plot_result.py
# Step 5/Plot: Read CSV outputs from results/ and save figures into figures/
# Input : results/*.csv
# Output: figures/*.png

import os
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "results")
FIG_DIR = os.path.join(BASE_DIR, "figures")
FS = 173.61

EEG_CHANNELS = [
    "Fp1", "AF3", "F3", "F7", "FC5", "FC1", "C3", "T7",
    "CP5", "CP1", "P3", "P7", "PO3", "O1", "Oz", "Pz",
    "Fp2", "AF4", "Fz", "F4", "F8", "FC6", "FC2", "Cz",
    "C4", "T8", "CP6", "CP2", "P4", "P8", "PO4", "O2",
]


def _safe_path(filename: str) -> str:
    return os.path.join(OUT_DIR, filename)


def _fig_path(filename: str) -> str:
    return os.path.join(FIG_DIR, filename)


def plot_raw_signal():
    path = _safe_path("eeg_raw.csv")
    if not os.path.isfile(path):
        return

    raw = pd.read_csv(path)
    ch_cols = [c for c in EEG_CHANNELS if c in raw.columns]
    if not ch_cols:
        return

    n_samples = len(raw)
    t = np.arange(n_samples) / FS
    sample_chs = ch_cols[: min(5, len(ch_cols))]

    fig, axes = plt.subplots(len(sample_chs), 1, figsize=(12, 2.2 * len(sample_chs)), sharex=True)
    if len(sample_chs) == 1:
        axes = [axes]

    for idx, ch in enumerate(sample_chs):
        axes[idx].plot(t, pd.to_numeric(raw[ch], errors="coerce").to_numpy(), linewidth=0.6)
        axes[idx].set_title(f"Channel: {ch}", fontsize=10)
        axes[idx].set_ylabel("Amplitude")

    axes[-1].set_xlabel("Time (s)")
    plt.suptitle("Raw EEG Signals (Sample Channels)")
    plt.tight_layout()
    plt.savefig(_fig_path("1_raw_signal.png"), dpi=150)
    plt.close()


def plot_feature_boxplot():
    path = _safe_path("eeg_features.csv")
    if not os.path.isfile(path):
        return

    feat = pd.read_csv(path)
    candidates = ["std", "line_length", "zero_cross", "log_delta", "log_alpha", "log_beta"]
    cols = [c for c in candidates if c in feat.columns]
    if not cols:
        return

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes_flat = axes.flatten()

    for i in range(6):
        ax = axes_flat[i]
        if i < len(cols):
            col = cols[i]
            vals = pd.to_numeric(feat[col], errors="coerce").dropna().to_numpy()
            if len(vals) > 0:
                ax.boxplot([vals], tick_labels=[col])
            ax.set_title(f"Distribution: {col}")
            ax.set_ylabel("Value")
        else:
            ax.axis("off")

    plt.suptitle("Feature Distribution Across 32 EEG Channels")
    plt.tight_layout()
    plt.savefig(_fig_path("2_feature_boxplot.png"), dpi=150)
    plt.close()


def plot_elbow():
    path = _safe_path("elbow_result.csv")
    if not os.path.isfile(path):
        return

    elbow = pd.read_csv(path)
    if elbow.empty or "k" not in elbow.columns:
        return

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(elbow["k"], elbow["inertia"], "o-", color="tab:blue", label="Inertia (WCSS)")
    ax1.set_xlabel("Number of clusters (k)")
    ax1.set_ylabel("Inertia (WCSS)", color="tab:blue")

    if "silhouette" in elbow.columns and not elbow["silhouette"].isna().all():
        ax2 = ax1.twinx()
        ax2.plot(elbow["k"], elbow["silhouette"], "s--", color="tab:red", label="Silhouette")
        ax2.set_ylabel("Silhouette score", color="tab:red")

    plt.title("Elbow Method and Silhouette Score")
    fig.tight_layout()
    plt.savefig(_fig_path("3_elbow.png"), dpi=150)
    plt.close()


def plot_cluster_pca():
    path = _safe_path("cluster_result.csv")
    if not os.path.isfile(path):
        return

    res = pd.read_csv(path)
    if not {"pc1", "pc2"}.issubset(res.columns):
        return

    if "cluster_k5" in res.columns:
        fig, ax = plt.subplots(figsize=(8, 6))
        for c in sorted(res["cluster_k5"].dropna().unique()):
            sub = res[res["cluster_k5"] == c]
            ax.scatter(sub["pc1"], sub["pc2"], s=28, label=f"Cluster {c}")
            if "channel" in sub.columns:
                for _, r in sub.iterrows():
                    ax.annotate(str(r["channel"]), (r["pc1"], r["pc2"]), fontsize=7, alpha=0.8)
        ax.set_title("K-Means PCA Projection (k=5)")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(_fig_path("4_cluster_pca_k5.png"), dpi=150)
        plt.close()

    if "cluster_k2" in res.columns:
        fig, ax = plt.subplots(figsize=(8, 6))
        for c in sorted(res["cluster_k2"].dropna().unique()):
            sub = res[res["cluster_k2"] == c]
            ax.scatter(sub["pc1"], sub["pc2"], s=28, label=f"Cluster {c}")
            if "channel" in sub.columns:
                for _, r in sub.iterrows():
                    ax.annotate(str(r["channel"]), (r["pc1"], r["pc2"]), fontsize=7, alpha=0.8)
        ax.set_title("K-Means PCA Projection (k=2)")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(_fig_path("5_cluster_pca_k2.png"), dpi=150)
        plt.close()


def plot_crosstab(file_name: str, title: str, out_name: str):
    path = _safe_path(file_name)
    if not os.path.isfile(path):
        return

    ct = pd.read_csv(path, index_col=0)
    if ct.empty:
        return

    vals = ct.apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy()
    max_val = float(np.max(vals)) if vals.size > 0 else 1.0

    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(vals, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(ct.columns)))
    ax.set_xticklabels([f"C{c}" for c in ct.columns], fontsize=8)
    ax.set_yticks(range(len(ct.index)))
    ax.set_yticklabels([str(i) for i in ct.index], fontsize=7)

    if ct.shape[0] <= 40 and ct.shape[1] <= 15:
        for i in range(vals.shape[0]):
            for j in range(vals.shape[1]):
                v = vals[i, j]
                txt_color = "white" if (max_val > 0 and v > max_val / 2) else "black"
                ax.text(j, i, f"{int(v)}" if float(v).is_integer() else f"{v:.2f}",
                        ha="center", va="center", color=txt_color, fontsize=7)

    ax.set_xlabel("Cluster")
    ax.set_ylabel(str(ct.index.name or "Category"))
    ax.set_title(title)
    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(_fig_path(out_name), dpi=150)
    plt.close()


def plot_evaluation():
    path = _safe_path("evaluation.csv")
    if not os.path.isfile(path):
        return

    ev = pd.read_csv(path)
    if ev.empty:
        return

    candidate_metrics = ["silhouette", "ARI", "NMI", "purity"]
    metrics = [m for m in candidate_metrics if m in ev.columns and not ev[m].isna().all()]
    if not metrics:
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    n_models = len(ev)
    width = 0.75 / max(1, n_models)
    x = np.arange(len(metrics))

    for i in range(n_models):
        values = pd.to_numeric(ev.loc[i, metrics], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        pos = x + i * width
        label_name = str(ev.loc[i, "model"]) if "model" in ev.columns else f"Model {i}"
        bars = ax.bar(pos, values, width=width, label=label_name)
        for b, v in zip(bars, values):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)

    ax.set_xticks(x + width * (n_models - 1) / 2)
    ax.set_xticklabels(metrics)
    ax.set_ylabel("Score")
    ax.set_title("Clustering Evaluation Metrics")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(_fig_path("8_evaluation.png"), dpi=150)
    plt.close()


def plot_tuning_scaler_k():
    path = _safe_path("tuning_best_per_k.csv")
    if not os.path.isfile(path):
        return

    best = pd.read_csv(path)
    if best.empty or "k" not in best.columns or "scaler" not in best.columns:
        return

    candidate_metrics = ["silhouette", "ARI_5class", "purity_seizure"]
    metrics = [m for m in candidate_metrics if m in best.columns and not best[m].isna().all()]
    if not metrics:
        return

    fig, axes = plt.subplots(1, len(metrics), figsize=(5.5 * len(metrics), 4.5))
    if len(metrics) == 1:
        axes = [axes]

    for i, m in enumerate(metrics):
        for scaler_name in ["standard", "minmax", "robust"]:
            sub = best[best["scaler"] == scaler_name].sort_values("k")
            if not sub.empty:
                axes[i].plot(sub["k"], sub[m], "o-", label=scaler_name)
        axes[i].set_title(f"{m} by k")
        axes[i].set_xlabel("k")
        axes[i].set_xticks(sorted(best["k"].dropna().unique()))
        axes[i].legend()

    plt.suptitle("Tuning: Effect of Scaler and k")
    plt.tight_layout()
    plt.savefig(_fig_path("9_tuning_scaler_k.png"), dpi=150)
    plt.close()


def plot_tuning_params():
    path = _safe_path("tuning_result.csv")
    if not os.path.isfile(path):
        return

    t = pd.read_csv(path)
    if t.empty:
        return

    if "scaler" in t.columns:
        t = t[t["scaler"] == "standard"]
    if "k" in t.columns and not t["k"].empty:
        target_k = 5 if 5 in t["k"].values else t["k"].max()
        t = t[t["k"] == target_k]

    params = [p for p in ["init", "n_init", "max_iter", "algorithm"] if p in t.columns]
    if not params or not {"inertia", "silhouette"}.issubset(t.columns):
        return

    fig, axes = plt.subplots(2, len(params), figsize=(4.2 * len(params), 7))
    if len(params) == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    for i, p in enumerate(params):
        mean_score = t.groupby(p)[["inertia", "silhouette"]].mean(numeric_only=True)
        names = [str(v) for v in mean_score.index]

        axes[0, i].bar(names, mean_score["inertia"], color="tab:blue")
        axes[0, i].set_title(f"{p} -> inertia")

        axes[1, i].bar(names, mean_score["silhouette"], color="tab:red")
        axes[1, i].set_title(f"{p} -> silhouette")

    plt.suptitle("Tuning: Average Effect of Parameters")
    plt.tight_layout()
    plt.savefig(_fig_path("10_tuning_params.png"), dpi=150)
    plt.close()


def plot_tuning_stability():
    path = _safe_path("tuning_stability.csv")
    if not os.path.isfile(path):
        return

    st = pd.read_csv(path)
    if st.empty or "inertia" not in st.columns:
        return

    groups = []
    names = []
    for init_val in ["k-means++", "random"]:
        for n_init_val in [1, 10, 20]:
            sub = st[(st["init"] == init_val) & (st["n_init"] == n_init_val)]
            if not sub.empty:
                groups.append(pd.to_numeric(sub["inertia"], errors="coerce").dropna().to_numpy())
                names.append(f"{init_val}\nn_init={n_init_val}")

    if not groups:
        return

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.boxplot(groups, tick_labels=names)
    ax.set_title("Tuning Stability: Inertia Over Random Seeds")
    ax.set_ylabel("Inertia")
    plt.tight_layout()
    plt.savefig(_fig_path("11_tuning_stability.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)

    plot_raw_signal()
    plot_feature_boxplot()
    plot_elbow()
    plot_cluster_pca()
    plot_crosstab("crosstab_k5.csv", "Distribution vs Cluster (k=5)", "6_crosstab_k5.png")
    plot_crosstab("crosstab_k2.csv", "Distribution vs Cluster (k=2)", "7_crosstab_k2.png")
    plot_evaluation()

    if os.path.isfile(_safe_path("tuning_result.csv")):
        plot_tuning_scaler_k()
        plot_tuning_params()
        plot_tuning_stability()
        plot_crosstab("crosstab_tuned.csv", "Distribution vs Tuned Cluster", "12_crosstab_tuned.png")

    print("Saved figures ->", FIG_DIR)