# tune_kmean.py
# Step 6: Fine-tune K-Means parameters on extracted 32-channel EEG features
#
# Experiment 1 - Grid search
#   n_clusters : 2, 3, 4, 5, 6 (adjusted automatically if n_samples is small)
#   init       : k-means++, random
#   n_init     : 1, 10, 20
#   max_iter   : 10, 100, 300
#   algorithm  : lloyd, elkan
#   scaler     : standard, minmax, robust
#
# Experiment 2 - Stability test
#   run across 10 random seeds to observe sensitivity to init and n_init
#
# Input : results/eeg_features.csv, results/cluster_result.csv
# Output: results/tuning_result.csv
#         results/tuning_best_per_k.csv
#         results/tuning_top10_ari.csv
#         results/tuning_stability.csv
#         results/cluster_result_tuned.csv
#         results/crosstab_tuned.csv

import os
import time
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

def purity_score(true_label, cluster) -> float:
    table = pd.crosstab(cluster, true_label)
    if table.empty or table.values.sum() == 0:
        return float("nan")
    return float(table.max(axis=1).sum() / table.values.sum())

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "results")
FEATURES_FILE = os.path.join(OUT_DIR, "eeg_features.csv")
CLUSTER_RESULT_FILE = os.path.join(OUT_DIR, "cluster_result.csv")

RANDOM_STATE = 42
K_LIST = [2, 3, 4, 5, 6]
INIT_LIST = ["k-means++", "random"]
N_INIT_LIST = [1, 10, 20]
MAX_ITER_LIST = [10, 100, 300]
ALGORITHM_LIST = ["lloyd", "elkan"]
SCALER_LIST = ["standard", "minmax", "robust"]
META_COLS = ["channel", "file", "label", "mean"]


def get_scaler(name: str):
    if name == "standard":
        return StandardScaler()
    if name == "minmax":
        return MinMaxScaler()
    return RobustScaler()


def load_clean_features(path: str = FEATURES_FILE):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"ไม่พบไฟล์ {path} กรุณารัน step 1.py และ step 2.py ก่อน")

    df = pd.read_csv(path)
    feature_cols = [c for c in df.columns if c not in META_COLS]
    if not feature_cols:
        raise ValueError("ไม่พบคอลัมน์ฟีเจอร์ตัวเลขสำหรับทำ tuning")

    clean_num = df[feature_cols].replace([np.inf, -np.inf], np.nan)
    clean_num = clean_num.fillna(clean_num.median(numeric_only=True)).fillna(0.0)
    df[feature_cols] = clean_num
    return df, feature_cols


def run_one(
    X: np.ndarray,
    k: int,
    init: str,
    n_init: int,
    max_iter: int,
    algorithm: str,
    seed: int,
    label_5: pd.Series | None = None,
    label_2: pd.Series | None = None,
):
    start = time.time()
    model = KMeans(
        n_clusters=k,
        init=init,
        n_init=n_init,
        max_iter=max_iter,
        algorithm=algorithm,
        random_state=seed,
    )
    cluster = model.fit_predict(X)
    used_time = time.time() - start

    n_clusters_found = len(np.unique(cluster))
    can_sil = (n_clusters_found >= 2) and (n_clusters_found < len(X))
    sil = float(silhouette_score(X, cluster)) if can_sil else np.nan

    row = {
        "inertia": float(model.inertia_),
        "n_iter": int(model.n_iter_),
        "time_sec": float(used_time),
        "silhouette": sil,
    }

    if label_5 is not None:
        row["ARI_5class"] = float(adjusted_rand_score(label_5, cluster))
        row["NMI_5class"] = float(normalized_mutual_info_score(label_5, cluster))
        row["purity_5class"] = purity_score(label_5, cluster)
    else:
        row["ARI_5class"] = np.nan
        row["NMI_5class"] = np.nan
        row["purity_5class"] = np.nan

    if label_2 is not None:
        row["ARI_seizure"] = float(adjusted_rand_score(label_2, cluster))
        row["purity_seizure"] = purity_score(label_2, cluster)
    else:
        row["ARI_seizure"] = np.nan
        row["purity_seizure"] = np.nan

    return row, cluster


if __name__ == "__main__":
    df, feature_cols = load_clean_features(FEATURES_FILE)
    n_samples = len(df)
    if n_samples < 3:
        raise ValueError(f"จำนวนแถวข้อมูล ({n_samples}) น้อยเกินไปสำหรับ K-Means tuning")

    valid_k_list = [k for k in K_LIST if 2 <= k < n_samples]
    if not valid_k_list:
        valid_k_list = [2]

    has_label = "label" in df.columns
    label_5 = df["label"] if has_label else None
    label_2 = df["label"].apply(lambda x: "seizure" if x == "E" else "non-seizure") if has_label else None

    # ปรับสเกลข้อมูลแยกตามแต่ละ scaler
    X_scaled = {}
    for s in SCALER_LIST:
        scaled_arr = get_scaler(s).fit_transform(df[feature_cols].to_numpy(dtype=np.float64))
        X_scaled[s] = np.nan_to_num(scaled_arr, nan=0.0, posinf=0.0, neginf=0.0)

    os.makedirs(OUT_DIR, exist_ok=True)

    # ---------- Experiment 1: Grid search ----------
    print("=== Experiment 1: Grid search ===")
    rows = []
    total = (
        len(SCALER_LIST)
        * len(valid_k_list)
        * len(INIT_LIST)
        * len(N_INIT_LIST)
        * len(MAX_ITER_LIST)
        * len(ALGORITHM_LIST)
    )
    count = 0
    for scaler_name in SCALER_LIST:
        for k in valid_k_list:
            for init in INIT_LIST:
                for n_init in N_INIT_LIST:
                    for max_iter in MAX_ITER_LIST:
                        for algorithm in ALGORITHM_LIST:
                            score, _ = run_one(
                                X_scaled[scaler_name],
                                k=k,
                                init=init,
                                n_init=n_init,
                                max_iter=max_iter,
                                algorithm=algorithm,
                                seed=RANDOM_STATE,
                                label_5=label_5,
                                label_2=label_2,
                            )
                            row = {
                                "scaler": scaler_name,
                                "k": k,
                                "init": init,
                                "n_init": n_init,
                                "max_iter": max_iter,
                                "algorithm": algorithm,
                            }
                            row.update(score)
                            rows.append(row)
                            count += 1
        print(f"scaler {scaler_name} done ({count}/{total})")

    tuning = pd.DataFrame(rows).round(4)
    tuning.to_csv(os.path.join(OUT_DIR, "tuning_result.csv"), index=False)

    sorted_tuning = tuning.sort_values(
        ["silhouette", "n_init", "max_iter"], ascending=[False, False, False], na_position="last"
    )
    best_per_k = sorted_tuning.drop_duplicates(["scaler", "k"]).sort_values(["scaler", "k"]).reset_index(drop=True)
    best_per_k.to_csv(os.path.join(OUT_DIR, "tuning_best_per_k.csv"), index=False)

    print("\nBest setting for each scaler and k (by silhouette):")
    show_cols = [
        "scaler", "k", "init", "n_init", "max_iter", "algorithm",
        "silhouette", "ARI_5class", "purity_5class", "ARI_seizure", "purity_seizure",
    ]
    print(best_per_k[show_cols].to_string(index=False))

    target_k = 5 if 5 in valid_k_list else valid_k_list[-1]
    k_sub = tuning[tuning["k"] == target_k]
    if has_label and not k_sub["ARI_5class"].isna().all():
        top_ari = k_sub.sort_values("ARI_5class", ascending=False, na_position="last").head(10)
    else:
        top_ari = k_sub.sort_values("silhouette", ascending=False, na_position="last").head(10)
    top_ari.to_csv(os.path.join(OUT_DIR, "tuning_top10_ari.csv"), index=False)

    # ---------- Experiment 2: Stability with 10 seeds ----------
    print(f"\n=== Experiment 2: Stability (10 seeds, standard scaler, k={target_k}) ===")
    stab_rows = []
    for init in INIT_LIST:
        for n_init in N_INIT_LIST:
            for seed in range(10):
                score, _ = run_one(
                    X_scaled["standard"],
                    k=target_k,
                    init=init,
                    n_init=n_init,
                    max_iter=300,
                    algorithm="lloyd",
                    seed=seed,
                    label_5=label_5,
                    label_2=label_2,
                )
                row = {"init": init, "n_init": n_init, "seed": seed}
                row.update(score)
                stab_rows.append(row)

    stability = pd.DataFrame(stab_rows).round(4)
    stability.to_csv(os.path.join(OUT_DIR, "tuning_stability.csv"), index=False)

    summary = stability.groupby(["init", "n_init"]).agg(
        inertia_mean=("inertia", "mean"),
        inertia_std=("inertia", "std"),
        silhouette_mean=("silhouette", "mean"),
        silhouette_std=("silhouette", "std"),
        ARI_mean=("ARI_5class", "mean"),
        ARI_std=("ARI_5class", "std"),
    ).round(4)
    print(summary)

    # ---------- Train tuned model ----------
    tuned_candidates = best_per_k[(best_per_k["scaler"] == "standard") & (best_per_k["k"] == target_k)]
    tuned = tuned_candidates.iloc[0]
    print(
        f"\nTuned model (standard, k={target_k}): init={tuned['init']}, "
        f"n_init={int(tuned['n_init'])}, max_iter={int(tuned['max_iter'])}, algorithm={tuned['algorithm']}"
    )

    _, cluster_tuned = run_one(
        X_scaled["standard"],
        k=target_k,
        init=str(tuned["init"]),
        n_init=int(tuned["n_init"]),
        max_iter=int(tuned["max_iter"]),
        algorithm=str(tuned["algorithm"]),
        seed=RANDOM_STATE,
        label_5=label_5,
        label_2=label_2,
    )

    if os.path.isfile(CLUSTER_RESULT_FILE):
        base = pd.read_csv(CLUSTER_RESULT_FILE)
    else:
        id_cols = [c for c in ["channel", "file", "label"] if c in df.columns]
        base = df[id_cols].copy() if id_cols else pd.DataFrame({"row_id": range(n_samples)})
        base["pc1"] = 0.0
        base["pc2"] = 0.0

    keep_cols = [c for c in ["channel", "file", "label", "pc1", "pc2"] if c in base.columns]
    result = base[keep_cols].copy()
    result["cluster_tuned"] = cluster_tuned
    result.to_csv(os.path.join(OUT_DIR, "cluster_result_tuned.csv"), index=False)

    ref_col = result["label"] if "label" in result.columns else result.get("channel")
    if ref_col is not None:
        ct = pd.crosstab(ref_col, result["cluster_tuned"])
        ct.to_csv(os.path.join(OUT_DIR, "crosstab_tuned.csv"))
        print("\n=== Distribution vs Tuned Cluster ===")
        print(ct)

    print("\nSaved tuned outputs ->", OUT_DIR)