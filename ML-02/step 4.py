# evaluation.py
# Step 4: Evaluate clustering result
#   Internal metrics (no ground-truth label required):
#       - Silhouette score       (higher is better, -1 to 1)
#       - Davies-Bouldin index   (lower is better)
#       - Calinski-Harabasz      (higher is better)
#   External metrics (when ground-truth label column exists):
#       - Adjusted Rand Index (ARI)
#       - Normalized Mutual Information (NMI)
#       - Purity
# Input : results/eeg_features.csv, results/cluster_result.csv
# Output: results/evaluation.csv
#         results/crosstab_k5.csv
#         results/crosstab_k2.csv

import os
import numpy as np
import pandas as pd
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "results")
FEATURES_FILE = os.path.join(OUT_DIR, "eeg_features.csv")
RESULT_FILE = os.path.join(OUT_DIR, "cluster_result.csv")

META_COLS = ["channel", "file", "label", "cluster_k5", "cluster_k2", "pc1", "pc2"]


def purity_score(true_label, cluster) -> float:
    table = pd.crosstab(cluster, true_label)
    if table.empty or table.values.sum() == 0:
        return np.nan
    return float(table.max(axis=1).sum() / table.values.sum())


def safe_internal_metrics(X: np.ndarray, labels: np.ndarray) -> dict:
    unique_labels = np.unique(labels)
    n_clusters = len(unique_labels)
    n_samples = len(X)

    # silhouette และ calinski_harabasz ต้องมีคลัสเตอร์อย่างน้อย 2 และน้อยกว่าจำนวนข้อมูล
    can_score = (n_clusters >= 2) and (n_clusters < n_samples)
    sil = float(silhouette_score(X, labels)) if can_score else np.nan
    db = float(davies_bouldin_score(X, labels)) if can_score else np.nan
    ch = float(calinski_harabasz_score(X, labels)) if can_score else np.nan

    return {
        "n_clusters": int(n_clusters),
        "silhouette": sil,
        "davies_bouldin": db,
        "calinski_harabasz": ch,
    }


def evaluate_row(
    X: np.ndarray,
    cluster: pd.Series,
    name: str,
    true_label: pd.Series | None = None,
) -> dict:
    labels_arr = cluster.to_numpy()
    metrics = {"model": name}
    metrics.update(safe_internal_metrics(X, labels_arr))

    if true_label is not None:
        metrics["ARI"] = float(adjusted_rand_score(true_label, labels_arr))
        metrics["NMI"] = float(normalized_mutual_info_score(true_label, labels_arr))
        metrics["purity"] = purity_score(true_label, labels_arr)
    else:
        metrics["ARI"] = np.nan
        metrics["NMI"] = np.nan
        metrics["purity"] = np.nan

    return metrics


def prepare_scaled_features(features_df: pd.DataFrame) -> np.ndarray:
    feature_cols = [c for c in features_df.columns if c not in META_COLS]
    if "mean" in feature_cols:
        feature_cols.remove("mean")
    if not feature_cols:
        raise ValueError("ไม่พบคอลัมน์ฟีเจอร์ตัวเลขสำหรับประเมินผลคลัสเตอร์")

    num_df = features_df[feature_cols].replace([np.inf, -np.inf], np.nan)
    num_df = num_df.fillna(num_df.median(numeric_only=True)).fillna(0.0)
    return StandardScaler().fit_transform(num_df.to_numpy(dtype=np.float64))


if __name__ == "__main__":
    if not os.path.isfile(FEATURES_FILE):
        raise FileNotFoundError(f"ไม่พบไฟล์ {FEATURES_FILE} กรุณารัน step 1.py และ step 2.py ก่อน")
    if not os.path.isfile(RESULT_FILE):
        raise FileNotFoundError(f"ไม่พบไฟล์ {RESULT_FILE} กรุณารัน step 3.py ก่อน")

    features = pd.read_csv(FEATURES_FILE)
    result = pd.read_csv(RESULT_FILE)

    if len(features) != len(result):
        raise ValueError(
            f"จำนวนแถวไม่ตรงกัน: eeg_features.csv ({len(features)}) vs cluster_result.csv ({len(result)})"
        )

    X = prepare_scaled_features(features)
    os.makedirs(OUT_DIR, exist_ok=True)

    scores = []
    if "cluster_k5" in result.columns:
        label_5 = result["label"] if "label" in result.columns else None
        scores.append(evaluate_row(X, result["cluster_k5"], "KMeans k=5", true_label=label_5))

    if "cluster_k2" in result.columns:
        if "label" in result.columns:
            label_2 = result["label"].apply(lambda x: "seizure" if x == "E" else "non-seizure")
        else:
            label_2 = None
        scores.append(evaluate_row(X, result["cluster_k2"], "KMeans k=2", true_label=label_2))

    scores_df = pd.DataFrame(scores).round(4)
    eval_path = os.path.join(OUT_DIR, "evaluation.csv")
    scores_df.to_csv(eval_path, index=False)

    print("=== Evaluation ===")
    print(scores_df.to_string(index=False))

    # สร้างตาราง crosstab เทียบกับ label หากมี หรือเทียบกับ channel หากเป็นข้อมูลไร้ฉลาก
    row_ref = result["label"] if "label" in result.columns else result.get("channel")
    if row_ref is not None and "cluster_k5" in result.columns:
        ct5 = pd.crosstab(row_ref, result["cluster_k5"])
        ct5.to_csv(os.path.join(OUT_DIR, "crosstab_k5.csv"))
        print("\n=== Distribution vs Cluster (k=5) ===")
        print(ct5)

    if row_ref is not None and "cluster_k2" in result.columns:
        if "label" in result.columns:
            ref_2 = result["label"].apply(lambda x: "seizure" if x == "E" else "non-seizure")
        else:
            ref_2 = row_ref
        ct2 = pd.crosstab(ref_2, result["cluster_k2"])
        ct2.to_csv(os.path.join(OUT_DIR, "crosstab_k2.csv"))
        print("\n=== Distribution vs Cluster (k=2) ===")
        print(ct2)

    print("\nSaved ->", OUT_DIR)