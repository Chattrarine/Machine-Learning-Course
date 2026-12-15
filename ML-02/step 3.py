# k_mean.py
# Step 3: K-Means clustering on extracted 32-channel EEG features
#   3.1 Standardize features (mean = 0, std = 1)
#   3.2 Elbow method + silhouette score to choose k
#   3.3 Train K-Means with k = 5 and k = 2
#   3.4 Reduce to 2D with PCA (for visualization)
# Input : results/eeg_features.csv
# Output: results/elbow_result.csv
#         results/cluster_result.csv
#         results/cluster_centers.csv

import os
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "results")
IN_FILE = os.path.join(OUT_DIR, "eeg_features.csv")

K_MAIN = 5
RANDOM_STATE = 42
META_COLS = ["channel", "file", "label"]


def load_features(path: str = IN_FILE):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"ไม่พบไฟล์ {path} กรุณารัน step 1.py และ step 2.py ก่อน")

    df = pd.read_csv(path)
    feature_cols = [c for c in df.columns if c not in META_COLS]

    # ตัดคอลัมน์ mean ออกตามแนวทางเดิม หากมีคอลัมน์นี้อยู่ในตารางฟีเจอร์
    if "mean" in feature_cols:
        feature_cols.remove("mean")

    if not feature_cols:
        raise ValueError("ไม่พบคอลัมน์ฟีเจอร์ตัวเลขสำหรับทำ Clustering")

    # จัดการค่า NaN / inf หากเกิดขึ้นจากการคำนวณฟีเจอร์
    clean_num = df[feature_cols].replace([np.inf, -np.inf], np.nan)
    clean_num = clean_num.fillna(clean_num.median(numeric_only=True)).fillna(0.0)
    df[feature_cols] = clean_num
    return df, feature_cols


def run_elbow(X: np.ndarray, k_min: int = 2, k_max: int = 10) -> pd.DataFrame:
    n_samples = len(X)
    upper_k = min(k_max, n_samples - 1)
    if upper_k < k_min:
        raise ValueError(f"จำนวนแถวข้อมูล ({n_samples}) น้อยเกินไปสำหรับ k_min={k_min}")

    result = []
    for k in range(k_min, upper_k + 1):
        model = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
        labels = model.fit_predict(X)
        sil = float(silhouette_score(X, labels)) if len(set(labels)) > 1 else 0.0
        result.append([k, float(model.inertia_), sil])
        print(f"k = {k} | inertia = {model.inertia_:.2f} | silhouette = {sil:.4f}")

    return pd.DataFrame(result, columns=["k", "inertia", "silhouette"])


def fit_kmeans_safe(X: np.ndarray, n_clusters: int, random_state: int = RANDOM_STATE):
    k_eff = min(n_clusters, max(1, len(X)))
    model = KMeans(n_clusters=k_eff, n_init=10, random_state=random_state)
    labels = model.fit_predict(X)
    return model, labels, k_eff


if __name__ == "__main__":
    df, feature_cols = load_features(IN_FILE)
    print("Loaded features:", df.shape)
    print(f"Use {len(feature_cols)} features:", feature_cols)

    # 3.1 Standardize features
    scaler = StandardScaler()
    X = scaler.fit_transform(df[feature_cols].to_numpy(dtype=np.float64))

    # 3.2 Elbow + silhouette
    print("\n--- Elbow method ---")
    elbow = run_elbow(X, k_min=2, k_max=10)
    os.makedirs(OUT_DIR, exist_ok=True)
    elbow.to_csv(os.path.join(OUT_DIR, "elbow_result.csv"), index=False)

    # 3.3 Train K-Means (k_main และ k=2)
    print(f"\n--- Train K-Means k = {K_MAIN} ---")
    km5, cluster_k5, k5_eff = fit_kmeans_safe(X, K_MAIN, RANDOM_STATE)

    print("--- Train K-Means k = 2 ---")
    _, cluster_k2, _ = fit_kmeans_safe(X, 2, RANDOM_STATE)

    # 3.4 Reduce to 2D with PCA for plotting
    n_pca = min(2, X.shape[1], len(X))
    pca = PCA(n_components=n_pca, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X)
    print("PCA explained variance:", np.round(pca.explained_variance_ratio_, 3))

    # บันทึกผลลัพธ์การจัดกลุ่ม โดยอิงคอลัมน์ identifier ที่มีอยู่จริง
    id_cols = [c for c in ["channel", "file", "label"] if c in df.columns]
    result = df[id_cols].copy() if id_cols else pd.DataFrame({"row_id": range(len(df))})
    result["cluster_k5"] = cluster_k5
    result["cluster_k2"] = cluster_k2
    result["pc1"] = X_pca[:, 0]
    result["pc2"] = X_pca[:, 1] if n_pca >= 2 else 0.0
    result.to_csv(os.path.join(OUT_DIR, "cluster_result.csv"), index=False)

    # บันทึกค่าจุดศูนย์กลางคลัสเตอร์กลับสู่สเกลเดิม
    centers_orig = scaler.inverse_transform(km5.cluster_centers_)
    centers_df = pd.DataFrame(centers_orig, columns=feature_cols)
    centers_df.insert(0, "cluster", range(k5_eff))
    centers_df.to_csv(os.path.join(OUT_DIR, "cluster_centers.csv"), index=False)

    print(f"\nCluster size (k={k5_eff}):")
    print(result["cluster_k5"].value_counts().sort_index())
    print("Saved ->", OUT_DIR)