# load_data.py
# Step 1: Load and clean multi-channel EEG data from features_raw.csv
# Input:  features_raw.csv (8,064 rows x 32 EEG channels + trailing comma)
# Output: results/eeg_raw.csv

import os
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "results")
OUT_FILE = os.path.join(OUT_DIR, "eeg_raw.csv")

# 32 ช่องสัญญาณ EEG ตามลำดับคอลัมน์ใน features_raw.csv
EEG_CHANNELS = [
    "Fp1", "AF3", "F3", "F7", "FC5", "FC1", "C3", "T7",
    "CP5", "CP1", "P3", "P7", "PO3", "O1", "Oz", "Pz",
    "Fp2", "AF4", "Fz", "F4", "F8", "FC6", "FC2", "Cz",
    "C4", "T8", "CP6", "CP2", "P4", "P8", "PO4", "O2",
]


def resolve_input_file() -> str:
    # ค้นหาไฟล์ features_raw.csv จากโฟลเดอร์โปรเจกต์ หรือโฟลเดอร์ Downloads/Desktop
    candidates = [
        os.path.join(BASE_DIR, "features_raw.csv"),
        os.path.join(os.path.expanduser("~"), "Downloads", "features_raw.csv"),
        os.path.join(os.path.expanduser("~"), "Desktop", "features_raw.csv"),
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path

    # กรณีมีโฟลเดอร์ชื่อ features_raw.csv และมีไฟล์ .csv อยู่ข้างใน
    nested_dir = os.path.join(BASE_DIR, "features_raw.csv")
    if os.path.isdir(nested_dir):
        csv_files = sorted(
            f for f in os.listdir(nested_dir) if f.lower().endswith(".csv")
        )
        if csv_files:
            return os.path.join(nested_dir, csv_files[0])

    raise FileNotFoundError("ไม่พบไฟล์ features_raw.csv กรุณาตรวจสอบตำแหน่งไฟล์")


def load_all_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)

    # ลบคอลัมน์ว่างส่วนเกิน เช่น Unnamed: 32 ที่เกิดจากเครื่องหมายจุลภาคท้ายแถว
    df = df.loc[:, ~df.columns.str.startswith("Unnamed:")]

    # เลือกเฉพาะคอลัมน์ช่องสัญญาณ EEG ที่มีอยู่จริงและแปลงเป็นตัวเลข float64
    channels = [c for c in EEG_CHANNELS if c in df.columns]
    if not channels:
        raise ValueError("ไม่พบคอลัมน์ช่องสัญญาณ EEG ในไฟล์")

    df = df[channels].apply(pd.to_numeric, errors="coerce").astype(np.float64)
    df = df.dropna(how="all").reset_index(drop=True)
    return df


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)

    input_path = resolve_input_file()
    print("Loaded file:", input_path)

    df = load_all_data(input_path)
    print("Data shape:", df.shape)
    print("Channels count:", len(df.columns))
    print("Missing values:", int(df.isna().sum().sum()))

    df.to_csv(OUT_FILE, index=False)
    print("Saved ->", OUT_FILE)