# step 2.py
# Step 2: Preprocess 32-channel EEG data and extract features for clustering
#   2.1 Butterworth low-pass filter (40 Hz)
#   2.2 Time-domain features: mean, std, min, max, range, skewness, kurtosis,
#                             line_length, zero_cross
#   2.3 Frequency-domain features: Welch PSD band power (delta, theta, alpha, beta, gamma)
#                                  with log10 and relative power
# Input : results/eeg_raw.csv
# Output: results/eeg_features.csv

import os
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, welch
from scipy.stats import kurtosis, skew

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "results")
IN_FILE = os.path.join(OUT_DIR, "eeg_raw.csv")
OUT_FILE = os.path.join(OUT_DIR, "eeg_features.csv")

# ปรับ FS (Hz) ให้ตรงกับความถี่สุ่มสัญญาณจริงของข้อมูลคุณ
FS = 173.61
CUTOFF = 40.0

EEG_CHANNELS = [
    "Fp1", "AF3", "F3", "F7", "FC5", "FC1", "C3", "T7",
    "CP5", "CP1", "P3", "P7", "PO3", "O1", "Oz", "Pz",
    "Fp2", "AF4", "Fz", "F4", "F8", "FC6", "FC2", "Cz",
    "C4", "T8", "CP6", "CP2", "P4", "P8", "PO4", "O2",
]

BANDS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 40.0),
}


def lowpass_filter(
    signal: np.ndarray,
    cutoff: float = CUTOFF,
    fs: float = FS,
    order: int = 4,
) -> np.ndarray:
    signal = np.asarray(signal, dtype=np.float64)
    nyq = 0.5 * fs
    if cutoff >= nyq:
        return signal

    padlen = 3 * (order + 1)
    if len(signal) <= padlen:
        return signal

    b, a = butter(order, cutoff / nyq, btype="low")
    return filtfilt(b, a, signal)


def band_power(signal: np.ndarray, fs: float = FS) -> dict:
    signal = np.asarray(signal, dtype=np.float64)
    if len(signal) == 0:
        return {name: 0.0 for name in BANDS}

    nperseg = min(256, len(signal))
    freqs, psd = welch(signal, fs=fs, nperseg=nperseg)
    df_step = float(freqs[1] - freqs[0]) if len(freqs) > 1 else 1.0

    powers = {}
    for name, (low, high) in BANDS.items():
        idx = (freqs >= low) & (freqs < high)
        powers[name] = float(np.sum(psd[idx]) * df_step) if np.any(idx) else 0.0
    return powers


def extract_features(signal: np.ndarray, fs: float = FS) -> dict:
    signal = np.asarray(signal, dtype=np.float64)
    f = {}

    # Time-domain features
    f["mean"] = float(np.mean(signal))
    f["std"] = float(np.std(signal))
    f["min"] = float(np.min(signal))
    f["max"] = float(np.max(signal))
    f["range"] = float(np.max(signal) - np.min(signal))
    f["skewness"] = float(skew(signal, nan_policy="omit"))
    f["kurtosis"] = float(kurtosis(signal, nan_policy="omit"))
    f["line_length"] = float(np.sum(np.abs(np.diff(signal)))) if len(signal) > 1 else 0.0

    centered = signal - np.mean(signal)
    f["zero_cross"] = float(np.sum(np.diff(np.sign(centered)) != 0)) if len(signal) > 1 else 0.0

    # Frequency-domain features (log10 & relative band power)
    powers = band_power(signal, fs=fs)
    total = float(sum(powers.values()))
    for name, val in powers.items():
        f["log_" + name] = float(np.log10(val + 1e-10))
        f["rel_" + name] = float(val / total) if total > 0 else 0.0

    return f


def build_feature_table(raw: pd.DataFrame, fs: float = FS) -> pd.DataFrame:
    channels = [c for c in EEG_CHANNELS if c in raw.columns]
    if not channels:
        raise ValueError("ไม่พบคอลัมน์ช่องสัญญาณ EEG ใน results/eeg_raw.csv")

    rows = []
    for ch in channels:
        sig = pd.to_numeric(raw[ch], errors="coerce").to_numpy(dtype=np.float64)
        sig = sig[~np.isnan(sig)]
        filtered_sig = lowpass_filter(sig, cutoff=CUTOFF, fs=fs, order=4)
        feats = extract_features(filtered_sig, fs=fs)
        feats["channel"] = ch
        rows.append(feats)

    features = pd.DataFrame(rows)
    cols = ["channel"] + [c for c in features.columns if c != "channel"]
    return features[cols]


if __name__ == "__main__":
    if not os.path.isfile(IN_FILE):
        raise FileNotFoundError(f"ไม่พบไฟล์ {IN_FILE} กรุณารัน step 1.py ก่อน")

    raw = pd.read_csv(IN_FILE)
    print("Raw data:", raw.shape)

    features = build_feature_table(raw, fs=FS)
    os.makedirs(OUT_DIR, exist_ok=True)
    features.to_csv(OUT_FILE, index=False)

    print("Feature table:", features.shape)
    print("Saved ->", OUT_FILE)