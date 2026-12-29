# 🧠 ML-02: 32-Channel EEG K-Means Clustering

จัดกลุ่มสัญญาณคลื่นสมอง EEG 32 ช่องสัญญาณ (`173.61 Hz`) ด้วยอัลกอริทึม K-Means พร้อมการกรองสัญญาณ สกัดฟีเจอร์ทางเวลา/ความถี่ ปรับจูนพารามิเตอร์ และสร้างกราฟสรุปผลผ่าน pipeline 6 ขั้นตอน

---

## 1. 🎯 วัตถุประสงค์
1. สร้าง Clustering pipeline แบบรันซ้ำได้ใน Python 3.13 ด้วย `numpy`, `pandas`, `scipy`, `scikit-learn` และ `matplotlib`
2. สกัดฟีเจอร์ทางเวลา (Time-domain) และความถี่ (Welch PSD) จากสัญญาณ EEG 32 ช่องสัญญาณหลังกรองความถี่ 40 Hz
3. ประเมินผลการจัดกลุ่ม (`k=5`, `k=2`), ทำ Grid Search ปรับจูนพารามิเตอร์ ทดสอบความเสถียรข้าม random seeds และบันทึกผลเป็นตารางและกราฟ

---

## 2. 🧪 ชุดข้อมูลและการตั้งค่าการทดลอง

| หัวข้อ | รายละเอียด |
| :--- | :--- |
| **ชุดข้อมูลต้นทาง** | 32-channel EEG CSV (`results/eeg_raw.csv`: `Fp1`–`O2`) |
| **ความถี่สุ่มสัญญาณ** | `173.61 Hz` |
| **การเตรียมข้อมูล** | ลบคอลัมน์ส่วนเกิน `Unnamed:`, แปลง 32 ช่องสัญญาณเป็น `float64` |
| **Preprocessing** | กรองความถี่ด้วย 4th-order Butterworth low-pass filter (`40 Hz`) |
| **การสกัดฟีเจอร์** | Time-domain (`mean`, `std`, `min`, `max`, `range`, `skewness`, `kurtosis`, `line_length`, `zero_cross`) + Welch PSD (`delta`, `theta`, `alpha`, `beta`, `gamma` ทั้งแบบ `log10` และ relative power) |
| **Scaling** | `StandardScaler` ในโมเดลหลัก (`standard`, `minmax`, `robust` ในขั้นตอน Tuning) |
| **โมเดลและการเลือกค่า k** | `K-Means` (`k=5`, `k=2`), วิเคราะห์ Elbow (Inertia) + Silhouette และลดมิติด้วย 2D PCA |
| **Hyperparameter Tuning** | Grid search (`scaler`, `k`, `init`, `n_init`, `max_iter`, `algorithm`) + ทดสอบความเสถียร 10 random seeds |

---

## 3. 🔀 ผังงานการทำงาน

```text
step 1.py ──▶ step 2.py ──▶ step 3.py ──▶ step 4.py ──▶ step 5.py ──▶ step 6.py
(คลีนข้อมูล)  (กรอง/สกัดฟีเจอร์)  (K-Means/PCA)  (ประเมินผล)   (Grid Search)  (สร้างกราฟ)

├── README.md                    # เอกสารสรุปโปรเจกต์และวิธีรัน
├── .gitignore                   # กันไฟล์ข้อมูลดิบ/แคช/ผลลัพธ์ (ถ้าใช้)
├── step 1.py                    # โหลดและทำความสะอาดข้อมูลดิบ EEG 32 ช่อง
├── step 2.py                    # กรองความถี่ 40 Hz และสกัดฟีเจอร์ Time/Frequency
├── step 3.py                    # ปรับสเกล, Elbow/Silhouette, K-Means (k=5, k=2) และ PCA
├── step 4.py                    # ประเมินคุณภาพคลัสเตอร์และสร้างตาราง crosstab
├── step 5.py                    # จูนพารามิเตอร์แบบ Grid search และทดสอบความเสถียร
├── step 6.py                    # อ่านไฟล์ CSV และสร้างกราฟลง figures/
├── 001/                         # โฟลเดอร์ข้อมูลต้นฉบับ (ถ้ามี)
├── results/
│   ├── eeg_raw.csv              # ข้อมูล EEG 32 ช่องที่ทำความสะอาดแล้ว
│   ├── eeg_features.csv         # ตารางฟีเจอร์ Time-domain และ Welch PSD
│   ├── elbow_result.csv         # ผลวิเคราะห์ Elbow และ Silhouette ตามค่า k
│   ├── cluster_result.csv       # ผลลัพธ์การจัดกลุ่ม (k=5, k=2) และพิกัด PCA
│   ├── cluster_result_tuned.csv # ผลจัดกลุ่มจากโมเดลที่ปรับจูนแล้ว
│   ├── cluster_centers.csv      # จุดศูนย์กลางคลัสเตอร์ (centroids)
│   ├── evaluation.csv           # ตัวชี้วัดคุณภาพคลัสเตอร์ (Silhouette, DB, CH ฯลฯ)
│   ├── crosstab_k5.csv          # ตาราง crosstab สำหรับ k=5
│   ├── crosstab_k2.csv          # ตาราง crosstab สำหรับ k=2
│   ├── crosstab_tuned.csv       # ตาราง crosstab ของโมเดลที่ปรับจูนแล้ว
│   ├── tuning_result.csv        # ผลลัพธ์ทั้งหมดจาก Grid search
│   ├── tuning_best_per_k.csv    # พารามิเตอร์ที่ดีที่สุดแยกตามค่า k
│   ├── tuning_stability.csv     # ผลทดสอบความเสถียรข้าม random seeds
│   └── tuning_top10_ari.csv     # อันดับ Top 10 ตามคะแนน ARI
└── figures/
    └── *.png                    # กราฟที่สร้างจาก step 6.py
