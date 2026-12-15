# 🧠 ระบบประมวลผลสัญญาณ EEG 32 ช่อง และจัดกลุ่มด้วย K-Means

![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Clustering-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-Signal%20%26%20PSD-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualization-11557C?style=for-the-badge)

> ชุดโปรแกรม Python สำหรับเตรียมข้อมูลสัญญาณ **EEG 32 ช่องสัญญาณ (ความถี่สุ่ม 173.61 Hz)** กรองสัญญาณ สกัดฟีเจอร์ทางเวลาและความถี่ด้วย Welch PSD ทำ K-Means clustering ประเมินคุณภาพคลัสเตอร์ ปรับจูนพารามิเตอร์ และสร้างกราฟสรุปผลอัตโนมัติ

---

## 🔄 ภาพรวมการทำงานของ Pipeline

| ขั้นตอน | สคริปต์ | หน้าที่หลัก | ไฟล์ผลลัพธ์หลัก |
| :---: | :--- | :--- | :--- |
| **1** | `step 1.py` | ค้นหาพาธไฟล์ CSV ต้นฉบับ ลบคอลัมน์ `Unnamed:` แปลง 32 ช่องสัญญาณ (`Fp1`–`O2`) เป็น `float64` | `results/eeg_raw.csv` |
| **2** | `step 2.py` | กรองความถี่สูงเกิน 40 Hz (Butterworth low-pass) และสกัดฟีเจอร์ Time-domain + Welch PSD (`delta`–`gamma`, `log10`, relative power) | `results/eeg_features.csv` |
| **3** | `step 3.py` | ปรับสเกล (`StandardScaler`) ทดสอบ Elbow & Silhouette เทรน K-Means (`k=5`, `k=2`) และลดมิติด้วย PCA | `results/elbow_result.csv`<br>`results/cluster_result.csv`<br>`results/cluster_centers.csv` |
| **4** | `step 4.py` | คำนวณตัวชี้วัดภายใน (Silhouette, Davies-Bouldin, Calinski-Harabasz) ตัวชี้วัดเทียบฉลากจริงหากมี (ARI, NMI, Purity) และ crosstab | `results/evaluation.csv`<br>`results/crosstab_k5.csv`<br>`results/crosstab_k2.csv` |
| **5** | `step 5.py` | ทำ Grid search (`scaler`, `k`, `init`, `n_init`, `max_iter`, `algorithm`) และทดสอบความเสถียรข้าม 10 random seeds | `results/tuning_result.csv`<br>`results/tuning_best_per_k.csv`<br>`results/tuning_stability.csv`<br>`results/cluster_result_tuned.csv` |
| **6** | `step 6.py` | อ่านไฟล์ `.csv` จาก `results/` แล้ววาดกราฟสรุปผลทั้งหมดบันทึกเป็นไฟล์ `.png` | `figures/*.png` |

---

## 📁 โครงสร้างไฟล์ในโปรเจกต์

```text
📦 โปรเจกต์ EEG K-Means
 ┣ 📜 step 1.py      # โหลดและทำความสะอาดข้อมูลดิบ EEG 32 ช่อง
 ┣ 📜 step 2.py      # กรองความถี่ต่ำกว่า 40 Hz และสกัดฟีเจอร์ทางเวลา/ความถี่
 ┣ 📜 step 3.py      # ปรับสเกล วิเคราะห์ Elbow/Silhouette เทรน K-Means และทำ PCA
 ┣ 📜 step 4.py      # ประเมินคุณภาพคลัสเตอร์และสร้างตาราง crosstab
 ┣ 📜 step 5.py      # ปรับจูนพารามิเตอร์แบบ Grid search และทดสอบความเสถียร 10 seeds
 ┣ 📜 step 6.py      # สร้างกราฟผลลัพธ์ลงในโฟลเดอร์ figures/
 ┣ 📂 results/       # โฟลเดอร์เก็บไฟล์ผลลัพธ์ .csv (สร้างให้อัตโนมัติ)
 ┗ 📂 figures/       # โฟลเดอร์เก็บไฟล์กราฟ .png (สร้างให้อัตโนมัติ)



