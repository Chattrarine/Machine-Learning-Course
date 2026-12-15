# ระบบประมวลผลสัญญาณ EEG 32 ช่อง และจัดกลุ่มด้วย K-Means

ชุดโปรแกรม Python สำหรับเตรียมข้อมูลสัญญาณ EEG 32 ช่องสัญญาณ (ความถี่สุ่ม 173.61 Hz) สกัดฟีเจอร์ทางเวลาและความถี่ด้วย Welch PSD ทำ K-Means clustering ประเมินคุณภาพคลัสเตอร์ ปรับจูนพารามิเตอร์ และสร้างกราฟสรุปผล

## ภาพรวมการทำงานของแต่ละขั้นตอน

1. **โหลดและทำความสะอาดข้อมูล (`step 1.py`)**: ค้นหาไฟล์ CSV ต้นฉบับจากพาธที่พบบ่อย (รวมถึงกรณีชื่อไฟล์มี `.csv` ซ้ำ หรืออยู่ในโฟลเดอร์ `Downloads` และโฟลเดอร์โปรเจกต์) ลบคอลัมน์ส่วนเกินที่ขึ้นต้นด้วย `Unnamed:` แปลงข้อมูล 32 ช่องสัญญาณ (`Fp1`–`O2`) เป็น `float64` และบันทึกเป็น `results/eeg_raw.csv`
2. **กรองสัญญาณและสกัดฟีเจอร์ (`step 2.py`)**: กรองความถี่สูงเกิน 40 Hz ด้วยตัวกรอง Butterworth low-pass (ที่ความถี่สุ่ม 173.61 Hz) แล้วคำนวณฟีเจอร์ทางเวลา (`mean`, `std`, `min`, `max`, `range`, `skewness`, `kurtosis`, `line_length`, `zero_cross`) ร่วมกับกำลังงานความถี่จาก Welch PSD ในย่าน `delta`, `theta`, `alpha`, `beta`, `gamma` (ทั้งแบบ `log10` และสัดส่วน relative power) บันทึกลง `results/eeg_features.csv`
3. **จัดกลุ่มด้วย K-Means และลดมิติด้วย PCA (`step 3.py`)**: ปรับสเกลฟีเจอร์ด้วย `StandardScaler` ทดสอบหาจำนวนกลุ่มที่เหมาะสมด้วย Elbow และ Silhouette (`results/elbow_result.csv`) เทรนโมเดล K-Means (`k=5` และ `k=2`) ลดมิติเป็น 2 มิติด้วย PCA เพื่อใช้พล็อตกราฟ และบันทึกผลลัพธ์ลง `results/cluster_result.csv` และ `results/cluster_centers.csv`
4. **ประเมินผลการจัดกลุ่ม (`step 4.py`)**: คำนวณตัวชี้วัดภายใน (Silhouette score, Davies-Bouldin index, Calinski-Harabasz score) ตัวชี้วัดเทียบกับฉลากจริงหากมีข้อมูลฉลาก (ARI, NMI, Purity) และตาราง crosstab บันทึกลง `results/evaluation.csv`, `results/crosstab_k5.csv` และ `results/crosstab_k2.csv`
5. **ปรับจูนพารามิเตอร์และทดสอบความเสถียร (`step 5.py`)**: ทดสอบแบบ Grid search ในตัวเลือกของ `scaler` (`standard`, `minmax`, `robust`), `k`, `init`, `n_init`, `max_iter` และ `algorithm` พร้อมทดสอบความเสถียรข้าม 10 random seeds และบันทึกผลลัพธ์ลง `results/` รวมถึง `results/cluster_result_tuned.csv`
6. **สร้างกราฟแสดงผล (`step 6.py`)**: อ่านไฟล์ผลลัพธ์ `.csv` จากโฟลเดอร์ `results/` แล้วสร้างไฟล์กราฟ `.png` เก็บไว้ในโฟลเดอร์ `figures/`

## โครงสร้างไฟล์ในโปรเจกต์

* `step 1.py` — โหลดและทำความสะอาดข้อมูลดิบ EEG 32 ช่อง
* `step 2.py` — กรองความถี่ต่ำกว่า 40 Hz และสกัดฟีเจอร์ทางเวลา/ความถี่
* `step 3.py` — ปรับสเกล วิเคราะห์ Elbow/Silhouette เทรน K-Means (`k=5`, `k=2`) และทำ PCA
* `step 4.py` — ประเมินคุณภาพคลัสเตอร์และสร้างตาราง crosstab
* `step 5.py` — ปรับจูนพารามิเตอร์แบบ Grid search และทดสอบความเสถียร 10 seeds
* `step 6.py` — สร้างกราฟผลลัพธ์ลงในโฟลเดอร์ `figures/`
* `results/` — โฟลเดอร์เก็บไฟล์ผลลัพธ์ `.csv` (สร้างให้อัตโนมัติเมื่อรันโค้ด)
* `figures/` — โฟลเดอร์เก็บไฟล์กราฟ `.png` (สร้างให้อัตโนมัติเมื่อรันโค้ด)

## สภาพแวดล้อมและแพ็กเกจที่ต้องใช้

* Python 3.13
* แพ็กเกจหลัก: `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`

คำสั่งติดตั้งแพ็กเกจ:

```bash
pip install numpy pandas scipy scikit-learn matplotlib

