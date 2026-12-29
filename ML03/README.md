# ⚡ ML-03: Pokémon Legendary Classification

จำแนกโปเกมอนระดับตำนาน (`is_legendary`) จาก `pokemon.csv` (801 ตัว, 41 columns) ด้วย Decision Tree และ `GridSearchCV` พร้อมเปรียบเทียบกับโมเดลอื่นผ่าน pipeline 6 ขั้นตอน

---

## 1. 🎯 วัตถุประสงค์
1. สร้าง Classification pipeline ที่รันซ้ำได้ด้วย `scikit-learn` (`Pipeline`, `ColumnTransformer`) และ `uv`
2. เทียบ `DecisionTree_Base`, `DT_Best` (`GridSearchCV`), `RandomForest` และ `LogisticRegression`
3. ประเมินผลด้วย Accuracy, Precision, Recall, F1-score และ Confusion Matrix พร้อมเก็บไฟล์ตารางและกราฟ

---

## 2. 🧪 ชุดข้อมูลและการตั้งค่าการทดลอง

| หัวข้อ | รายละเอียด |
| :--- | :--- |
| **ชุดข้อมูลต้นทาง** | `data/pokemon.csv` (801 แถว, 41 columns) |
| **เป้าหมาย** | `is_legendary` (`0` = Non-Legendary, `1` = Legendary) |
| **การเตรียมข้อมูล** | แปลง `capture_rate`, เติม missing values ของธาตุ, แบ่ง Train/Test 80/20 (`stratify=y`, Train 640 / Test 161) |
| **Preprocessing** | `SimpleImputer`, `StandardScaler`, `OneHotEncoder` ใน `ColumnTransformer` และ `Pipeline` (กัน Data Leakage) |
| **Hyperparameter Tuning** | 5-fold `GridSearchCV` (`scoring="f1"`) บน `DecisionTreeClassifier` |
| **โมเดลที่เทียบ** | `DecisionTree_Base`, `DT_Best`, `RandomForest`, `LogisticRegression` |

---

## 3. 🔀 ผังงานการทำงาน

```text
load_data.py ──▶ plot_data.py ──▶ preprocess.py ──▶ decision_tree.py ──▶ fine_tune.py ──▶ dt_test.py
 (สรุปข้อมูล)      (กราฟ EDA)     (แบ่ง Train/Test)   (Baseline DT)     (GridSearchCV)  (เทียบโมเดล & CM)
```

---

## 4. 📁 โครงสร้างโฟลเดอร์

```text
ML03/
├── README.md                    # เอกสารสรุปโปรเจกต์และวิธีรัน
├── run_proj.py                  # รันสคริปต์ Step 1-6 ต่อเนื่อง
├── load_data.py                 # โหลดข้อมูลและสรุป missing values
├── plot_data.py                 # สร้างกราฟ EDA เบื้องต้น
├── preprocess.py                # คลีนข้อมูลและแบ่ง Train/Test
├── decision_tree.py             # เทรน Baseline Decision Tree
├── fine_tune.py                 # จูน hyperparameters ด้วย GridSearchCV
├── dt_test.py                   # ประเมินบน Test Set และเทียบโมเดล
├── data/pokemon.csv             # ข้อมูลดิบ (801 แถว, 41 columns)
├── model/
│   ├── dt_base.pkl              # โมเดล Baseline ที่เซฟไว้
│   ├── dt_best.pkl              # โมเดลที่ดีที่สุดจาก GridSearchCV
│   └── feature_cols.json        # รายชื่อคอลัมน์ฟีเจอร์ที่ใช้เทรน
├── result_csv/
│   ├── 01_data_summary.csv      # สรุปชนิดข้อมูลและค่าว่าง
│   ├── 04_dt_base_metrics.csv   # เมตริกของ Baseline Decision Tree
│   ├── 05_best_params.json      # พารามิเตอร์และคะแนน CV ที่ดีที่สุด
│   ├── 05_grid_results.csv      # ตารางผลทุกชุดจาก GridSearchCV
│   └── 06_model_comparison.csv  # ตารางเทียบผลทุกโมเดลบน Test Set
└── result_plot/
    ├── 02_base_total_box.png    # Boxplot ของ base_total แยกตาม Legendary
    ├── 02_legendary_dist.png    # สัดส่วนคลาส is_legendary
    ├── 02_stats_corr.png        # Heatmap ความสัมพันธ์ของค่าพลัง
    ├── 02_type1_dist.png        # การกระจายของธาตุหลัก (type1)
    ├── 06_dt_best_cm.png        # Confusion Matrix ของ DT_Best
    └── 06_model_comparison.png  # กราฟเทียบคะแนนทุกโมเดล
```
---

## 5. 📊 ผลการทดลอง

- 🏆 **GridSearchCV (`DT_Best`):** CV F1 `0.9651` (`criterion='gini'`, `max_depth=3`, `min_samples_leaf=2`, `min_samples_split=2`)
- ✅ **Test Set (161 ตัว — Non-Legendary 147, Legendary 14):** Accuracy `1.0000`, Precision / Recall / F1 `1.0000` ทั้งสองคลาส
- 📄 **ตารางเปรียบเทียบโมเดล:** ดูใน `result_csv/06_model_comparison.csv`

| Model Comparison | Confusion Matrix (`DT_Best`) |
| :---: | :---: |
| ![Model Comparison](result_plot/06_model_comparison.png) | ![Confusion Matrix](result_plot/06_dt_best_cm.png) |

---

## 6. 🔍 อภิปรายผลและข้อจำกัด
- คะแนน `1.0000` บน Test Set ส่วนหนึ่งมาจากฟีเจอร์อย่าง `base_egg_steps` และ `base_total` ที่แยกกลุ่ม Legendary ได้ชัดมากในชุดข้อมูลนี้
- ก่อนนำไปใช้งานจริงควรลองทำ ablation (ตัดฟีเจอร์ที่สัมพันธ์กับ target สูงมากออก) และตรวจ ROC-AUC เพื่อเช็กโอกาส overfitting

---

## 7. 🚀 วิธีรัน

```powershell
uv venv
uv pip install numpy pandas matplotlib seaborn scikit-learn joblib
uv run python run_proj.py
```

---

## 8. 📚 แหล่งข้อมูล
- Dataset: [Complete Pokémon Dataset (Kaggle)](https://www.kaggle.com/datasets/rounakbanik/pokemon)
