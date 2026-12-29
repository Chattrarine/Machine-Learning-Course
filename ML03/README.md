# ML-03: Pokémon Legendary Classification

โปรเจกต์ Machine Learning แบบ Classification สำหรับทำนายว่าโปเกมอนตัวใดเป็น **Legendary (`is_legendary`)** จากข้อมูลค่าพลังและธาตุใน `pokemon.csv` (801 ตัว) ด้วย Decision Tree, GridSearchCV และเปรียบเทียบกับโมเดลอื่น

## โครงสร้างโปรเจกต์
```text
ML03/
├── run_proj.py        # รันทุกขั้นตอนรวดเดียว (Step 1 - 6)
├── load_data.py       # Step 1: โหลด pokemon.csv และสรุปข้อมูล
├── plot_data.py       # Step 2: สร้างกราฟ EDA -> result_plot/
├── preprocess.py      # Step 3: คลีนข้อมูลและแบ่ง train/test (80/20)
├── decision_tree.py   # Step 4: เทรน Baseline Decision Tree -> model/dt_base.pkl
├── fine_tune.py       # Step 5: จูน Hyperparameter ด้วย GridSearchCV -> model/dt_best.pkl
├── dt_test.py         # Step 6: ทดสอบและเปรียบเทียบโมเดล -> result_csv/, result_plot/
├── data/              # ข้อมูลดิบ (pokemon.csv)
├── result_csv/        # ผลลัพธ์ตาราง .csv และค่า best params
├── result_plot/       # กราฟ EDA, Confusion Matrix และ Model Comparison
└── model/             # โมเดลที่บันทึกไว้ (.pkl)
```

## วิธีติดตั้งและรัน
```powershell
uv venv
uv pip install numpy pandas matplotlib seaborn scikit-learn joblib
uv run python run_proj.py
```

## ผลลัพธ์โดยสรุป
- **GridSearchCV (`DT_Best`)**: ได้ `Best CV F1 = 0.9651` (`criterion='gini'`, `max_depth=3`, `min_samples_leaf=2`, `min_samples_split=2`)
- **Test Set (`161` ตัวอย่าง)**: `DT_Best` ได้ **Accuracy = `1.0000`**, **Precision = `1.0000`**, **Recall = `1.0000`**, **F1-score = `1.0000`**
- **หมายเหตุ**: ค่าพลังอย่าง `base_egg_steps` และ `base_total` แยกกลุ่ม Legendary ได้ชัดเจนมากในชุดข้อมูลนี้ ทำให้โมเดลต้นไม้ทำคะแนนได้เต็ม 1.0000
````[cite: 21, 22]

วางเสร็จแล้วกด Commit ได้เลยครับ หน้า GitHub จะเรนเดอร์ตารางและบล็อกโค้ดออกมาสวย ๆ อัตโนมัติ!