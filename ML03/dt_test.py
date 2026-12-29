from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline

from decision_tree import build_preprocessor

TRAIN_PATH = Path("result_csv/train_data.csv")
TEST_PATH = Path("result_csv/test_data.csv")
OUT_CSV = Path("result_csv/06_model_comparison.csv")
OUT_PLOT_DIR = Path("result_plot")


def main() -> None:
    OUT_PLOT_DIR.mkdir(parents=True, exist_ok=True)
    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    X_train = train_df.drop(columns=["is_legendary"])
    y_train = train_df["is_legendary"].astype(int)
    X_test = test_df.drop(columns=["is_legendary"])
    y_test = test_df["is_legendary"].astype(int)

    rf_pipe = Pipeline([
        ("prep", build_preprocessor(X_train)),
        ("clf", RandomForestClassifier(n_estimators=200, random_state=42)),
    ]).fit(X_train, y_train)

    lr_pipe = Pipeline([
        ("prep", build_preprocessor(X_train)),
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
    ]).fit(X_train, y_train)

    models = {
        "DT_Base": joblib.load("model/dt_base.pkl"),
        "DT_Best": joblib.load("model/dt_best.pkl"),
        "RandomForest": rf_pipe,
        "LogReg": lr_pipe,
    }

    rows = []
    for name, model in models.items():
        pred = model.predict(X_test)
        rows.append({
            "model": name,
            "accuracy": round(accuracy_score(y_test, pred), 4),
            "precision": round(precision_score(y_test, pred, zero_division=0), 4),
            "recall": round(recall_score(y_test, pred, zero_division=0), 4),
            "f1": round(f1_score(y_test, pred, zero_division=0), 4),
        })

    comp_df = pd.DataFrame(rows).sort_values("f1", ascending=False)
    comp_df.to_csv(OUT_CSV, index=False)

    best_pred = models["DT_Best"].predict(X_test)
    cm = confusion_matrix(y_test, best_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["Pred 0", "Pred 1"], yticklabels=["True 0", "True 1"])
    ax.set_title("DT_Best Confusion Matrix")
    plt.tight_layout()
    plt.savefig(OUT_PLOT_DIR / "06_dt_best_cm.png", dpi=150)
    plt.close()

    fig, ax = plt.subplots(figsize=(8, 4.5))
    melted = comp_df.melt(id_vars="model", value_vars=["accuracy", "precision", "recall", "f1"],
                          var_name="metric", value_name="score")
    sns.barplot(data=melted, x="model", y="score", hue="metric", ax=ax)
    ax.set_ylim(0, 1.08)
    ax.set_title("Model Comparison on Test Set")
    plt.tight_layout()
    plt.savefig(OUT_PLOT_DIR / "06_model_comparison.png", dpi=150)
    plt.close()

    print(comp_df.to_string(index=False))
    print("\nDT_Best Classification Report:")
    print(classification_report(y_test, best_pred, digits=4))


if __name__ == "__main__":
    main()