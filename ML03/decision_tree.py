import json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

TRAIN_PATH = Path("result_csv/train_data.csv")
TEST_PATH = Path("result_csv/test_data.csv")
MODEL_PATH = Path("model/dt_base.pkl")
METRICS_PATH = Path("result_csv/04_dt_base_metrics.csv")
PREP_META_PATH = Path("model/feature_cols.json")


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    cat_cols = [c for c in ["type1", "type2"] if c in X.columns]
    num_cols = [c for c in X.columns if c not in cat_cols]

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols),
    ])


def main() -> None:
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    X_train = train_df.drop(columns=["is_legendary"])
    y_train = train_df["is_legendary"].astype(int)
    X_test = test_df.drop(columns=["is_legendary"])
    y_test = test_df["is_legendary"].astype(int)

    pipe = Pipeline([
        ("prep", build_preprocessor(X_train)),
        ("clf", DecisionTreeClassifier(random_state=42)),
    ])
    pipe.fit(X_train, y_train)
    joblib.dump(pipe, MODEL_PATH)
    PREP_META_PATH.write_text(json.dumps(list(X_train.columns), indent=2))

    pred = pipe.predict(X_test)
    metrics = pd.DataFrame([{
        "model": "DecisionTree_Base",
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred, zero_division=0),
        "f1": f1_score(y_test, pred, zero_division=0),
    }])
    metrics.to_csv(METRICS_PATH, index=False)
    print(f"[Step 4] Saved {MODEL_PATH} | F1={metrics['f1'].iloc[0]:.4f}")


if __name__ == "__main__":
    main()