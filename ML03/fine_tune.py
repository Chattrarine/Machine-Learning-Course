import json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from decision_tree import build_preprocessor

TRAIN_PATH = Path("result_csv/train_data.csv")
MODEL_PATH = Path("model/dt_best.pkl")
CV_PATH = Path("result_csv/05_grid_results.csv")
PARAMS_PATH = Path("result_csv/05_best_params.json")


def main() -> None:
    train_df = pd.read_csv(TRAIN_PATH)
    X_train = train_df.drop(columns=["is_legendary"])
    y_train = train_df["is_legendary"].astype(int)

    pipe = Pipeline([
        ("prep", build_preprocessor(X_train)),
        ("clf", DecisionTreeClassifier(random_state=42)),
    ])

    param_grid = {
        "clf__max_depth": [3, 5, 7, 10, None],
        "clf__min_samples_split": [2, 5, 10],
        "clf__min_samples_leaf": [1, 2, 4],
        "clf__criterion": ["gini", "entropy"],
    }

    grid = GridSearchCV(pipe, param_grid=param_grid, cv=5, scoring="f1", n_jobs=-1)
    grid.fit(X_train, y_train)

    joblib.dump(grid.best_estimator_, MODEL_PATH)
    pd.DataFrame(grid.cv_results_).sort_values("rank_test_score").to_csv(CV_PATH, index=False)
    PARAMS_PATH.write_text(json.dumps({
        "best_score_f1_cv": float(grid.best_score_),
        "best_params": grid.best_params_,
    }, indent=2))
    print(f"[Step 5] Best CV F1={grid.best_score_:.4f} | params={grid.best_params_}")


if __name__ == "__main__":
    main()