from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = Path("data/pokemon.csv")
OUT_DIR = Path("result_csv")

NUM_COLS = [
    "hp", "attack", "defense", "sp_attack", "sp_defense", "speed",
    "base_total", "capture_rate", "base_egg_steps", "base_happiness",
    "experience_growth", "height_m", "weight_kg", "percentage_male", "generation",
]
CAT_COLS = ["type1", "type2"]
TARGET_COL = "is_legendary"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH)

    df["capture_rate"] = pd.to_numeric(df["capture_rate"], errors="coerce")
    df["type1"] = df["type1"].fillna("Unknown").astype(str)
    df["type2"] = df["type2"].fillna("None").astype(str)

    X = df[NUM_COLS + CAT_COLS].copy()
    y = df[TARGET_COL].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    train_df = X_train.copy()
    train_df[TARGET_COL] = y_train.values
    test_df = X_test.copy()
    test_df[TARGET_COL] = y_test.values

    train_df.to_csv(OUT_DIR / "train_data.csv", index=False)
    test_df.to_csv(OUT_DIR / "test_data.csv", index=False)
    print(f"[Step 3] train={train_df.shape}, test={test_df.shape}")


if __name__ == "__main__":
    main()