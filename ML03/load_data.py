from pathlib import Path
import pandas as pd

DATA_PATH = Path("data/pokemon.csv")
OUT_PATH = Path("result_csv/01_data_summary.csv")


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH)

    summary = pd.DataFrame({
        "column": df.columns,
        "dtype": df.dtypes.astype(str).values,
        "missing_count": df.isna().sum().values,
        "missing_pct": (df.isna().mean() * 100).round(2).values,
        "nunique": df.nunique(dropna=True).values,
    })
    summary.to_csv(OUT_PATH, index=False)
    print(f"[Step 1] Saved {OUT_PATH} | shape={df.shape}")


if __name__ == "__main__":
    main()