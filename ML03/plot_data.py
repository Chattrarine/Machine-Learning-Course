from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

DATA_PATH = Path("data/pokemon.csv")
OUT_DIR = Path("result_plot")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    df = pd.read_csv(DATA_PATH)

    # 1. Legendary count
    fig, ax = plt.subplots(figsize=(6, 4))
    vc = df["is_legendary"].value_counts().sort_index()
    sns.barplot(x=["Non-Legendary (0)", "Legendary (1)"], y=vc.values, ax=ax, palette="viridis")
    ax.set_title("Legendary Distribution")
    ax.set_ylabel("Count")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "02_legendary_dist.png", dpi=150)
    plt.close()

    # 2. Primary type count
    fig, ax = plt.subplots(figsize=(10, 5))
    t_vc = df["type1"].value_counts()
    sns.barplot(x=t_vc.values, y=t_vc.index, ax=ax, palette="mako")
    ax.set_title("Primary Type (type1) Count")
    ax.set_xlabel("Count")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "02_type1_dist.png", dpi=150)
    plt.close()

    # 3. Base total boxplot
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.boxplot(data=df, x="is_legendary", y="base_total", ax=ax, palette="Set2")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Non-Legendary (0)", "Legendary (1)"])
    ax.set_title("Base Total Stats by Legendary Status")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "02_base_total_box.png", dpi=150)
    plt.close()

    # 4. Correlation heatmap
    stat_cols = ["hp", "attack", "defense", "sp_attack", "sp_defense", "speed", "base_total", "is_legendary"]
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(df[stat_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
    ax.set_title("Core Stats Correlation Matrix")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "02_stats_corr.png", dpi=150)
    plt.close()

    print(f"[Step 2] Saved EDA plots to {OUT_DIR}/")


if __name__ == "__main__":
    main()