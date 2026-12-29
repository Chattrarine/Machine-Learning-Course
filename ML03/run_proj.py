import subprocess
import sys

STEPS = [
    "load_data.py",
    "plot_data.py",
    "preprocess.py",
    "decision_tree.py",
    "fine_tune.py",
    "dt_test.py",
]


def main() -> None:
    for script in STEPS:
        print(f"=== Running {script} ===")
        subprocess.run([sys.executable, script], check=True)
    print("All steps completed.")


if __name__ == "__main__":
    main()