from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

def main():
    run_dir = Path(r"results\runs\20260112_203952")
    df = pd.read_csv(run_dir / "budget_sweep.csv")

    plt.figure()
    plt.plot(df["budget"], df["best_cost"], marker="o")
    plt.xlabel("Budget")
    plt.ylabel("Best total system cost")
    plt.title("Budget vs. best objective value")
    plt.grid(True, linestyle="--", linewidth=0.5)
    plt.tight_layout()

    out = run_dir / "budget_vs_cost.png"
    plt.savefig(out, dpi=200)
    print("Saved plot to:", out)

if __name__ == "__main__":
    main()
