"""Train the nets and write results/summary.json plus the phone model."""

from cropadv.study import run_study

if __name__ == "__main__":
    run_study(quick=False)
