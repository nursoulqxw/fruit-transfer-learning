import glob
import os

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score


def main():
    rows = []
    for path in sorted(glob.glob("results/predictions/*.csv")):
        df = pd.read_csv(path)
        run = os.path.basename(path)[:-4]
        rows.append({
            "run": run,
            "group": run.rsplit("_seed", 1)[0],
            "accuracy": accuracy_score(df["true"], df["pred"]),
            "macro_f1": f1_score(df["true"], df["pred"], average="macro"),
        })
    scores = pd.DataFrame(rows)
    summary = scores.groupby("group")[["accuracy", "macro_f1"]].agg(["mean", "std", "count"])
    print(scores.round(4).to_string(index=False))
    print()
    print(summary.round(4))
    scores.to_csv("results/test_scores.csv", index=False)
    summary.to_csv("results/test_summary.csv")


if __name__ == "__main__":
    main()