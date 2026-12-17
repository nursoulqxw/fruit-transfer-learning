"""Accuracy and macro-F1 on single-fruit vs multi-fruit test photos (from saved predictions).

data/test_multi_fruit.csv: multi = 1 if another fruit or vegetable is visible in the photo (labelled by hand).
Usage: python src/subset_metrics.py
"""
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

GROUPS = {
    "final: ResNet18 FT, SGD + strong aug": "conf_sgd_strong_seed{}",
    "SmallCNN from scratch (v2, aug)": "v2_small_cnn_aug1_seed{}",
}


def main():
    tags = pd.read_csv("data/test_multi_fruit.csv")
    print(f"single-fruit photos: {(tags.multi == 0).sum()}, multi-fruit photos: {(tags.multi == 1).sum()}")
    rows = []
    for group, pattern in GROUPS.items():
        for seed in [0, 1, 2]:
            df = pd.read_csv(f"results/predictions/{pattern.format(seed)}.csv").merge(tags, on="path")
            for name, part in [("single", df[df.multi == 0]), ("multi", df[df.multi == 1]), ("all", df)]:
                rows.append({"model": group, "seed": seed, "subset": name,
                             "accuracy": accuracy_score(part["true"], part["pred"]),
                             "macro_f1": f1_score(part["true"], part["pred"], average="macro")})
    res = pd.DataFrame(rows)
    summary = res.groupby(["model", "subset"])[["accuracy", "macro_f1"]].agg(["mean", "std"]).round(3)
    print(summary)
    summary.to_csv("results/analysis/subset_metrics.csv")


if __name__ == "__main__":
    main()
