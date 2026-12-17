"""E11 + E12: analysis of the final model from saved CSVs only (no training, no new test runs).

Usage: python src/analyze.py --run conf_sgd_strong_seed2
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="conf_sgd_strong_seed2")  # median-F1 seed, not the best one
    parser.add_argument("--out", default="results/analysis")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    df = pd.read_csv(f"results/predictions/{args.run}.csv")
    classes = [c.removeprefix("p_") for c in df.columns if c.startswith("p_")]

    # 1. per-class precision / recall / F1
    report = classification_report(df["true"], df["pred"], labels=classes, digits=3, zero_division=0)
    print(report)
    with open(f"{args.out}/per_class.txt", "w") as f:
        f.write(report)

    # top-k accuracy: is the true class among the k most likely ones?
    probs = df[[f"p_{c}" for c in classes]].to_numpy()
    y = np.array([classes.index(t) for t in df["true"]])
    ranks = (-probs).argsort(axis=1)
    for k in (1, 2, 3):
        print(f"top-{k} accuracy: {(ranks[:, :k] == y[:, None]).any(axis=1).mean():.3f}")

    # 2. confusion matrix (rows = true, columns = predicted)
    cm = confusion_matrix(df["true"], df["pred"], labels=classes)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"Test confusion matrix: {args.run}")
    fig.tight_layout()
    fig.savefig(f"{args.out}/confusion_matrix.png", dpi=150)

    # 3. most frequent mistakes (true -> pred pairs)
    errors = df[df["true"] != df["pred"]].copy()
    pairs = errors.groupby(["true", "pred"]).size().sort_values(ascending=False)
    print(f"errors: {len(errors)} of {len(df)}")
    print("top confused pairs:")
    print(pairs.head(8).to_string())

    # 4. error list for manual cause labelling (most confident mistakes first)
    errors = errors.sort_values("confidence", ascending=False)
    errors["p_true"] = [row[f"p_{row['true']}"] for _, row in errors.iterrows()]
    errors["cause"] = ""  # filled in by hand after looking at the photo
    out = f"{args.out}/errors.csv"
    if os.path.exists(out):  # keep the causes already labelled by hand
        old = pd.read_csv(out).set_index("path")["cause"].dropna()
        errors["cause"] = errors["path"].map(old).fillna("")
    errors[["path", "true", "pred", "confidence", "p_true", "cause"]].to_csv(out, index=False)

    # 5. E11: confidence threshold -> coverage vs accuracy (descriptive, no threshold is chosen on test)
    correct = (df["true"] == df["pred"]).to_numpy()
    conf = df["confidence"].to_numpy()
    rows = []
    for t in np.arange(0.0, 1.0, 0.1):
        keep = conf >= t
        rows.append({"threshold": round(t, 1), "coverage": keep.mean(),
                     "accuracy_on_kept": correct[keep].mean() if keep.any() else np.nan})
    thr = pd.DataFrame(rows)
    thr.to_csv(f"{args.out}/threshold.csv", index=False)
    print()
    print(thr.round(3).to_string(index=False))
    print(f"mean confidence: correct {conf[correct].mean():.3f}, wrong {conf[~correct].mean():.3f}")

    # 6. loss curves: final model vs SmallCNN (same data, v2)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for name, color in [(args.run, "tab:blue"), ("v2_small_cnn_aug1_seed0", "tab:orange")]:
        h = pd.read_csv(f"results/history/{name}.csv")
        axes[0].plot(h["epoch"], h["train_loss"], "--", color=color, label=f"{name} train")
        axes[0].plot(h["epoch"], h["val_loss"], color=color, label=f"{name} val")
        axes[1].plot(h["epoch"], h["val_f1"], color=color, label=name)
    axes[0].set_title("loss")
    axes[1].set_title("val macro-F1")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{args.out}/curves.png", dpi=150)
    print(f"saved to {args.out}/")


if __name__ == "__main__":
    main()