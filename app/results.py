"""Read the saved project results (prediction CSVs, experiment log, analysis files) for the website.

Every test score is recomputed here from results/predictions/*.csv, the same files src/metrics.py uses,
so the website shows the same numbers as the README.
"""
import csv
import statistics
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
CLASSES = ["apple", "banana", "clementine", "grape", "lemon", "mandarin", "pear"]

# how each group of runs is shown on the website
GROUPS = {
    "conf_sgd_strong": ("Open Images (v2)", "Final: ResNet18 fine-tune, SGD 1e-3, strong aug"),
    "v2_resnet18_finetune_aug1": ("Open Images (v2)", "ResNet18 fine-tune, Adam 1e-4, aug"),
    "v2_resnet18_finetune_aug0": ("Open Images (v2)", "ResNet18 fine-tune, no aug"),
    "v2_resnet18_frozen_aug1": ("Open Images (v2)", "ResNet18 frozen + new head"),
    "v2_small_cnn_aug1": ("Open Images (v2)", "SmallCNN from scratch, aug"),
    "v2_small_cnn_aug0": ("Open Images (v2)", "SmallCNN from scratch, no aug"),
    "resnet18_finetune_aug1": ("Fruits-360 (v1)", "ResNet18 fine-tune, aug"),
    "resnet18_finetune_aug0": ("Fruits-360 (v1)", "ResNet18 fine-tune, no aug"),
    "resnet18_frozen_aug1": ("Fruits-360 (v1)", "ResNet18 frozen"),
    "small_cnn_aug1": ("Fruits-360 (v1)", "SmallCNN, aug"),
    "small_cnn_aug0": ("Fruits-360 (v1)", "SmallCNN, no aug"),
}


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def scores(rows):
    """Accuracy, macro-F1, per-class precision/recall/F1 and the confusion matrix (rows = true, columns = predicted)."""
    cm = [[0] * len(CLASSES) for _ in CLASSES]
    for r in rows:
        cm[CLASSES.index(r["true"])][CLASSES.index(r["pred"])] += 1
    per_class = []
    for i, c in enumerate(CLASSES):
        tp = cm[i][i]
        predicted = sum(cm[j][i] for j in range(len(CLASSES)))
        support = sum(cm[i])
        p = tp / predicted if predicted else 0.0
        r = tp / support if support else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        per_class.append({"class": c, "precision": p, "recall": r, "f1": f1, "support": support, "predicted": predicted})
    present = [pc for pc in per_class if pc["support"] or pc["predicted"]]  # like sklearn: true or predicted
    return {
        "n": len(rows),
        "accuracy": sum(cm[i][i] for i in range(len(CLASSES))) / len(rows) if rows else 0.0,
        "macro_f1": sum(pc["f1"] for pc in present) / len(present) if present else 0.0,
        "per_class": per_class,
        "confusion": cm,
    }


@lru_cache
def multi_fruit():
    return {r["path"]: int(r["multi"]) for r in read_csv(ROOT / "data" / "test_multi_fruit.csv")}


def runs():
    return sorted(p.stem for p in (RESULTS / "predictions").glob("*.csv"))


@lru_cache
def run_rows(run):
    if run not in runs():
        raise KeyError(run)
    rows = read_csv(RESULTS / "predictions" / f"{run}.csv")
    multi = multi_fruit()
    for r in rows:
        r["multi"] = multi.get(r["path"], 0)
        r["confidence"] = float(r["confidence"])
        r["probs"] = {c: float(r.pop(f"p_{c}")) for c in CLASSES}
    return rows


def run_detail(run):
    rows = run_rows(run)
    single = [r for r in rows if not r["multi"]]
    several = [r for r in rows if r["multi"]]
    return {"run": run, "rows": rows, "all": scores(rows), "single": scores(single), "multi": scores(several)}


def _mean_std(values):
    return statistics.mean(values), (statistics.stdev(values) if len(values) > 1 else None)


@lru_cache
def summary():
    groups = {}
    for run in runs():
        groups.setdefault(run.rsplit("_seed", 1)[0], []).append(run)
    out = []
    for group, members in groups.items():
        s = [scores(run_rows(r)) for r in members]
        acc, acc_std = _mean_std([x["accuracy"] for x in s])
        f1, f1_std = _mean_std([x["macro_f1"] for x in s])
        data, label = GROUPS.get(group, ("", group))
        out.append({"group": group, "data": data, "label": label, "runs": members, "seeds": len(members),
                    "accuracy": acc, "accuracy_std": acc_std, "macro_f1": f1, "macro_f1_std": f1_std})
    return sorted(out, key=lambda g: (g["data"] != "Open Images (v2)", -g["macro_f1"]))


def experiments():
    keep = ["run", "exp", "optim", "lr", "aug", "seed", "lpft", "head_lr_mult", "schedule",
            "best_epoch", "best_val_f1", "dev_recall", "score", "minutes"]
    return [{k: r.get(k, "") for k in keep} for r in read_csv(RESULTS / "experiments.csv")]


def errors():
    return read_csv(RESULTS / "analysis" / "errors.csv")


def threshold():
    return [{k: float(v) for k, v in r.items()} for r in read_csv(RESULTS / "analysis" / "threshold.csv")]


def experiments_markdown():
    return (ROOT / "EXPERIMENTS.md").read_text()
