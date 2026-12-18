"""Calibrate the "is this a fruit at all?" gate used by the website (src/predictor.py).

The gate is the original ImageNet ResNet18 (before my fine-tuning). Fruit score = the total ImageNet probability
of produce classes (vegetables, fruits, acorn, hip, buckeye). The test set is NOT used here.
  positives: my 50 dev photos + Open Images validation photos labelled with exactly one of my 7 fruits
  negatives: Open Images validation photos of laptops, phones, mugs, books, tables, people with no food label
Usage: python src/calibrate_gate.py   (downloads ~150 photos to data/gate_calibration/, ~1 min)
"""
import collections
import csv
import glob
import os
import random
import subprocess
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageOps

from sklearn.metrics import roc_auc_score

from predictor import FruitGate, Predictor

DST = "data/gate_calibration"
LABELS_URL = "https://storage.googleapis.com/openimages/v7/oidv7-val-annotations-human-imagelabels.csv"
IMAGE_URL = "https://open-images-dataset.s3.amazonaws.com/validation/{}.jpg"
FRUITS = {"apple": "/m/014j1m", "banana": "/m/09qck", "clementine": "/m/0l7hb", "grape": "/m/0388q",
          "lemon": "/m/09k_b", "mandarin": "/m/01b4k8", "pear": "/m/061_f"}
NON_FRUIT = {"laptop": "/m/01c648", "phone": "/m/050k8", "mug": "/m/02jvh9", "book": "/m/0bt_c3",
             "table": "/m/04bcr3", "person": "/m/01g317"}
FOOD = set(FRUITS.values()) | {"/m/02wbm", "/m/02xwb", "/m/0f4s2w", "/m/0fszt", "/m/02y6n", "/m/0663v", "/m/0hkxq"}
PER_LABEL = 14
THRESHOLDS = [0.0005, 0.001, 0.002, 0.003, 0.005, 0.01]


def download_sample():
    csv_path = f"{DST}/val_labels.csv"
    os.makedirs(f"{DST}/pos", exist_ok=True)
    os.makedirs(f"{DST}/neg", exist_ok=True)
    if not os.path.exists(csv_path):
        subprocess.run(["curl", "-sL", LABELS_URL, "-o", csv_path], check=True)
    labels = collections.defaultdict(set)
    for r in csv.DictReader(open(csv_path)):
        if r["Confidence"] == "1":
            labels[r["ImageID"]].add(r["LabelName"])
    rng = random.Random(0)
    jobs = []
    for name, lab in FRUITS.items():
        ids = sorted(i for i, l in labels.items() if lab in l and len(l & set(FRUITS.values())) == 1)
        rng.shuffle(ids)
        jobs += [("pos", name, i) for i in ids[:PER_LABEL]]
    for name, lab in NON_FRUIT.items():
        ids = sorted(i for i, l in labels.items() if lab in l and not (l & FOOD))
        rng.shuffle(ids)
        jobs += [("neg", name, i) for i in ids[:PER_LABEL]]

    def fetch(job):
        kind, name, image_id = job
        path = f"{DST}/{kind}/{name}_{image_id}.jpg"
        if not os.path.exists(path):
            try:
                urllib.request.urlretrieve(IMAGE_URL.format(image_id), path)
            except Exception:  # photo removed from Open Images
                pass

    with ThreadPoolExecutor(16) as pool:
        list(pool.map(fetch, jobs))


def main():
    download_sample()
    gate = FruitGate()
    sets = {"dev (own photos)": glob.glob("data/dev/*/*.jpg"), "Open Images fruit": glob.glob(f"{DST}/pos/*.jpg"),
            "Open Images non-fruit": glob.glob(f"{DST}/neg/*.jpg")}
    # photos are rotated upright by their EXIF tag first, as the website does by default
    scores = {k: np.array([gate.check(ImageOps.exif_transpose(Image.open(p)))["fruit_score"] for p in sorted(v)])
              for k, v in sets.items()}
    rows = []
    for t in THRESHOLDS:
        row = {"threshold": t}
        for k, s in scores.items():
            row[k] = float(np.mean(s < t))  # share sent to "not a fruit"
        rows.append(row)
        print(f"t={t:<6} fruit wrongly rejected: dev {row['dev (own photos)']:.0%}, Open Images fruit "
              f"{row['Open Images fruit']:.0%} | non-fruit caught {row['Open Images non-fruit']:.0%}")
    with open("results/analysis/gate_calibration.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print({k: len(v) for k, v in scores.items()})

    # compare: how well does my own model's confidence (max softmax) separate fruit from non-fruit?
    model = Predictor("checkpoints/conf_sgd_strong_seed2.pt", gate=False)
    conf = {k: np.array([model.predict(Image.open(p))["top_k"][0]["prob"] for p in sorted(v)]) for k, v in sets.items()}
    y = np.r_[np.ones(len(scores["dev (own photos)"]) + len(scores["Open Images fruit"])), np.zeros(len(scores["Open Images non-fruit"]))]
    order = ["dev (own photos)", "Open Images fruit", "Open Images non-fruit"]
    print(f"AUC fruit vs non-fruit: gate fruit score {roc_auc_score(y, np.concatenate([scores[k] for k in order])):.3f}, "
          f"my model's max softmax {roc_auc_score(y, np.concatenate([conf[k] for k in order])):.3f}")


if __name__ == "__main__":
    main()
