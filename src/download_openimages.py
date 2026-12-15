"""Download real-scene fruit photos from Open Images V7 for train and val.

Images: CC BY 2.0 (authors listed by Open Images), labels: CC BY 4.0.
Source: https://storage.googleapis.com/openimages/web/index.html
"""
import os
import random
import shutil

import fiftyone.zoo as foz

DST = "data/train_val_oi"
PER_CLASS = 400        # images asked from Open Images per class
VAL_SHARE = 0.2        # 20% of the kept images go to val
SEED = 42

# my class name -> Open Images class name
CLASSES = {
    "apple": "Apple",
    "banana": "Banana",
    "clementine": "Clementine",
    "grape": "Grape",
    "lemon": "Lemon (plant)",
    "mandarin": "Mandarin orange",
    "pear": "Pear",
}
OI_NAMES = set(CLASSES.values())


def main():
    random.seed(SEED)
    for cls, oi_name in CLASSES.items():
        ds = foz.load_zoo_dataset(
            "open-images-v7",
            split="train",
            label_types=["classifications"],
            classes=[oi_name],
            max_samples=PER_CLASS,
            shuffle=True,
            seed=SEED,
            dataset_name=f"oi_{cls}",
        )
        # keep a photo only if, of my 7 classes, it shows this one class alone
        paths = []
        for sample in ds:
            labels = {c.label for c in sample.positive_labels.classifications}
            if labels & OI_NAMES == {oi_name}:
                paths.append(sample.filepath)

        random.shuffle(paths)
        n_val = int(len(paths) * VAL_SHARE)
        for split, part in [("val", paths[:n_val]), ("train", paths[n_val:])]:
            out_dir = os.path.join(DST, split, cls)
            os.makedirs(out_dir, exist_ok=True)
            for p in part:
                shutil.copy(p, out_dir)
        print(f"{cls:10} kept {len(paths):4}  train {len(paths) - n_val:4}  val {n_val:4}")


if __name__ == "__main__":
    main()
