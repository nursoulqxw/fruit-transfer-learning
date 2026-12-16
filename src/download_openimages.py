"""Download real-scene fruit photos from Open Images V7 for train and val.

Uses the human-verified image-level labels of Open Images V7.
Images: CC BY 2.0 (authors listed by Open Images), labels: CC BY 4.0.
Source: https://storage.googleapis.com/openimages/web/index.html
"""
import os
import random
import subprocess
import time
import shutil
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

DST = "data/train_val_oi"
CACHE = "data/oi_cache"     # every downloaded image, before the split
PER_CLASS = 300        # at most this many photos per class
VAL_SHARE = 0.2        # 20% of the photos of each class go to val
SEED = 42

# my class name -> Open Images label id
CLASSES = {
    "apple": "/m/014j1m",
    "banana": "/m/09qck",
    "clementine": "/m/0l7hb",
    "grape": "/m/0388q",
    "lemon": "/m/09k_b",
    "mandarin": "/m/01b4k8",
    "pear": "/m/061_f",
}
ID_TO_CLASS = {v: k for k, v in CLASSES.items()}

LABELS_URL = "https://storage.googleapis.com/openimages/v7/oidv7-{}-annotations-human-imagelabels.csv"
IMAGE_URL = "https://open-images-dataset.s3.amazonaws.com/{}/{}.jpg"
SPLITS = ["train", "validation", "test"]   # Open Images splits, all used as one pool


def positive_labels(split):
    """Rows 'ImageID,Source,LabelName,1' for my 7 labels only (grep is much faster than Python)."""
    name = "val" if split == "validation" else split
    pattern = "|".join(f",{label},1" for label in CLASSES.values())
    cmd = f"curl -sL {LABELS_URL.format(name)} | grep -E '{pattern}'"
    out = subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout
    return [line.split(",") for line in out.splitlines()]


def is_valid_image(path):
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception:
        return False


def download(job):
    """Download one image. True if a valid image is on disk afterwards."""
    url, path = job
    if os.path.exists(path) and is_valid_image(path):
        return True
    for attempt in range(3):
        try:
            urllib.request.urlretrieve(url, path)
            if is_valid_image(path):
                return True
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):   # image removed from Open Images, do not retry
                break
            time.sleep(2 * (attempt + 1))
        except Exception:
            time.sleep(2 * (attempt + 1))
    if os.path.exists(path):
        os.remove(path)                # never keep a broken file
    return False


def download_class(cls, ids, image_split, pool):
    """Go through ids in order until PER_CLASS images are downloaded. Some are gone (404)."""
    out_dir = os.path.join(CACHE, cls)
    os.makedirs(out_dir, exist_ok=True)
    got, tried = [], 0
    while len(got) < PER_CLASS and tried < len(ids):
        batch = ids[tried:tried + 64]
        tried += len(batch)
        jobs = [(IMAGE_URL.format(image_split[i], i), os.path.join(out_dir, f"{i}.jpg"))
                for i in batch]
        for image_id, ok in zip(batch, pool.map(download, jobs)):
            if ok and len(got) < PER_CLASS:
                got.append(image_id)
    return got, tried


def main():
    random.seed(SEED)

    # 1. which of my 7 classes each image shows
    image_classes = defaultdict(set)
    image_split = {}
    for split in SPLITS:
        rows = positive_labels(split)
        print(f"{split:10} {len(rows)} label rows")
        for image_id, _source, label, _conf in rows:
            image_classes[image_id].add(ID_TO_CLASS[label])
            image_split[image_id] = split

    # 2. keep images with exactly one of my classes, so the label is not ambiguous
    per_class = defaultdict(list)
    for image_id, classes in sorted(image_classes.items()):
        if len(classes) == 1:
            per_class[classes.pop()].append(image_id)

    # 3. download in a random (seeded) order, then split 80/20 into train/val
    shutil.rmtree(DST, ignore_errors=True)
    with ThreadPoolExecutor(max_workers=16) as pool:
        for cls in CLASSES:
            ids = per_class[cls]
            random.shuffle(ids)
            got, tried = download_class(cls, ids, image_split, pool)
            n_val = int(len(got) * VAL_SHARE)
            for split, part in [("val", got[:n_val]), ("train", got[n_val:])]:
                out_dir = os.path.join(DST, split, cls)
                os.makedirs(out_dir, exist_ok=True)
                for image_id in part:
                    shutil.copy(os.path.join(CACHE, cls, f"{image_id}.jpg"), out_dir)
            print(f"{cls:10} labeled {len(ids):5}  tried {tried:5}  downloaded {len(got):4}  "
                  f"train {len(got) - n_val:4}  val {n_val:4}")


if __name__ == "__main__":
    main()
