import os
import random
import shutil

SRC = "fruits-360-100x100"
DST = "data/train_val"
MAX_PER_CLASS = {"train": 600, "val": 150}
SEED = 42

CLASSES = {
    "banana": ["Banana 1", "Banana 2", "Banana 3", "Banana 4", "Banana Lady Finger 1"],
    "lemon": ["Lemon 1", "Lemon Meyer 1"],
    "mandarin": ["Mandarine 1"],
    "clementine": ["Clementine 1"],
    "grape": ["Grape Blue 1"],
    "apple": "Apple ",
    "pear": "Pear ",
}


def find_folders(split_dir, rule):
    if isinstance(rule, list):
        return rule
    return [f for f in os.listdir(split_dir) if f.startswith(rule)]


def main():
    random.seed(SEED)
    for split, src_name in [("train", "Training"), ("val", "Test")]:
        split_dir = os.path.join(SRC, src_name)
        for cls, rule in CLASSES.items():
            files = []
            for folder in find_folders(split_dir, rule):
                folder_path = os.path.join(split_dir, folder)
                for name in os.listdir(folder_path):
                    files.append((folder, name))

            random.shuffle(files)
            files = files[:MAX_PER_CLASS[split]]

            out_dir = os.path.join(DST, split, cls)
            os.makedirs(out_dir, exist_ok=True)
            for folder, name in files:
                new_name = f"{folder}_{name}".replace(" ", "_")
                shutil.copy(os.path.join(split_dir, folder, name),
                            os.path.join(out_dir, new_name))
            print(f"{split:5} {cls:10} {len(files)}")


if __name__ == "__main__":
    main()