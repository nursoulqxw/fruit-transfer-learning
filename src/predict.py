import argparse
import csv
import os

import torch

from data import get_test_loader
from models import build_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--model", default=None)  # needed for new run names like conf_sgd_strong_seed0 67 anau mnau
    args = parser.parse_args()

    model_name = args.model or args.run.split("_aug")[0].removeprefix("v2_")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    test_loader, test_ds = get_test_loader()
    classes = test_ds.classes
    model = build_model(model_name, len(classes))
    model.load_state_dict(torch.load(f"checkpoints/{args.run}.pt", map_location=device))
    model.to(device).eval()

    rows, i = [], 0
    with torch.no_grad():
        for images, labels in test_loader:
            probs = torch.softmax(model(images.to(device)), dim=1).cpu()
            for p, y in zip(probs, labels):
                path = test_ds.samples[i][0]
                i += 1
                pred = int(p.argmax())
                rows.append([path, classes[y], classes[pred], round(float(p[pred]), 4)]
                            + [round(float(v), 4) for v in p])

    os.makedirs("results/predictions", exist_ok=True)
    out = f"results/predictions/{args.run}.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "true", "pred", "confidence"] + [f"p_{c}" for c in classes])
        w.writerows(rows)
    print(f"saved {len(rows)} predictions to {out}")


if __name__ == "__main__":
    main()