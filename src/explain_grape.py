"""E12c: why are black grapes on my test photos called apple / banana / pear?

Diagnosis only: the final model and the test set are not changed, no setting is chosen here.
1. every grape test photo: prediction as fed in the test run, upright (EXIF), and cropped around the dark berries
2. control: one berry repeated k x k times (does the number of berries alone make it "grape"?)
3. Grad-CAM on layer4: which part of the photo the answer comes from

Usage: python src/explain_grape.py   -> results/analysis/grape_probe.csv, grape_gradcam.png
"""
import csv
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

from data import get_transforms
from models import build_model
from predictor import CLASSES

GRAPE = CLASSES.index("grape")
OUT = "results/analysis"
# berries visible in each single-fruit grape photo (counted by hand from the photos)
BERRIES = {"IMG_6522": "bunch", "IMG_6523": "bunch", "IMG_6524": "8", "IMG_6525": "~10 in a cup",
           "IMG_6526": "1", "IMG_6527": "3", "IMG_6528": "1", "IMG_6529": "1", "IMG_6530": "3",
           "IMG_6531": "3", "IMG_6532": "1", "IMG_6533": "1", "IMG_6417": "1"}

model = build_model("resnet18_finetune", len(CLASSES))
model.load_state_dict(torch.load("checkpoints/conf_sgd_strong_seed2.pt", map_location="cpu"))
model.eval()
transform = get_transforms("none")


def probs(image):
    with torch.no_grad():
        return torch.softmax(model(transform(image.convert("RGB")).unsqueeze(0)), dim=1)[0].numpy()


def crop_dark(image):
    """Square crop around the dark pixels (the black berries), with a margin."""
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    ys, xs = np.where(gray < 60)
    if len(xs) < 50:
        return image
    x0, x1 = np.percentile(xs, [2, 98])
    y0, y1 = np.percentile(ys, [2, 98])
    cx, cy, side = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) * 1.6 + 40
    return image.crop((int(max(0, cx - side / 2)), int(max(0, cy - side / 2)),
                       int(min(image.width, cx + side / 2)), int(min(image.height, cy + side / 2))))


features = {}
model.layer4.register_forward_hook(lambda module, inp, out: features.__setitem__("a", out))


def grad_cam(image, cls):
    out = model(transform(image.convert("RGB")).unsqueeze(0))
    a = features["a"]
    a.retain_grad()
    model.zero_grad()
    out[0, cls].backward()
    weights = a.grad.mean(dim=(2, 3), keepdim=True)          # how much each feature map pushes this class
    cam = F.relu((weights * a).sum(dim=1, keepdim=True))      # weighted sum of the 7x7 feature maps
    cam = F.interpolate(cam, size=(224, 224), mode="bilinear")[0, 0].detach().numpy()
    return cam / (cam.max() + 1e-8)


def main():
    multi = {r["path"]: int(r["multi"]) for r in csv.DictReader(open("data/test_multi_fruit.csv"))}
    rows = []
    for path in sorted(glob.glob("data/test/grape/*.jpg")):
        raw = Image.open(path)
        raw.load()
        upright = ImageOps.exif_transpose(raw)
        name = os.path.basename(path)[:-4]
        row = {"photo": name, "several_fruits": multi[path], "berries": BERRIES.get(name, "")}
        for key, image in [("as_fed", raw), ("upright", upright), ("crop", crop_dark(upright))]:
            p = probs(image)
            row[f"{key}_pred"], row[f"{key}_p_grape"] = CLASSES[p.argmax()], round(float(p[GRAPE]), 3)
        rows.append(row)
    with open(f"{OUT}/grape_probe.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    print(f"{'photo':9} {'berries':12} {'as fed':16} {'upright':16} {'crop':16}")
    for r in rows:
        if r["berries"]:
            print(f"{r['photo']:9} {r['berries']:12} " + " ".join(
                f"{r[k + '_pred']:7} {r[k + '_p_grape']:.2f}  " for k in ["as_fed", "upright", "crop"]))
    groups = {"bunch or >= 8 berries": [r for r in rows if r["berries"] in ("bunch", "8", "~10 in a cup")],
              "1-3 loose berries": [r for r in rows if r["berries"] in ("1", "3")],
              "with other fruit": [r for r in rows if r["several_fruits"]]}
    for g, rs in groups.items():
        print(f"{g:22} n={len(rs):2}  correct as fed {sum(r['as_fed_pred'] == 'grape' for r in rs)}, "
              f"upright {sum(r['upright_pred'] == 'grape' for r in rs)}, crop {sum(r['crop_pred'] == 'grape' for r in rs)}")

    print("\ncontrol: one berry repeated k x k times -> p(grape)")
    for name in ["IMG_6526", "IMG_6529"]:
        berry = crop_dark(ImageOps.exif_transpose(Image.open(f"data/test/grape/{name}.jpg"))).convert("RGB").resize((160, 160))
        line = []
        for k in [1, 2, 3, 4]:
            tiled = Image.new("RGB", (160 * k, 160 * k))
            for i in range(k):
                for j in range(k):
                    tiled.paste(berry, (160 * i, 160 * j))
            p = probs(tiled)
            line.append(f"k={k}: {p[GRAPE]:.2f} ({CLASSES[p.argmax()]})")
        print(name, " | ".join(line))

    names = ["IMG_6522", "IMG_6524", "IMG_6526", "IMG_6528", "IMG_6532", "IMG_6370"]
    fig, axes = plt.subplots(2, len(names), figsize=(3 * len(names), 6.4))
    for k, name in enumerate(names):
        image = Image.open(f"data/test/grape/{name}.jpg")
        image.load()  # as fed in the test run
        p = probs(image)
        base = np.asarray(image.convert("RGB").resize((224, 224))) / 255
        for row, cls in enumerate([int(p.argmax()), GRAPE]):
            ax = axes[row, k]
            ax.imshow(base)
            ax.imshow(grad_cam(image, cls), cmap="jet", alpha=0.45)
            ax.axis("off")
            title = f"{name}\nwhy '{CLASSES[cls]}' ({p[cls]:.2f})" if row == 0 else f"evidence for 'grape' ({p[GRAPE]:.2f})"
            ax.set_title(title, fontsize=9)
    plt.suptitle("Grad-CAM, final model (seed 2): red = the part of the photo that pushes the class up", fontsize=11)
    plt.tight_layout()
    plt.savefig(f"{OUT}/grape_gradcam.png", dpi=110)
    print(f"\nsaved {OUT}/grape_probe.csv and {OUT}/grape_gradcam.png")


if __name__ == "__main__":
    main()
