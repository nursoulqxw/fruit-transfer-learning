"""Live demo: one photo -> top-3 classes, with an optional "not sure" threshold.

Usage: python src/demo.py path/to/photo.jpg --threshold 0.8
"""
import argparse

import torch
from PIL import Image, ImageOps

from data import get_transforms
from models import build_model

CLASSES = ["apple", "banana", "clementine", "grape", "lemon", "mandarin", "pear"]  # ImageFolder order (alphabetical)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--run", default="conf_sgd_strong_seed2")
    parser.add_argument("--model", default="resnet18_finetune")
    parser.add_argument("--threshold", type=float, default=0.0)  # 0 = always answer
    parser.add_argument("--upright", action="store_true")  # apply the EXIF rotation (predict.py does not)
    args = parser.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = build_model(args.model, len(CLASSES))
    model.load_state_dict(torch.load(f"checkpoints/{args.run}.pt", map_location=device))
    model.to(device).eval()

    # same steps as predict.py on the test set: RGB -> resize 224x224 -> tensor -> ImageNet normalisation
    image = Image.open(args.image)
    if args.upright:  # phone photos are stored sideways with an EXIF "rotate" tag; ImageFolder ignores it
        image = ImageOps.exif_transpose(image)
    image = image.convert("RGB")
    x = get_transforms("none")(image).unsqueeze(0).to(device)  # add batch dimension: [1, 3, 224, 224]

    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0].cpu()

    top = probs.topk(3)
    for p, i in zip(top.values, top.indices):
        print(f"{CLASSES[i]:<11} {p:.3f}")
    best = float(top.values[0])
    if best < args.threshold:
        print(f"answer: not sure (top confidence {best:.3f} < threshold {args.threshold})")
    else:
        print(f"answer: {CLASSES[top.indices[0]]}")


if __name__ == "__main__":
    main()