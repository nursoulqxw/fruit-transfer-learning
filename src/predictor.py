"""Load the trained model once and classify single photos. Used by the web app (app/main.py).

Two steps, like many real systems: a gate ("is this a fruit at all?") and then the specialist (which of my 7 fruits).
"""
import time

import torch
from PIL import Image, ImageOps
from torchvision.models import ResNet18_Weights, resnet18

from data import get_transforms
from models import build_model

CLASSES = ["apple", "banana", "clementine", "grape", "lemon", "mandarin", "pear"]  # ImageFolder order (alphabetical)

# ImageNet classes that are produce: 936-957 (cabbage ... pomegranate) and 987-990 (corn, acorn, hip, buckeye).
# ImageNet has no pear and no grape, so the gate sums all of them instead of asking for one exact fruit.
PRODUCE = list(range(936, 958)) + list(range(987, 991))
GATE_THRESHOLD = 0.003  # chosen in src/calibrate_gate.py on dev + Open Images photos, not on the test set


class FruitGate:
    """The original ImageNet ResNet18 (before fine-tuning): it knows 1000 classes, including non-fruit ones."""

    def __init__(self, device="cpu"):
        weights = ResNet18_Weights.IMAGENET1K_V1
        self.model = resnet18(weights=weights).to(device).eval()
        self.categories = weights.meta["categories"]
        self.transform = get_transforms("none")
        self.device = device

    @torch.no_grad()
    def check(self, image: Image.Image, threshold=GATE_THRESHOLD):
        x = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        p = torch.softmax(self.model(x), dim=1)[0].cpu()
        score = float(p[PRODUCE].sum())  # total probability of "some fruit or vegetable"
        top = p.topk(3)
        return {"is_fruit": score >= threshold, "fruit_score": round(score, 4),
                "imagenet_top3": [{"label": self.categories[i], "prob": round(float(q), 4)} for q, i in zip(top.values, top.indices)]}


class Predictor:
    def __init__(self, checkpoint, model_name="resnet18_finetune", device="cpu", gate=True):
        self.device = device
        self.model = build_model(model_name, len(CLASSES))
        self.model.load_state_dict(torch.load(checkpoint, map_location=device))
        self.model.to(device).eval()  # eval: BatchNorm uses its saved statistics, no dropout
        self.transform = get_transforms("none")  # same steps as the test set: resize 224x224, ImageNet normalisation
        self.gate = FruitGate(device) if gate else None

    @torch.no_grad()
    def predict(self, image: Image.Image, threshold=0.0, upright=True, k=3, use_gate=True, gate_threshold=GATE_THRESHOLD):
        start = time.perf_counter()
        if upright:  # phone photos are stored sideways with an EXIF "rotate" tag
            image = ImageOps.exif_transpose(image)
        x = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)  # [1, 3, 224, 224]
        probs = torch.softmax(self.model(x), dim=1)[0].cpu()
        top = probs.topk(k)
        top_k = [{"label": CLASSES[i], "prob": round(float(p), 4)} for p, i in zip(top.values, top.indices)]

        gate = self.gate.check(image, gate_threshold) if (use_gate and self.gate) else None
        if gate and not gate["is_fruit"]:
            status, answer = "not_a_fruit", "not a fruit"   # a valid result, not an error: the photo is fine
        elif top_k[0]["prob"] < threshold:
            status, answer = "not_sure", "not sure"
        else:
            status, answer = "ok", top_k[0]["label"]
        return {
            "status": status,
            "answer": answer,
            "confident": status == "ok",
            "threshold": threshold,
            "top_k": top_k,            # always returned, so a wrong gate decision can still be seen
            "gate": gate,
            "latency_ms": round((time.perf_counter() - start) * 1000, 1),
        }
