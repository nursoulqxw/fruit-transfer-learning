import argparse
import csv
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score

from data import get_train_val_loaders
from models import build_model

DEFAULT_LR = {"small_cnn": 1e-3, "resnet18_frozen": 1e-3, "resnet18_finetune": 1e-4}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, all_preds, all_labels = 0.0, [], []
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = loss_fn(logits, labels)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * images.size(0)
            all_preds += logits.argmax(1).tolist()
            all_labels += labels.tolist()
    n = len(all_labels)
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="macro")
    return total_loss / n, acc, f1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=list(DEFAULT_LR))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--data", default="data/train_val")
    parser.add_argument("--tag", default="", help="prefix for run name, e.g. v2_")
    args = parser.parse_args()

    lr = args.lr or DEFAULT_LR[args.model]
    run_name = f"{args.tag}{args.model}_aug{int(args.augment)}_seed{args.seed}"
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_loader, val_loader, classes = get_train_val_loaders(
        root=args.data, batch_size=args.batch_size, augment=args.augment, seed=args.seed)
    model = build_model(args.model, len(classes)).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    os.makedirs("results/history", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)
    history, best_f1, best_epoch = [], -1.0, 0
    start = time.time()

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc, _ = run_epoch(model, train_loader, loss_fn, device, optimizer)
        va_loss, va_acc, va_f1 = run_epoch(model, val_loader, loss_fn, device)
        history.append([epoch, tr_loss, tr_acc, va_loss, va_acc, va_f1])
        print(f"epoch {epoch:2} train_loss {tr_loss:.4f} val_loss {va_loss:.4f} "
              f"val_acc {va_acc:.3f} val_f1 {va_f1:.3f}")
        if va_f1 > best_f1:
            best_f1, best_epoch = va_f1, epoch
            torch.save(model.state_dict(), f"checkpoints/{run_name}.pt")

    minutes = (time.time() - start) / 60
    with open(f"results/history/{run_name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "val_f1"])
        w.writerows(history)

    log_path = "results/experiment_log.csv"
    new_file = not os.path.exists(log_path)
    with open(log_path, "a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["run", "model", "seed", "augment", "lr", "epochs", "best_epoch",
                        "best_val_f1", "minutes", "device", "torch", "notes"])
        gpu = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
        w.writerow([run_name, args.model, args.seed, args.augment, lr, args.epochs,
                    best_epoch, round(best_f1, 4), round(minutes, 2), gpu,
                    torch.__version__, ""])
    print(f"done: best val_f1 {best_f1:.3f} at epoch {best_epoch}")


if __name__ == "__main__":
    main()