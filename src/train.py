import argparse
import csv
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, recall_score

from data import get_eval_loader, get_train_val_loaders
from models import build_model, head_of

DEFAULT_LR = {"small_cnn": 1e-3, "resnet18_frozen": 1e-3, "resnet18_finetune": 1e-4,
              "resnet50_finetune": 1e-4, "efficientnet_b0_finetune": 1e-4}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def run_epoch(model, loader, loss_fn, device, optimizer=None, scheduler=None):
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
                if scheduler is not None:
                    scheduler.step()
            total_loss += loss.item() * images.size(0)
            all_preds += logits.argmax(1).tolist()
            all_labels += labels.tolist()
    n = len(all_labels)
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="macro")
    return total_loss / n, acc, f1, all_preds, all_labels


def make_optimizer(model, args, lr):
    head = list(head_of(model).parameters())
    head_ids = {id(p) for p in head}
    body = [p for p in model.parameters() if id(p) not in head_ids]
    groups = [{"params": body, "lr": lr}, {"params": head, "lr": lr * args.head_lr_mult}]
    if args.optim == "adam":
        return torch.optim.Adam(groups, lr=lr)
    if args.optim == "adamw":
        return torch.optim.AdamW(groups, lr=lr, weight_decay=args.wd)
    return torch.optim.SGD(groups, lr=lr, momentum=0.9)


def warmup_cosine(steps_per_epoch, epochs):
    warmup, total = steps_per_epoch, steps_per_epoch * epochs
    def factor(step):
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / (total - warmup)))
    return factor


def set_body_trainable(model, trainable):
    head_ids = {id(p) for p in head_of(model).parameters()}
    for p in model.parameters():
        if id(p) not in head_ids:
            p.requires_grad = trainable


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=list(DEFAULT_LR))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--augment", action="store_true", help="old flag, same as --aug full")
    parser.add_argument("--aug", default=None, choices=["none", "geo", "color", "full", "strong"])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--data", default="data/train_val")
    parser.add_argument("--tag", default="", help="prefix for run name, e.g. v2_")
    # new for the experiment protocol (EXPERIMENTS.md)
    parser.add_argument("--name", default=None, help="run name, e.g. e01_adam_1e-3")
    parser.add_argument("--exp", default="", help="experiment id, e.g. E01")
    parser.add_argument("--optim", default="adam", choices=["adam", "adamw", "sgd"])
    parser.add_argument("--wd", type=float, default=0.01, help="weight decay, AdamW only")
    parser.add_argument("--head_lr_mult", type=float, default=1.0, help="head lr = lr * this")
    parser.add_argument("--schedule", default="constant", choices=["constant", "cosine"])
    parser.add_argument("--lpft", type=int, default=0, help="first N epochs train only the head")
    parser.add_argument("--label_smoothing", type=float, default=0.0)
    parser.add_argument("--train_frac", type=float, default=1.0)
    parser.add_argument("--dev", default="data/dev")
    args = parser.parse_args()

    aug = args.aug or ("full" if args.augment else "none")
    lr = args.lr or DEFAULT_LR[args.model]
    run_name = args.name or f"{args.tag}{args.model}_aug{int(aug != 'none')}_seed{args.seed}"
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_loader, val_loader, classes = get_train_val_loaders(
        root=args.data, batch_size=args.batch_size, aug=aug, seed=args.seed,
        train_frac=args.train_frac)
    model = build_model(args.model, len(classes)).to(device)
    optimizer = make_optimizer(model, args, lr)
    scheduler = None
    if args.schedule == "cosine":
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, warmup_cosine(len(train_loader), args.epochs))
    loss_fn = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    if args.lpft > 0:
        set_body_trainable(model, False)

    os.makedirs("results/history", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)
    history, best_f1, best_epoch = [], -1.0, 0
    start = time.time()

    for epoch in range(1, args.epochs + 1):
        if args.lpft > 0 and epoch == args.lpft + 1:
            set_body_trainable(model, True)
            print("lpft: whole network is trainable from now on")
        tr_loss, tr_acc, _, _, _ = run_epoch(model, train_loader, loss_fn, device, optimizer, scheduler)
        va_loss, va_acc, va_f1, _, _ = run_epoch(model, val_loader, loss_fn, device)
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
    gpu = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"

    # dev: best checkpoint (chosen on val) on my new phone photos
    dev_recall = None
    if os.path.isdir(args.dev):
        model.load_state_dict(torch.load(f"checkpoints/{run_name}.pt", map_location=device))
        dev_loader, dev_ds = get_eval_loader(args.dev, classes, args.batch_size)
        _, _, _, preds, labels = run_epoch(model, dev_loader, loss_fn, device)
        present = sorted(set(labels))
        dev_recall = recall_score(labels, preds, labels=present, average="macro", zero_division=0)
        os.makedirs("results/dev_predictions", exist_ok=True)
        with open(f"results/dev_predictions/{run_name}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["path", "true", "pred"])
            for (path, _), t, p in zip(dev_ds.samples, labels, preds):
                w.writerow([path, classes[t], classes[p]])

    if args.name is None:  # old runs: same log as before
        log_path = "results/experiment_log.csv"
        new_file = not os.path.exists(log_path)
        with open(log_path, "a", newline="") as f:
            w = csv.writer(f)
            if new_file:
                w.writerow(["run", "model", "seed", "augment", "lr", "epochs", "best_epoch",
                            "best_val_f1", "minutes", "device", "torch", "notes"])
            w.writerow([run_name, args.model, args.seed, aug != "none", lr, args.epochs,
                        best_epoch, round(best_f1, 4), round(minutes, 2), gpu,
                        torch.__version__, ""])
    else:  # protocol runs: every setting goes into the log
        log_path = "results/experiments.csv"
        row = {"run": run_name, **vars(args), "aug": aug, "lr": lr, "best_epoch": best_epoch,
               "best_val_f1": round(best_f1, 4),
               "dev_recall": None if dev_recall is None else round(dev_recall, 4),
               "score": None if dev_recall is None else round((best_f1 + dev_recall) / 2, 4),
               "minutes": round(minutes, 2), "device": gpu, "torch": torch.__version__}
        for k in ("augment", "name", "tag", "data", "dev"):
            row.pop(k)
        new_file = not os.path.exists(log_path)
        with open(log_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new_file:
                w.writeheader()
            w.writerow(row)

    msg = f"done: best val_f1 {best_f1:.3f} at epoch {best_epoch}"
    if dev_recall is not None:
        msg += f" | dev_recall {dev_recall:.3f} | score {(best_f1 + dev_recall) / 2:.3f}"
    print(msg)


if __name__ == "__main__":
    main()