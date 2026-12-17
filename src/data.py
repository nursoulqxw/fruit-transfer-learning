import random

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

IMAGE_SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def get_transforms(aug="none"):
    # aug: none | geo | color | full | strong
    if aug == "none":
        steps = [transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))]
    else:
        if aug in ("geo", "full"):
            steps = [transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.6, 1.0))]
        elif aug == "strong":
            steps = [transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.25, 1.0))]
        else:  # color
            steps = [transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))]
        if aug in ("geo", "full", "strong"):
            steps += [transforms.RandomHorizontalFlip(), transforms.RandomRotation(20)]
        if aug in ("color", "full", "strong"):
            steps += [transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.02)]
    return transforms.Compose(steps + [transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


def take_fraction(ds, frac):
    # same photos for every seed; 25% is inside 50%, 50% is inside 100%
    rng = random.Random(42)
    keep = []
    for c in range(len(ds.classes)):
        idx = [i for i, t in enumerate(ds.targets) if t == c]
        rng.shuffle(idx)
        keep += idx[:max(1, round(len(idx) * frac))]
    return Subset(ds, sorted(keep))


def get_train_val_loaders(root="data/train_val", batch_size=32, aug="none", seed=42, train_frac=1.0):
    train_ds = datasets.ImageFolder(f"{root}/train", transform=get_transforms(aug))
    val_ds = datasets.ImageFolder(f"{root}/val", transform=get_transforms("none"))
    classes = train_ds.classes
    if train_frac < 1.0:
        train_ds = take_fraction(train_ds, train_frac)
    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              generator=g, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2)
    return train_loader, val_loader, classes


def get_eval_loader(root, classes, batch_size=32):
    # works when the folder has only some of the classes (dev: apple, lemon, pear):
    # label numbers are taken from the full class list, not from the folder
    ds = datasets.ImageFolder(root, transform=get_transforms("none"))
    ds.samples = [(path, classes.index(ds.classes[t])) for path, t in ds.samples]
    ds.targets = [t for _, t in ds.samples]
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2)
    return loader, ds


def get_test_loader(root="data/test", batch_size=32):
    test_ds = datasets.ImageFolder(root, transform=get_transforms("none"))
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    return test_loader, test_ds