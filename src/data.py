import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

IMAGE_SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def get_transforms(augment):
    if augment:
        return transforms.Compose([
            transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.6, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(20),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.02),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ])
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def get_train_val_loaders(root="data/train_val", batch_size=32, augment=False, seed=42):
    train_ds = datasets.ImageFolder(f"{root}/train", transform=get_transforms(augment))
    val_ds = datasets.ImageFolder(f"{root}/val", transform=get_transforms(False))
    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              generator=g, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2)
    return train_loader, val_loader, train_ds.classes


def get_test_loader(root="data/test", batch_size=32):
    test_ds = datasets.ImageFolder(root, transform=get_transforms(False))
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    return test_loader, test_ds