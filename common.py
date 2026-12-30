"""Shared settings, data loading and preprocessing."""
import random
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

CLASSES = ["CNV", "DME", "DRUSEN", "NORMAL"]
MODELS = ["custom", "resnet18", "vgg16", "mobilenet_v2", "densenet121"]
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
EVAL_TF = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize(MEAN, STD)])
TRAIN_TF = T.Compose([
    T.Resize((224, 224)),
    T.RandomHorizontalFlip(),
    T.RandomAffine(degrees=10, scale=(0.9, 1.1), fill=0),
    T.ColorJitter(brightness=0.2, contrast=0.2),
    T.ToTensor(),
    T.Normalize(MEAN, STD),
])


def seed_all(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def is_valid(path):
    """Return False for corrupted or unreadable images."""
    try:
        with Image.open(path) as image:
            image.verify()
        return True
    except Exception:
        return False


def patient_id(path):
    """CNV-1016042-1.jpeg -> 1016042; otherwise the file is its own group."""
    match = re.match(r"[A-Za-z]+-(\d+)-\d+", path.stem)
    return match.group(1) if match else str(path)


def scan(folder):
    """List (path, label) pairs from folder/CLASS/*.jpeg."""
    items = []
    for label, name in enumerate(CLASSES):
        for path in sorted(Path(folder, name).glob("*")):
            if path.suffix.lower() in {".jpg", ".jpeg", ".png"} and is_valid(path):
                items.append((path, label))
    if not items:
        raise FileNotFoundError(f"No images found in {folder}")
    return items


def split_data(root, val_fraction=0.1, limit=None, seed=42):
    """Patient-wise train/val/test split that avoids data leakage."""
    test = scan(Path(root, "test"))
    test_patients = {patient_id(p) for p, _ in test}
    pool = [x for x in scan(Path(root, "train"))
            if patient_id(x[0]) not in test_patients]
    patients = sorted({patient_id(p) for p, _ in pool})
    random.Random(seed).shuffle(patients)
    val_ids = set(patients[:max(1, int(len(patients) * val_fraction))])
    train = [x for x in pool if patient_id(x[0]) not in val_ids]
    val = [x for x in pool if patient_id(x[0]) in val_ids]
    if limit:  # cap images per class in train for quick experiments
        random.Random(seed).shuffle(train)
        train = [x for c in range(4)
                 for x in [i for i in train if i[1] == c][:limit]]
    return train, val, test


class OCTDataset(Dataset):
    def __init__(self, items, transform):
        self.items, self.transform = items, transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        path, label = self.items[index]
        with Image.open(path) as image:
            return self.transform(image.convert("RGB")), label
