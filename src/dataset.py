"""TNMammo dataset loaders — single-view and multi-view."""

import os
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T

DENSITY_CLASSES = ["A", "B", "C", "D"]
LABEL_TO_IDX = {c: i for i, c in enumerate(DENSITY_CLASSES)}
IDX_TO_LABEL = {i: c for c, i in LABEL_TO_IDX.items()}
VIEWS = ["left_cc", "left_mlo", "right_cc", "right_mlo"]


def get_transforms(train: bool, img_size: int = 224):
    if train:
        return T.Compose([
            T.Resize((img_size, img_size)),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.RandomRotation(10),
            T.ColorJitter(brightness=0.2, contrast=0.2),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    return T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


class TNMammoDataset(Dataset):
    """Single-view loader. `view` is one of VIEWS."""

    def __init__(self, df: pd.DataFrame, images_dir: str, view: str = "left_cc", transform=None):
        assert view in VIEWS, f"view must be one of {VIEWS}"
        self.df = df.reset_index(drop=True)
        self.images_dir = images_dir
        self.view = view
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.images_dir, str(row["ID"]), f"{self.view}.jpg")
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, LABEL_TO_IDX[row["Labels"]], str(row["ID"])


class TNMammoMultiViewDataset(Dataset):
    """Multi-view loader — returns a list of 4 tensors (L-CC, L-MLO, R-CC, R-MLO)."""

    def __init__(self, df: pd.DataFrame, images_dir: str, transform=None):
        self.df = df.reset_index(drop=True)
        self.images_dir = images_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        views = []
        for view in VIEWS:
            img_path = os.path.join(self.images_dir, str(row["ID"]), f"{view}.jpg")
            image = Image.open(img_path).convert("RGB")
            if self.transform:
                image = self.transform(image)
            views.append(image)
        return views, LABEL_TO_IDX[row["Labels"]], str(row["ID"])
