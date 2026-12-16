import os

import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "MAMe_dataset.csv")
DATA_DIR = os.path.join(BASE_DIR, "data")


def compute_mean_std():
    # Computes the mean and std of the images
    df = pd.read_csv(CSV_PATH)
    files = df[df["Subset"] == "train"]["Image file"] # Use only the training set to compute mean and std

    channel_sum = np.zeros(3)
    channel_sq_sum = np.zeros(3)
    n_pixels = 0
    for filename in files:
        path = os.path.join(DATA_DIR, filename)
        if not os.path.exists(path):
            continue
        image = np.asarray(Image.open(path).convert("RGB"), dtype=np.float64) / 255.0  # [H, W, 3]
        pixels = image.reshape(-1, 3)  # one row per pixel, one column per channel
        channel_sum += pixels.sum(axis=0)
        channel_sq_sum += (pixels ** 2).sum(axis=0)
        n_pixels += pixels.shape[0]

    mean = channel_sum / n_pixels
    std = np.sqrt(channel_sq_sum / n_pixels - mean ** 2)
    return mean.tolist(), std.tolist()


def get_transforms(mean, std):
    normalize = transforms.Normalize(mean=mean, std=std)

    train_transform = transforms.Compose([
        transforms.ToTensor(),  # PIL image (256x256) -> tensor of shape [3, 256, 256] in [0, 1]
        normalize,
    ])

    eval_transform = transforms.Compose([
        transforms.ToTensor(),
        normalize,
    ])
    return train_transform, eval_transform


def get_transforms_with_data_augmentation(mean, std):
    normalize = transforms.Normalize(mean=mean, std=std)

    # The label is the artistic medium, so texture and colour carry the signal.
    # Geometry and occlusion are augmented strongly; colour and fine texture only
    # mildly (no hue shift, grayscale, blur, posterize or solarize).
    train_transform = transforms.Compose([
        # Random crop of 50-100% of the image, resized back to 256x256. Forces the
        # model to recognise the medium from any region, not the whole composition.
        transforms.RandomResizedCrop(
            256, scale=(0.5, 1.0), ratio=(3 / 4, 4 / 3),
            interpolation=transforms.InterpolationMode.BILINEAR
        ),
        transforms.RandomHorizontalFlip(p=0.5),
        # Medium is orientation-independent, so vertical flips are label-preserving
        transforms.RandomVerticalFlip(p=0.2),
        transforms.RandomApply([
            transforms.RandomRotation(
                degrees=15, interpolation=transforms.InterpolationMode.BILINEAR
            )
        ], p=0.3),
        # Lighting / photography differences between museums
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.15),
        transforms.ToTensor(),  # From image 256x256 to tensor of shape [3, 256, 256]
        normalize,
        # Erase a random rectangle (after normalisation, so fill 0 = mean colour)
        transforms.RandomErasing(p=0.25, scale=(0.02, 0.15), ratio=(0.3, 3.3), value=0),
    ])

    eval_transform = transforms.Compose([
        transforms.ToTensor(),  # From image 256x256 to tensor of shape [3, 256, 256]
        normalize,
    ])
    return train_transform, eval_transform


class MAMeDataset(Dataset):
    def __init__(self, subset, transform=None):
        df = pd.read_csv(CSV_PATH)
        df["Medium"] = df["Medium"].str.strip().str.lower()

        # Get an integer value for each class
        self.classes = sorted(df["Medium"].unique())
        self.class_to_idx = {name: i for i, name in enumerate(self.classes)}

        # Filter the dataset to only include the specified subset and existing image files
        df = df[df["Subset"] == subset]
        df = df[df["Image file"].apply(lambda f: os.path.exists(os.path.join(DATA_DIR, f)))]

        self.files = df["Image file"].tolist()
        self.labels = [self.class_to_idx[m] for m in df["Medium"]]
        self.transform = transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        image = Image.open(os.path.join(DATA_DIR, self.files[idx])).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, self.labels[idx]