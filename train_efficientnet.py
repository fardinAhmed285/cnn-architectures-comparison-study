
import os
import csv
import time
import json
import argparse
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader
from torchvision import models

from dataset import (
    MAMeDataset,
    get_transforms_with_data_augmentation
)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

WEIGHTS_PATH = os.path.join(
    BASE_DIR,
    "efficientnet_b0_rwightman-7f5810bc.pth"
)

MODELS_DIR = os.path.join(BASE_DIR, "models", "efficientnet_b0")
RESULTS_DIR = os.path.join(BASE_DIR, "results", "efficientnet_b0")

SEED = 42
NUM_CLASSES = 29

DEFAULT_PATIENCE = 7
DEFAULT_MIN_DELTA = 0.002

# The pretrained weights expect inputs normalized with ImageNet statistics
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# REPRODUCIBILITY

def set_seed(seed=SEED):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# MODEL

def build_model(num_classes):

    if not os.path.isfile(WEIGHTS_PATH):
        raise FileNotFoundError(
            f"Pretrained weights not found: {WEIGHTS_PATH}"
        )

    print("Loading EfficientNet-B0 architecture...")

    model = models.efficientnet_b0(weights=None)

    print("Loading local ImageNet pretrained weights...")

    state_dict = torch.load(
        WEIGHTS_PATH,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state_dict)

    print("Pretrained weights loaded successfully.")

    # Replace the original ImageNet classifier.

    in_features = model.classifier[1].in_features

    model.classifier[1] = nn.Linear(
        in_features,
        num_classes
    )

    # Increase classifier dropout to reduce overfitting.

    model.classifier[0] = nn.Dropout(
        p=0.3,
        inplace=True
    )

    print(f"Classifier output classes: {num_classes}")
    print("Classifier dropout: 0.3")

    return model


# TRAINING

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device
):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()

        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_accuracy = 100.0 * correct / total

    return epoch_loss, epoch_accuracy


# VALIDATION

def validate(
    model,
    loader,
    criterion,
    device
):

    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            outputs = model(images)

            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()

            total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_accuracy = 100.0 * correct / total

    return epoch_loss, epoch_accuracy


# MAIN

def main():

    parser = argparse.ArgumentParser(
        description="Train EfficientNet-B0 on the MAMe dataset"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=50
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32
    )

    parser.add_argument(
        "--num-workers",
        type=int,
        default=8
    )

    parser.add_argument(
        "--backbone-lr",
        type=float,
        default=5e-5
    )

    parser.add_argument(
        "--head-lr",
        type=float,
        default=5e-4
    )

    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-3
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=DEFAULT_PATIENCE
    )

    parser.add_argument(
        "--min-delta",
        type=float,
        default=DEFAULT_MIN_DELTA
    )

    args = parser.parse_args()

    if args.epochs <= 0:
        raise ValueError("Epochs must be greater than zero.")

    if args.patience <= 0:
        raise ValueError("Patience must be greater than zero.")

    if args.min_delta < 0:
        raise ValueError("Minimum delta cannot be negative.")

    set_seed()

    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # DEVICE

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 60)
    print("EFFICIENTNET-B0 TRAINING")
    print("=" * 60)

    print(f"Device: {device}")

    if device.type == "cuda":

        print(f"GPU: {torch.cuda.get_device_name(0)}")

    else:

        raise RuntimeError(
            "CUDA is unavailable. This training script requires a GPU."
        )

    # DATASETS

    print("\nLoading datasets...")

    # Same data augmentation as the refined experiments in main.py, but with
    # ImageNet normalization to match the pretrained weights
    train_transform, eval_transform = get_transforms_with_data_augmentation(
        IMAGENET_MEAN,
        IMAGENET_STD
    )

    train_dataset = MAMeDataset(
        subset="train",
        transform=train_transform
    )

    val_dataset = MAMeDataset(
        subset="val",
        transform=eval_transform
    )

    num_classes = len(train_dataset.classes)

    if num_classes != NUM_CLASSES:

        print(
            f"WARNING: Expected {NUM_CLASSES} classes, "
            f"but dataset contains {num_classes}."
        )

    if train_dataset.class_to_idx != val_dataset.class_to_idx:

        raise RuntimeError(
            "Training and validation class mappings do not match."
        )

    print(f"Training images: {len(train_dataset)}")
    print(f"Validation images: {len(val_dataset)}")
    print(f"Number of classes: {num_classes}")

    # DATA LOADERS

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0
    )

    # MODEL

    model = build_model(num_classes)

    model = model.to(device)

    # LOSS FUNCTION

    criterion = nn.CrossEntropyLoss(
        label_smoothing=0.15
    )

    # OPTIMIZER

    optimizer = optim.AdamW(

        [

            {
                "params": model.features.parameters(),
                "lr": args.backbone_lr
            },

            {
                "params": model.classifier.parameters(),
                "lr": args.head_lr
            }

        ],

        weight_decay=args.weight_decay

    )

    # LEARNING RATE SCHEDULER

    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs
    )

    # TRAINING LOOP

    best_val_loss = float("inf")

    # Reference loss used to measure significant improvements.
    significant_best_val_loss = float("inf")

    epochs_without_improvement = 0

    best_checkpoint_epoch = 0

    history = []

    checkpoint_path = os.path.join(
        MODELS_DIR,
        "refined.pt"
    )

    log_path = os.path.join(
        RESULTS_DIR,
        "refined_log.csv"
    )

    print("\nTRAINING CONFIGURATION")
    print(f"Maximum epochs: {args.epochs}")
    print(f"Patience: {args.patience}")
    print(f"Minimum improvement: {args.min_delta}")
    print(f"Backbone LR: {args.backbone_lr}")
    print(f"Classifier LR: {args.head_lr}")
    print(f"Weight decay: {args.weight_decay}")
    print("Label smoothing: 0.15")
    print("Classifier dropout: 0.3")

    for epoch in range(args.epochs):

        print("\n" + "=" * 60)

        print(
            f"Epoch {epoch + 1}/{args.epochs}"
        )

        print("=" * 60)

        epoch_start = time.time()

        # Training

        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device
        )

        # Validation

        val_loss, val_accuracy = validate(
            model,
            val_loader,
            criterion,
            device
        )

        scheduler.step()

        current_lr_backbone = optimizer.param_groups[0]["lr"]
        current_lr_head = optimizer.param_groups[1]["lr"]

        print(
            f"Train Loss: {train_loss:.4f} | "
            f"Train Accuracy: {train_accuracy:.2f}%"
        )

        print(
            f"Validation Loss: {val_loss:.4f} | "
            f"Validation Accuracy: {val_accuracy:.2f}%"
        )

        print(
            f"Backbone LR: {current_lr_backbone:.7f} | "
            f"Classifier LR: {current_lr_head:.7f}"
        )

        # SAVE EPOCH HISTORY

        history.append({

            "epoch": epoch + 1,

            "train_loss": train_loss,

            "train_accuracy": train_accuracy,

            "val_loss": val_loss,

            "val_accuracy": val_accuracy,

            "epoch_time_s": time.time() - epoch_start

        })

        # SAVE BEST CHECKPOINT
        # Save whenever validation loss reaches a new lowest value.
        # This is independent of the early-stopping threshold.

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            best_checkpoint_epoch = epoch + 1

            torch.save(
                model.state_dict(),
                checkpoint_path
            )

            print("Best model checkpoint saved.")

        # SIGNIFICANT IMPROVEMENT CHECK
        # Validation loss must improve by at least min_delta
        # to reset the early-stopping patience counter.

        if val_loss < significant_best_val_loss - args.min_delta:

            significant_best_val_loss = val_loss

            epochs_without_improvement = 0

            print(
                "Significant validation loss improvement detected."
            )

        else:

            epochs_without_improvement += 1

            print(
                "No significant validation loss improvement: "
                f"{epochs_without_improvement}/{args.patience}"
            )

        # SAVE TRAINING HISTORY AFTER EVERY EPOCH

        with open(log_path, "w", newline="") as file:

            writer = csv.DictWriter(
                file,
                fieldnames=[
                    "epoch",
                    "train_loss",
                    "train_accuracy",
                    "val_loss",
                    "val_accuracy",
                    "epoch_time_s"
                ]
            )

            writer.writeheader()

            writer.writerows(history)

        # EARLY STOPPING

        if epochs_without_improvement >= args.patience:

            print("\nEarly stopping triggered.")

            print(
                "Validation loss did not improve significantly "
                f"for {args.patience} consecutive epochs."
            )

            break

    # SAVE CONFIGURATION

    config = {

        "architecture": "efficientnet_b0",

        "num_classes": num_classes,

        "classes": train_dataset.classes,

        "class_to_idx": train_dataset.class_to_idx,

        "epochs_requested": args.epochs,

        "epochs_completed": len(history),

        "batch_size": args.batch_size,

        "backbone_lr": args.backbone_lr,

        "head_lr": args.head_lr,

        "weight_decay": args.weight_decay,

        "patience": args.patience,

        "early_stopping_min_delta": args.min_delta,

        "loss_function": "CrossEntropyLoss",

        "label_smoothing": 0.15,

        "classifier_dropout": 0.3,

        "optimizer": "AdamW",

        "scheduler": "CosineAnnealingLR",

        "normalization": "ImageNet",

        "normalization_mean": IMAGENET_MEAN,

        "normalization_std": IMAGENET_STD,

        "data_augmentation": "get_transforms_with_data_augmentation",

        "pretrained_weights": os.path.basename(WEIGHTS_PATH),

        "best_validation_loss": best_val_loss,

        "best_checkpoint_epoch": best_checkpoint_epoch

    }

    config_path = os.path.join(
        RESULTS_DIR,
        "best_config.json"
    )

    with open(config_path, "w") as file:

        json.dump(
            config,
            file,
            indent=4
        )

    # FINISH

    print("\n" + "=" * 60)

    print("EFFICIENTNET-B0 TRAINING COMPLETED")

    print("=" * 60)

    print(f"Epochs completed: {len(history)}")

    print(f"Best validation loss: {best_val_loss:.4f}")

    print(f"Best checkpoint epoch: {best_checkpoint_epoch}")

    print(f"Model saved: {checkpoint_path}")

    print(f"Training log saved: {log_path}")

    print(f"Configuration saved: {config_path}")


if __name__ == "__main__":

    main()
