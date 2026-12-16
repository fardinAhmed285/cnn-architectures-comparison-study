
"""Train underfit, overfit and refined MAMe CNN experiments."""

import argparse
import copy
import itertools
import json
import os
import random
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from dataset import (
    MAMeDataset,
    compute_mean_std,
    get_transforms,
    get_transforms_with_data_augmentation
)

from non_standard_cnn import NonStandardCNN
from standard_cnn import StandardCNN


SEED = 42

PATIENCE = 10

# Epoch budget shared by every experiment (underfit, overfit, tuning, refined)
NUM_EPOCHS = 60

RESULTS_DIR = "results"
MODELS_DIR = "models"

NUM_WORKERS = 8

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

ARCHITECTURES = {
    "standard_cnn": StandardCNN,
    "non_standard_cnn": NonStandardCNN
}

# Set seed for reproducibility
def set_seed(seed=SEED):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# Main training function
def train_model(
    architecture,
    train_dataset,
    val_dataset,
    run_name,
    num_epochs,
    batch_size,
    learning_rate,
    refined=False,
    weight_decay=0.0,
    dropout=None,
    residual_scale=None,
    save_outputs=True,
    trial_log_dir=None
):
    """Train one model.

    dropout: None keeps each architecture's default behaviour.
    save_outputs: False skips the CSV log and the .pt file (used for
    hyperparameter search trials, where only the metrics are kept).
    Returns (model, summary) with the best validation metrics.
    """

    set_seed()

    # DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=DEVICE.type == "cuda",
        drop_last=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=DEVICE.type == "cuda"
    )

    # Model initialization
    model_kwargs = {
        "num_classes": len(train_dataset.classes),
        "regularization": refined
    }

    if dropout is not None:
        model_kwargs["dropout"] = dropout
    elif architecture == "non_standard_cnn":
        model_kwargs["dropout"] = 0.4

    if residual_scale is not None:
        model_kwargs["residual_scale"] = residual_scale

    model = ARCHITECTURES[architecture](
        **model_kwargs
    ).to(DEVICE)

    # Loss function
    criterion = torch.nn.CrossEntropyLoss(
        label_smoothing=0.1 if refined else 0.0
    )

    # Optimizer and scheduler
    if refined:

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=num_epochs
        )

    else:

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )

        scheduler = None

    # Output directories
    results_dir = os.path.join(
        RESULTS_DIR,
        architecture
    )

    model_dir = os.path.join(
        MODELS_DIR,
        architecture
    )

    if save_outputs:
        os.makedirs(results_dir, exist_ok=True)
        os.makedirs(model_dir, exist_ok=True)

    # Training history
    history = []

    best_loss = float("inf")
    best_acc = 0.0
    best_train_loss = float("nan")
    best_train_acc = float("nan")
    train_started = time.time()
    best_weights = None
    best_epoch = 0
    stale = 0

    log_path = os.path.join(
        results_dir,
        f"{run_name}_log.csv"
    )

    print("\n" + "=" * 60)
    print(f"Training: {run_name}")
    print(f"Architecture: {architecture}")
    print(f"Device: {DEVICE}")
    print(f"Epochs: {num_epochs}")
    print(f"Batch size: {batch_size}")
    print(f"Learning rate: {learning_rate}")
    print(f"Refined (regularization): {refined}")
    print("=" * 60)

    # Epoch loop
    for epoch in range(num_epochs):

        started = time.time()

        # Training
        model.train()

        train_loss_sum = 0.0
        train_correct = 0
        train_total = 0

        for images, labels in train_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad(set_to_none=True)

            logits = model(images)

            loss = criterion(logits, labels)

            loss.backward()

            optimizer.step()

            train_loss_sum += (
                loss.item() * labels.size(0)
            )

            train_correct += (
                logits.argmax(1) == labels
            ).sum().item()

            train_total += labels.size(0)

        # Validation
        model.eval()

        val_loss_sum = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():

            for images, labels in val_loader:

                images = images.to(DEVICE)
                labels = labels.to(DEVICE)

                logits = model(images)

                loss = criterion(logits, labels)

                val_loss_sum += (
                    loss.item() * labels.size(0)
                )

                val_correct += (
                    logits.argmax(1) == labels
                ).sum().item()

                val_total += labels.size(0)

        # Epoch metrics
        row = {
            "epoch": epoch + 1,

            "train_loss": train_loss_sum / train_total,
            "train_acc": train_correct / train_total,

            "val_loss": val_loss_sum / val_total,
            "val_acc": val_correct / val_total,

            "learning_rate": optimizer.param_groups[0]["lr"],

            "epoch_time_s": time.time() - started
        }

        history.append(row)

        if save_outputs:
            pd.DataFrame(history).to_csv(
                log_path,
                index=False
            )

        print(
            f"Epoch {epoch + 1}/{num_epochs}: "
            f"train loss {row['train_loss']:.4f}, "
            f"acc {row['train_acc']:.3%}; "
            f"val loss {row['val_loss']:.4f}, "
            f"acc {row['val_acc']:.3%}; "
            f"lr {row['learning_rate']:.6f}; "
            f"time {row['epoch_time_s']:.1f}s"
        )


        # Save best validation weights
        if row["val_loss"] < best_loss:
            best_loss = row["val_loss"]
            best_acc = row["val_acc"]
            best_train_loss = row["train_loss"]
            best_train_acc = row["train_acc"]

            best_epoch = epoch + 1

            best_weights = copy.deepcopy(
                model.state_dict()
            )

            stale = 0

        else:
            stale += 1

        if scheduler is not None:
            scheduler.step()

        # Early stopping
        if refined and stale >= PATIENCE:

            print(
                f"\nEarly stopping at epoch {epoch + 1}. "
                f"Best epoch: {best_epoch}"
            )

            break

    # Save model
    # Refined experiment saves best validation-loss weights.
    # Underfit and overfit experiments save final-epoch weights.
    if refined and best_weights is not None:

        model.load_state_dict(best_weights)

    saved_epoch = (
        best_epoch if refined else len(history)
    )

    print("\nTraining completed.")
    print(f"Best validation loss: {best_loss:.4f}")
    print(f"Best validation accuracy: {best_acc:.3%}")
    print(f"Best epoch: {best_epoch}")
    print(f"Saved epoch: {saved_epoch}")

    if save_outputs:

        model_path = os.path.join(
            model_dir,
            f"{run_name}.pt"
        )

        torch.save(
            model.state_dict(),
            model_path
        )

        print(f"Model saved: {model_path}")
        print(f"Training log: {log_path}")

    summary = {
        "best_val_loss": best_loss,
        "best_val_acc": best_acc,
        "train_loss_at_best": best_train_loss,
        "train_acc_at_best": best_train_acc,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "total_time_s": time.time() - train_started
    }

    # Tuning trials do not save a normal log; keep their curves separately
    if trial_log_dir is not None:
        os.makedirs(trial_log_dir, exist_ok=True)
        pd.DataFrame(history).to_csv(
            os.path.join(trial_log_dir, f"{run_name}_log.csv"),
            index=False
        )

    return model, summary


# Hyperparameter search (refined models only)
SEARCH_SPACE = {
    "learning_rate": [3e-3, 1e-3, 3e-4],
    "dropout": [0.4, 0.6],
    "weight_decay": [1e-4, 1e-2],
}

def tune_refined(
    architecture,
    train_dataset,
    val_dataset,
    num_epochs,
    batch_size,
):
    # Grid search over hyperparameters for a refined model.
    space = SEARCH_SPACE
    names = list(space.keys())
    configs = [
        dict(zip(names, values))
        for values in itertools.product(*space.values())
    ]
    n_trials = len(configs)

    results_path = os.path.join(
        RESULTS_DIR,
        architecture,
        "tuning_results.csv"
    )
    os.makedirs(os.path.dirname(results_path), exist_ok=True)

    trials = []

    for i, config in enumerate(configs):

        print(f"\nTuning trial {i + 1}/{n_trials}: {config}")

        _, summary = train_model(
            architecture,
            train_dataset,
            val_dataset,
            f"tune_{i}",
            num_epochs,
            batch_size,
            config["learning_rate"],
            refined=True,
            weight_decay=config["weight_decay"],
            dropout=config.get("dropout"),
            save_outputs=False,
            trial_log_dir=os.path.join(
                RESULTS_DIR, architecture, "tuning_logs"
            )
        )

        trials.append({"trial": i, **config, **summary})

        # Rewrite after every trial so partial results survive a crash
        pd.DataFrame(trials).to_csv(results_path, index=False)

    best = min(trials, key=lambda t: t["best_val_loss"])

    print("\n" + "=" * 60)
    print(f"Best config (trial {best['trial']}): "
          f"val loss {best['best_val_loss']:.4f}, "
          f"val acc {best['best_val_acc']:.3%}")
    print("=" * 60)

    # Record the winning config so evaluate.py can rebuild the exact model
    best_config = {
        k: v for k, v in best.items()
        if k in ("learning_rate", "dropout", "weight_decay")
    }

    with open(
        os.path.join(RESULTS_DIR, architecture, "best_config.json"), "w"
    ) as f:
        json.dump(best_config, f, indent=2)

    # Retrain the winner with the full epoch budget and save it
    model, _ = train_model(
        architecture,
        train_dataset,
        val_dataset,
        "refined",
        num_epochs,
        batch_size,
        best["learning_rate"],
        refined=True,
        weight_decay=best["weight_decay"],
        dropout=best.get("dropout")
    )

    return model, best



# Standard CNN experiments
def run_standard_experiments(train, val, augmented):

    # Underfitting experiment
    # Unaugmented + low learning rate + large batch
    train_model(
        "standard_cnn",
        train,
        val,
        "underfitted",
        NUM_EPOCHS,
        64,
        1e-6
    )

    # Overfitting experiment
    # Unaugmented + no regularization + smaller batch
    train_model(
        "standard_cnn",
        train,
        val,
        "overfitted",
        NUM_EPOCHS,
        16,
        1e-4
    )

    tune_refined("standard_cnn", augmented, val, NUM_EPOCHS, 32)



# Non-standard CNN experiments
def run_non_standard_experiments(train, val, augmented):

    # Underfitting experiment
    train_model(
        "non_standard_cnn",
        train,
        val,
        "underfitted",
        NUM_EPOCHS,
        64,
        1e-6
    )

    # Overfitting experiment
    train_model(
        "non_standard_cnn",
        train,
        val,
        "overfitted",
        NUM_EPOCHS,
        16,
        1e-4
    )

    # Refined experiment
    # Inception-Residual architecture
    # Data augmentation + BatchNorm + Dropout
    # AdamW + label smoothing + cosine scheduling
    # Early stopping
    tune_refined("non_standard_cnn", augmented, val, NUM_EPOCHS, 32)



# Main
if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--architecture",
        type=str,
        default=None,
        choices=list(ARCHITECTURES.keys())
    )

    args = parser.parse_args()

    set_seed()

    # Dataset statistics
    mean, std = compute_mean_std()

    # Transforms
    plain_train, eval_transform = get_transforms(
        mean,
        std
    )

    augmented_train, _ = get_transforms_with_data_augmentation(
        mean,
        std
    )

    # Datasets
    train = MAMeDataset(
        "train",
        transform=plain_train
    )

    val = MAMeDataset(
        "val",
        transform=eval_transform
    )

    augmented = MAMeDataset(
        "train",
        transform=augmented_train
    )

    test = MAMeDataset(
        "test",
        transform=eval_transform
    )

    print("\nDataset information")
    print("-" * 40)

    print(f"Training samples: {len(train)}")
    print(f"Validation samples: {len(val)}")
    print(f"Test samples: {len(test)}")

    print(f"Number of classes: {len(train.classes)}")
    print(f"Device: {DEVICE}")

    # Run selected experiments
    if args.architecture in ("standard_cnn", None):

        run_standard_experiments(
            train,
            val,
            augmented
        )

    if args.architecture in ("non_standard_cnn", None):

        run_non_standard_experiments(
            train,
            val,
            augmented
        )

    print("\nAll selected experiments completed.")
