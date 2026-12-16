import json
from pathlib import Path
import argparse
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from dataset import CSV_PATH
from main import ARCHITECTURES

RUNS_PREFIXES = {
    "Underfit": "underfitted",
    "Overfit": "overfitted",
    "Refined": "refined",
}

ARCHITECTURES_NAMES = {
   "standard_cnn": "Standard CNN",
    "non_standard_cnn": "Non-standard CNN",
    "efficientnet_b0": "EfficientNet-B0",
}
PALETTE = {"Standard CNN": "tab:blue", "Non-standard CNN": "tab:orange", "EfficientNet-B0": "tab:green"}
ALL_ARCHITECTURES = list(ARCHITECTURES) + ["efficientnet_b0"]


def read_log(path):
    # EfficientNet logs use train_accuracy/val_accuracy in percent; the CNN logs use train_acc/val_acc as fractions
    frame = pd.read_csv(path)
    for split in ("train", "val"):
        if f"{split}_accuracy" in frame:
            frame[f"{split}_acc"] = frame[f"{split}_accuracy"] / 100
    return frame

def main(architecture="standard_cnn"):
    FOLDER = Path("results", architecture)
    # Only the runs that exist (EfficientNet has just the refined one)
    runs = {name: prefix for name, prefix in RUNS_PREFIXES.items() if (FOLDER / f"{prefix}_log.csv").exists()}
    logs = {name: read_log(FOLDER / f"{prefix}_log.csv") for name, prefix in runs.items()}
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for name, frame in logs.items():
        axes[0].plot(frame["epoch"], frame["train_loss"], label=f"{name} train")
        axes[0].plot(frame["epoch"], frame["val_loss"], "--", label=f"{name} val")
        axes[1].plot(frame["epoch"], frame["train_acc"] * 100, label=f"{name} train")
        axes[1].plot(frame["epoch"], frame["val_acc"] * 100, "--", label=f"{name} val")
    axes[0].set(title="Training and validation loss", xlabel="Epoch", ylabel="Loss")
    axes[1].set(title="Training and validation accuracy", xlabel="Epoch", ylabel="Accuracy (%)")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FOLDER / "learning_curves.png", dpi=160)
    plt.close(fig)

    # Accuracies at the epoch of the saved checkpoint for the refined model, as it has early stopping. For the other models, the selected epoch is the last one
    checkpoint_rows = [frame.loc[frame["val_loss"].idxmin()] if name == "Refined" else frame.iloc[-1]
                       for name, frame in logs.items()]
    series = {
        "Train": [row["train_acc"] * 100 for row in checkpoint_rows],
        "Validation": [row["val_acc"] * 100 for row in checkpoint_rows],
    }
    test_file = FOLDER / "test_accuracy.json"
    test_scores = json.loads(test_file.read_text()) if test_file.exists() else {}
    if any(prefix in test_scores for prefix in runs.values()):
        series["Test"] = [test_scores.get(prefix, np.nan) * 100 for prefix in runs.values()]
    fig, axis = plt.subplots(figsize=(9, 5))
    x = np.arange(len(logs))
    width = 0.8 / len(series)
    for i, (label, values) in enumerate(series.items()):
        offset = (i - (len(series) - 1) / 2) * width
        bars = axis.bar(x + offset, values, width, label=label)
        for bar, value in zip(bars, values):
            if not np.isnan(value):
                axis.text(bar.get_x() + bar.get_width() / 2, value + 1, f"{value:.1f}%",
                          ha="center", fontsize=8)
    axis.set_xticks(x, list(logs))
    axis.set(title=f"{ARCHITECTURES_NAMES[architecture]}: Train vs. validation vs. test accuracy", ylabel="Accuracy (%)",
             ylim=(0, 100))
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(FOLDER / "model_comparison.png", dpi=160)
    plt.close(fig)

def plot_per_class_accuracy(architecture, run="refined"):
    """Horizontal bars of the test accuracy of every class, sorted, from the saved confusion matrix."""
    path = Path("results", architecture, f"confusion_matrix_{run}.csv")
    if not path.exists():
        print(f"Skipping per-class accuracy of {architecture}: {path} not found (run evaluate.py)")
        return
    confusion = pd.read_csv(path, index_col=0)
    support = confusion.sum(axis=1)
    accuracy = (pd.Series(np.diag(confusion.values), index=confusion.index) / support * 100).dropna().sort_values()
    fig, axis = plt.subplots(figsize=(9, 0.28 * len(accuracy) + 1.5))
    axis.barh(accuracy.index, accuracy.values, color="tab:blue")
    for y, value in enumerate(accuracy.values):
        axis.text(value + 0.5, y, f"{value:.1f}%", va="center", fontsize=7)
    axis.axvline(np.diag(confusion.values).sum() / support.sum() * 100, color="tab:red", ls="--",
                 label="Overall accuracy")
    axis.set(title=f"{ARCHITECTURES_NAMES[architecture]}: test accuracy per class", xlabel="Accuracy (%)",
             xlim=(0, 105))
    axis.tick_params(axis="y", labelsize=8)
    axis.grid(axis="x", alpha=0.25)
    axis.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(Path("results", architecture, "per_class_accuracy.png"), dpi=160)
    plt.close(fig)


def plot_confusion_matrix(architecture, run="refined"):
    """Row-normalized confusion matrix: each row shows how the images of a true class are classified."""
    path = Path("results", architecture, f"confusion_matrix_{run}.csv")
    if not path.exists():
        print(f"Skipping confusion matrix of {architecture}: {path} not found (run evaluate.py)")
        return
    confusion = pd.read_csv(path, index_col=0)
    normalized = confusion.div(confusion.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    fig, axis = plt.subplots(figsize=(11, 9.5))
    image = axis.imshow(normalized.values, cmap="Blues", vmin=0, vmax=1)
    ticks = np.arange(len(normalized))
    axis.set_xticks(ticks, normalized.columns, rotation=90, fontsize=7)
    axis.set_yticks(ticks, normalized.index, fontsize=7)
    axis.set(title=f"{ARCHITECTURES_NAMES[architecture]}: confusion matrix (test, row-normalized)",
             xlabel="Predicted class", ylabel="True class")
    fig.colorbar(image, ax=axis, fraction=0.046, pad=0.02, label="Fraction of the true class")
    fig.tight_layout()
    fig.savefig(Path("results", architecture, "confusion_matrix.png"), dpi=160)
    plt.close(fig)


def plot_architecture_comparison(output_path=Path("results", "architecture_comparison.png")):
    """Refined models side by side: test accuracy, and test accuracy against training time."""
    names, accuracies, minutes = [], [], []
    for architecture in ALL_ARCHITECTURES:
        scores_path = Path("results", architecture, "test_accuracy.json")
        log_path = Path("results", architecture, "refined_log.csv")
        if not scores_path.exists() or "refined" not in json.loads(scores_path.read_text()):
            continue
        names.append(ARCHITECTURES_NAMES[architecture])
        accuracies.append(json.loads(scores_path.read_text())["refined"] * 100)
        frame = pd.read_csv(log_path) if log_path.exists() else pd.DataFrame()
        minutes.append(frame["epoch_time_s"].sum() / 60 if "epoch_time_s" in frame else np.nan)
    if not names:
        print("Skipping architecture comparison: no test accuracies found (run evaluate.py)")
        return
    colors = [PALETTE[name] for name in names]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    bars = axes[0].bar(names, accuracies, color=colors)
    for bar, value in zip(bars, accuracies):
        axes[0].text(bar.get_x() + bar.get_width() / 2, value + 1, f"{value:.1f}%", ha="center", fontsize=9)
    axes[0].set(title="Refined models: test accuracy", ylabel="Test accuracy (%)", ylim=(0, 100))
    axes[0].grid(axis="y", alpha=0.25)
    for name, minute, accuracy, color in zip(names, minutes, accuracies, colors):
        if not np.isnan(minute):
            axes[1].scatter(minute, accuracy, s=120, color=color, label=name)
    axes[1].set(title="Test accuracy vs. training time", xlabel="Training time (minutes)",
                ylabel="Test accuracy (%)")
    axes[1].grid(alpha=0.25)
    if axes[1].get_legend_handles_labels()[0]:
        axes[1].legend()
    else:
        axes[1].text(0.5, 0.5, "No epoch_time_s recorded yet", ha="center", transform=axes[1].transAxes)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_class_distribution(output_path=Path("results", "class_distribution.png")):
    """Number of images of every class in the train, validation and test subsets."""
    frame = pd.read_csv(CSV_PATH)
    frame["Medium"] = frame["Medium"].str.strip().str.lower()
    counts = frame.groupby(["Medium", "Subset"]).size().unstack(fill_value=0)
    counts = counts[[subset for subset in ("train", "val", "test") if subset in counts]]
    counts = counts.loc[counts.sum(axis=1).sort_values().index]
    fig, axis = plt.subplots(figsize=(9, 0.28 * len(counts) + 1.5))
    counts.plot.barh(stacked=True, ax=axis, width=0.8)
    axis.set(title="Images per class and subset", xlabel="Number of images", ylabel="")
    axis.tick_params(axis="y", labelsize=8)
    axis.grid(axis="x", alpha=0.25)
    axis.legend(title="Subset")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_training_times(output_path=Path("results", "training_times.png")):
    """Horizontal bar chart of the total training time (sum of epoch_time_s) of every experiment."""
    entries = []
    for architecture in ALL_ARCHITECTURES:
        for name, prefix in RUNS_PREFIXES.items():
            entries.append((f"{ARCHITECTURES_NAMES[architecture]} - {name}", Path("results", architecture, f"{prefix}_log.csv")))

    labels, minutes, colors = [], [], []
    for label, path in entries:
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        if "epoch_time_s" not in frame:
            print(f"Skipping {label}: {path} has no epoch_time_s column (re-run training to record it)")
            continue
        labels.append(f"{label} ({len(frame)} epochs)")
        minutes.append(frame["epoch_time_s"].sum() / 60)
        colors.append(PALETTE[label.split(" - ")[0]])

    fig, axis = plt.subplots(figsize=(9, 0.5 * len(labels) + 1.5))
    bars = axis.barh(labels, minutes, color=colors)
    axis.invert_yaxis()
    for bar, value in zip(bars, minutes):
        axis.text(value, bar.get_y() + bar.get_height() / 2, f" {value:.1f} min", va="center", fontsize=8)
    axis.set(title="Total training time per experiment", xlabel="Training time (minutes)")
    axis.set_xlim(0, max(minutes, default=1) * 1.15)
    axis.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--architecture", type=str, default=None,
                        choices=ALL_ARCHITECTURES)
    args = parser.parse_args()
    # Without --architecture, plot the results of every architecture
    for architecture in [args.architecture] if args.architecture else ALL_ARCHITECTURES:
        main(architecture)
        plot_per_class_accuracy(architecture)
        plot_confusion_matrix(architecture)
    plot_training_times()
    plot_architecture_comparison()
    plot_class_distribution()
