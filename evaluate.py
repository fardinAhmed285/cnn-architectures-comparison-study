import argparse
import json
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models

from dataset import MAMeDataset, compute_mean_std, get_transforms
from main import ARCHITECTURES, MODELS_DIR

# In eval mode the predictions do not depend on the batch size, so one batch size is valid for every trained model
EVAL_BATCH_SIZE = 32

EFFICIENTNET = "efficientnet_b0"
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_efficientnet(num_classes):
    # Same head as train_efficientnet.py; the pretrained backbone weights come from the checkpoint
    model = models.efficientnet_b0(weights=None)
    model.classifier[0] = nn.Dropout(p=0.3, inplace=True)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    return model

def save_test_accuracy(run_name, architecture, accuracy):
    # Store the test accuracy per run so plot_results.py can compare it with validation
    path = Path("results", architecture) / "test_accuracy.json"
    scores = json.loads(path.read_text()) if path.exists() else {}
    scores[run_name] = accuracy
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(scores, indent=2))


def save_confusion_matrix(run_name, architecture, confusion, classes):
    # Rows are the true classes, columns the predicted ones; plot_results.py draws it
    path = Path("results", architecture) / f"confusion_matrix_{run_name}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(confusion.numpy(), index=classes, columns=classes).to_csv(path)


def evaluate(checkpoint, architecture, loader):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = loader.dataset
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    if architecture == EFFICIENTNET:
        model = build_efficientnet(len(dataset.classes)).to(device)
    else:
        # Regularized runs were trained with BatchNorm and its running statistics are in the weights
        regularization = any(key.endswith("running_mean") for key in state)
        model_kwargs = {}
        # residual_scale is not stored in the weights; take it from the tuning result
        config_path = Path("results", architecture) / "best_config.json"
        if Path(checkpoint).stem == "refined" and config_path.exists():
            config = json.loads(config_path.read_text())
            if "residual_scale" in config:
                model_kwargs["residual_scale"] = config["residual_scale"]
        model = ARCHITECTURES[architecture](num_classes=len(dataset.classes),
                                   regularization=regularization,
                                   **model_kwargs).to(device)
    model.load_state_dict(state)
    model.eval()
    num_classes = len(dataset.classes)
    confusion = torch.zeros(num_classes, num_classes, dtype=torch.long)
    with torch.inference_mode():
        for images, labels in loader:
            predictions = model(images.to(device)).argmax(dim=1).cpu()
            labels = labels.long()
            confusion += torch.bincount(labels * num_classes + predictions,
                                        minlength=num_classes ** 2).reshape(num_classes, num_classes)
    correct = confusion.diagonal()
    count = confusion.sum(dim=1)
    total_correct, total = int(correct.sum()), int(count.sum())
    print(f"{checkpoint}")
    print(f"Overall test accuracy: {total_correct}/{total} = {total_correct / total:.2%}")
    save_test_accuracy(Path(checkpoint).stem, architecture, total_correct / total)
    save_confusion_matrix(Path(checkpoint).stem, architecture, confusion, dataset.classes)
    print("Per-class test accuracy:")
    for name, class_index in dataset.class_to_idx.items():
        n = int(count[class_index])
        accuracy = int(correct[class_index]) / n if n else float("nan")
        print(f"{name}: {int(correct[class_index])}/{n} = "
              f"{'N/A' if n == 0 else f'{accuracy:.2%}'}")


def make_loader(architecture, cache={}):
    # EfficientNet uses ImageNet normalization to match its pretrained weights;
    # the other models use the training set's own mean/std.
    # Loaders are built once per normalization because computing the dataset mean/std is slow
    key = "imagenet" if architecture == EFFICIENTNET else "dataset"
    if key not in cache:
        if key == "imagenet":
            mean, std = IMAGENET_MEAN, IMAGENET_STD
        else:
            mean, std = compute_mean_std()
        _, eval_transform = get_transforms(mean, std)
        dataset = MAMeDataset("test", transform=eval_transform)
        cache[key] = DataLoader(dataset, batch_size=EVAL_BATCH_SIZE, shuffle=False, num_workers=8)
    return cache[key]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--architecture", type=str, default=None,
                        choices=list(ARCHITECTURES.keys()) + [EFFICIENTNET])
    args = parser.parse_args()

    # Without --architecture, evaluate every saved model of every architecture
    for architecture in [args.architecture] if args.architecture else [*ARCHITECTURES, EFFICIENTNET]:
        for checkpoint in sorted(Path(MODELS_DIR, architecture).glob("*.pt")):
            evaluate(checkpoint, architecture, make_loader(architecture))
