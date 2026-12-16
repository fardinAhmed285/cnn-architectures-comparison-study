# Deep Convolutional Neural Networks: Art Medium Classification

<p align="center">
  <img src="results/architecture_comparison.png" alt="CNN Architecture Comparison" width="850"/>
</p>

<p align="center">
  <strong>Comparative study of deep convolutional architectures for multi-class art medium classification using the MAMe dataset.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-blue?logo=python" alt="Python"/>
  <img src="https://img.shields.io/badge/PyTorch-Deep%20Learning-ee4c2c?logo=pytorch" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/Computer%20Vision-CNNs-green" alt="Computer Vision"/>
  <img src="https://img.shields.io/badge/Task-29--Class%20Classification-purple" alt="Classification"/>
</p>

## Overview

This project investigates the performance of different deep convolutional neural network architectures for classifying artworks according to their artistic medium.

Using the **MAMe (Multimedia Artworks of the MAMe) dataset**, the study implements, trains, and evaluates three distinct convolutional architectures:

1. **Standard CNN** – A conventional convolutional neural network constructed using sequential convolutional blocks.
2. **Non-Standard CNN** – A custom architecture incorporating Inception-Residual blocks to explore more sophisticated feature extraction and multi-scale representations.
3. **EfficientNet-B0** – A transfer-learning approach using ImageNet-pretrained weights, followed by task-specific fine-tuning.

The experiments compare these architectures in terms of classification performance, training behaviour, computational cost, and generalisation.

The objective is not simply to identify the most accurate model, but also to investigate how architectural design choices and transfer learning influence performance on a challenging, fine-grained visual classification task.

## Dataset

The project uses the **MAMe dataset**, which contains images of artworks belonging to different artistic medium categories.

### Dataset statistics

| Property | Value |
|---|---:|
| Total images | 37,407 |
| Number of classes | 29 |
| Image resolution | 256 × 256 |
| Training set | 20,300 |
| Validation set | 1,450 |
| Test set | 15,657 |

The dataset is divided into three subsets:

- **Training:** Used to optimise model parameters.
- **Validation:** Used for model selection, hyperparameter tuning, and monitoring generalisation.
- **Testing:** Used for final performance evaluation.

The training and validation sets contain balanced class distributions, while the test set preserves its naturally unbalanced distribution.

### Class distribution

![Dataset class distribution](results/class_distribution.png)

## Model Architectures

Three architectures were investigated to compare conventional CNN design, custom architectural modifications, and transfer learning.

### 1. Standard CNN

A conventional convolutional neural network consisting of six convolutional blocks.

The architecture provides a baseline for evaluating the effectiveness of more sophisticated architectural designs.

Its primary purpose is to learn hierarchical visual representations directly from the artwork images without relying on pretrained feature extractors.

### 2. Non-Standard CNN — Inception-Residual Architecture

A custom CNN incorporating Inception-Residual blocks.

The architecture explores two complementary ideas:

- **Inception:** Parallel feature extraction paths allow the network to capture information at different receptive-field scales.
- **Residual connections:** Identity shortcuts facilitate information and gradient propagation through deeper networks.

This architecture investigates whether combining multi-scale feature extraction with residual learning improves classification performance compared with a conventional CNN.

### 3. EfficientNet-B0 — Transfer Learning

EfficientNet-B0 is a convolutional architecture pretrained on ImageNet.

Instead of training an entire network from random initialisation, the pretrained model provides an initial set of general-purpose visual features.

The original classification head was replaced with a task-specific classifier:

- Input features: 1,280
- Output classes: 29
- Dropout: 0.3
- All network layers fine-tuned.

This approach investigates the benefits of transferring previously learned visual representations to a specialised artwork classification task.

## Training Methodology

### Image preprocessing

All images are processed at a resolution of 256 × 256 pixels.

For EfficientNet-B0, ImageNet channel normalisation is applied to match the pretrained model's expected input distribution.

### Data augmentation

Training-time augmentation is used to improve generalisation and reduce overfitting.

The EfficientNet-B0 training pipeline includes:

- Random resized cropping.
- Random horizontal flipping.
- Random rotation (±10°).
- Brightness and contrast adjustments.

Augmentation is applied only during training. Validation and test images are evaluated without random training augmentations.

### EfficientNet-B0 optimisation

The transfer-learning experiment uses the following configuration:

| Parameter | Configuration |
|---|---|
| Optimiser | AdamW |
| Batch size | 32 |
| Backbone learning rate | 0.00005 |
| Classification head learning rate | 0.0005 |
| Weight decay | 0.001 |
| Loss function | Cross-Entropy |
| Label smoothing | 0.15 |
| Learning-rate scheduler | Cosine annealing |
| Early stopping patience | 7 epochs |
| Minimum improvement | 0.002 |

Differential learning rates are used to apply smaller updates to the pretrained backbone while allowing the newly introduced classification head to adapt more quickly.

The best validation checkpoint was obtained at epoch 24. Training subsequently stopped at epoch 31 according to the early-stopping procedure.

## Experimental Results

### Overall performance

EfficientNet-B0 achieved a test accuracy of **87.03%**, correctly classifying 13,626 out of 15,657 test images.

| Metric | EfficientNet-B0 |
|---|---:|
| Training accuracy | 98.95% |
| Validation accuracy | 87.10% |
| Test accuracy | **87.03%** |
| Correct test predictions | 13,626 / 15,657 |
| Best checkpoint | Epoch 24 |
| Training stopped | Epoch 31 |

The difference between training and validation accuracy indicates that the model fits the training data more closely than unseen data. Nevertheless, its test performance demonstrates effective transfer of pretrained visual representations to the artwork classification task.

### Architecture comparison

![Model comparison](results/efficientnet_b0/model_comparison.png)

The following visualisations provide additional comparisons between the architectures:

![Architecture comparison](results/architecture_comparison.png)

![Training time comparison](results/training_times.png)

### Training and validation behaviour

The learning curves illustrate the evolution of model performance throughout training.

**EfficientNet-B0**

![EfficientNet learning curves](results/efficientnet_b0/learning_curves.png)

**Non-Standard CNN**

![Non-standard CNN learning curves](results/non_standard_cnn/learning_curves.png)

**Standard CNN**

![Standard CNN learning curves](results/standard_cnn/learning_curves.png)

### Confusion matrices

Confusion matrices provide a more detailed examination of classification behaviour, showing the distribution of correct and incorrect predictions across the 29 classes.

**EfficientNet-B0**

![EfficientNet confusion matrix](results/efficientnet_b0/confusion_matrix.png)

**Non-Standard CNN**

![Non-standard CNN confusion matrix](results/non_standard_cnn/confusion_matrix.png)

**Standard CNN**

![Standard CNN confusion matrix](results/standard_cnn/confusion_matrix.png)

### Per-class performance

Overall accuracy alone does not capture how consistently a model performs across different artwork categories.

Per-class accuracy plots help identify categories that are easier or more difficult to distinguish.

**EfficientNet-B0**

![EfficientNet per-class accuracy](results/efficientnet_b0/per_class_accuracy.png)

**Non-Standard CNN**

![Non-standard CNN per-class accuracy](results/non_standard_cnn/per_class_accuracy.png)

**Standard CNN**

![Standard CNN per-class accuracy](results/standard_cnn/per_class_accuracy.png)

### Additional experimental outputs

The repository also includes:

- Refined confusion matrices in CSV format.
- Training logs and learning histories.
- Hyperparameter tuning results.
- Best configuration files.
- Test accuracy summaries.

These files provide additional information for analysing model behaviour and experimental reproducibility.

## Repository Structure

```text
cnn-architectures-comparison-study/
│
├── dataset.py
├── main.py
├── evaluate.py
├── plot_results.py
│
├── standard_cnn.py
├── non_standard_cnn.py
├── train_efficientnet.py
│
├── launcher-train.sh
├── launcher-efficientnet.sh
│
├── FardinEric_report.pdf
│
└── results/
    ├── architecture_comparison.png
    ├── class_distribution.png
    ├── training_times.png
    │
    ├── standard_cnn/
    │   ├── best_config.json
    │   ├── confusion_matrix.png
    │   ├── learning_curves.png
    │   ├── model_comparison.png
    │   ├── per_class_accuracy.png
    │   ├── tuning_logs/
    │   └── ...
    │
    ├── non_standard_cnn/
    │   ├── best_config.json
    │   ├── confusion_matrix.png
    │   ├── learning_curves.png
    │   ├── model_comparison.png
    │   ├── per_class_accuracy.png
    │   ├── tuning_logs/
    │   └── ...
    │
    └── efficientnet_b0/
        ├── best_config.json
        ├── confusion_matrix.png
        ├── confusion_matrix_refined.csv
        ├── learning_curves.png
        ├── model_comparison.png
        ├── per_class_accuracy.png
        ├── refined_log.csv
        └── test_accuracy.json
```

## Installation and Execution

### Requirements

The project is implemented in Python using PyTorch and supporting scientific-computing and visualisation libraries.

The execution environment requires compatible versions of:

- Python
- PyTorch
- Torchvision
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Pillow

Install the required dependencies in an appropriate Python environment, ensuring that the PyTorch and Torchvision versions are compatible with your hardware and CUDA installation.

### Dataset preparation

The MAMe dataset is not included in this repository.

Download and prepare the dataset separately, following the expected directory structure and dataset paths configured in the project.

### Running the experiments

The repository contains separate implementation and execution files:

| File | Purpose |
|---|---|
| `main.py` | Main CNN training entry point |
| `standard_cnn.py` | Standard CNN architecture |
| `non_standard_cnn.py` | Inception-Residual CNN architecture |
| `train_efficientnet.py` | EfficientNet-B0 training and fine-tuning |
| `evaluate.py` | Model evaluation |
| `plot_results.py` | Results visualisation |
| `launcher-train.sh` | CNN training launcher |
| `launcher-efficientnet.sh` | EfficientNet training launcher |

Refer to the launcher scripts and Python argument configurations for the exact execution commands and environment-specific dataset paths.

## Project Report

The complete academic report, including the experimental methodology, architectural descriptions, implementation details, results, and discussion, is available here:

**[FardinEric_report.pdf](FardinEric_report.pdf)**

## Authors

**Fardin Ahmed**  
**Eric Fernández Padrós**

Deep Learning — Practical Work 1  
Master's in Artificial Intelligence

---

<p align="center">
  <strong>Deep Learning · Computer Vision · Convolutional Neural Networks · Transfer Learning</strong>
</p>
