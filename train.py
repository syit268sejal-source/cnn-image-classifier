"""
CNN image classifier for CIFAR-10 (PyTorch).

Features:
  * 3 convolutional blocks (Conv -> BatchNorm -> ReLU -> MaxPool -> Dropout)
  * Data augmentation (random crop, horizontal flip, rotation, color jitter)
  * Early stopping on validation loss (always trains at least MIN_EPOCHS)
  * Classification report (precision / recall / F1) and confusion matrix
"""

import copy
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # works without a display
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
SEED = 42
BATCH_SIZE = 128
MAX_EPOCHS = 40
MIN_EPOCHS = 10          # assignment requires at least 10 epochs
PATIENCE = 5             # early-stopping patience (epochs)
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
VAL_SIZE = 5000
DATA_DIR = "./data"
OUTPUT_DIR = Path("./outputs")

CLASS_NAMES = ["airplane", "automobile", "bird", "cat", "deer",
               "dog", "frog", "horse", "ship", "truck"]
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def get_dataloaders():
    """Return train / validation / test loaders. Only training data is augmented."""
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])
    eval_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])

    # Two copies of the training set so validation images are not augmented
    train_full = datasets.CIFAR10(DATA_DIR, train=True, download=True, transform=train_tf)
    val_full = datasets.CIFAR10(DATA_DIR, train=True, download=True, transform=eval_tf)
    test_set = datasets.CIFAR10(DATA_DIR, train=False, download=True, transform=eval_tf)

    indices = np.random.permutation(len(train_full))
    val_idx, train_idx = indices[:VAL_SIZE], indices[VAL_SIZE:]

    train_loader = DataLoader(Subset(train_full, train_idx), batch_size=BATCH_SIZE,
                              shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(Subset(val_full, val_idx), batch_size=BATCH_SIZE,
                            shuffle=False, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_set, batch_size=BATCH_SIZE,
                             shuffle=False, num_workers=2, pin_memory=True)
    return train_loader, val_loader, test_loader


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
def conv_block(in_ch: int, out_ch: int, dropout: float) -> nn.Sequential:
    """Two convs + BatchNorm + ReLU, then MaxPool and Dropout."""
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
        nn.Dropout(dropout),
    )


class CNN(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 32, 0.2),     # 32x32 -> 16x16
            conv_block(32, 64, 0.3),    # 16x16 -> 8x8
            conv_block(64, 128, 0.4),   # 8x8   -> 4x4
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),  # logits; softmax is inside the loss
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# --------------------------------------------------------------------------
# Training utilities
# --------------------------------------------------------------------------
class EarlyStopping:
    """Stop when validation loss hasn't improved for `patience` epochs."""

    def __init__(self, patience: int, min_epochs: int, min_delta: float = 1e-4):
        self.patience = patience
        self.min_epochs = min_epochs
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.best_state = None
        self.counter = 0

    def step(self, val_loss: float, model: nn.Module, epoch: int) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.best_state = copy.deepcopy(model.state_dict())
            self.counter = 0
        else:
            self.counter += 1
        return epoch >= self.min_epochs and self.counter >= self.patience


def run_epoch(model, loader, criterion, device, optimizer=None):
    """One pass over `loader`. Trains if an optimizer is given, else evaluates."""
    training = optimizer is not None
    model.train(training)
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []

    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            preds = outputs.argmax(dim=1)
            total_loss += loss.item() * images.size(0)
            correct += (preds == labels).sum().item()
            total += images.size(0)
            if not training:
                all_preds.append(preds.cpu())
                all_labels.append(labels.cpu())

    avg_loss, acc = total_loss / total, correct / total
    if training:
        return avg_loss, acc
    return avg_loss, acc, torch.cat(all_preds).numpy(), torch.cat(all_labels).numpy()


# --------------------------------------------------------------------------
# Plots / evaluation
# --------------------------------------------------------------------------
def plot_history(history: dict, path: Path) -> None:
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(epochs, history["train_loss"], label="Train")
    axes[0].plot(epochs, history["val_loss"], label="Validation")
    axes[0].set(title="Loss", xlabel="Epoch", ylabel="Cross-entropy")
    axes[1].plot(epochs, history["train_acc"], label="Train")
    axes[1].plot(epochs, history["val_acc"], label="Validation")
    axes[1].set(title="Accuracy", xlabel="Epoch", ylabel="Accuracy")
    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(cm: np.ndarray, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
    ax.set(title="Confusion Matrix (Test Set)", xlabel="Predicted", ylabel="True")
    plt.xticks(rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    set_seed(SEED)
    OUTPUT_DIR.mkdir(exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, val_loader, test_loader = get_dataloaders()
    model = CNN(num_classes=len(CLASS_NAMES)).to(device)
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters()):,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE,
                                  weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=2)
    early_stopping = EarlyStopping(PATIENCE, MIN_EPOCHS)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    for epoch in range(1, MAX_EPOCHS + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_acc, _, _ = run_epoch(model, val_loader, criterion, device)
        scheduler.step(val_loss)

        for key, value in zip(history, (train_loss, train_acc, val_loss, val_acc)):
            history[key].append(value)
        print(f"Epoch {epoch:02d}/{MAX_EPOCHS} | "
              f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
              f"val loss {val_loss:.4f} acc {val_acc:.4f}")

        if early_stopping.step(val_loss, model, epoch):
            print(f"Early stopping triggered at epoch {epoch}.")
            break

    # Restore best weights and save them
    model.load_state_dict(early_stopping.best_state)
    torch.save(model.state_dict(), OUTPUT_DIR / "best_model.pt")
    plot_history(history, OUTPUT_DIR / "training_curves.png")

    # Final evaluation on the untouched test set
    test_loss, test_acc, preds, labels = run_epoch(model, test_loader, criterion, device)
    print(f"\nTest loss: {test_loss:.4f} | Test accuracy: {test_acc:.4f}\n")

    report = classification_report(labels, preds, target_names=CLASS_NAMES, digits=4)
    print(report)
    (OUTPUT_DIR / "classification_report.txt").write_text(
        f"Test accuracy: {test_acc:.4f}\n\n{report}")

    plot_confusion_matrix(confusion_matrix(labels, preds), OUTPUT_DIR / "confusion_matrix.png")
    print(f"Artifacts saved to {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
