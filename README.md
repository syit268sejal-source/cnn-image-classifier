# CNN Image Classifier (CIFAR-10, PyTorch)

A convolutional neural network built from scratch in PyTorch to classify the 10 classes of the
[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) dataset (60,000 32x32 colour images).

## Features
- 3 convolutional blocks (2x Conv -> BatchNorm -> ReLU, then MaxPool + Dropout) and a fully connected output head
- Data augmentation: random crop, horizontal flip, rotation (15°), colour jitter
- Regularisation: BatchNorm, Dropout, weight decay (AdamW), LR scheduling
- Early stopping on validation loss (minimum 10 epochs, patience 5), best weights restored
- Evaluation: precision / recall / F1 per class, confusion matrix, training curves

## Project structure
```
cnn-image-classifier/
├── train.py              # full pipeline: data, model, training, evaluation
├── requirements.txt
├── outputs/              # generated: curves, confusion matrix, report
└── README.md
```

## Setup & run
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python train.py
```
CIFAR-10 downloads automatically on first run. A GPU is recommended (Google Colab's free GPU works well);
CPU training works but is slow.

## Architecture
| Stage | Layers | Output |
|---|---|---|
| Block 1 | 2x Conv(3x3, 32) + BN + ReLU, MaxPool, Dropout 0.2 | 32x16x16 |
| Block 2 | 2x Conv(3x3, 64) + BN + ReLU, MaxPool, Dropout 0.3 | 64x8x8 |
| Block 3 | 2x Conv(3x3, 128) + BN + ReLU, MaxPool, Dropout 0.4 | 128x4x4 |
| Head | Flatten, FC 256 + ReLU, Dropout 0.5, FC 10 | 10 logits |

## Results
After training, paste your numbers and images here:

- Test accuracy: **XX.X%**
- ![Training curves](outputs/training_curves.png)
- ![Confusion matrix](outputs/confusion_matrix.png)

See `outputs/classification_report.txt` for per-class precision, recall and F1.

## Possible improvements
Residual connections, mixup/cutmix, a cosine LR schedule, or transfer learning (e.g. ResNet-18).
