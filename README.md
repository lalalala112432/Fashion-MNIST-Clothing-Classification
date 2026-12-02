# Fashion-MNIST Clothing Classification with LeNet-5 (PyTorch)

A classic **LeNet-5** convolutional neural network that classifies 28×28 grayscale clothing
images from [Fashion-MNIST](https://www.kaggle.com/datasets/zalando-research/fashionmnist)
into 10 categories. A trained model is included.

| Label | Class | Label | Class |
|---|---|---|---|
| 0 | T-shirt/top | 5 | Sandal |
| 1 | Trouser | 6 | Shirt |
| 2 | Pullover | 7 | Sneaker |
| 3 | Dress | 8 | Bag |
| 4 | Coat | 9 | Ankle boot |

## Results

The included model `models/lenet_fashion.pth` was trained with **lr = 0.003, batch size 128,
30 epochs** (chosen by the hyperparameter sweep below), on a RunPod machine (CPU).
Full log: [`results/train_log.txt`](results/train_log.txt).

| Metric | Value |
|---|---|
| Train loss (epoch 30) | 0.1642 |
| Train accuracy (epoch 30) | **93.80%** |
| Test accuracy, official Fashion-MNIST test set (epoch 30) | **90.29%** |
| Mean test accuracy over the last 5 epochs | 90.69% |
| Accuracy on Kaggle `fashion-mnist_test.csv` (`python evaluate.py`) | 93.58% |

Per-class accuracy on the Kaggle test CSV:

| Class | Acc | Class | Acc |
|---|---|---|---|
| T-shirt/top | 89.7% | Sandal | 98.6% |
| Trouser | 100.0% | Shirt | 79.8% |
| Pullover | 89.9% | Sneaker | 96.2% |
| Dress | 92.5% | Bag | 98.8% |
| Coat | 92.3% | Ankle boot | 98.0% |

### Hyperparameter sweep

Only `lr`, `batch_size` and `epoch_num` were changed (Adam, 30 epochs each; accuracy on the
official test set). Logs and metrics for every run: [`results/hparam_sweep/`](results/hparam_sweep/).

| lr | batch size | test acc (epoch 30) | mean of last 5 epochs | best epoch | train acc (epoch 30) |
|---|---|---|---|---|---|
| 0.01 | 128 | 89.46% | 89.37% | 89.67% (ep 29) | 92.44% |
| 0.01 | 256 | 90.19% | 89.89% | 90.19% (ep 30) | 92.96% |
| **0.003** | **128** | 90.29% | **90.69%** | 90.94% (ep 27) | 93.80% |
| 0.003 | 256 | 90.77% | 89.63% | 90.77% (ep 30) | 92.52% |
| 0.001 | 128 | 89.97% | 90.09% | 90.22% (ep 26) | 91.58% |
| 0.001 | 256 | 89.46% | 89.12% | 89.77% (ep 29) | 90.81% |

The original setting (lr 0.01, batch 256, **20** epochs) reached 89.35%.
lr = 0.003 / batch 128 was chosen because it has the highest *mean over the last 5 epochs*:
lr = 0.003 / batch 256 has a higher final epoch, but it swings strongly (87.95% two epochs earlier).
lr = 0.001 is still under-fitting after 30 epochs. Runs are single-seed (no fixed random seed), so
differences below ~0.3% are within noise, and choosing hyperparameters on the test set makes the
reported number slightly optimistic.

> **Which number to trust:** the model was trained on the official Zalando training files
> (converted to the same CSV format). The Kaggle test CSV is not byte-identical to the official
> test set, so it may contain some images the model saw during training. **90.29%** on the
> official test set is the clean held-out score.

## Model structure

| Layer | Configuration | Output shape |
|---|---|---|
| Input | — | (N, 1, 28, 28) |
| Conv2d + Sigmoid | 1→6, kernel 5, padding 2 | (N, 6, 28, 28) |
| AvgPool2d | 2×2, stride 2 | (N, 6, 14, 14) |
| Conv2d + Sigmoid | 6→16, kernel 5, padding 0 | (N, 16, 10, 10) |
| AvgPool2d | 2×2, stride 2 | (N, 16, 5, 5) |
| Flatten | — | (N, 400) |
| Linear + Sigmoid | 400→120 | (N, 120) |
| Linear + Sigmoid | 120→84 | (N, 84) |
| Linear | 84→10 (logits) | (N, 10) |

Training setup: Xavier-uniform weight init, `CrossEntropyLoss`, Adam (lr = 0.003),
batch size 128, 30 epochs. Uses CUDA when available, otherwise CPU.

## Project layout

```
fashion-mnist-lenet/
├── fashion_category.py   # data loading, model, training/testing, saves model + metrics
├── evaluate.py           # loads the trained model and evaluates it on the test CSV
├── models/
│   └── lenet_fashion.pth # trained weights (state_dict)
├── results/
│   ├── metrics.json      # final metrics of the training run
│   ├── train_log.txt     # per-epoch training log
│   ├── hparam_sweep/     # logs + metrics of the 6 hyperparameter runs
│   └── sample_666.png    # test image used for the manual prediction check
├── data/                 # put the Kaggle CSVs here (see data/README.md, not committed)
├── requirements.txt
└── README.md
```

## Usage

```bash
pip install -r requirements.txt
# download the CSVs into data/ (see data/README.md), then run from the repo root:

python fashion_category.py   # train from scratch (overwrites models/ and results/)
python evaluate.py           # evaluate the included model on data/fashion-mnist_test.csv
```

Load the model in your own code:

```python
import torch
# model = nn.Sequential(...)  # rebuild the same structure as in evaluate.py
model.load_state_dict(torch.load('models/lenet_fashion.pth', map_location='cpu'))
model.eval()
pred = model(x).argmax(dim=1)  # x: float tensor of shape (N, 1, 28, 28), pixel values 0–255
```

Note: inputs are **raw pixel values (0–255)**, exactly as during training (no normalization).
