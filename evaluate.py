# Load the trained model (models/lenet_fashion.pth) and evaluate it on data/fashion-mnist_test.csv
# Usage (from the repo root): python evaluate.py

import torch
import torch.nn as nn
import pandas as pd

LABELS = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
          'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

# Same structure as in fashion_category.py (LeNet-5)
model = nn.Sequential(
    nn.Conv2d(1, 6, kernel_size=5, stride=1, padding=2), nn.Sigmoid(),
    nn.AvgPool2d(kernel_size=2, stride=2),
    nn.Conv2d(6, 16, kernel_size=5, stride=1, padding=0), nn.Sigmoid(),
    nn.AvgPool2d(kernel_size=2, stride=2),
    nn.Flatten(),
    nn.Linear(400, 120), nn.Sigmoid(),
    nn.Linear(120, 84), nn.Sigmoid(),
    nn.Linear(84, 10),
)
model.load_state_dict(torch.load('models/lenet_fashion.pth', map_location='cpu'))
model.eval()

test = pd.read_csv('data/fashion-mnist_test.csv')
x = torch.tensor(test.iloc[:, 1:].values, dtype=torch.float).reshape(-1, 1, 28, 28)
y = torch.tensor(test.iloc[:, 0].values, dtype=torch.int64)

with torch.no_grad():
    pred = model(x).argmax(dim=1)

print(f'test_acc: {pred.eq(y).float().mean().item():.4f}  ({pred.eq(y).sum().item()}/{len(y)})')
for c, name in enumerate(LABELS):
    mask = y == c
    print(f'  {c} {name:<12} acc: {pred[mask].eq(c).float().mean().item():.4f}')
