# Data

This project uses the **Fashion-MNIST** CSV files from Kaggle:
https://www.kaggle.com/datasets/zalando-research/fashionmnist

Download the dataset and put these two files in this folder:

```
data/
├── fashion-mnist_train.csv   # 60,000 images (~133 MB)
└── fashion-mnist_test.csv    # 10,000 images (~22 MB)
```

Each row is one 28×28 grayscale image: the first column is `label` (0–9),
the next 784 columns are the pixel values `pixel1` … `pixel784` (0–255).

The CSV files are not committed to the repository (`.gitignore`) because the
training file is larger than GitHub's 100 MB file limit.
