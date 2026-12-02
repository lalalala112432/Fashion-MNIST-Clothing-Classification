# Clothing recognition
# kaggle: https://www.kaggle.com/datasets/zalando-research/fashionmnist

import torch
import torch.nn as nn
import pandas as pd     # Used to read the csv data
import matplotlib.pyplot as plt # To manually check whether predictions are accurate, we need to take part of the data and plot it
from torch.utils.data import TensorDataset, DataLoader  # Wrap the datasets
import os       # [Added for repo] create the output folders
import json     # [Added for repo] save the metrics file

# 1. Load data
fashion_train = pd.read_csv('data/fashion-mnist_train.csv')     # [Added for repo] path changed from '../data/' to 'data/' (run from the repo root)
fashion_test = pd.read_csv('data/fashion-mnist_test.csv')       # [Added for repo] path changed from '../data/' to 'data/' (run from the repo root)

# First observe the data
# kaggle has already split the data into train and test, no extra splitting is needed
# Observing the data, we can see kaggle vectorized the data into 1 dimension; originally it should be 28*28 grayscale images. Considering that 2D fashion images preserve the most information, we first need to convert the data back to 2 dimensions

# Extract X, y (features and target) from the data, and convert them to tensors:
# Training set conversion:
x_train = fashion_train.iloc[:, 1:].values     # Select all rows, and slice starting from the 2nd column (pixel1 - 784)
x_train = torch.tensor(x_train, dtype = torch.float).reshape(-1, 1, 28, 28)    # Convert to a tensor, convenient for later dataset packaging and model computation; then convert to a 2D shape (for every sample image, convert into a 28*28 grayscale image (in_channel=1)), this shape is the correct input format for a CNN (N, C, H, W)
y_train = fashion_train.iloc[:, 0].values   # Select all rows, the first column (label)
y_train = torch.tensor(y_train, dtype = torch.int64)    # Convert to a tensor, clothing labels can only be integers

# Test set conversion:
x_test = fashion_test.iloc[:, 1:].values
x_test = torch.tensor(x_test, dtype = torch.float).reshape(-1, 1, 28, 28)
y_test = fashion_test.iloc[:, 0].values
y_test  = torch.tensor(y_test, dtype = torch.int64)

# Check how well the 2D image is restored, take one sample and look at it
# Display the image and label information (remember to uncomment if needed):
# plt.imshow(x_train[12345, 0, :, :], cmap = 'gray')   # Take out the 12345th grayscale image data
# plt.show()
# print(y_train[12345])   # Print the corresponding label
# The label list is as follows:
# 0 T-shirt/top
# 1 Trouser
# 2 Pullover
# 3 Dress
# 4 Coat
# 5 Sandal
# 6 Shirt
# 7 Sneaker
# 8 Bag
# 9 Ankle boot

# Build the Tensor datasets (link X-y)
train_dataset = TensorDataset(x_train, y_train)
test_dataset = TensorDataset(x_test, y_test)


# 2. Build the model
model = nn.Sequential(
    nn.Conv2d(in_channels = 1, out_channels = 6, kernel_size = 5, stride = 1, padding = 2),
    nn.Sigmoid(),
    nn.AvgPool2d(kernel_size = 2, stride = 2),    # padding defaults to 0

    nn.Conv2d(in_channels = 6, out_channels = 16, kernel_size = 5, stride = 1, padding = 0),
    nn.Sigmoid(),
    nn.AvgPool2d(kernel_size = 2, stride = 2),

    nn.Flatten(),   # To fit the fully connected layers, the feature vectors extracted from the image need to be flattened

    nn.Linear(in_features = 400, out_features = 120),
    nn.Sigmoid(),

    nn.Linear(in_features = 120, out_features = 84),
    nn.Sigmoid(),

    nn.Linear(in_features = 84, out_features = 10)  # The output layer has 10 neurons --> 10 kinds of labels
)


# Randomly generate a piece of data, check the whole forward propagation of the model: iterate over all layers, get the output of each layer
x = torch.randn(size = (1, 1, 28, 28), dtype = torch.float)
for layer in model:
    x = layer(x)
    print(f'{layer.__class__.__name__:<12}output shape: {x.shape}')

# 3. Model training and testing
def train_test(model, train_dataset, test_dataset, lr, epoch_num, batch_size, device):
    # Parameter initialization function
    def init_weight(layer):
        if isinstance(layer, nn.Conv2d) or isinstance(layer, nn.Linear):
            # Since the activation functions of the conv layers and fully connected layers are all Sigmoid, use xavier_uniform_ to initialize the weight parameters
            nn.init.xavier_uniform_(layer.weight)
            # bias uses the default initialization method

    # 3.1 Initialization-related operations
    # Initialize parameters
    model.apply(init_weight)
    # Initialize device
    model.to(device)    #  Put the model on the specified device to run computations
    # Define the loss function
    loss = nn.CrossEntropyLoss()    # CrossEntropyLoss internally does log(softmax(x)) by itself, and then computes the negative log-likelihood
    # Define the optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr = lr)


    # 3.2 Training process
    for epoch in range(epoch_num):
        model.train()   # Switch the model into training mode (used to decide which concrete behavior the layers whose "training/inference behavior differs" should use)

        # Define the dataloader
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle = True)

        # Used to record the training prediction performance
        train_loss = 0
        train_correct_num = 0

        # Loop over the mini-batches assigned by the data_loader
        for batch_idx, (X, y) in enumerate(train_loader):
            X, y = X.to(device), y.to(device)   # Put the data of each training step on the specified device for computation and training
            # 3.2.1 Forward propagation
            output = model(X)

            # 3.2.2 Compute the loss
            loss_value = loss(output, y)

            # 3.2.3 Backpropagation
            loss_value.backward()

            # 3.2.4 Update the parameters
            optimizer.step()

            # 3.2.5 Zero the gradients
            optimizer.zero_grad()

            # Record the prediction results
            # Accumulate the loss
            train_loss += loss_value.item() * X.shape[0]
            # Accumulate the number of correct predictions
            pred = output.argmax(dim = 1)   # Within one row of data, select the index [0, 9] corresponding to the highest probability value
            train_correct_num += pred.eq(y).sum()   # If pred=y, it is counted and accumulated into train_correct_num

            # Print the iteration progress bar
            print(f"\rEpoch:{epoch+1:0>2}[{'='* int(((batch_idx+1)/len(train_loader) * 50))}]", end="")
            # \r —— carriage return: \r means the cursor goes back to the start of the current line, but without a line break. The effect is: the content of the next print will overwrite the text previously printed on this line, so visually the progress bar "refreshes in place", instead of printing a new line downward every time
            # Epoch:{epoch+1:0>2} —— format the display of the current epoch: if epoch+1 is a single digit (e.g. 3), it is automatically padded to 03; if it is already two digits (e.g. 12), it stays unchanged. This way the printed epoch numbers have aligned widths, and the progress bar length won't be uneven because of 1-digit vs. 2-digit numbers
            # Progress bar body: [{'=' * int(...)}] :
            # Compute the current progress percentage: (batch_idx + 1) / len(train_loader) --> what percentage of train_loader has been trained so far
            # Convert into the number of characters of the progress bar: int(((batch_idx+1)/len(train_loader) * 50)) --> multiplying by 50 means the whole progress bar is set to be "50 characters long in total"; int(...) rounds the decimal down, giving an integer between 0~50, which is how many = symbols should currently be printed
            # '=' * int(...): generate the corresponding number of = symbols
            # end='': here it is explicitly set to end="", cancelling the automatic line break; together with the \r above, this achieves the "stay on the same line and refresh repeatedly" effect —— otherwise every print would start a new line, and the progress bar would be printed line by line downward, instead of updating in place

        # This epoch's training is finished, compute the average training loss and prediction accuracy
        this_loss = train_loss / len(train_dataset)
        this_train_acc = train_correct_num / len(train_dataset)


        # 3.3 Validation process
        # Start testing
        # After each epoch of training, start testing
        model.eval()
        # Load the test data
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=True)
        # Prepare to accumulate the number of correct test predictions
        test_correct_num = 0
        # Predict iteratively, accumulating the number of correct predictions
        with torch.no_grad():   # context_manager: turn off gradient computation during testing, to prevent too much gradient accumulation (inside this code block, PyTorch's autograd tracking mechanism is temporarily turned off —— no matter whether a tensor's requires_grad was originally True or False, none of the operations done inside this block build a computation graph or record grad_fn, and the results automatically have requires_grad=False)(the benefits are: the test phase doesn't need to compute gradients at all, which would just waste GPU memory and computation; not recording the computation graph greatly reduces GPU memory usage)
            for X, y in test_loader:
                X, y = X.to(device), y.to(device)   # Load the data onto the device
                output = model(X)   # Forward propagation prediction

                # Accumulate the number of correct predictions
                pred = output.argmax(dim = 1)  # Within one row of data, select the index [0, 9] corresponding to the highest probability value
                test_correct_num += pred.eq(y).sum()   # Accumulate the number of correct predictions

        # Compute the prediction accuracy
        this_test_acc = test_correct_num / len(test_dataset)

        # Print the results of this epoch's training and testing
        print(f'train_loss: {this_loss:.4f}, train_acc: {this_train_acc:.4f}, test_acc: {this_test_acc:.4f}')

    return this_loss, this_train_acc.item(), this_test_acc.item()   # [Added for repo] return the last epoch's results so they can be saved

# Define the parameters needed by train_test, for passing them in later
# Define the specified running device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# Define the hyperparameters
lr = 0.003    # Since the Adam optimizer uses Momentum + RMSProp's gentler learning-rate decay, lr can be set smaller
epoch_num = 30      # [Added for repo] tuned: was lr = 0.01, epoch_num = 20, batch_size = 256 (see README, hyperparameter sweep)
batch_size = 128

# Call the function to do training and testing
final_loss, final_train_acc, final_test_acc = train_test(model, train_dataset, test_dataset, lr, epoch_num, batch_size, device)   # [Added for repo] receive the returned results

# [Added for repo] save the trained model parameters and the final metrics
os.makedirs('models', exist_ok = True)
os.makedirs('results', exist_ok = True)
torch.save(model.state_dict(), 'models/lenet_fashion.pth')
with open('results/metrics.json', 'w') as f:
    json.dump({'epochs': epoch_num, 'lr': lr, 'batch_size': batch_size, 'optimizer': 'Adam',
               'device': str(device), 'train_loss': round(final_loss, 4),
               'train_acc': round(final_train_acc, 4), 'test_acc': round(final_test_acc, 4)}, f, indent = 4)



# Select one piece of data for a manual comparison test, to check the prediction performance
plt.imshow(x_test[666, 0, :, :], cmap = 'gray')   # Take out the 666th grayscale image data
plt.savefig('results/sample_666.png')   # [Added for repo] also save the image (plt.show() shows nothing on a headless server)
plt.show()
print(f'real label: {y_test[666]}')  # Check the corresponding real class label
# Pass into the trained model, do forward propagation, make a prediction
output = model(x_test[666].unsqueeze(0).to(device))    # Since the shape extracted by x_test[666] is (1, 28, 28), but the model needs shape (1, 1, 28, 28) --> one piece of data, 1 color channel, 28H, 28W, so we need to add a dimension (unsqueeze)
y_pred = output.argmax(dim=1)   # From [0-9], select the label with the highest probability as the final prediction
print(f'predict label: {y_pred}')   # Print the model's prediction result
