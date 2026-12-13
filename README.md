# Multilayer Perceptron from Scratch — MNIST Digit Classification

A fully connected neural network (Multilayer Perceptron, MLP) built **from scratch with NumPy**, without any deep-learning framework (no PyTorch, TensorFlow or Keras), and trained to classify the handwritten digits of the MNIST dataset.

The goal of the project is educational: to understand how a neural network works internally — forward propagation, backpropagation, gradient descent and the training procedure — by implementing every part by hand.

---

## Results

| Configuration | Value |
|---|---|
| Architecture | 784 → 128 → 128 → 10 |
| Hidden activation | ReLU |
| Output | Softmax + cross-entropy |
| Optimizer | Mini-batch gradient descent |
| Learning rate / batch size | 0.3 / 128 |
| Epochs run | 36 (early stopping; best weights from epoch 16 restored) |
| **Validation accuracy** | **98.00 %** (validation loss 0.0847) |
| **Test accuracy** | **97.98 %** (test loss 0.0718) |

Training loss kept falling towards zero (0.0005 by epoch 36) while the validation loss reached its minimum at epoch 16 and then slowly rose. That growing gap is overfitting, which early stopping caught by stopping training and restoring the epoch-16 weights.

For reference, the best results ever published on MNIST are around 99.9 %, obtained with ensembles of convolutional networks and data augmentation. A small fully connected network trained with plain gradient descent typically reaches 97–98.5 %, so this result is in the expected range for the architecture.

---

## Project structure

```
.
├── data/
│   ├── mnist_train.csv     # 60,000 training images (not versioned)
│   └── mnist_test.csv      # 10,000 test images (not versioned)
├── model.ipynb             # the whole project: data, network, training, evaluation
└── README.md
```

---

## Setup

The only dependencies are NumPy (the network), pandas (CSV loading), Matplotlib (plots) and Jupyter. The project uses an isolated virtual environment created with Python's built-in `venv`, so its packages don't interfere with the system Python or with other projects:

```bash
# create the environment inside the project folder
python -m venv .venv

# activate it
source .venv/bin/activate          # Linux / macOS
.venv\Scripts\activate             # Windows

# install the dependencies
pip install numpy pandas matplotlib jupyter
```

The `.venv/` folder should not be committed to version control.

Download the dataset in CSV format (e.g. the Kaggle dataset *"MNIST in CSV"*) and place `mnist_train.csv` and `mnist_test.csv` in the `data/` folder. Then open `model.ipynb` and run all cells.

---

## Dataset

MNIST contains 70,000 grayscale images of handwritten digits (0–9), each 28 × 28 pixels:

- **Training set:** 60,000 images
- **Test set:** 10,000 images

In the CSV format each row is one image: the first column is the `label`, followed by 784 columns with the pixel values (0–255), already flattened row by row. The classes are approximately balanced (between ~5,400 and ~6,700 training images per digit), so accuracy is a fair evaluation metric.

---

## Pipeline

### 1. Loading and exploration
The CSV files are loaded with pandas, inspected (`shape`, `head`, `describe`) and visualized: a grid of sample images and the label distribution of both sets.

Pandas is used **only to read and inspect the data**. Everything related to the network works on NumPy arrays (`.to_numpy()`).

### 2. Normalization
Pixel values are converted to `float32` and divided by 255, mapping them from [0, 255] to [0, 1]. Without this, the weighted sums in the first layer become very large and training is unstable.

### 3. One-hot encoding
Labels are kept in two formats:
- **integer labels** `y` (shape `(N,)`) — used to measure accuracy;
- **one-hot labels** `Y = np.eye(10)[y]` (shape `(N, 10)`) — used by the loss and its gradient, since the network outputs 10 probabilities per image.

### 4. Train / validation split
The 60,000 training images are split with a **random permutation and a fixed seed** (`SEED = 42`) into:

| Set | Size | Use |
|---|---|---|
| Training | 55,000 | computing gradients and updating the weights |
| Validation | 5,000 | monitoring training, early stopping, hyperparameter choice |
| Test | 10,000 | final evaluation, used **only once** at the end |

The indices are shuffled (not the arrays separately) so that every image stays paired with its label, and the fixed seed makes the split reproducible.

---

## Network implementation

The network is made of two classes.

### `Layer`
One fully connected layer: a linear transformation followed by an activation function.

- **Parameters:** weights `w` of shape `(n_in, n_out)` and biases `b` of shape `(1, n_out)` — one bias per neuron.
- **Initialization:** He initialization, `w ~ N(0, 1) · √(2 / n_in)`, suited to ReLU; biases start at zero.
- **Activations:** `relu`, `sigmoid`, `tanh` and `linear` (identity, used by the output layer, since softmax is applied by the network).

**Forward pass** — data is processed in mini-batches: every array has one example per row.

```
z = a_prev @ w + b          (N, n_in) @ (n_in, n_out) + (1, n_out) → (N, n_out)
a = f(z)                    element-wise activation
```

The layer caches `a_prev` and `z`, which are needed by the backward pass.

**Backward pass** — receives `da = ∂L/∂a`, the gradient of the loss with respect to the layer's output, and applies the chain rule with its local derivatives:

```
dz      = da * f'(z)              ∂L/∂z          (N, n_out)
dw      = a_prev.T @ dz           ∂L/∂w          (n_in, n_out)  – sums over the batch
db      = sum(dz, axis=0)         ∂L/∂b          (1, n_out)
da_prev = dz @ w.T                ∂L/∂a_prev     (N, n_in)      – passed to the previous layer
```

Every gradient has the same shape as the quantity it refers to. The matrix product `a_prev.T @ dz` is where the contributions of all the examples of the mini-batch are added together.

### `NN`
Holds the list of layers and implements the training logic.

- **Construction:** hidden layers are created automatically from the `hidden_sizes` hyperparameter (e.g. `[128, 128]`), followed by a linear output layer with 10 neurons. Each layer's input size is the previous layer's output size.
- **Output and loss:** the output layer produces raw scores (*logits*); softmax turns them into probabilities, and the loss is computed on them.
  - `cross_entropy` (default): `L = −(1/N) Σ Σ Y · log(P)`
  - `mse`: mean squared error on the raw outputs (implemented for comparison; cross-entropy is the appropriate choice for classification).
- **`iteration`:** one mini-batch → forward pass, loss, backward pass, weight update. Returns the loss.
- **`epoch`:** shuffles the training set and runs one iteration per mini-batch. Returns the average training loss.
- **`prediction`:** forward pass only, returning class probabilities.
- **`weight_update`:** plain gradient descent, `w ← w − η · dw`, `b ← b − η · db`.

#### Softmax + cross-entropy gradient
Softmax is applied outside the `Layer` class because it is not element-wise (each probability depends on all the logits) and because, combined with cross-entropy, its gradient simplifies to:

```
∂L/∂z = (P − Y) / N
```

(derivation: `∂L/∂p_k = −y_k / p_k`, `∂p_k/∂z_j = p_k (δ_kj − p_j)`; combining them with the chain rule and using `Σ y_k = 1` gives `p_j − y_j`). This is the gradient that starts the backward pass. The `1/N` comes from averaging the loss over the mini-batch and is applied **only here**: it is carried through every layer by the chain rule, so `Layer.backward` does not divide by the batch size again. It is also numerically stable, since it never divides by a probability. Softmax itself subtracts the row maximum before exponentiating to avoid overflow, and the loss adds `1e-12` inside the logarithm to avoid `log(0)`.

#### Why mini-batches allow matrix multiplication
The weights are updated only once per mini-batch, after its forward and backward passes are complete. During an iteration they are constant, so all the images of the batch can be stacked as the rows of one matrix and processed in a single matrix multiplication. With pure stochastic gradient descent (batch size 1) the weights change after every image, so the images must be processed one at a time.

---

## Training procedure

Training is handled by the `train` function:

1. Train for one epoch on the training set.
2. Evaluate loss and accuracy on the validation set.
3. If the validation loss improved by more than `min_delta`, save a copy of the weights as the best model so far.
4. **Early stopping:** if the validation loss has not improved for `patience` consecutive epochs, stop training.
5. At the end, **restore the best weights** found.

The validation loss is monitored rather than accuracy because it changes more smoothly and reveals overfitting earlier. The weights are saved with `.copy()`; otherwise the saved arrays would be modified in place by later updates.

The function returns a `history` dictionary (`train_loss`, `val_loss`, `val_acc`) that can be used to plot learning curves.

### Hyperparameters

All hyperparameters are kept in a single `config` dictionary:

| Hyperparameter | Value used | Notes |
|---|---|---|
| `hidden_sizes` | `[128, 128]` | list of hidden layer sizes |
| `learning_rate` | `0.3` | chosen with a log-scale sweep (0.001 – 3); 0.1–0.3 trained best, 3.0 diverged |
| `batch_size` | `128` | |
| `epochs` | `500` | maximum number of epochs (early stopping ends training much sooner) |
| `patience` | `20` | early stopping |
| `activation`, `init` | `relu`, `he` | documented in the config, set in the code |
| `momentum`, `weight_decay`, `lr_decay` | — | **not implemented yet** (see below) |

---

## Evaluation

After training, the restored best model is evaluated **once** on the test set, reporting test loss and accuracy. Individual test images can be displayed together with the true label, the predicted label and the prediction confidence (the maximum softmax probability).

---

## Not implemented (out of scope)

The aim of the project was to build and understand the core mechanics of a neural network. The following techniques were deliberately left out; most of them are small additions to the existing code.

### Optimization
- **Momentum** — accumulate a running average of past gradients per layer and update along it; usually speeds up and stabilizes training. (`momentum` is in the config but unused.)
- **Adam / RMSProp** — adaptive learning rates per parameter.
- **Learning-rate decay** — reduce the learning rate during training (e.g. multiply by 0.95 per epoch, or halve it when the validation loss plateaus). (`lr_decay` is in the config but unused.)

### Regularization
- **Weight decay (L2 regularization)** — add `λ · w` to the weight gradient to keep weights small and reduce overfitting. (`weight_decay` is in the config but unused.)
- **Dropout** — randomly disable neurons during training; requires a training/evaluation mode in `Layer`.
- **Data augmentation** — random small shifts and rotations of the training images; the most effective single improvement for MNIST.

### Architecture
- **Batch normalization.**
- **Xavier initialization** for `sigmoid` / `tanh` layers (He initialization is used for every layer).
- **Convolutional layers** — the natural next step: an MLP treats the 784 pixels as unrelated inputs, while convolutions exploit the spatial structure of images and hold the best results on MNIST.

### Tooling and analysis
- **Numerical gradient check** — compare the analytic gradients with finite differences to verify backpropagation.
- **Learning-curve plots** and a **confusion matrix** to see which digits are confused.
- **Saving and loading** the trained weights (e.g. `np.savez`).
- **Fully reproducible training** — the data split uses a fixed seed, but weight initialization and shuffling use NumPy's global generator without a seed.
