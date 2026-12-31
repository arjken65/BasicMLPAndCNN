"""A fully connected 784 -> 128 -> 64 -> 10 network for MNIST, in plain NumPy.

Sigmoid hidden layers, Xavier initialization, dropout, SGD with momentum,
weight decay, a step learning rate schedule and early stopping.
"""
from pathlib import Path

import numpy as np

from download_mnist import download
from mlp import load_split

WEIGHTS_PATH = Path(__file__).parent / "revised_mlp_weights.npz"
LAYER_SIZES = (784, 128, 64, 10)
N_TRAIN = 50_000         # the other 10,000 training images become the validation set
BATCH_SIZE = 32
MAX_EPOCHS = 100         # upper limit; early stopping normally ends training sooner
LEARNING_RATE = 0.005
LR_HALVE_EVERY = 8       # epochs
MOMENTUM = 0.95
WEIGHT_DECAY = 0.0001
DROPOUT = 0.15           # probability of dropping each hidden neuron, training only
PATIENCE = 10            # stop after this many epochs without a better validation accuracy


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def softmax(z):
    exp = np.exp(z - z.max(axis=1, keepdims=True))  # subtracting the max avoids overflow
    return exp / exp.sum(axis=1, keepdims=True)


class RevisedMLP:
    def __init__(self, sizes=LAYER_SIZES, dropout=DROPOUT, seed=0):
        self.rng = np.random.default_rng(seed)
        self.dropout = dropout
        self.weights, self.biases = [], []
        for n_in, n_out in zip(sizes[:-1], sizes[1:]):
            limit = np.sqrt(6 / (n_in + n_out))  # Xavier (Glorot) uniform
            self.weights.append(self.rng.uniform(-limit, limit, (n_in, n_out)).astype(np.float32))
            self.biases.append(np.zeros(n_out, np.float32))
        self.weight_velocity = [np.zeros_like(w) for w in self.weights]
        self.bias_velocity = [np.zeros_like(b) for b in self.biases]

    def forward(self, x, training=False):
        """Return (probabilities, layer inputs, sigmoid outputs, dropout masks)."""
        inputs, activations, masks = [x], [], []
        for w, b in zip(self.weights[:-1], self.biases[:-1]):
            a = sigmoid(inputs[-1] @ w + b)
            activations.append(a)
            if training and self.dropout > 0:
                # Inverted dropout: scaling up the surviving neurons here means
                # nothing needs to change at validation or test time.
                keep = 1 - self.dropout
                mask = (self.rng.random(a.shape) < keep).astype(a.dtype) / a.dtype.type(keep)
                a = a * mask
            else:
                mask = None
            masks.append(mask)
            inputs.append(a)
        return softmax(inputs[-1] @ self.weights[-1] + self.biases[-1]), inputs, activations, masks

    def gradients(self, x, y):
        """Backpropagation with dropout on. Return (loss, weight grads, bias grads)."""
        rows = np.arange(len(x))
        probs, inputs, activations, masks = self.forward(x, training=True)
        loss = -np.log(probs[rows, y] + 1e-12).mean()

        delta = probs.copy()
        delta[rows, y] -= 1
        delta /= len(x)
        weight_grads, bias_grads = [], []
        for layer in reversed(range(len(self.weights))):
            weight_grads.insert(0, inputs[layer].T @ delta)
            bias_grads.insert(0, delta.sum(axis=0))
            if layer > 0:
                a, mask = activations[layer - 1], masks[layer - 1]
                delta = delta @ self.weights[layer].T
                if mask is not None:
                    delta = delta * mask
                delta = delta * a * (1 - a)  # derivative of sigmoid
        return loss, weight_grads, bias_grads

    def train_step(self, x, y, lr):
        loss, weight_grads, bias_grads = self.gradients(x, y)
        for w, v, grad in zip(self.weights, self.weight_velocity, weight_grads):
            v *= MOMENTUM
            v += grad + WEIGHT_DECAY * w  # weight decay applies to weights, not biases
            w -= lr * v
        for b, v, grad in zip(self.biases, self.bias_velocity, bias_grads):
            v *= MOMENTUM
            v += grad
            b -= lr * v
        return loss

    def predict(self, x):
        return self.forward(x)[0].argmax(axis=1)  # training=False, so no dropout

    def accuracy(self, x, y):
        return (self.predict(x) == y).mean()

    def get_params(self):
        return [p.copy() for p in self.weights + self.biases]

    def set_params(self, params):
        n = len(self.weights)
        self.weights = [p.copy() for p in params[:n]]
        self.biases = [p.copy() for p in params[n:]]

    def save(self, path=WEIGHTS_PATH):
        np.savez(path, *self.get_params())

    @classmethod
    def load(cls, path=WEIGHTS_PATH):
        model = cls()
        with np.load(path) as saved:
            model.set_params([saved[name] for name in saved.files])
        return model


def load_data(seed=0):
    """Return shuffled (train, validation, test) splits of 50k / 10k / 10k images."""
    x, y = load_split("train")
    order = np.random.default_rng(seed).permutation(len(x))
    train, val = order[:N_TRAIN], order[N_TRAIN:]
    return (x[train], y[train]), (x[val], y[val]), load_split("t10k")


def train(model, x_train, y_train, x_val, y_val, seed=0):
    """Train with early stopping, leaving the model with its best validation weights."""
    rng = np.random.default_rng(seed)
    best_accuracy, best_epoch, best_params = -1.0, 0, None
    for epoch in range(1, MAX_EPOCHS + 1):
        lr = LEARNING_RATE * 0.5 ** ((epoch - 1) // LR_HALVE_EVERY)
        order = rng.permutation(len(x_train))
        total_loss = 0.0
        for start in range(0, len(order), BATCH_SIZE):
            batch = order[start:start + BATCH_SIZE]
            total_loss += model.train_step(x_train[batch], y_train[batch], lr) * len(batch)

        val_accuracy = model.accuracy(x_val, y_val)
        improved = val_accuracy > best_accuracy
        if improved:
            best_accuracy, best_epoch, best_params = val_accuracy, epoch, model.get_params()
        print(f"epoch {epoch:3d}  lr {lr:.2e}  loss {total_loss / len(order):.4f}  "
              f"validation accuracy {val_accuracy:.2%}{'  *best' if improved else ''}")
        if epoch - best_epoch >= PATIENCE:
            print(f"early stop: no improvement for {PATIENCE} epochs")
            break
    model.set_params(best_params)
    return best_accuracy, best_epoch


def main():
    download()
    (x_train, y_train), (x_val, y_val), (x_test, y_test) = load_data()
    print(f"train: {len(x_train):,}  validation: {len(x_val):,}  test: {len(x_test):,}")

    model = RevisedMLP()
    n_params = sum(p.size for p in model.get_params())
    print(f"network: {' -> '.join(map(str, LAYER_SIZES))} ({n_params:,} parameters)")

    best_accuracy, best_epoch = train(model, x_train, y_train, x_val, y_val)
    print(f"best validation accuracy {best_accuracy:.2%} (epoch {best_epoch})")
    print(f"train accuracy {model.accuracy(x_train, y_train):.2%}")
    # The test set is only used here, after training has finished.
    print(f"test accuracy {model.accuracy(x_test, y_test):.2%}")
    model.save()
    print(f"saved weights to {WEIGHTS_PATH.name}")


if __name__ == "__main__":
    main()
