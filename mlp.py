"""A fully connected 784 -> 28 -> 10 network for MNIST, in plain NumPy."""
import gzip
from pathlib import Path

import numpy as np

from download_mnist import DATA_DIR, download

WEIGHTS_PATH = Path(__file__).parent / "mlp_weights.npz"
EPOCHS = 5
BATCH_SIZE = 128
LEARNING_RATE = 0.01


def load_split(prefix):
    """Return (images, labels): images are (N, 784) floats in [0, 1]."""
    with gzip.open(DATA_DIR / f"{prefix}-images-idx3-ubyte.gz") as f:
        images = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 784)
    with gzip.open(DATA_DIR / f"{prefix}-labels-idx1-ubyte.gz") as f:
        labels = np.frombuffer(f.read(), np.uint8, offset=8).astype(np.int64)
    return images.astype(np.float32) / 255, labels


class MLP:
    def __init__(self, n_in=784, n_hidden=28, n_out=10, seed=0):
        rng = np.random.default_rng(seed)
        # Weights are scaled by layer size so signals start at a sensible magnitude.
        self.W1 = (rng.standard_normal((n_in, n_hidden)) * np.sqrt(2 / n_in)).astype(np.float32)
        self.b1 = np.zeros(n_hidden, np.float32)
        self.W2 = (rng.standard_normal((n_hidden, n_out)) * np.sqrt(1 / n_hidden)).astype(np.float32)
        self.b2 = np.zeros(n_out, np.float32)

    def forward(self, x):
        """Return (hidden activations, output probabilities)."""
        hidden = np.maximum(0, x @ self.W1 + self.b1)  # ReLU
        logits = hidden @ self.W2 + self.b2
        logits = logits - logits.max(axis=1, keepdims=True)  # avoids overflow in exp
        exp = np.exp(logits)
        return hidden, exp / exp.sum(axis=1, keepdims=True)  # softmax

    def gradients(self, x, y):
        """Backpropagation. Return (mean cross-entropy loss, gradient per parameter)."""
        n = len(x)
        hidden, probs = self.forward(x)
        loss = -np.log(probs[np.arange(n), y] + 1e-12).mean()

        d_logits = probs.copy()
        d_logits[np.arange(n), y] -= 1
        d_logits /= n
        d_hidden = (d_logits @ self.W2.T) * (hidden > 0)
        return loss, {
            "W1": x.T @ d_hidden,
            "b1": d_hidden.sum(axis=0),
            "W2": hidden.T @ d_logits,
            "b2": d_logits.sum(axis=0),
        }

    def train_step(self, x, y, lr):
        loss, grads = self.gradients(x, y)
        for name, grad in grads.items():
            param = getattr(self, name)
            param -= lr * grad  # updates the array in place
        return loss

    def predict(self, x):
        return self.forward(x)[1].argmax(axis=1)

    def accuracy(self, x, y):
        return (self.predict(x) == y).mean()

    def save(self, path=WEIGHTS_PATH):
        np.savez(path, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2)

    @classmethod
    def load(cls, path=WEIGHTS_PATH):
        model = cls()
        with np.load(path) as weights:
            for name in weights.files:
                setattr(model, name, weights[name])
        return model


def main():
    download()
    x_train, y_train = load_split("train")
    x_test, y_test = load_split("t10k")
    print(f"train: {x_train.shape}, test: {x_test.shape}")

    model = MLP()
    n_params = sum(p.size for p in (model.W1, model.b1, model.W2, model.b2))
    print(f"network: 784 -> 28 -> 10 ({n_params:,} parameters)")

    rng = np.random.default_rng(0)
    for epoch in range(1, EPOCHS + 1):
        order = rng.permutation(len(x_train))
        total_loss = 0.0
        for start in range(0, len(order), BATCH_SIZE):
            batch = order[start:start + BATCH_SIZE]
            total_loss += model.train_step(x_train[batch], y_train[batch], LEARNING_RATE) * len(batch)
        print(f"epoch {epoch:2d}  loss {total_loss / len(order):.4f}  "
              f"train accuracy {model.accuracy(x_train, y_train):.2%}")

    # The test set is only used here, after training has finished.
    print(f"test accuracy {model.accuracy(x_test, y_test):.2%}")
    model.save()
    print(f"saved weights to {WEIGHTS_PATH.name}")


if __name__ == "__main__":
    main()
