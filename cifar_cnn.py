"""A convolutional neural network for CIFAR-10, in PyTorch.

Every setting you are likely to tune is in the block below.
"""
from pathlib import Path

import torch
from torch import nn
from torchvision.datasets import CIFAR10

# ============================ HYPERPARAMETERS ============================

# --- Data ---
VAL_SIZE = 5_000              # images held out of the 50,000 training images for validation
BATCH_SIZE = 128              # if you multiply this, consider multiplying LEARNING_RATE too
SEED = 0                      # controls the split, starting weights, shuffling and dropout

# --- Data augmentation (training images only) ---
RANDOM_FLIP = True            # mirror half of the images left-right
CROP_PADDING = 0              # shift images by up to this many pixels; 0 = off

# --- Convolutional layers ---
CONV_CHANNELS = (16, 32, 64) # filters in each block; add or remove numbers to change depth
CONVS_PER_BLOCK = 1           # convolution layers in each block before pooling
KERNEL_SIZE = 3               # filter width and height
POOL_SIZE = 2                 # each block divides image width and height by this
USE_BATCH_NORM = True         # normalize after each convolution

# --- Fully connected layers ---
DENSE_SIZES = (128,)          # neurons in each hidden layer; () = none

# --- Activation and dropout ---
ACTIVATION = "relu"           # "relu", "leaky_relu", "gelu", "sigmoid" or "tanh"
CONV_DROPOUT = 0.0            # chance of dropping a whole feature map after each block
DENSE_DROPOUT = 0.0           # chance of dropping a neuron after each hidden dense layer

# --- Optimizer ---
OPTIMIZER = "sgd"             # "sgd", "adam" or "adamw"
LEARNING_RATE = 0.05          # for adam/adamw, start around 0.001
MOMENTUM = 0.9                # sgd only
WEIGHT_DECAY = 0.0005
LABEL_SMOOTHING = 0.0         # 0 = off; 0.1 is a common value

# --- Learning rate schedule ---
LR_SCHEDULE = "cosine"        # "cosine" (falls smoothly to ~0 by MAX_EPOCHS), "step" or "none"
LR_STEP_EVERY = 8             # "step" only: epochs between drops
LR_STEP_FACTOR = 0.5          # "step" only: multiply the learning rate by this at each drop

# --- Training length ---
MAX_EPOCHS = 8
PATIENCE = 8                 # stop after this many epochs without a better validation accuracy

# =========================================================================

PROJECT_DIR = Path(__file__).parent
DATA_DIR = PROJECT_DIR / "data"
WEIGHTS_PATH = PROJECT_DIR / "cifar_cnn_weights.pt"

ACTIVATIONS = {
    "relu": nn.ReLU,
    "leaky_relu": nn.LeakyReLU,
    "gelu": nn.GELU,
    "sigmoid": nn.Sigmoid,
    "tanh": nn.Tanh,
}


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():  # Mac GPU
        return torch.device("mps")
    return torch.device("cpu")


def load_data():
    """Return (train, validation, test), each a pair of (uint8 images, labels)."""
    def to_tensors(dataset):
        images = torch.from_numpy(dataset.data).permute(0, 3, 1, 2).contiguous()
        return images, torch.tensor(dataset.targets)

    x, y = to_tensors(CIFAR10(DATA_DIR, train=True, download=True))
    test = to_tensors(CIFAR10(DATA_DIR, train=False, download=True))
    order = torch.randperm(len(x), generator=torch.Generator().manual_seed(SEED))
    val, train = order[:VAL_SIZE], order[VAL_SIZE:]
    return (x[train], y[train]), (x[val], y[val]), test


def augment(images):
    """Randomly flip and shift each image in a batch."""
    n, channels, height, width = images.shape
    if RANDOM_FLIP:
        flip = torch.rand(n) < 0.5
        images = torch.where(flip[:, None, None, None], images.flip(3), images)
    if CROP_PADDING > 0:
        padded = nn.functional.pad(images, (CROP_PADDING,) * 4)
        rows = torch.randint(0, 2 * CROP_PADDING + 1, (n, 1)) + torch.arange(height)
        cols = torch.randint(0, 2 * CROP_PADDING + 1, (n, 1)) + torch.arange(width)
        images = padded[
            torch.arange(n)[:, None, None, None],
            torch.arange(channels)[None, :, None, None],
            rows[:, None, :, None],
            cols[:, None, None, :],
        ]
    return images


class CNN(nn.Module):
    def __init__(self, n_classes=10, in_channels=3, image_size=32):
        super().__init__()
        activation = ACTIVATIONS[ACTIVATION]
        # Pixel mean and spread of the CIFAR-10 training images, per color channel.
        self.register_buffer("mean", torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1))

        layers = []
        for out_channels in CONV_CHANNELS:
            for _ in range(CONVS_PER_BLOCK):
                layers.append(nn.Conv2d(in_channels, out_channels, KERNEL_SIZE,
                                        padding="same", bias=not USE_BATCH_NORM))
                if USE_BATCH_NORM:
                    layers.append(nn.BatchNorm2d(out_channels))
                layers.append(activation())
                in_channels = out_channels
            layers.append(nn.MaxPool2d(POOL_SIZE))
            layers.append(nn.Dropout2d(CONV_DROPOUT))
            image_size //= POOL_SIZE
        if image_size < 1:
            raise ValueError("Too many blocks: pooling shrinks the image to nothing. "
                             "Shorten CONV_CHANNELS or lower POOL_SIZE.")
        self.features = nn.Sequential(*layers)

        layers = [nn.Flatten()]
        n_in = in_channels * image_size * image_size
        for size in DENSE_SIZES:
            layers += [nn.Linear(n_in, size), activation(), nn.Dropout(DENSE_DROPOUT)]
            n_in = size
        layers.append(nn.Linear(n_in, n_classes))
        self.classifier = nn.Sequential(*layers)

    def forward(self, images):
        """Take uint8 images and return raw scores; softmax turns them into probabilities."""
        x = (images.float() / 255 - self.mean) / self.std
        return self.classifier(self.features(x))


def make_optimizer(model):
    if OPTIMIZER == "sgd":
        return torch.optim.SGD(model.parameters(), lr=LEARNING_RATE,
                               momentum=MOMENTUM, weight_decay=WEIGHT_DECAY)
    if OPTIMIZER == "adam":
        return torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    if OPTIMIZER == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    raise ValueError(f"Unknown OPTIMIZER: {OPTIMIZER!r}")


def make_scheduler(optimizer):
    if LR_SCHEDULE == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS)
    if LR_SCHEDULE == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, LR_STEP_EVERY, gamma=LR_STEP_FACTOR)
    if LR_SCHEDULE == "none":
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda epoch: 1.0)
    raise ValueError(f"Unknown LR_SCHEDULE: {LR_SCHEDULE!r}")


def train_one_epoch(model, optimizer, loss_fn, x, y, device):
    model.train()  # dropout on
    order = torch.randperm(len(x))
    # The last incomplete batch is skipped; shuffling means it differs every epoch.
    batches = order[:len(order) // BATCH_SIZE * BATCH_SIZE].split(BATCH_SIZE)
    total_loss = 0.0
    for batch in batches:
        images, labels = augment(x[batch]).to(device), y[batch].to(device)
        optimizer.zero_grad()
        loss = loss_fn(model(images), labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(batches)


@torch.no_grad()
def accuracy(model, x, y, device):
    model.eval()  # dropout off
    correct = 0
    for images, labels in zip(x.split(500), y.split(500)):
        correct += (model(images.to(device)).argmax(dim=1).cpu() == labels).sum().item()
    return correct / len(x)


def main():
    torch.manual_seed(SEED)
    device = pick_device()
    (x_train, y_train), (x_val, y_val), (x_test, y_test) = load_data()
    print(f"train: {len(x_train):,}  validation: {len(x_val):,}  test: {len(x_test):,}")

    model = CNN().to(device)
    print(model)
    print(f"{sum(p.numel() for p in model.parameters()):,} parameters, training on {device}")

    optimizer = make_optimizer(model)
    scheduler = make_scheduler(optimizer)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)

    best_accuracy, best_epoch = -1.0, 0
    for epoch in range(1, MAX_EPOCHS + 1):
        lr = optimizer.param_groups[0]["lr"]
        loss = train_one_epoch(model, optimizer, loss_fn, x_train, y_train, device)
        scheduler.step()
        val_accuracy = accuracy(model, x_val, y_val, device)
        improved = val_accuracy > best_accuracy
        if improved:
            best_accuracy, best_epoch = val_accuracy, epoch
            torch.save(model.state_dict(), WEIGHTS_PATH)
        print(f"epoch {epoch:3d}  lr {lr:.2e}  loss {loss:.4f}  "
              f"validation accuracy {val_accuracy:.2%}{'  *best' if improved else ''}", flush=True)
        if epoch - best_epoch >= PATIENCE:
            print(f"early stop: no improvement for {PATIENCE} epochs")
            break

    # Go back to the best epoch. The test set is only used here, after training.
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=device))
    print(f"best validation accuracy {best_accuracy:.2%} (epoch {best_epoch})")
    print(f"train accuracy {accuracy(model, x_train, y_train, device):.2%}")
    print(f"test accuracy {accuracy(model, x_test, y_test, device):.2%}")
    print(f"saved weights to {WEIGHTS_PATH.name}")


if __name__ == "__main__":
    main()
