"""Loads Fashion-MNIST (all 10 classes) for this assignment.

Usage:
    from data import get_task
    d = get_task()
    d["X_train"], d["y_train"], d["X_val"], d["y_val"], d["X_test"], d["y_test"]
    d["class_names"]          # list of class names; label i is class_names[i]
    d["mean"], d["std"]       # the standardisation that was applied (one value each: images are grayscale)

Images come back flattened to 784 numbers and standardised.
To display one, use to_image(x, d["mean"], d["std"]) -> (28, 28) uint8 array for plt.imshow(..., cmap="gray").
Run `python helper/data.py` to print a summary.
"""
import os

import numpy as np

from config import FASHION_DIR, SPLIT_SEED, VAL_FRACTION

CLASS_NAMES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

CLASSES = list(range(10))   # Fashion-MNIST label ids used in this assignment (all of them)


def _read_idx(path):
    """Reads an (uncompressed) IDX file: 16-byte header for images, 8-byte header for labels."""
    with open(path, "rb") as f:
        raw = f.read()
    if int.from_bytes(raw[:4], "big") == 2051:            # images
        n, rows, cols = (int.from_bytes(raw[i:i + 4], "big") for i in (4, 8, 12))
        return np.frombuffer(raw, np.uint8, offset=16).reshape(n, rows, cols)
    return np.frombuffer(raw, np.uint8, offset=8).astype(np.int64)    # labels


def _load_fashion_mnist():
    """Returns raw uint8 images (N,28,28), labels 0-9, for train and test, plus class names."""
    if not os.path.isdir(FASHION_DIR):
        raise FileNotFoundError(f"{FASHION_DIR} not found. Unzip archive.zip inside "
                                f"{os.path.dirname(FASHION_DIR)} first (unzip archive.zip -d archive).")
    X_train = _read_idx(os.path.join(FASHION_DIR, "train-images-idx3-ubyte"))
    y_train = _read_idx(os.path.join(FASHION_DIR, "train-labels-idx1-ubyte"))
    X_test = _read_idx(os.path.join(FASHION_DIR, "t10k-images-idx3-ubyte"))
    y_test = _read_idx(os.path.join(FASHION_DIR, "t10k-labels-idx1-ubyte"))
    return X_train, y_train, X_test, y_test, CLASS_NAMES


def _select_classes(X, y, classes):
    """Keeps only images of the given original classes and relabels them 0..len-1."""
    keep = np.isin(y, classes)
    new_label = {c: i for i, c in enumerate(classes)}
    return X[keep], np.array([new_label[c] for c in y[keep]])


def _split_train_val(y, rng):
    """Stratified split: each class is split val_fraction / (1 - val_fraction)."""
    train_idx, val_idx = [], []
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0])
        n_val = int(round(len(idx) * VAL_FRACTION))
        val_idx.append(idx[:n_val])
        train_idx.append(idx[n_val:])
    # shuffle so classes are mixed
    return rng.permutation(np.concatenate(train_idx)), rng.permutation(np.concatenate(val_idx))


def _flatten(X, mean, std):
    X = (X.astype(np.float32) / 255.0 - mean) / std
    return X.reshape(len(X), -1)


def to_image(x, mean, std):
    """Turns ONE standardised, flattened image x of shape (784,) back into a (28, 28)
    uint8 picture that can be shown with plt.imshow(..., cmap="gray")."""
    img = x.reshape(28, 28) * std + mean
    return (np.clip(img, 0, 1) * 255).round().astype(np.uint8)


def get_task(max_train=None):
    """max_train: optional, keep only this many training images (used for quick tests).
    Validation and test sets are not reduced."""
    X_tr_all, y_tr_all, X_te_all, y_te_all, names = _load_fashion_mnist()

    X, y = _select_classes(X_tr_all, y_tr_all, CLASSES)
    X_test, y_test = _select_classes(X_te_all, y_te_all, CLASSES)
    tr, va = _split_train_val(y, np.random.default_rng(SPLIT_SEED))

    # pixel mean/std, computed on the full training split (before max_train)
    pixels = X[tr].astype(np.float32) / 255.0
    mean, std = np.float32(pixels.mean()), np.float32(pixels.std())
    if max_train is not None:
        tr = tr[:max_train]

    return {
        "X_train": _flatten(X[tr], mean, std), "y_train": y[tr],
        "X_val": _flatten(X[va], mean, std), "y_val": y[va],
        "X_test": _flatten(X_test, mean, std), "y_test": y_test,
        "class_names": [names[c] for c in CLASSES],
        "mean": mean, "std": std,
    }


if __name__ == "__main__":
    d = get_task()
    print(f"classes = {d['class_names']}")
    for s in ["train", "val", "test"]:
        X, y = d[f"X_{s}"], d[f"y_{s}"]
        print(f"  {s:5s} X{X.shape} {X.dtype}  per-class counts {np.bincount(y).tolist()}"
              f"  mean {X.mean():+.3f} std {X.std():.3f}")
