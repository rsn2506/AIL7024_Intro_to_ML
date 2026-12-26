"""Generic training code used by run_part_a.py and the autograder."""
import copy
import importlib.util
import os

import numpy as np
from sklearn.metrics import log_loss

from config import BATCH_SIZE, LR, MOMENTUM


def load_module(folder, name):
    """Imports <folder>/<name>.py (e.g. folder='implement', name='part_a')."""
    path = os.path.join(folder, name + ".py")
    spec = importlib.util.spec_from_file_location(f"{os.path.basename(folder)}_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def evaluate(part_a, params, X, y, chunk=1000):
    """Returns (loss, accuracy) of a NumPy model on (X, y)."""
    total_loss, correct = 0.0, 0
    for i in range(0, len(X), chunk):
        logits, _ = part_a.forward(params, X[i:i + chunk])
        loss, _ = part_a.softmax_cross_entropy(logits, y[i:i + chunk])
        total_loss += loss * len(logits)
        correct += (logits.argmax(axis=1) == y[i:i + chunk]).sum()
    return total_loss / len(X), correct / len(X)


def train_numpy(part_a, params, data, trainable, epochs, seed, verbose=True):
    """Trains `params` in place with mini-batch SGD + momentum.
    Only the parameter names in `trainable` are updated.
    Returns (best_params, history): best_params is a copy of the parameters from the
    epoch with the highest validation accuracy."""
    X, y = data["X_train"], data["y_train"]
    rng = np.random.default_rng(seed)                       # controls the batch order
    velocity = {k: np.zeros_like(v) for k, v in params.items()}
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_acc, best_params = -1.0, None

    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(X))
        losses = []
        for i in range(0, len(X), BATCH_SIZE):
            idx = order[i:i + BATCH_SIZE]
            logits, cache = part_a.forward(params, X[idx])
            loss, dlogits = part_a.softmax_cross_entropy(logits, y[idx])
            grads = part_a.backward(params, cache, dlogits)
            part_a.sgd_momentum_step(params, grads, velocity, LR, MOMENTUM, trainable)
            losses.append(loss)

        val_loss, val_acc = evaluate(part_a, params, data["X_val"], data["y_val"])
        _, train_acc = evaluate(part_a, params, X, y)       # accuracy on the full training set, end of epoch
        history["train_loss"].append(float(np.mean(losses)))
        history["train_acc"].append(float(train_acc))
        history["val_loss"].append(float(val_loss))
        history["val_acc"].append(float(val_acc))
        if val_acc > best_acc:
            best_acc, best_params = val_acc, {k: v.copy() for k, v in params.items()}
        if verbose:
            print(f"  epoch {epoch:2d}  train loss {np.mean(losses):.4f}  train acc {train_acc:.4f}  "
                  f"val loss {val_loss:.4f}  val acc {val_acc:.4f}")
    return best_params, history


def train_sklearn(model, data, epochs, verbose=True):
    """Trains an sklearn MLPClassifier one epoch at a time (partial_fit) so we can
    track validation accuracy. Restores the weights of the best validation epoch.
    Returns history."""
    classes = np.unique(data["y_train"])
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_acc, best_weights = -1.0, None

    for epoch in range(1, epochs + 1):
        model.partial_fit(data["X_train"], data["y_train"], classes=classes)
        val_acc = model.score(data["X_val"], data["y_val"])
        train_acc = model.score(data["X_train"], data["y_train"])
        val_loss = log_loss(data["y_val"], model.predict_proba(data["X_val"]), labels=classes)
        history["train_loss"].append(float(model.loss_))
        history["train_acc"].append(float(train_acc))
        history["val_loss"].append(float(val_loss))
        history["val_acc"].append(float(val_acc))
        if val_acc > best_acc:
            best_acc = val_acc
            best_weights = (copy.deepcopy(model.coefs_), copy.deepcopy(model.intercepts_))
        if verbose:
            print(f"  epoch {epoch:2d}  train loss {model.loss_:.4f}  train acc {train_acc:.4f}  "
                  f"val loss {val_loss:.4f}  val acc {val_acc:.4f}")

    model.coefs_, model.intercepts_ = best_weights
    return history
