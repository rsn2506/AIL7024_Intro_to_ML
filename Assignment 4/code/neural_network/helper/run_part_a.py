"""Trains A1 (NumPy network) and A2 (sklearn) on Fashion-MNIST (all 10 classes).

    python helper/run_part_a.py              # uses the files in implement/
    python helper/run_part_a.py --seed 1     # different seed
"""
import argparse
import json
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import CHECKPOINT_DIR, EPOCHS, HIDDEN_SIZES, RESULTS_DIR, ROOT, SEED
from data import get_task
from plots import save_prediction_grid
from train_loop import evaluate, load_module, train_numpy, train_sklearn


def run(part_a, seed=SEED, epochs=EPOCHS, max_train=None, verbose=True):
    """Returns a dict with the test accuracies and the training histories."""
    data = get_task(max_train=max_train)
    n_classes = len(data["class_names"])

    if verbose:
        print("A1: NumPy network")
    params = part_a.init_params([data["X_train"].shape[1]] + HIDDEN_SIZES + [n_classes], np.random.default_rng(seed))
    trainable = list(params.keys())
    best_params, hist1 = train_numpy(part_a, params, data, trainable, epochs, seed, verbose)
    _, acc1 = evaluate(part_a, best_params, data["X_test"], data["y_test"])

    if verbose:
        print("A2: sklearn MLPClassifier")
    model = part_a.build_sklearn_mlp(seed)
    hist2 = train_sklearn(model, data, epochs, verbose)
    acc2 = model.score(data["X_test"], data["y_test"])

    return {"numpy_test_acc": float(acc1), "sklearn_test_acc": float(acc2),
            "numpy_history": hist1, "sklearn_history": hist2,
            "numpy_params": best_params, "sklearn_model": model}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default="implement", help="folder containing part_a.py")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    args = ap.parse_args()

    part_a = load_module(os.path.join(ROOT, args.folder), "part_a")
    out = run(part_a, args.seed, args.epochs)

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    params, model = out.pop("numpy_params"), out.pop("sklearn_model")
    np.savez(os.path.join(CHECKPOINT_DIR, f"numpy_mlp_seed{args.seed}.npz"), **params)
    with open(os.path.join(CHECKPOINT_DIR, f"sklearn_mlp_seed{args.seed}.pkl"), "wb") as f:
        pickle.dump(model, f)
    with open(os.path.join(RESULTS_DIR, f"part_a_seed{args.seed}.json"), "w") as f:
        json.dump(out, f)

    grid_path = os.path.join(RESULTS_DIR, f"part_a_predictions_seed{args.seed}.png")
    save_prediction_grid(get_task(),
                         {"A1 NumPy": lambda X: part_a.forward(params, X)[0].argmax(axis=1),
                          "A2 sklearn": model.predict},
                         grid_path, args.seed)

    print("\n=== Part A: test accuracy on the 10 classes ===")
    print(f"  A1  NumPy network : {out['numpy_test_acc']:.4f}")
    print(f"  A2  sklearn MLP   : {out['sklearn_test_acc']:.4f}")
    print(f"  difference        : {abs(out['numpy_test_acc'] - out['sklearn_test_acc']) * 100:.2f} points")
    print(f"\nSaved: results/part_a_seed{args.seed}.json, the 2 models in checkpoints/, and {os.path.relpath(grid_path, ROOT)}")
