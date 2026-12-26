"""Trains Part B: the exact polynomial and the NumPy networks on f(t) = T_6(t), with 1 input (B1) and 10 inputs (B2).

    python helper/run_part_b.py              # uses the files in implement/
    python helper/run_part_b.py --seed 1     # different seed
    python helper/run_part_b.py --skip-b2-poly   # skip the slow (~1 min) 8,008-feature fit
"""
import argparse
import json
import os
import sys
import time
from math import comb

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import B_DEGREE, B_EPOCHS, B_WIDTHS, CHECKPOINT_DIR, RESULTS_DIR, ROOT, SEED
from synthetic import get_part_b_data, target
from train_loop import load_module


def rel_mse(pred, y):
    """Test MSE divided by Var(y): 1.0 is no better than predicting the mean."""
    return float(np.mean((pred - y) ** 2) / np.var(y))


def run_one(name, part_a, part_b, X_train, y_train, X_test, y_test, seed, epochs, fit_poly=True, verbose=True):
    n_inputs = X_train.shape[1]
    out = {"n_inputs": n_inputs, "poly": None, "networks": {}}
    if verbose:
        print(f"\n{name}: {n_inputs} input(s)")
    if fit_poly:
        start = time.time()
        predict = part_b.fit_poly(X_train, y_train, B_DEGREE)
        out["poly"] = {"degree": B_DEGREE, "n_params": comb(n_inputs + B_DEGREE, B_DEGREE),
                       "test_rel_mse": rel_mse(predict(X_test), y_test), "seconds": time.time() - start}
        if verbose:
            p = out["poly"]
            print(f"  polynomial p={B_DEGREE}  params {p['n_params']:6d}  test MSE/Var {p['test_rel_mse']:.2e}  ({p['seconds']:.1f}s)")
    params_by_width = {}
    for h in B_WIDTHS:
        start = time.time()
        params = part_b.fit_network(part_a, X_train, y_train, h, np.random.default_rng(seed), epochs)
        pred = part_a.forward(params, X_test.astype(np.float32))[0][:, 0]
        params_by_width[h] = params
        out["networks"][str(h)] = {"n_params": int(sum(v.size for v in params.values())),
                                   "test_rel_mse": rel_mse(pred, y_test), "seconds": time.time() - start}
        if verbose:
            r = out["networks"][str(h)]
            print(f"  network H={h:<3d}   params {r['n_params']:6d}  test MSE/Var {r['test_rel_mse']:.2e}  ({r['seconds']:.1f}s)")
    return out, params_by_width


def plot_b1(part_a, params_by_width, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    g = np.linspace(-1, 1, 1000)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(g, target(g), color="black", linewidth=2.5, label=f"true f(x) = T_{B_DEGREE}(x)")
    for color, (h, params) in zip(["#eb6834", "#9b59b6", "#2a9d8f", "#2a78d6"], params_by_width.items()):
        n = sum(v.size for v in params.values())
        pred = part_a.forward(params, g[:, None].astype(np.float32))[0][:, 0]
        ax.plot(g, pred, "--", color=color, linewidth=1.5, label=f"network H={h} ({n:,} params)")
    ax.set_xlabel("x")
    ax.set_ylabel("f(x)")
    ax.set_title(f"B1: degree-{B_DEGREE} polynomial with 1 input")
    ax.grid(True, color="#e4e3dd", linewidth=0.6)
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default="implement", help="folder containing part_a.py and part_b.py")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--epochs", type=int, default=B_EPOCHS)
    ap.add_argument("--skip-b2-poly", action="store_true", help="skip the slow exact polynomial fit in B2")
    args = ap.parse_args()

    part_a = load_module(os.path.join(ROOT, args.folder), "part_a")
    part_b = load_module(os.path.join(ROOT, args.folder), "part_b")
    data = get_part_b_data(args.seed)

    b1, nets1 = run_one("B1", part_a, part_b, data["X1_train"], data["y_train"], data["X1_test"], data["y_test"],
                        args.seed, args.epochs)
    b2, nets2 = run_one("B2", part_a, part_b, data["X2_train"], data["y_train"], data["X2_test"], data["y_test"],
                        args.seed, args.epochs, fit_poly=not args.skip_b2_poly)

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    for part, nets in [("b1", nets1), ("b2", nets2)]:
        for h, params in nets.items():
            np.savez(os.path.join(CHECKPOINT_DIR, f"part_{part}_H{h}_seed{args.seed}.npz"), **params)
    with open(os.path.join(RESULTS_DIR, f"part_b_seed{args.seed}.json"), "w") as f:
        json.dump({"B1": b1, "B2": b2}, f, indent=2)
    plot_path = os.path.join(RESULTS_DIR, f"part_b1_function_seed{args.seed}.png")
    plot_b1(part_a, nets1, plot_path)

    print(f"\nSaved: results/part_b_seed{args.seed}.json, the networks in checkpoints/part_b{{1,2}}_H*_seed{args.seed}.npz, "
          f"and {os.path.relpath(plot_path, ROOT)}")
    print("For B2 plots: get_part_b_data(seed) in helper/synthetic.py gives the same data and the direction w.")
