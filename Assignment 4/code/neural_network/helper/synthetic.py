"""Synthetic data for Part B (students do not edit this).

Target: f(t) = T_d(t) = cos(d * arccos(t)), the Chebyshev polynomial of degree d, for t in [-1, 1].
    B1: the input is t itself, X has shape (N, 1).
    B2: the input is x = t * w + (noise orthogonal to w) in R^n, X has shape (N, n). w is a random unit
        vector; the n - 1 noise coordinates are uniform in [-1, 1] and f does not depend on them.
Both parts use the same t and the same targets y = f(t).
"""
import numpy as np

from config import B_DEGREE, B_INPUTS, B_TEST, B_TRAIN


def target(t, degree=B_DEGREE):
    return np.cos(degree * np.arccos(np.clip(t, -1, 1)))


def get_part_b_data(seed, degree=B_DEGREE, n_inputs=B_INPUTS, n_train=B_TRAIN, n_test=B_TEST):
    """Returns a dict with
        t_train, t_test          (N,)    the hidden 1D input
        y_train, y_test          (N,)    f(t)
        X1_train, X1_test        (N, 1)  B1 inputs (= t)
        X2_train, X2_test        (N, n)  B2 inputs
        w                        (n,)    the direction with t = X2 @ w  (for plots only, not for the models)"""
    rng = np.random.default_rng(seed)
    t_train, t_test = rng.uniform(-1, 1, n_train), rng.uniform(-1, 1, n_test)
    Q, _ = np.linalg.qr(rng.normal(size=(n_inputs, n_inputs)))
    w, perp = Q[:, 0], Q[:, 1:]
    embed = lambda t: t[:, None] * w + rng.uniform(-1, 1, (len(t), n_inputs - 1)) @ perp.T
    return {"t_train": t_train, "t_test": t_test,
            "y_train": target(t_train, degree), "y_test": target(t_test, degree),
            "X1_train": t_train[:, None], "X1_test": t_test[:, None],
            "X2_train": embed(t_train), "X2_test": embed(t_test), "w": w}


if __name__ == "__main__":
    data = get_part_b_data(0)
    for k, v in data.items():
        print(f"{k:9s} {v.shape}")
    assert np.allclose(data["X2_test"] @ data["w"], data["t_test"])
