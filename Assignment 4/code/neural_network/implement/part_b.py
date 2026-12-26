"""PART B: fitting the same degree-6 polynomial with 1 input (B1) and 10 inputs (B2), using
(i) polynomial regression on all monomials and (ii) your Part A network, trained with a squared-error loss.

X is (N, n) with n = 1 (B1) or n = 10 (B2); y is (N,). helper/run_part_b.py calls these functions.
Use only numpy (no sklearn here).
"""
import itertools

import numpy as np

from config import BATCH_SIZE, LR, MOMENTUM


def mse_loss(pred, y):
    """Mean squared error.  pred is (N, 1) (the network output), y is (N,).
        loss  = mean over i of (pred[i, 0] - y[i])^2
    Return (loss, dpred): loss is a float, dpred (N, 1) float32 is d(loss)/d(pred)."""
    N = pred.shape[0]
    diff = pred[:, 0] - y
    loss = float(np.mean(diff ** 2))
    dpred = (2.0 / N * diff)[:, None].astype(np.float32)
    return loss, dpred


def poly_features(X, p):
    """All monomials of the n columns of X with total degree 0, 1, ..., p.  X is (N, n).
    Return F of shape (N, C(n + p, p)) whose columns are, in this order:
        the constant 1; then for d = 1, ..., p, for each idx in
        itertools.combinations_with_replacement(range(n), d):  the product of X[:, j] for j in idx.
    Example, n = 2, p = 2:  [1, x0, x1, x0*x0, x0*x1, x1*x1]."""
    cols = [np.ones(len(X))]
    for d in range(1, p + 1):
        for idx in itertools.combinations_with_replacement(range(X.shape[1]), d):
            cols.append(np.prod(X[:, idx], axis=1))
    return np.stack(cols, axis=1)


def fit_poly(X, y, p):
    """Least-squares polynomial regression of degree p.
    Build F = poly_features(X, p), find the coefficients c that minimise ||F c - y||^2, and return a
    function predict(X_new) -> (N_new,) giving the fitted polynomial at new points.
    Hints: standardise the non-constant columns of F (with the training mean and std, re-used in
    predict) so the problem is well conditioned; solving the normal equations
    (F^T F + 1e-8 I) c = F^T y with np.linalg.solve is much faster than np.linalg.lstsq for B2."""
    # Memory-friendly version of the hint: F (N x C(n+p,p)) is never stored whole. Column mean/std and then
    # F^T F and F^T y are accumulated over row chunks (for B2: F alone would be ~1.3 GB, F^T F is 0.5 GB).
    N = len(X)
    chunk = 2000
    n_feat = None
    s1 = s2 = 0.0
    for a in range(0, N, chunk):
        G = poly_features(X[a:a + chunk], p)[:, 1:]
        s1 = s1 + G.sum(0)
        s2 = s2 + (G ** 2).sum(0)
    mu = s1 / N
    sd = np.sqrt(np.maximum(s2 / N - mu ** 2, 0.0))
    sd[sd == 0] = 1.0                                     # constant column: avoid dividing by zero
    n_feat = len(mu) + 1
    FtF = np.zeros((n_feat, n_feat))
    Fty = np.zeros(n_feat)
    for a in range(0, N, chunk):
        G = poly_features(X[a:a + chunk], p)
        G[:, 1:] = (G[:, 1:] - mu) / sd
        FtF += G.T @ G
        Fty += G.T @ y[a:a + chunk]
    FtF[np.diag_indices(n_feat)] += 1e-8
    coef = np.linalg.solve(FtF, Fty)
    del FtF

    def predict(X_new):
        out = np.empty(len(X_new))
        for a in range(0, len(X_new), chunk):
            G = poly_features(X_new[a:a + chunk], p)
            G[:, 1:] = (G[:, 1:] - mu) / sd
            out[a:a + chunk] = G @ coef
        return out

    return predict


def fit_network(part_a, X, y, width, rng, epochs):
    """Train the Part A network  n -> width -> width -> 1  on (X, y) with mse_loss, and return its params.
    Use your Part A functions (part_a.init_params, part_a.forward, part_a.backward,
    part_a.sgd_momentum_step) and float32 arrays. Do the steps in exactly this order, so that the
    result is reproducible:
        params = part_a.init_params([n, width, width, 1], rng); velocities start at zero
        for each epoch:  order = rng.permutation(N)
            for each batch b = order[start:start + BATCH_SIZE] (start = 0, BATCH_SIZE, 2*BATCH_SIZE, ...):
                forward, mse_loss, backward, then one SGD-momentum step (LR, MOMENTUM) on ALL parameters
    No validation set and no best-epoch selection: return the params after the last epoch."""
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    N, n = X.shape
    params = part_a.init_params([n, width, width, 1], rng)
    velocity = {k: np.zeros_like(v) for k, v in params.items()}
    trainable = list(params.keys())
    for _ in range(epochs):
        order = rng.permutation(N)
        for start in range(0, N, BATCH_SIZE):
            b = order[start:start + BATCH_SIZE]
            pred, cache = part_a.forward(params, X[b])
            _, dpred = mse_loss(pred, y[b])
            grads = part_a.backward(params, cache, dpred)
            part_a.sgd_momentum_step(params, grads, velocity, LR, MOMENTUM, trainable)
    return params
