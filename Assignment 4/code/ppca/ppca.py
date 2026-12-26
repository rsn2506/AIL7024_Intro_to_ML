"""AIL 7024, Assignment 4: Probabilistic PCA on Galaxy10 DECaLS galaxy images. Starter code.

    python ppca.py --data galaxy10_decals.npz --out outputs/ppca

Fill in every function marked TODO. Use only numpy and matplotlib.

Images are RGB, 32 x 32 x 3, flattened in (row, column, channel) order, so D = 3072 and
x.reshape(-1, 32, 32, 3) recovers the images. The helper functions below (loading, plotting) are
provided and you may use them as they are.

Do not change the names or signatures of the functions marked TODO: they may be tested individually.
"""
import argparse
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LOG2PI = np.log(2 * np.pi)
OUT = "outputs/ppca"


# ---------------------------------------------------------------------------------------------------
# Provided utilities
# ---------------------------------------------------------------------------------------------------

def load_data(path):
    """Load galaxy10_decals.npz. Images are converted to float64 in [0, 1]."""
    d = np.load(path)
    data = {k: d[k] for k in d.files}
    for k in ("x_train", "x_test"):
        data[k] = data[k].astype(np.float64) / 255.0
    data["shape"] = tuple(int(s) for s in data["image_shape"])          # (32, 32, 3)
    return data


def tile(images, shape, nrows, ncols, pad=1, fill=1.0):
    """Arrange flattened images into one (nrows x ncols) mosaic for imshow.
    Use it for every image grid: principal components, samples, filled images, outliers.
    Example: show(ax, tile(x_test[:16], data["shape"], 4, 4))"""
    side, _, C = shape
    out = np.full((nrows * (side + pad) - pad, ncols * (side + pad) - pad, C), fill)
    for i, img in enumerate(images[:nrows * ncols]):
        r, c = divmod(i, ncols)
        out[r * (side + pad):r * (side + pad) + side, c * (side + pad):c * (side + pad) + side] = \
            img.reshape(side, side, C)
    return out.squeeze()


def show(ax, mosaic, title=None):
    """Display a mosaic (values are clipped to [0, 1])."""
    ax.imshow(np.clip(mosaic, 0, 1), interpolation="nearest")
    ax.set_axis_off()
    if title:
        ax.set_title(title, fontsize=9)


def save(name):
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, name), dpi=110)
    plt.close()


# Mask helpers (Section 5.3(c)).
# The .npz has three masks, loaded by load_data as data["observed_10"], data["observed_30"], data["observed_50"]
# (10/30/50% of pixels missing). Each is a boolean array of shape 2000 x 3072, laid out like the images:
#   - row n is the mask for image n (use them with the first 2000 test images, x_test[:2000]);
#   - True = seen, False = missing; the 3 colour values of a pixel are always seen or missing together;
#   - nested: a value missing at 10% is also missing at 30% and 50%.
# Example:
#     O = data["observed_30"]; X = data["x_test"][:len(O)]
#     X_filled = fill_missing(X, O, mu, W, s2)
#     print(mask_mse(X, X_filled, O), mask_mse(X, mean_fill(X, O, mu), O))
#     show(ax, holes_to_colour(tile(apply_mask(X, O)[:5], data["shape"], 1, 5)))

def apply_mask(X, O):
    """Copy of X with the missing entries set to NaN (for plotting)."""
    return np.where(O, X, np.nan)


def mask_mse(X_true, X_filled, O):
    """Mean squared error over the missing entries only."""
    miss = ~O
    return np.mean((X_filled[miss] - X_true[miss]) ** 2)


def mean_fill(X, O, mu):
    """Baseline: fill every missing entry with the mean image mu."""
    return np.where(O, X, mu)


def holes_to_colour(mosaic, colour=(1.0, 0.0, 1.0)):
    """Paint the NaN (missing) pixels of a tile() mosaic in a colour (default magenta) so they are visible."""
    return np.where(np.isnan(mosaic), np.asarray(colour), mosaic)


# ---------------------------------------------------------------------------------------------------
# PCA and PPCA
# ---------------------------------------------------------------------------------------------------

def pca_eig(X):
    """PCA by eigen-decomposition of the sample covariance S.

    Returns (mu, lam, U): the mean (D,), ALL eigenvalues in descending order (D,) and the
    corresponding eigenvectors as columns (D, D)."""
    N = X.shape[0]
    mu = X.mean(axis=0)
    Xc = X - mu
    S = (Xc.T @ Xc) / N                      # maximum-likelihood (1/N) sample covariance
    lam, U = np.linalg.eigh(S)               # ascending
    lam, U = lam[::-1].copy(), U[:, ::-1].copy()
    lam = np.maximum(lam, 0.0)               # tiny negative values are round-off (rank(S) <= N - 1)
    return mu, lam, U


def ppca_ml(lam, U, M):
    """Closed-form maximum likelihood W and sigma^2 (Section 5.2) with R = I.

    lam, U: eigenvalues (descending) and eigenvectors of S, as returned by pca_eig.
    Returns (W (D, M), s2)."""
    D = len(lam)
    s2 = float(lam[M:].mean()) if M < D else 0.0     # 1/(D-M) * sum of the discarded eigenvalues
    s2 = max(s2, 1e-12)                                # keeps ln(s2) finite when M >= rank(S)
    W = U[:, :M] * np.sqrt(np.maximum(lam[:M] - s2, 0.0))   # U_M (L_M - s2 I)^{1/2}, R = I
    return W, s2


def ppca_loglik_per_sample(X, mu, W, s2):
    """ln N(x_n | mu, W W^T + s2 I) for every row of X, shape (N,).

    Must NOT form, invert or take the determinant of any D x D matrix (see Bishop, Section 16.2.2)."""
    D, M = W.shape
    Xc = X - mu
    Mmat = W.T @ W + s2 * np.eye(M)                    # M x M, never D x D
    A = Xc @ W                                         # (N, M)
    B = np.linalg.solve(Mmat, A.T).T                   # A M^{-1}
    # C^{-1} = (I - W M^{-1} W^T) / s2   (Woodbury)  ->  x^T C^{-1} x = (|x|^2 - x^T W M^{-1} W^T x) / s2
    maha = (np.sum(Xc ** 2, axis=1) - np.sum(A * B, axis=1)) / s2
    # |C| = s2^{D-M} |M|   (matrix determinant lemma)
    logdet = (D - M) * np.log(s2) + np.linalg.slogdet(Mmat)[1]
    return -0.5 * (D * LOG2PI + logdet + maha)


def ppca_loglik(X, mu, W, s2):
    """Average log-likelihood of a data set."""
    return ppca_loglik_per_sample(X, mu, W, s2).mean()


def ppca_posterior(X, mu, W, s2):
    """Posterior p(z | x), (model in the problem setup). Returns (means (N, M), covariance (M, M))."""
    M = W.shape[1]
    Mmat = W.T @ W + s2 * np.eye(M)
    Minv = np.linalg.inv(Mmat)
    means = (X - mu) @ W @ Minv                        # M^{-1} W^T (x - mu), row-wise (Minv is symmetric)
    return means, s2 * Minv


# ---------------------------------------------------------------------------------------------------
# EM
# ---------------------------------------------------------------------------------------------------

def em_ppca(Xc, M, n_iter, seed=0):
    """EM for PPCA on CENTRED data Xc (updates in Section 5.3), vectorized over n, O(NDM) per iteration, never
    forming the D x D matrix S. Initialise W with standard Gaussian entries from
    np.random.default_rng(seed) and s2 = 1.

    Returns (W, s2, history) where history[t] is the average log-likelihood BEFORE update t."""
    N, D = Xc.shape
    rng = np.random.default_rng(seed)
    W = rng.standard_normal((D, M))
    s2 = 1.0
    sumsq = np.sum(Xc ** 2)                            # sum_n |x_n|^2 (constant)
    sq_n = np.sum(Xc ** 2, axis=1)
    history = []
    for _ in range(n_iter):
        # ---- E-step ----
        Mmat = W.T @ W + s2 * np.eye(M)
        Minv = np.linalg.inv(Mmat)
        A = Xc @ W                                     # (N, M)
        Ez = A @ Minv                                  # rows are E[z_n]
        # average log-likelihood of the CURRENT parameters (re-uses A and Ez, so it is almost free)
        maha = (sq_n - np.sum(Ez * A, axis=1)) / s2
        logdet = (D - M) * np.log(s2) + np.linalg.slogdet(Mmat)[1]
        history.append(float(np.mean(-0.5 * (D * LOG2PI + logdet + maha))))
        # ---- M-step ----
        sum_Ezz = N * s2 * Minv + Ez.T @ Ez            # sum_n E[z_n z_n^T]
        XtEz = Xc.T @ Ez                               # sum_n x_n E[z_n]^T   (D, M)
        W_new = np.linalg.solve(sum_Ezz, XtEz.T).T     # XtEz @ inv(sum_Ezz)
        s2 = (sumsq - 2.0 * np.sum(W_new * XtEz) + np.sum(sum_Ezz * (W_new.T @ W_new))) / (N * D)
        W = W_new
    return W, s2, history


def fill_missing(X, O, mu, W, s2):
    """Return a copy of X whose unobserved entries (O == False) are filled with w_d^T E[z_n] + mu_d, where E[z_n]
    is inferred from the observed pixels of image n only (Section 5.3(c))."""
    M = W.shape[1]
    X_filled = X.copy()
    for n in range(len(X)):
        seen = O[n]
        if seen.all():
            continue
        Wo = W[seen]                                   # rows of W for the seen entries
        Mn = Wo.T @ Wo + s2 * np.eye(M)
        ez = np.linalg.solve(Mn, Wo.T @ (X[n, seen] - mu[seen]))
        X_filled[n, ~seen] = W[~seen] @ ez + mu[~seen]
    return X_filled


# ---------------------------------------------------------------------------------------------------
# Experiments. Each function prints its results and saves its figures in OUT.
# ---------------------------------------------------------------------------------------------------

def q1(data):
    """Section 5.1. Save 5.1_eigen_spectrum.png and 5.1_principal_components.png.
    Return the PCA of x_train as {"mu", "lam", "U"}."""
    x = data["x_train"]
    mu, lam, U = pca_eig(x)
    frac = np.cumsum(lam) / lam.sum()
    for M in (10, 50, 100):
        print(f"[5.1] fraction of variance captured by the first {M:3d} components: {frac[M - 1]:.4f}")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].semilogy(np.arange(1, len(lam) + 1), np.maximum(lam, 1e-12))
    ax[0].set_xlabel("component index i"); ax[0].set_ylabel("eigenvalue $\\lambda_i$ (log scale)")
    ax[0].set_title("Eigenvalue spectrum of the sample covariance"); ax[0].grid(alpha=0.3)
    ax[1].plot(np.arange(1, len(lam) + 1), frac)
    for M in (10, 50, 100):
        ax[1].plot([M], [frac[M - 1]], "o", color="C3")
        ax[1].annotate(f"M={M}: {frac[M - 1]:.3f}", (M, frac[M - 1]), textcoords="offset points", xytext=(8, -12), fontsize=8)
    ax[1].set_xscale("log"); ax[1].set_xlabel("number of components M"); ax[1].set_ylabel("fraction of total variance")
    ax[1].set_title("Cumulative explained variance"); ax[1].grid(alpha=0.3)
    save("5.1_eigen_spectrum.png")

    pcs = []
    for i in range(16):                                   # min-max scale each eigenvector to [0, 1] for display
        v = U[:, i]
        pcs.append((v - v.min()) / (v.max() - v.min()))
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    show(ax, tile(np.array(pcs), data["shape"], 4, 4), "First 16 principal components (each rescaled to [0,1])")
    save("5.1_principal_components.png")
    return {"mu": mu, "lam": lam, "U": U}


def q2(data, pca):
    """Section 5.2. Save 5.2b_model_selection.png, 5.2c_latent_2d.png and 5.2c_ppca_samples.png."""
    x_tr, x_te, y_te = data["x_train"], data["x_test"], data["y_test"]
    mu, lam, U = pca["mu"], pca["lam"], pca["U"]
    names = [n.decode() if isinstance(n, bytes) else str(n) for n in data["label_names"]]

    # (a) M = 20 on the full training set
    W, s2 = ppca_ml(lam, U, 20)
    print(f"[5.2a] M=20: sigma^2_ML = {s2:.6f}, average test log-likelihood = {ppca_loglik(x_te, mu, W, s2):.2f}")

    # (b) model selection
    Ns, Ms = [500, 2000, len(x_tr)], [5, 10, 20, 50, 100, 200, 400]
    curves = {}
    for N in Ns:
        if N == len(x_tr):
            m_N, lam_N, U_N = mu, lam, U
        else:
            m_N, lam_N, U_N = pca_eig(x_tr[:N])
        curves[N] = []
        for M in Ms:
            W, s2 = ppca_ml(lam_N, U_N, M)
            curves[N].append(ppca_loglik(x_te, m_N, W, s2))
            if N == len(x_tr):
                print(f"[5.2b] N={N} M={M:3d}: sigma^2_ML = {s2:.6f}, test avg loglik = {curves[N][-1]:.2f}")
        print(f"[5.2b] N={N}: best M = {Ms[int(np.argmax(curves[N]))]}  (loglik values: "
              + ", ".join(f"{v:.1f}" for v in curves[N]) + ")")
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for N in Ns:
        ax.plot(Ms, curves[N], "o-", label=f"N = {N}")
        b = int(np.argmax(curves[N]))
        ax.plot([Ms[b]], [curves[N][b]], "k*", markersize=12)
    ax.set_xscale("log"); ax.set_xlabel("latent dimension M"); ax.set_ylabel("average test log-likelihood")
    ax.set_title("PPCA model selection (star = best M)"); ax.grid(alpha=0.3); ax.legend()
    ax.set_ylim(bottom=max(ax.get_ylim()[0], min(max(c) for c in curves.values()) - 3000))
    save("5.2b_model_selection.png")

    # (c) posterior means for M = 2, coloured by class
    W2, s22 = ppca_ml(lam, U, 2)
    z, _ = ppca_posterior(x_te, mu, W2, s22)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for c in range(len(names)):
        k = y_te == c
        ax.scatter(z[k, 0], z[k, 1], s=6, color=plt.cm.tab10(c), label=names[c], alpha=0.7)
    ax.set_xlabel("E[z_1 | x]"); ax.set_ylabel("E[z_2 | x]"); ax.set_title("PPCA (M=2) posterior means of the test images")
    ax.legend(markerscale=3, fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5)); ax.grid(alpha=0.3)
    save("5.2c_latent_2d.png")

    # (c) ancestral sampling, M = 20
    W20, s20 = ppca_ml(lam, U, 20)
    rng = np.random.default_rng(0)
    zs = rng.standard_normal((25, 20))
    mean_img = zs @ W20.T + mu
    noisy = mean_img + np.sqrt(s20) * rng.standard_normal(mean_img.shape)
    fig, ax = plt.subplots(1, 2, figsize=(10, 5.2))
    show(ax[0], tile(noisy, data["shape"], 5, 5), "x ~ N(Wz + mu, s2 I)  (with observation noise)")
    show(ax[1], tile(mean_img, data["shape"], 5, 5), "Wz + mu  (noise-free mean)")
    save("5.2c_ppca_samples.png")


def q3(data, pca):
    """Section 5.3(a)-(c). Save 5.3b_em_convergence.png and 5.3c_imputation.png.
    Return the EM model (W, s2)."""
    x_tr, x_te = data["x_train"], data["x_test"]
    mu, lam, U = pca["mu"], pca["lam"], pca["U"]
    M = 20
    # (a) EM
    t0 = time.time()
    W, s2, hist = em_ppca(x_tr - mu, M, 300, seed=0)
    ll = hist + [ppca_loglik(x_tr, mu, W, s2)]            # l_0 ... l_300
    print(f"[5.3a] EM, M={M}, 300 iterations: {time.time() - t0:.1f}s, sigma^2_EM = {s2:.6f}")
    # (b) comparison with closed form
    W_ml, s2_ml = ppca_ml(lam, U, M)
    ll_ml = ppca_loglik(x_tr, mu, W_ml, s2_ml)
    gap = ll_ml - np.array(ll)
    print(f"[5.3b] l_ML = {ll_ml:.4f}, l_0 = {ll[0]:.1f}, l_300 = {ll[-1]:.4f}")
    print(f"[5.3b] l_ML - l_300 = {gap[-1]:.6f},  |sigma2_EM - sigma2_ML| = {abs(s2 - s2_ml):.3e}  (sigma2_ML = {s2_ml:.6f})")
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.semilogy(np.arange(len(gap)), np.maximum(gap, 1e-12))
    ax.set_xlabel("EM iteration t"); ax.set_ylabel("$\\ell_{ML} - \\ell_t$ (log scale)")
    ax.set_title("EM for PPCA converges to the closed-form optimum"); ax.grid(alpha=0.3, which="both")
    save("5.3b_em_convergence.png")

    # (c) filling missing pixels
    rates = (10, 30, 50)
    filled, masked = {}, {}
    for r in rates:
        O = data[f"observed_{r}"]
        X = x_te[:len(O)]
        Xf = fill_missing(X, O, mu, W, s2)
        filled[r], masked[r] = Xf, apply_mask(X, O)
        print(f"[5.3c] {r:2d}% missing: MSE PPCA fill = {mask_mse(X, Xf, O):.6f}   MSE mean-image fill = "
              f"{mask_mse(X, mean_fill(X, O, mu), O):.6f}")
    imgs = []
    for n in range(5):
        row = [x_te[n]]
        for r in rates:
            row += [masked[r][n], filled[r][n]]
        imgs += row
    mosaic = holes_to_colour(tile(np.array(imgs), data["shape"], 5, 7), colour=(1.0, 0.0, 0.0))
    fig, ax = plt.subplots(figsize=(11, 8.2))
    show(ax, mosaic)
    heads = ["original", "masked 10%", "filled 10%", "masked 30%", "filled 30%", "masked 50%", "filled 50%"]
    for j, h in enumerate(heads):
        ax.text(j * 33 + 16, -3, h, ha="center", va="bottom", fontsize=9)
    save("5.3c_imputation.png")
    return {"W": W, "s2": s2}


def q4(data, pca, em_model):
    """Section 5.3(d). Save 5.3d_outliers.png."""
    x_te, mu = data["x_test"], pca["mu"]
    W, s2 = em_model["W"], em_model["s2"]
    lp = ppca_loglik_per_sample(x_te, mu, W, s2)
    order = np.argsort(lp)
    low, high = order[:16], order[::-1][:16]
    names = [n.decode() if isinstance(n, bytes) else str(n) for n in data["label_names"]]
    bright = x_te.mean(axis=1)
    print(f"[5.3d] ln p(x): min {lp.min():.1f}, median {np.median(lp):.1f}, max {lp.max():.1f}")
    print(f"[5.3d] mean pixel value  lowest-16: {bright[low].mean():.3f}   highest-16: {bright[high].mean():.3f}   all: {bright.mean():.3f}")
    print(f"[5.3d] corr(ln p, mean pixel value) = {np.corrcoef(lp, bright)[0, 1]:.3f}")
    print("[5.3d] classes of the 16 lowest :", [names[c] for c in data["y_test"][low]])
    print("[5.3d] classes of the 16 highest:", [names[c] for c in data["y_test"][high]])
    fig = plt.figure(figsize=(11, 8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.5])
    ax = fig.add_subplot(gs[0, :])
    ax.hist(lp, bins=60, color="C0"); ax.set_xlabel("ln p(x_n)"); ax.set_ylabel("number of test images")
    ax.set_title("PPCA (EM, M=20) log-likelihood of the test images"); ax.grid(alpha=0.3)
    show(fig.add_subplot(gs[1, 0]), tile(x_te[low], data["shape"], 4, 4), "16 lowest ln p(x)")
    show(fig.add_subplot(gs[1, 1]), tile(x_te[high], data["shape"], 4, 4), "16 highest ln p(x)")
    save("5.3d_outliers.png")


def main():
    global OUT
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="galaxy10_decals.npz")
    p.add_argument("--out", default="outputs/ppca")
    args = p.parse_args()
    OUT = args.out
    os.makedirs(OUT, exist_ok=True)
    data = load_data(args.data)
    print(f"x_train {data['x_train'].shape}, x_test {data['x_test'].shape}, image shape {data['shape']}")
    pca = q1(data)
    q2(data, pca)
    em_model = q3(data, pca)
    q4(data, pca, em_model)


if __name__ == "__main__":
    main()
