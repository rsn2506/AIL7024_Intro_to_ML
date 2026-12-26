"""
Everything is in this one file. Fill in the functions marked TODO; do not change their names or signatures:
the autograder imports this file and calls them directly. `main()` (at the bottom) is provided: it runs
all the parts, prints the numbers you need for the report and saves the plots.

Conventions (the autograder relies on them):
  * Labels are 0 (residential) and 1 (industrial) everywhere OUTSIDE the class. Inside `fit` convert them to -1/+1.
  * Training example i is a support vector if alpha_i > SV_TOL.
  * The intercept b is the average of  y_i - sum_j alpha_j y_j K(x_j, x_i)  over the FREE support vectors,
    i.e. those with SV_TOL < alpha_i < C - SV_TOL (if there are none, average over all support vectors).
  * Keep cvxopt's default solver tolerances (turning off show_progress is fine): looser ones leave many
    alphas just above SV_TOL, which changes the set of support vectors.
"""
import argparse
import os
import time

import numpy as np
from cvxopt import matrix, solvers
from PIL import Image
from sklearn.svm import SVC

SV_TOL = 1e-5
CLASSES = ["residential", "industrial"]     # label 0 = residential, label 1 = industrial
IMG_SHAPE = (32, 32, 3)

solvers.options["show_progress"] = False


def load_images(folder):
    """Loads every image in <folder>/residential and <folder>/industrial.

    Order: all residential images first, then all industrial ones; inside a class, files sorted by name (sorted(os.listdir(...)),
    skipping hidden files that start with '.').
    Each image: Image.open(path).convert("RGB").resize((32, 32), Image.BILINEAR), turned into a
    (32, 32, 3) array, flattened (row-major, so reshape(32, 32, 3) gives the image back) to length 3072,
    and divided by 255.

    Returns X: float64 array (N, 3072) with values in [0, 1], and y: int array (N,) with 0 = residential, 1 = industrial.
    """
    X, y = [], []
    for label, cls in enumerate(CLASSES):
        d = os.path.join(folder, cls)
        for name in sorted(os.listdir(d)):
            if name.startswith("."):
                continue
            img = Image.open(os.path.join(d, name)).convert("RGB").resize((32, 32), Image.BILINEAR)
            X.append(np.asarray(img, dtype=np.float64).reshape(-1) / 255.0)
            y.append(label)
    return np.array(X, dtype=np.float64), np.array(y, dtype=int)


def kernel_matrix(X1, X2, kernel="linear", gamma=0.001):
    """Returns the (n1, n2) matrix K with K[i, j] = K(X1[i], X2[j]).
    kernel == "linear":   K(x, z) = x . z
    kernel == "gaussian": K(x, z) = exp(-gamma * ||x - z||^2)
    Do it with matrix operations (no Python loop over examples); for the Gaussian kernel use
    ||x - z||^2 = ||x||^2 + ||z||^2 - 2 x . z."""
    G = X1 @ X2.T
    if kernel == "linear":
        return G
    sq1 = np.sum(X1 ** 2, axis=1)[:, None]
    sq2 = np.sum(X2 ** 2, axis=1)[None, :]
    d2 = np.maximum(sq1 + sq2 - 2.0 * G, 0.0)
    return np.exp(-gamma * d2)


class SupportVectorMachine:
    """Soft-margin SVM trained by solving the dual problem with cvxopt.solvers.qp."""

    def fit(self, X, y, kernel="linear", C=1.0, gamma=0.001):
        """Solves the dual
            max_alpha  sum_i alpha_i - 1/2 sum_ij alpha_i alpha_j y_i y_j K(x_i, x_j)
            s.t.       0 <= alpha_i <= C,   sum_i alpha_i y_i = 0
        (y in {-1, +1}) with cvxopt.solvers.qp, written as  min 1/2 a^T P a + q^T a  s.t. G a <= h, A a = b.

        X: (m, d) array.  y: (m,) array of 0/1 labels.  kernel: "linear" or "gaussian".

        After fit, these attributes must exist:
            self.alpha   (m,) float array, the solution of the dual (one value per training example)
            self.sv_idx  int array of the indices i (into X) with alpha_i > SV_TOL, in increasing order
            self.b       float, the intercept (see the module docstring for how to compute it)
            self.w       (d,) float array = sum_i alpha_i y_i x_i   (linear kernel only)
        plus whatever decision_function needs (e.g. the support vectors, their labels and alphas).
        Returns self."""
        m = X.shape[0]
        ys = np.where(y == 1, 1.0, -1.0)
        K = kernel_matrix(X, X, kernel, gamma)
        P = matrix(np.outer(ys, ys) * K)
        q = matrix(-np.ones(m))
        G = matrix(np.vstack([-np.eye(m), np.eye(m)]))
        h = matrix(np.hstack([np.zeros(m), C * np.ones(m)]))
        A = matrix(ys.reshape(1, -1))
        b0 = matrix(0.0)
        sol = solvers.qp(P, q, G, h, A, b0)
        alpha = np.array(sol["x"]).ravel()
        self.kernel, self.C, self.gamma = kernel, C, gamma
        self.alpha = alpha
        self.sv_idx = np.where(alpha > SV_TOL)[0]
        free = self.sv_idx[alpha[self.sv_idx] < C - SV_TOL]
        use = free if len(free) > 0 else self.sv_idx
        self.sv_X, self.sv_y, self.sv_alpha = X[self.sv_idx], ys[self.sv_idx], alpha[self.sv_idx]
        self.b = float(np.mean(ys[use] - (K[use][:, self.sv_idx] @ (self.sv_alpha * self.sv_y))))
        if kernel == "linear":
            self.w = (alpha * ys) @ X
        self.n_free = len(free)
        self.n_bound = int(np.sum(alpha >= C - SV_TOL))
        return self

    def decision_function(self, X):
        """Returns the (N,) array of scores  sum_i alpha_i y_i K(x_i, x) + b  (= w . x + b for the linear kernel)."""
        if self.kernel == "linear":
            return X @ self.w + self.b
        K = kernel_matrix(X, self.sv_X, self.kernel, self.gamma)
        return K @ (self.sv_alpha * self.sv_y) + self.b

    def predict(self, X):
        """Returns an (N,) int array of labels in {0, 1}: 1 where the score is > 0, else 0."""
        return (self.decision_function(X) > 0).astype(int)


def train_sklearn(X, y, kernel="linear", C=1.0, gamma=0.001):
    """Trains and returns sklearn.svm.SVC on (X, y) with labels 0/1.
    kernel is "linear" or "gaussian" (use SVC's "rbf" kernel for "gaussian", with the given gamma).
    Leave every other SVC setting at its default."""
    if kernel == "linear":
        return SVC(kernel="linear", C=C).fit(X, y)
    return SVC(kernel="rbf", C=C, gamma=gamma).fit(X, y)


# ---------------------------------------------------------------------------------------------
# Provided: runs all the parts and prints / saves what the report needs. You do not need to edit it.
# ---------------------------------------------------------------------------------------------
def plot_images(vectors, titles, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(vectors), figsize=(2.2 * len(vectors), 2.6), squeeze=False)
    for ax, v, t in zip(axes[0], vectors, titles):
        img = np.asarray(v, dtype=float).reshape(IMG_SHAPE)
        img = (img - img.min()) / (img.max() - img.min() + 1e-12)       # rescale to [0, 1] for display
        ax.imshow(img)
        ax.set_title(t, fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  saved {path}")


def top5(model, X):
    order = np.argsort(-model.alpha[model.sv_idx])[:5]
    idx = model.sv_idx[order]
    return [X[i] for i in idx], [f"#{i}  alpha={model.alpha[i]:.3f}" for i in idx]


def accuracy(pred, y):
    return 100.0 * np.mean(np.asarray(pred) == y)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    default_data = next((p for p in (os.path.join(here, *[".."] * k, "data", "svm") for k in range(1, 4))
                         if os.path.isdir(p)), None)                 # finds data/svm next to code/
    ap.add_argument("--data", default=default_data, help="folder containing train/ and test/")
    ap.add_argument("--out", default=os.path.join(here, "outputs"), help="where the plots are saved")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    X_train, y_train = load_images(os.path.join(args.data, "train"))
    X_test, y_test = load_images(os.path.join(args.data, "test"))
    m = len(y_train)
    print(f"train {X_train.shape}, test {X_test.shape}")

    print("\nPart 1: CVXOPT, linear kernel, C = 1")
    t = time.time()
    lin = SupportVectorMachine().fit(X_train, y_train, kernel="linear", C=1.0)
    t_lin = time.time() - t
    print(f"  (a) support vectors: {len(lin.sv_idx)} ({100 * len(lin.sv_idx) / m:.2f}% of the training set)")
    print(f"  (b) b = {lin.b:.4f}, ||w|| = {np.linalg.norm(lin.w):.4f}, test accuracy {accuracy(lin.predict(X_test), y_test):.2f}%")
    vecs, titles = top5(lin, X_train)
    plot_images(vecs, titles, os.path.join(args.out, "part1_top5_sv.png"))
    plot_images([lin.w], ["w"], os.path.join(args.out, "part1_w.png"))

    print("\nPart 2: CVXOPT, Gaussian kernel, C = 1, gamma = 0.001")
    t = time.time()
    gau = SupportVectorMachine().fit(X_train, y_train, kernel="gaussian", C=1.0, gamma=0.001)
    t_gau = time.time() - t
    common = len(np.intersect1d(lin.sv_idx, gau.sv_idx))
    print(f"  (a) support vectors: {len(gau.sv_idx)} (linear: {len(lin.sv_idx)}), {common} in common with the linear case")
    print(f"  (b) test accuracy {accuracy(gau.predict(X_test), y_test):.2f}%")
    vecs, titles = top5(gau, X_train)
    plot_images(vecs, titles, os.path.join(args.out, "part2_top5_sv.png"))

    print("\nPart 3: scikit-learn (LIBSVM)")
    t = time.time()
    sk_lin = train_sklearn(X_train, y_train, kernel="linear", C=1.0)
    t_sk_lin = time.time() - t
    t = time.time()
    sk_gau = train_sklearn(X_train, y_train, kernel="gaussian", C=1.0, gamma=0.001)
    t_sk_gau = time.time() - t
    print(f"  (a) nSV sklearn linear {len(sk_lin.support_)} (CVXOPT {len(lin.sv_idx)}, "
          f"{len(np.intersect1d(sk_lin.support_, lin.sv_idx))} in common)")
    print(f"      nSV sklearn Gaussian {len(sk_gau.support_)} (CVXOPT {len(gau.sv_idx)}, "
          f"{len(np.intersect1d(sk_gau.support_, gau.sv_idx))} in common)")
    w_sk, b_sk = sk_lin.coef_.ravel(), float(sk_lin.intercept_[0])
    print(f"  (b) ||w_sklearn - w_cvxopt|| / ||w_cvxopt|| = {np.linalg.norm(w_sk - lin.w) / np.linalg.norm(lin.w):.2e}, "
          f"b sklearn {b_sk:.4f} vs CVXOPT {lin.b:.4f}")
    print(f"  (c) test accuracy sklearn linear {accuracy(sk_lin.predict(X_test), y_test):.2f}%, "
          f"Gaussian {accuracy(sk_gau.predict(X_test), y_test):.2f}%")
    print(f"  (d) training time (s): linear CVXOPT {t_lin:.2f} vs sklearn {t_sk_lin:.2f}; "
          f"Gaussian CVXOPT {t_gau:.2f} vs sklearn {t_sk_gau:.2f}")


if __name__ == "__main__":
    main()
