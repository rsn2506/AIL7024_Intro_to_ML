"""AIL 7024, Assignment 4, Q1: Variational Autoencoder (MLP encoder/decoder, 2-D latent) on MNIST-Hindi.

Training:
    python vae.py --mode train --dataset_path /path_to_root --model_save_path /path_to_model.pth
Inference / evaluation:
    python vae.py --mode inference --dataset_path /path_to_root --model_path /path_to_model.pth --output_path final.csv

--dataset_path is the root folder whose sub-folders are the class folders (0, 1, ..., 9) holding the images.
(If the root contains a single "train" folder that itself holds the class folders, that folder is used.)

Files written to OUT_DIR (default ../../outputs/vae, change with --output_dir):
    model.pt                (state_dict, always written at the end of training)
    reconstruction.png      Figure 1   inputs vs. reconstructions, with per-image SSIM
    interpolation.png       Figure 2   latent interpolation between two images
    latent_grid.png         Figure 3   2-D latent grid
    samples.png, latent_scatter.png, loss_curves.png   extra figures (new samples, latent space by class, train/val loss)
    metrics.json            train / validation loss, FID, SSIM, combined score
"""
import argparse
import csv
import glob
import json
import os

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:                                   # torch is only needed for the model / training code
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:                    # lets the numpy-only helpers (data, metrics, figures) be imported and tested
    torch = None
    nn = type("nn", (), {"Module": object})()
    F = None

IMG = 32                      # all images are resized to IMG x IMG (MNIST-Hindi is already 32 x 32)
D_IN = IMG * IMG
LATENT = 2                    # fixed by the assignment
HIDDEN = (512, 256)
SEED = 0
FID_MAX = 300.0               # normaliser of the final score, FID_norm = max(1 - FID / FID_MAX, 0). Instructor-defined.
ALPHA = 0.5                   # weight of FID_norm in the final score
OUT_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "outputs", "vae"))


# =====================================================================================================
# Data (numpy only)
# =====================================================================================================
def _class_root(root):
    sub = [d for d in sorted(os.listdir(root)) if os.path.isdir(os.path.join(root, d))]
    if len(sub) == 1 and sub[0] in ("train", "test") and not sub[0].isdigit():
        return os.path.join(root, sub[0])
    return root


def load_images(root):
    """Reads every image of every class sub-folder. Returns X (N, 1024) float32 in [0, 1], y (N,), paths."""
    root = _class_root(root)
    X, y, paths = [], [], []
    for cls in sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))):
        files = sorted(glob.glob(os.path.join(root, cls, "*")))
        for f in files:
            if not f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
                continue
            im = Image.open(f).convert("L")
            if im.size != (IMG, IMG):
                im = im.resize((IMG, IMG), Image.BILINEAR)          # resize to the fixed resolution
            X.append(np.asarray(im, dtype=np.float32).reshape(-1) / 255.0)   # normalise to [0, 1]
            y.append(int(cls) if cls.isdigit() else len(set(y)))
            paths.append(f)
    return np.stack(X), np.array(y), paths


def train_val_split(n, frac=0.8, seed=SEED):
    idx = np.random.default_rng(seed).permutation(n)
    k = int(round(frac * n))
    return idx[:k], idx[k:]


# =====================================================================================================
# Model (torch)
# =====================================================================================================
class VAE(nn.Module):
    """MLP encoder 1024 -> 512 -> 256 -> (mu, log-variance) in R^2 ; MLP decoder 2 -> 256 -> 512 -> 1024 (sigmoid)."""

    def __init__(self, d_in=D_IN, hidden=HIDDEN, latent=LATENT):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d_in, hidden[0]), nn.ReLU(), nn.Linear(hidden[0], hidden[1]), nn.ReLU())
        self.fc_mu = nn.Linear(hidden[1], latent)
        self.fc_logvar = nn.Linear(hidden[1], latent)
        self.dec = nn.Sequential(nn.Linear(latent, hidden[1]), nn.ReLU(), nn.Linear(hidden[1], hidden[0]), nn.ReLU(),
                                 nn.Linear(hidden[0], d_in), nn.Sigmoid())

    def encode(self, x):
        h = self.enc(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)            # z = mu + sigma * eps,  eps ~ N(0, I)

    def decode(self, z):
        return self.dec(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar


def elbo_loss(x_hat, x, mu, logvar):
    """Negative ELBO (summed over pixels / latent dims, averaged over the batch).
    reconstruction: Bernoulli log-likelihood = binary cross-entropy;  KL( N(mu, sigma^2) || N(0, I) ) in closed form."""
    rec = F.binary_cross_entropy(x_hat, x, reduction="sum") / x.shape[0]
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.shape[0]
    return rec + kl, rec, kl


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_codec(model, device):
    """numpy <-> torch wrappers, so the metric / figure code below never touches torch."""
    @torch.no_grad()
    def encode(x):                                          # (N, 1024) -> mu, logvar (N, 2)
        mu, lv = model.encode(torch.as_tensor(x, dtype=torch.float32, device=device))
        return mu.cpu().numpy(), lv.cpu().numpy()

    @torch.no_grad()
    def decode(z):                                          # (N, 2) -> (N, 1024)
        return model.decode(torch.as_tensor(z, dtype=torch.float32, device=device)).cpu().numpy()

    return encode, decode


def reconstruct(encode, decode, X, batch=1000):
    """Deterministic reconstruction through the posterior mean."""
    return np.concatenate([decode(encode(X[i:i + batch])[0]) for i in range(0, len(X), batch)])


@torch.no_grad() if torch is not None else (lambda f: f)
def dataset_loss(model, X, device, batch=1000):
    """Average negative ELBO (and its two terms) of a data set (one stochastic z per image)."""
    tot = np.zeros(3)
    for i in range(0, len(X), batch):
        x = torch.as_tensor(X[i:i + batch], device=device)
        x_hat, mu, lv = model(x)
        l, r, k = elbo_loss(x_hat, x, mu, lv)
        tot += np.array([l.item(), r.item(), k.item()]) * len(x)
    return tot / len(X)


# =====================================================================================================
# Metrics (numpy; FID / SSIM may use libraries, as allowed by the assignment)
# =====================================================================================================
def ssim_per_image(X, X_hat):
    """SSIM of every (image, reconstruction) pair, images in [0, 1]."""
    try:
        from skimage.metrics import structural_similarity
        return np.array([structural_similarity(a.reshape(IMG, IMG), b.reshape(IMG, IMG), data_range=1.0)
                         for a, b in zip(X, X_hat)])
    except ImportError:                                     # small self-contained SSIM (11x11 Gaussian window, sigma 1.5)
        return np.array([_ssim_np(a.reshape(IMG, IMG), b.reshape(IMG, IMG)) for a, b in zip(X, X_hat)])


def _ssim_np(a, b, win=7, c1=0.01 ** 2, c2=0.03 ** 2):
    """Fallback that mirrors skimage's defaults (uniform 7x7 window, sample covariance, data_range = 1)."""
    npx = win * win
    cov_norm = npx / (npx - 1.0)

    def filt(img):                                          # mean over every valid win x win window
        c = np.cumsum(np.cumsum(np.pad(img, ((1, 0), (1, 0))), 0), 1)
        return (c[win:, win:] - c[:-win, win:] - c[win:, :-win] + c[:-win, :-win]) / npx
    mu_a, mu_b = filt(a), filt(b)
    saa = cov_norm * (filt(a * a) - mu_a ** 2)
    sbb = cov_norm * (filt(b * b) - mu_b ** 2)
    sab = cov_norm * (filt(a * b) - mu_a * mu_b)
    s = ((2 * mu_a * mu_b + c1) * (2 * sab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (saa + sbb + c2))
    return float(s.mean())                                  # "valid" windows only == skimage after its border crop


def frechet_distance(f1, f2):
    """FID formula between two feature sets (rows = samples)."""
    m1, m2 = f1.mean(0), f2.mean(0)
    s1, s2 = np.cov(f1, rowvar=False), np.cov(f2, rowvar=False)
    eig = np.linalg.eigvals(s1 @ s2)                        # Tr sqrt(S1 S2) = sum sqrt(eigenvalues)
    tr_sqrt = np.sum(np.sqrt(np.maximum(eig.real, 0.0)))
    return float(np.sum((m1 - m2) ** 2) + np.trace(s1) + np.trace(s2) - 2 * tr_sqrt)


def fid(X_real, X_fake, batch=256):
    """FID with Inception-v3 pool features (torchmetrics / torch-fidelity). If that library is not installed
    the Frechet distance is computed on raw pixels instead and a warning is printed (NOT comparable with FID)."""
    try:
        from torchmetrics.image.fid import FrechetInceptionDistance
        metric = FrechetInceptionDistance(feature=2048, normalize=True)
        for name, A in (("real", X_real), ("fake", X_fake)):
            for i in range(0, len(A), batch):
                img = torch.as_tensor(A[i:i + batch]).reshape(-1, 1, IMG, IMG).repeat(1, 3, 1, 1)
                metric.update(img, real=(name == "real"))
        return float(metric.compute())
    except Exception as e:                                  # missing package, no weights (offline), ...
        print(f"[warning] Inception FID unavailable ({type(e).__name__}: {e}); using pixel-space Frechet distance.")
        return frechet_distance(X_real, X_fake)


def final_score(fid_value, ssim_value, fid_max=FID_MAX, alpha=ALPHA):
    fid_norm = max(1.0 - fid_value / fid_max, 0.0)
    return alpha * fid_norm + (1 - alpha) * ssim_value


def evaluate_split(encode, decode, X):
    X_hat = reconstruct(encode, decode, X)
    s = ssim_per_image(X, X_hat)
    f = fid(X, X_hat)
    return {"fid": f, "ssim": float(s.mean()), "score": final_score(f, float(s.mean()))}, X_hat, s


# =====================================================================================================
# Figures (numpy / matplotlib only)
# =====================================================================================================
def _row(ax_row, imgs):
    for ax, im in zip(ax_row, imgs):
        ax.imshow(im.reshape(IMG, IMG), cmap="gray", vmin=0, vmax=1)
        ax.set_xticks([]); ax.set_yticks([])


def fig_reconstruction(path, X, X_hat, ssim, n=8, seed=SEED):
    idx = np.random.default_rng(seed).choice(len(X), n, replace=False)
    fig, ax = plt.subplots(2, n, figsize=(1.3 * n, 3.1))
    _row(ax[0], X[idx]); _row(ax[1], X_hat[idx])
    for j, i in enumerate(idx):
        ax[1, j].set_xlabel(f"SSIM {ssim[i]:.2f}", fontsize=8)
    ax[0, 0].set_ylabel("input", fontsize=9); ax[1, 0].set_ylabel("recon.", fontsize=9)
    fig.suptitle(f"Original (top) vs. VAE reconstruction (bottom); mean SSIM of these {n}: {ssim[idx].mean():.3f}", fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
    print("Figure 1 SSIM values:", np.round(ssim[idx], 3).tolist())


def fig_interpolation(path, encode, decode, X, y, steps=10):
    """Linear interpolation between the posterior means of two images of different classes."""
    classes = np.unique(y)
    a = int(np.where(y == classes[0])[0][0])
    b = int(np.where(y == classes[min(1, len(classes) - 1)])[0][0])
    za = encode(X[[a]])[0][0]; zb = encode(X[[b]])[0][0]
    ts = np.linspace(0, 1, steps)[:, None]
    imgs = decode((1 - ts) * za + ts * zb)
    fig, ax = plt.subplots(1, steps, figsize=(1.2 * steps, 1.6))
    _row(ax, imgs)
    fig.suptitle(f"Latent interpolation: class {classes[0]} -> class {classes[min(1, len(classes) - 1)]} "
                 f"(z: {np.round(za, 2).tolist()} -> {np.round(zb, 2).tolist()})", fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def _ppf(p):
    """Standard-normal quantile (Acklam's rational approximation, abs. error < 1.2e-9), so scipy is not needed."""
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00]
    p = np.asarray(p, dtype=float); out = np.empty_like(p)
    lo, hi = p < 0.02425, p > 1 - 0.02425; mid = ~(lo | hi)
    q = np.sqrt(-2 * np.log(p[lo])); out[lo] = (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    q = np.sqrt(-2 * np.log(1 - p[hi])); out[hi] = -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    q = p[mid] - 0.5; r = q * q
    out[mid] = (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5]) * q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)
    return out


def fig_latent_grid(path, decode, n=10):
    """n x n grid of decoded images; z1 varies along the columns, z2 along the rows (top row = largest z2).
    Grid points are the N(0, I) quantiles, so every cell has equal prior mass."""
    q = _ppf(np.linspace(0.05, 0.95, n))
    z1, z2 = np.meshgrid(q, q[::-1])
    imgs = decode(np.stack([z1.ravel(), z2.ravel()], 1)).reshape(n, n, IMG, IMG)
    canvas = imgs.transpose(0, 2, 1, 3).reshape(n * IMG, n * IMG)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(canvas, cmap="gray", vmin=0, vmax=1)
    ax.set_xticks(np.arange(n) * IMG + IMG / 2); ax.set_xticklabels([f"{v:.1f}" for v in q], fontsize=6)
    ax.set_yticks(np.arange(n) * IMG + IMG / 2); ax.set_yticklabels([f"{v:.1f}" for v in q[::-1]], fontsize=6)
    ax.set_xlabel("$z_1$"); ax.set_ylabel("$z_2$"); ax.set_title("Decoded images over the 2-D latent grid")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def fig_samples(path, decode, n=8, seed=SEED):
    z = np.random.default_rng(seed).standard_normal((n * n, LATENT))
    canvas = decode(z).reshape(n, n, IMG, IMG).transpose(0, 2, 1, 3).reshape(n * IMG, n * IMG)
    fig, ax = plt.subplots(figsize=(5, 5)); ax.imshow(canvas, cmap="gray", vmin=0, vmax=1); ax.axis("off")
    ax.set_title("New samples: z ~ N(0, I), x = decoder(z)"); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def fig_latent_scatter(path, mu, y):
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for c in np.unique(y):
        k = y == c
        ax.scatter(mu[k, 0], mu[k, 1], s=3, color=plt.cm.tab10(int(c) % 10), label=str(c), alpha=0.6)
    ax.legend(markerscale=4, title="class", fontsize=7); ax.set_xlabel("$\\mu_1$"); ax.set_ylabel("$\\mu_2$")
    ax.set_title("Posterior means of the validation images"); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def fig_losses(path, hist):
    ep = np.arange(1, len(hist["train"]) + 1)
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    for a, k, t in zip(ax, range(3), ("negative ELBO (loss)", "reconstruction term (BCE)", "KL term")):
        a.plot(ep, [h[k] for h in hist["train"]], label="train"); a.plot(ep, [h[k] for h in hist["val"]], "--", label="validation")
        a.set_xlabel("epoch"); a.set_title(t); a.grid(alpha=0.3); a.legend()
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def make_all_figures(out_dir, encode, decode, X, y, X_hat, ssim):
    """X, y: the images the figures are made from (validation set during training)."""
    fig_reconstruction(os.path.join(out_dir, "reconstruction.png"), X, X_hat, ssim)
    fig_interpolation(os.path.join(out_dir, "interpolation.png"), encode, decode, X, y)
    fig_latent_grid(os.path.join(out_dir, "latent_grid.png"), decode)
    fig_samples(os.path.join(out_dir, "samples.png"), decode)
    fig_latent_scatter(os.path.join(out_dir, "latent_scatter.png"), encode(X)[0], y)


# =====================================================================================================
# Train / inference
# =====================================================================================================
def train(args):
    torch.manual_seed(SEED); np.random.seed(SEED)
    device = get_device()
    X, y, _ = load_images(args.dataset_path)
    tr, va = train_val_split(len(X))
    print(f"{len(X)} images ({len(tr)} train / {len(va)} validation), device = {device}")
    Xtr, Xva = X[tr], X[va]

    model = VAE().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    Xtr_t = torch.as_tensor(Xtr, device=device)
    hist = {"train": [], "val": []}
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(Xtr_t), device=device)
        for i in range(0, len(perm), args.batch_size):
            x = Xtr_t[perm[i:i + args.batch_size]]
            x_hat, mu, lv = model(x)
            loss, _, _ = elbo_loss(x_hat, x, mu, lv)
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        hist["train"].append(dataset_loss(model, Xtr, device).tolist())
        hist["val"].append(dataset_loss(model, Xva, device).tolist())
        print(f"epoch {ep:3d}  train loss {hist['train'][-1][0]:.2f} (rec {hist['train'][-1][1]:.2f}, kl {hist['train'][-1][2]:.2f})  "
              f"val loss {hist['val'][-1][0]:.2f}")

    os.makedirs(OUT_DIR, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(OUT_DIR, "model.pt"))          # required location
    if args.model_save_path:
        os.makedirs(os.path.dirname(os.path.abspath(args.model_save_path)), exist_ok=True)
        torch.save(model.state_dict(), args.model_save_path)

    encode, decode = make_codec(model, device)
    metrics = {"train_loss": hist["train"][-1][0], "val_loss": hist["val"][-1][0]}
    for name, A in (("train", Xtr), ("val", Xva)):
        m, X_hat, s = evaluate_split(encode, decode, A)
        metrics[name] = m
        if name == "val":
            make_all_figures(OUT_DIR, encode, decode, Xva, y[va], X_hat, s)
    fig_losses(os.path.join(OUT_DIR, "loss_curves.png"), hist)
    metrics["history"] = hist
    json.dump(metrics, open(os.path.join(OUT_DIR, "metrics.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in metrics.items() if k != "history"}, indent=1))


def inference(args):
    device = get_device()
    model = VAE().to(device)
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.eval()
    X, y, paths = load_images(args.dataset_path)
    encode, decode = make_codec(model, device)
    m, X_hat, s = evaluate_split(encode, decode, X)
    mu = encode(X)[0]
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(args.output_path, "w", newline="") as f:                         # one row per image
        w = csv.writer(f); w.writerow(["image_path", "label", "z1", "z2", "recon_ssim"])
        for p, lab, z, sc in zip(paths, y, mu, s):
            w.writerow([p, int(lab), f"{z[0]:.6f}", f"{z[1]:.6f}", f"{sc:.6f}"])
    make_all_figures(OUT_DIR, encode, decode, X, y, X_hat, s)
    json.dump(m, open(os.path.join(OUT_DIR, "metrics_inference.json"), "w"), indent=1)
    print(json.dumps(m, indent=1))


def main():
    global OUT_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["train", "inference"], required=True)
    ap.add_argument("--dataset_path", required=True)
    ap.add_argument("--model_save_path", default=None)
    ap.add_argument("--model_path", default=None)
    ap.add_argument("--output_path", default="final.csv")
    ap.add_argument("--output_dir", default=None, help="folder for model.pt and the figures (default ../../outputs/vae)")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()
    if args.output_dir:
        OUT_DIR = os.path.abspath(args.output_dir)
    os.makedirs(OUT_DIR, exist_ok=True)
    if args.mode == "train":
        train(args)
    else:
        if not args.model_path:
            raise SystemExit("--model_path is required in inference mode")
        inference(args)


if __name__ == "__main__":
    main()
