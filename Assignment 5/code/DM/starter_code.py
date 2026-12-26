"""Diffusion Models for Galaxy Imaging: AIL 7024.

Usage:
    python starter_code.py --part test        # check your TODO functions (runs on CPU)
    python starter_code.py --part 1           # forward process plots
    python starter_code.py --part 2           # train the DDPM (5,000 steps)
    python starter_code.py --part 3           # sampling and nearest-neighbour check
    python starter_code.py --part 4           # denoising

If the galaxy64 folder is not next to this script (for example on Kaggle, under /kaggle/input/...),
add --data <path to galaxy64> to every command. Requires PyTorch 2.3 or newer.

Implement only the functions marked TODO. Do not change any other code, constants or seeds.
Outputs are written to outputs/diffusion/, checkpoints to checkpoints/.
"""
import argparse
import copy
import json
import math
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------------------------------------------------------- constants
SEED = 7024
T = 250                      # diffusion steps
TRAIN_STEPS = 5000
BATCH = 128
LR = 2e-4
EMA_DECAY = 0.9999
EARLY_CKPTS = (1000, 2000)   # extra checkpoints saved during training
N_CLASSES = 4
CLASS_NAMES = ["Disturbed/merging", "Smooth", "Edge-on/cigar", "Spiral"]
CLASS_DIRS = ["disturbed_merging", "smooth", "edge_on_cigar", "spiral"]  # folder names in the data set
OUT = Path("outputs/diffusion")
CKPT_DIR = Path("checkpoints")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ----------------------------------------------------------------------------- data
def load_split(root, split, device=DEVICE):
    """Reads root/split/<class folder>/*.png. Returns images in [-1, 1], shape (N, 3, 64, 64), and labels, shape (N,)."""
    imgs, labels = [], []
    for c, name in enumerate(CLASS_DIRS):
        files = sorted((Path(root) / split / name).glob("*.png"))
        imgs += [np.asarray(Image.open(f).convert("RGB")) for f in files]
        labels += [c] * len(files)
    x = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).float() / 127.5 - 1
    return x.to(device), torch.tensor(labels).long().to(device)


SIGMAS = (0.1, 0.3, 0.6)  # noise levels of the provided noisy images


def load_repair(root, device=DEVICE):
    """Reads root/repair/: the clean originals and the noisy images. Images with the same file name show the same galaxy."""
    r = Path(root) / "repair"
    clean, y = load_split(r, "clean", device)
    noisy = {s: load_split(r, f"noisy_{s}", device)[0] for s in SIGMAS}
    return clean, y, noisy


def fixed_subset(n_total, n, seed=SEED):
    """A fixed random selection of n indices, mixing all classes."""
    return torch.randperm(n_total, generator=torch.Generator().manual_seed(seed))[:n]


# ----------------------------------------------------------------------------- noise schedules
# A schedule `sch` (built by make_schedule) is a dict with sch["T"] (an int) and three 1-D float tensors
# sch["beta"], sch["alpha"], sch["abar"] of length T+1, indexed by t = 0..T, with beta[0] = 0 and abar[0] = 1,
# so that index t matches the equations on the sheet: sch["abar"][t] is abar_t.

def linear_schedule(T):
    """TODO (item 1, linear schedule). Return abar as a float64 tensor of shape (T+1,), indexed by t = 0..T.

    beta_t is spaced evenly from (1000/T) * 1e-4 to (1000/T) * 0.02 for t = 1..T, and abar_t is the product of
    (1 - beta_s) over s = 1..t. (The DDPM range 1e-4..0.02 was chosen for T = 1000; scaling by 1000/T keeps the
    image fully destroyed at t = T.)
    Careful: index 0 is t = 0, where beta_0 = 0 and abar_0 = 1, so the result has T+1 entries, not T.
    """
    betas = torch.linspace(1000 / T * 1e-4, 1000 / T * 0.02, T, dtype=torch.float64)
    return torch.cat([torch.ones(1, dtype=torch.float64), torch.cumprod(1 - betas, dim=0)])


def cosine_schedule(T, s=0.008):
    """TODO (item 1, cosine schedule). Return abar as a float64 tensor of shape (T+1,), indexed by t = 0..T, with abar[0] = 1.

    abar_t = f(t) / f(0) with f(t) = cos^2(((t/T + s) / (1 + s)) * pi/2), and beta_t = min(1 - abar_t / abar_{t-1}, 0.999).
    Careful: after capping beta_t at 0.999, recompute abar from the capped betas (as in linear_schedule),
    so that abar and beta agree.
    """
    t = torch.arange(T + 1, dtype=torch.float64)
    f = torch.cos(((t / T + s) / (1 + s)) * math.pi / 2) ** 2
    abar_raw = f / f[0]
    betas = torch.clamp(1 - abar_raw[1:] / abar_raw[:-1], max=0.999)
    return torch.cat([torch.ones(1, dtype=torch.float64), torch.cumprod(1 - betas, dim=0)])


def make_schedule(name, T, device=DEVICE):
    """Given. Builds beta, alpha and abar (each of shape (T+1,)) from abar."""
    abar = linear_schedule(T) if name == "linear" else cosine_schedule(T)
    alpha = torch.ones_like(abar)
    alpha[1:] = abar[1:] / abar[:-1]
    sch = {"abar": abar, "alpha": alpha, "beta": 1 - alpha}
    sch = {k: v.float().to(device) for k, v in sch.items()}
    sch["T"] = T
    return sch


def bcast(v, t, x):
    """Given. Picks v[t] for a batch of steps t and reshapes it to broadcast against x."""
    return v[t].view(-1, *([1] * (x.dim() - 1)))


def q_sample(sch, x0, t, eps):
    """TODO (item 1, Eq. 1 left). Return the noisy images x_t = sqrt(abar_t) x0 + sqrt(1 - abar_t) eps, same shape as x0.

    x0, eps: (B, 3, H, W). t: (B,) long tensor with one step in 1..T per image.
    Careful: abar_t differs per image; bcast(sch["abar"], t, x0) gives it in a shape that broadcasts against x0.
    """
    ab = bcast(sch["abar"], t, x0)
    return ab.sqrt() * x0 + (1 - ab).sqrt() * eps


def predict_x0(sch, xt, t, eps_hat):
    """TODO (item 1, Eq. 1 right). Return the clean-image estimate (x_t - sqrt(1 - abar_t) eps_hat) / sqrt(abar_t), same shape as xt.

    xt, eps_hat: (B, 3, H, W). t: (B,) long tensor with one step in 1..T per image.
    Careful: as in q_sample, use bcast(sch["abar"], t, xt) to get abar_t in a broadcastable shape.
    """
    ab = bcast(sch["abar"], t, xt)
    return (xt - (1 - ab).sqrt() * eps_hat) / ab.sqrt()


# ----------------------------------------------------------------------------- network (given)
def timestep_embedding(t, dim):
    """TODO (item 2, step embedding). Return a float tensor of shape (B, dim) that tells the network the step t.

    t: (B,) long tensor of steps. With half = dim // 2 and frequencies w_k = 10000^(-k / half) for k = 0, ..., half-1,
    the first half of each row is sin(t * w_k) and the second half is cos(t * w_k).
    Careful: t is an integer tensor, so convert it to float; create the frequencies on t's device.
    """
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device).float() / half)
    args = t.float()[:, None] * freqs[None, :]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, c_in, c_out, emb):
        super().__init__()
        self.n1, self.n2 = nn.GroupNorm(8, c_in), nn.GroupNorm(8, c_out)
        self.c1, self.c2 = nn.Conv2d(c_in, c_out, 3, padding=1), nn.Conv2d(c_out, c_out, 3, padding=1)
        self.film = nn.Linear(emb, 2 * c_out)
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()
        self.drop = nn.Dropout(0.1)
        nn.init.zeros_(self.c2.weight)
        nn.init.zeros_(self.c2.bias)

    def forward(self, x, e):
        h = self.c1(F.silu(self.n1(x)))
        scale, shift = self.film(F.silu(e))[..., None, None].chunk(2, 1)
        h = self.n2(h) * (1 + scale) + shift
        return self.c2(self.drop(F.silu(h))) + self.skip(x)


class Attention(nn.Module):
    def __init__(self, c, heads=4):
        super().__init__()
        self.norm, self.heads = nn.GroupNorm(8, c), heads
        self.qkv, self.proj = nn.Conv2d(c, 3 * c, 1), nn.Conv2d(c, c, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.qkv(self.norm(x)).view(b, 3, self.heads, c // self.heads, h * w).unbind(1)
        o = F.scaled_dot_product_attention(q.transpose(-1, -2), k.transpose(-1, -2), v.transpose(-1, -2))
        return x + self.proj(o.transpose(-1, -2).reshape(b, c, h, w))


class UNet(nn.Module):
    """Predicts the noise eps_theta(x_t, t, y) from the noisy image, the step and the galaxy class."""

    def __init__(self, n_classes=N_CLASSES, base=32, mults=(1, 2, 4, 8), blocks=1, attn_res=(16,), size=64):
        super().__init__()
        self.n_classes, self.base = n_classes, base
        emb = base * 4
        self.time = nn.Sequential(nn.Linear(base, emb), nn.SiLU(), nn.Linear(emb, emb))
        self.cls = nn.Embedding(n_classes, emb)
        self.first = nn.Conv2d(3, base, 3, padding=1)
        self.down, self.up = nn.ModuleList(), nn.ModuleList()
        chans, c, res = [base], base, size
        for lvl, m in enumerate(mults):
            for _ in range(blocks):
                self.down.append(nn.ModuleList([ResBlock(c, base * m, emb),
                                                Attention(base * m) if res in attn_res else nn.Identity()]))
                c = base * m
                chans.append(c)
            if lvl != len(mults) - 1:
                self.down.append(nn.Conv2d(c, c, 3, stride=2, padding=1))
                chans.append(c)
                res //= 2
        self.mid = nn.ModuleList([ResBlock(c, c, emb), Attention(c), ResBlock(c, c, emb)])
        for lvl, m in reversed(list(enumerate(mults))):
            for _ in range(blocks + 1):
                self.up.append(nn.ModuleList([ResBlock(c + chans.pop(), base * m, emb),
                                              Attention(base * m) if res in attn_res else nn.Identity()]))
                c = base * m
            if lvl != 0:
                self.up.append(nn.Sequential(nn.Upsample(scale_factor=2), nn.Conv2d(c, c, 3, padding=1)))
                res *= 2
        self.last = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, 3, 3, padding=1))
        nn.init.zeros_(self.last[-1].weight)
        nn.init.zeros_(self.last[-1].bias)

    def forward(self, x, t, y):
        e = self.time(timestep_embedding(t, self.base)) + self.cls(y)
        h = self.first(x)
        skips = [h]
        for m in self.down:
            h = m[1](m[0](h, e)) if isinstance(m, nn.ModuleList) else m(h)
            skips.append(h)
        h = self.mid[2](self.mid[1](self.mid[0](h, e)), e)
        for m in self.up:
            h = m[1](m[0](torch.cat([h, skips.pop()], 1), e)) if isinstance(m, nn.ModuleList) else m(h)
        return self.last(h)


# ----------------------------------------------------------------------------- training
def p_losses(model, sch, x0, y):
    """TODO (item 2). Return the scalar training loss for clean images x0 (B, 3, H, W) with class labels y (B,).

    For each image draw a random step t and Gaussian noise eps (same shape as x0), make x_t with q_sample, and return
    the mean squared error between eps and the network's prediction model(x_t, t, y).
    Careful: t must be integers from 1 to T inclusive (not starting at 0), on the same device as x0.
    """
    B = x0.shape[0]
    t = torch.randint(1, sch["T"] + 1, (B,), device=x0.device)
    eps = torch.randn_like(x0)
    xt = q_sample(sch, x0, t, eps)
    eps_hat = model(xt, t, y)
    return F.mse_loss(eps_hat.float(), eps)


def augment(x):
    """Given. Galaxies have no preferred orientation, so random flips and transposes are valid."""
    n = len(x)
    for flip in (lambda b: b.flip(3), lambda b: b.flip(2), lambda b: b.transpose(2, 3)):
        m = (torch.rand(n, device=x.device) < 0.5)[:, None, None, None]
        x = torch.where(m, flip(x), x)
    return x


def train(data_path, steps=TRAIN_STEPS):
    """Given. Trains the DDPM, keeps an EMA copy of the weights, and saves it.
    Also saves the EMA weights after 1,000 and 2,000 steps, used in Part 3 to show how samples improve with training."""
    torch.manual_seed(SEED)
    x, y = load_split(data_path, "train")
    sch = make_schedule("cosine", T)
    net = UNet().to(DEVICE)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    # bfloat16 only on GPUs that support it natively (compute capability 8.0+, e.g. A100);
    # older GPUs such as the T4 on Kaggle/Colab use float16 with a gradient scaler.
    use_bf16 = DEVICE == "cuda" and torch.cuda.get_device_capability()[0] >= 8
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE == "cuda" and not use_bf16)
    print(f"parameters: {sum(p.numel() for p in net.parameters()):,}  device: {DEVICE}")
    losses, t0 = [], time.time()
    for step in range(1, steps + 1):
        i = torch.randint(0, len(x), (BATCH,), device=DEVICE)
        with torch.autocast(DEVICE, dtype=dtype, enabled=DEVICE == "cuda"):
            loss = p_losses(net, sch, augment(x[i]), y[i])
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        decay = min(EMA_DECAY, (1 + step) / (10 + step))
        with torch.no_grad():
            for pe, pn in zip(ema.parameters(), net.parameters()):
                pe.lerp_(pn, 1 - decay)
        losses.append(loss.item())
        if step % 250 == 0:
            print(f"step {step}  loss {np.mean(losses[-250:]):.4f}  {time.time() - t0:.0f}s", flush=True)
        if step in EARLY_CKPTS and step < steps:
            CKPT_DIR.mkdir(exist_ok=True)
            torch.save({"ema": ema.state_dict(), "step": step}, CKPT_DIR / f"ddpm_{step}.pt")
    CKPT_DIR.mkdir(exist_ok=True)
    torch.save({"ema": ema.state_dict(), "step": steps}, CKPT_DIR / "ddpm.pt")
    return losses, time.time() - t0, sum(p.numel() for p in net.parameters())


def load_model(path):
    """Given. Loads the EMA weights saved by train()."""
    net = UNet().to(DEVICE).eval()
    net.load_state_dict(torch.load(path, map_location=DEVICE)["ema"])
    return net


# ----------------------------------------------------------------------------- reverse process
def posterior_step(sch, xt, t, eps_hat):
    """TODO (item 3). One reverse step: return x_{t-1} (same shape as xt) from x_t and the noise prediction eps_hat.

    t is a Python int in 1..T. Estimate x0_hat with predict_x0 and clip it to [-1, 1], then apply Eq. 3.
    Careful: predict_x0 expects a (B,) tensor of steps, not an int; Eq. 3 uses both abar_t and abar_{t-1};
    and no noise z is added when t == 1.
    """
    tt = torch.full((xt.shape[0],), t, device=xt.device, dtype=torch.long)
    x0_hat = predict_x0(sch, xt, tt, eps_hat).clamp(-1, 1)
    ab_t, ab_prev = sch["abar"][t], sch["abar"][t - 1]
    beta_t, alpha_t = sch["beta"][t], sch["alpha"][t]
    mean = (ab_prev.sqrt() * beta_t / (1 - ab_t)) * x0_hat + (alpha_t.sqrt() * (1 - ab_prev) / (1 - ab_t)) * xt
    if t > 1:
        var = (1 - ab_prev) / (1 - ab_t) * beta_t
        mean = mean + var.sqrt() * torch.randn_like(xt)
    return mean


def predict_eps(model, xt, t, y):
    """Given. Runs the network for an integer step t."""
    return model(xt, torch.full((xt.shape[0],), t, device=xt.device, dtype=torch.long), y)


@torch.no_grad()
def sample(model, sch, y, on_step=None):
    """TODO (item 3, generation). Generate one new 64x64 galaxy per label in y (a (B,) tensor of classes); return shape (B, 3, 64, 64).

    Start from pure noise x_T ~ N(0, I), on y's device, and apply posterior_step for t = T, T-1, ..., 1, using
    predict_eps(model, x, t, y) as the noise prediction at each step; the result is x_0.
    If on_step is given, call on_step(t, x, eps_hat) at every step, just before the reverse step (the plots use it).
    Careful: count t down from T to 1 (not up), and pass the current x, not the starting noise, into each step.
    """
    x = torch.randn(len(y), 3, 64, 64, device=y.device)
    for t in range(sch["T"], 0, -1):
        eps_hat = predict_eps(model, x, t, y)
        if on_step is not None:
            on_step(t, x, eps_hat)
        x = posterior_step(sch, x, t, eps_hat)
    return x


# ----------------------------------------------------------------------------- denoising
def t_star(sch, sigma):
    """TODO (item 4). Return the step t in 1..T, as a Python int, whose noise level sqrt((1 - abar_t) / abar_t) is closest to sigma.

    Careful: sch["abar"] has T+1 entries and index 0 is t = 0, which is not a valid start; make sure the step you
    return is t itself, not a position in a shortened array.
    """
    Tn = sch["T"]
    ab = sch["abar"][1:Tn + 1]
    level = ((1 - ab) / ab).sqrt()
    return int((level - sigma).abs().argmin().item()) + 1


@torch.no_grad()
def denoise(model, sch, noisy, sigma, y):
    """TODO (item 4). Remove noise of strength sigma from images `noisy` (B, 3, 64, 64) of classes y; return the denoised images.

    Choose the start step with t_star, scale the noisy images as in item 4 so they look like x_{t*}, then apply
    posterior_step, with predict_eps(model, x, t, y) as the noise prediction, for t = t*, ..., 1.
    Careful: start at t*, not at T; starting at T would ignore the input and generate a new galaxy.
    """
    t0 = t_star(sch, sigma)
    x = sch["abar"][t0].sqrt() * noisy
    for t in range(t0, 0, -1):
        eps_hat = predict_eps(model, x, t, y)
        x = posterior_step(sch, x, t, eps_hat)
    return x


# ----------------------------------------------------------------------------- metrics and plotting (given)
def psnr(x, x_hat):
    """TODO (Part 4). Return the PSNR in dB between x and x_hat, both (B, 3, H, W) in [-1, 1]: one value per image, shape (B,).

    PSNR = 10 log10(4 / MSE), where MSE is the mean squared pixel error of the image (4 = 2^2, as pixels span [-1, 1]).
    Careful: average over each image separately, not over the whole batch, and avoid dividing by 0 when x_hat == x.
    """
    mse = ((x - x_hat) ** 2).flatten(1).mean(dim=1)
    return 10 * torch.log10(4.0 / mse.clamp_min(1e-12))


def nearest_train_distance(x, train, chunk=2048):
    """Per-image L2 distance (in [-1, 1] pixel space) to the closest training image."""
    xf = x.flatten(1)
    best = torch.full((len(x),), float("inf"), device=x.device)
    for s in range(0, len(train), chunk):
        best = torch.minimum(best, torch.cdist(xf, train[s:s + chunk].flatten(1)).min(1).values)
    return best


def to_img(x):
    return ((x.clamp(-1, 1) + 1) / 2).permute(0, 2, 3, 1).cpu().numpy()


def grid(rows, titles, row_labels, path):
    fig, axes = plt.subplots(len(rows), len(rows[0]), figsize=(1.4 * len(rows[0]), 1.5 * len(rows)), squeeze=False)
    for r, row in enumerate(rows):
        for c, im in enumerate(row):
            axes[r, c].imshow(im)
            axes[r, c].set_xticks([]), axes[r, c].set_yticks([])
            if r == 0 and titles:
                axes[r, c].set_title(titles[c], fontsize=8)
        axes[r, 0].set_ylabel(row_labels[r], fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_results(update):
    path = OUT / "results.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    res.update(update)
    path.write_text(json.dumps(res, indent=2))
    print(json.dumps(update, indent=2))


# ----------------------------------------------------------------------------- tests (given)
class _Oracle(nn.Module):
    """Returns the exact noise for a known target image, so a correct reverse process recovers it."""

    n_classes = N_CLASSES

    def __init__(self, sch, x0):
        super().__init__()
        self.sch, self.x0 = sch, x0

    def forward(self, x, t, y):
        ab = bcast(self.sch["abar"], t, x)
        return (x - ab.sqrt() * self.x0) / (1 - ab).sqrt()


def run_tests():
    torch.manual_seed(0)
    ok = lambda name: print(f"  passed: {name}")
    lb = linear_schedule(250)
    assert lb.shape == (251,) and lb.dtype == torch.float64 and abs(lb[0] - 1) < 1e-12, "linear_schedule shape, dtype or abar[0]"
    assert (lb[1:] < lb[:-1]).all(), "linear_schedule: abar must fall"
    assert abs(lb[125].item() - 0.07714) < 1e-4 and abs(lb[-1].item() - 3.264e-5) < 1e-7, \
        f"linear_schedule values (did you scale by 1000/T?), got abar[125]={lb[125]:.5f}"
    ok("linear_schedule")
    ab = cosine_schedule(1000)
    assert ab.shape == (1001,) and abs(ab[0] - 1) < 1e-12 and (ab[1:] < ab[:-1]).all(), "cosine_schedule shape or order"
    assert abs(ab[500].item() - 0.4938) < 1e-3 and ab[-1] < 1e-6, f"cosine_schedule values, got abar[500]={ab[500]:.4f}"
    ok("cosine_schedule")
    sch = make_schedule("cosine", T, "cpu")
    x0, e = torch.rand(4, 3, 8, 8) * 2 - 1, torch.randn(4, 3, 8, 8)
    t = torch.tensor([1, 60, 125, 250])
    xt = q_sample(sch, x0, t, e)
    a = sch["abar"][t].view(-1, 1, 1, 1)
    assert torch.allclose(xt, a.sqrt() * x0 + (1 - a).sqrt() * e, atol=1e-6), "q_sample"
    ok("q_sample")
    assert torch.allclose(predict_x0(sch, xt, t, e), x0, atol=1e-3), "predict_x0"
    ok("predict_x0")

    emb = timestep_embedding(torch.tensor([0, 1, 250]), 8)
    expected = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1],
                             [0.841471, 0.0998334, 0.00999983, 0.001, 0.540302, 0.995004, 0.99995, 1.0],
                             [-0.970528, -0.132354, 0.598472, 0.247404, 0.240988, 0.991203, -0.801144, 0.968912]])
    assert emb.shape == (3, 8) and emb.dtype == torch.float32, f"timestep_embedding: expected a float tensor of shape (3, 8), got {tuple(emb.shape)} {emb.dtype}"
    assert torch.allclose(emb, expected, atol=1e-4), "timestep_embedding values: first half sin(t * w_k), second half cos(t * w_k), w_k = 10000^(-k / half)"
    ok("timestep_embedding")

    class Zero(nn.Module):
        seen = []

        def forward(self, x, t, y):
            self.seen.append((t.clone(), y.clone()))
            return torch.zeros_like(x)

    z = Zero()
    labels = torch.randint(0, N_CLASSES, (20000,))
    loss = p_losses(z, sch, torch.zeros(20000, 1, 2, 2), labels)
    tt, yy = z.seen[-1]
    assert abs(loss.item() - 1) < 0.02, "p_losses should be E||eps||^2 = 1 for a model that predicts zero"
    assert tt.min() >= 1 and tt.max() <= T and len(tt.unique()) > T // 2, "p_losses: t must be uniform in 1..T"
    assert torch.equal(yy, labels), "p_losses: pass the labels y to the model unchanged"
    ok("p_losses")

    target = torch.rand(2, 3, 8, 8) * 1.6 - 0.8
    oracle = _Oracle(sch, target)
    x = torch.randn_like(target)
    for s in range(T, 0, -1):
        x = posterior_step(sch, x, s, oracle(x, torch.full((2,), s), None))
    assert (x - target).abs().max() < 1e-2, "posterior_step: the reverse process should recover the target"
    torch.manual_seed(1)
    a1 = posterior_step(sch, torch.zeros(1, 3, 2, 2), 1, torch.zeros(1, 3, 2, 2))
    assert torch.allclose(a1, torch.zeros_like(a1)), "posterior_step: no noise at t = 1"
    xs, es = torch.randn(1, 3, 4, 4), torch.randn(1, 3, 4, 4)
    torch.manual_seed(2)
    n1 = posterior_step(sch, xs, 100, es)
    torch.manual_seed(3)
    n2 = posterior_step(sch, xs, 100, es)
    assert not torch.allclose(n1, n2), "posterior_step: add fresh noise z for t > 1"
    ok("posterior_step")

    big = torch.rand(2, 3, 64, 64) * 1.6 - 0.8
    seen = []
    torch.manual_seed(4)
    gen = sample(_Oracle(sch, big), sch, torch.zeros(2, dtype=torch.long), on_step=lambda t, xt, e: seen.append((t, xt.std().item())))
    assert gen.shape == (2, 3, 64, 64), f"sample: expected shape (2, 3, 64, 64), got {tuple(gen.shape)}"
    assert [s[0] for s in seen] == list(range(T, 0, -1)), "sample: call the reverse step for t = T, T-1, ..., 1 (and on_step once per step)"
    assert abs(seen[0][1] - 1) < 0.05, "sample: start from pure Gaussian noise x_T ~ N(0, I)"
    assert (gen - big).abs().max() < 1e-2, "sample with a perfect model should end at the target image (pass the current x into each step)"
    ok("sample")

    for sig in (0.1, 0.3, 0.6):
        k = t_star(sch, sig)
        r = math.sqrt((1 - sch["abar"][k]) / sch["abar"][k])
        assert isinstance(k, int) and 1 <= k <= T and abs(r - sig) < 0.02, f"t_star({sig}) gave {k}"
    ok("t_star")

    class Counting(_Oracle):
        calls = 0

        def forward(self, x, t, y):
            Counting.calls += 1
            return super().forward(x, t, y)

    noisy = target + 0.3 * torch.randn_like(target)
    counter = Counting(sch, target)
    out = denoise(counter, sch, noisy, 0.3, None)
    assert Counting.calls == t_star(sch, 0.3), \
        f"denoise: run the reverse process from t* = {t_star(sch, 0.3)} down to 1, not from T (model called {Counting.calls} times)"
    assert (out - target).abs().max() < 1e-2, "denoise with a perfect model should recover the clean image (check the sqrt(abar) scaling)"
    ok("denoise")

    a = torch.rand(3, 3, 8, 8) * 1.6 - 0.8
    p = psnr(a, a + 0.2)
    assert p.shape == (3,), "psnr: return one value per image, shape (B,)"
    assert torch.allclose(p, torch.full((3,), 20.0), atol=1e-3), f"psnr: an error of 0.2 on every pixel should give 20 dB, got {p.tolist()}"
    assert (psnr(a, a) > 90).all() and torch.isfinite(psnr(a, a)).all(), "psnr: identical images should give a very high, finite value"
    ok("psnr")
    print("all tests passed")


# ----------------------------------------------------------------------------- parts (given)
def part1(args):
    sch_l, sch_c = make_schedule("linear", T, "cpu"), make_schedule("cosine", T, "cpu")
    ts = np.arange(1, T + 1)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for name, s in (("linear", sch_l), ("cosine", sch_c)):
        ab = s["abar"][1:].numpy()
        ax[0].plot(ts, ab, label=name)
        ax[1].plot(ts, np.log10(ab / (1 - ab)), label=name)
    ax[0].set(xlabel="t", ylabel=r"$\bar\alpha_t$")
    ax[1].set(xlabel="t", ylabel=r"$\log_{10}$ SNR$(t)$")
    for a in ax:
        a.legend()
    fig.tight_layout()
    fig.savefig(OUT / "schedules.png", dpi=120)
    x, y = load_split(args.data, "val", "cpu")
    img = x[y == 3][0:1]
    steps = np.linspace(0, T, 8).round().astype(int)
    torch.manual_seed(SEED)
    eps = torch.randn_like(img)
    rows = []
    for s in (sch_l, sch_c):
        rows.append([to_img(img if k == 0 else q_sample(s, img, torch.tensor([k]), eps))[0] for k in steps])
    grid(rows, [f"t={k}" for k in steps], ["linear", "cosine"], OUT / "noising_strip.png")
    save_results({"part1": {"abar_mid_linear": float(sch_l["abar"][T // 2]), "abar_mid_cosine": float(sch_c["abar"][T // 2])}})


def part2(args):
    losses, sec, n_params = train(args.data, args.steps)
    fig, ax = plt.subplots(figsize=(6, 3.6))
    k = 50
    ax.plot(np.arange(k, len(losses) + 1), np.convolve(losses, np.ones(k) / k, mode="valid"))
    ax.set(xlabel="training step", ylabel="loss (moving average of 50)", yscale="log")
    fig.tight_layout()
    fig.savefig(OUT / "train_loss.png", dpi=120)
    # Experiment: how hard is each noise level? Loss of the trained model on validation images at fixed t.
    model, sch = load_model(CKPT_DIR / "ddpm.pt"), make_schedule("cosine", T)
    xv, yv = load_split(args.data, "val")
    xv, yv = xv[:256], yv[:256]
    ts = [int(t) for t in np.linspace(1, T, 25).round()]
    gen = torch.Generator().manual_seed(SEED)
    eps = torch.randn(xv.shape, generator=gen).to(DEVICE)
    loss_t = []
    with torch.no_grad():
        for t in ts:
            tt = torch.full((len(xv),), t, device=DEVICE, dtype=torch.long)
            loss_t.append(F.mse_loss(model(q_sample(sch, xv, tt, eps), tt, yv), eps).item())
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(ts, loss_t, marker="o")
    ax.set(xlabel="noise level t", ylabel="loss on validation images", yscale="log")
    fig.tight_layout()
    fig.savefig(OUT / "loss_vs_t.png", dpi=120)
    save_results({"part2": {"parameters": n_params, "train_seconds": round(sec, 1), "final_loss": float(np.mean(losses[-250:])),
                            "device": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu",
                            "loss_vs_t": dict(zip(map(str, ts), loss_t))}})


def part3(args):
    model, sch = load_model(args.ckpt), make_schedule("cosine", T)
    torch.manual_seed(SEED)
    y = torch.arange(N_CLASSES, device=DEVICE).repeat_interleave(16)
    keep = tuple(int(k) for k in np.linspace(0, T, 8).round()[::-1])
    trace, guesses = {}, {}

    def record(t, xt, eps):  # keeps x_t and the model's guess of x_0 at the plotted steps
        if t in keep:
            trace[t] = xt.cpu()
            tt = torch.full((len(xt),), t, device=xt.device, dtype=torch.long)
            guesses[t] = predict_x0(sch, xt, tt, eps).clamp(-1, 1).cpu()

    x = sample(model, sch, y, on_step=record)
    grid([list(to_img(x[c * 16:(c + 1) * 16])) for c in range(N_CLASSES)], None, CLASS_NAMES, OUT / "samples_by_class.png")

    # Experiment: coarse to fine, for the first spiral. Top row x_t, bottom row the model's clean-image guess at the same step.
    steps, i = keep[:-1], 3 * 16
    grid([[to_img(trace[k][i:i + 1])[0] for k in steps], [to_img(guesses[k][i:i + 1])[0] for k in steps]],
         [f"t={k}" for k in steps], ["x_t", "guess of x_0"], OUT / "reverse_steps.png")

    # Experiment: samples after 1,000, 2,000 and all training steps, from the same starting noise.
    y8 = torch.arange(N_CLASSES, device=DEVICE).repeat_interleave(2)
    rows, labels = [], []
    for path in [CKPT_DIR / f"ddpm_{s}.pt" for s in EARLY_CKPTS] + [Path(args.ckpt)]:
        if path.exists():
            torch.manual_seed(SEED)
            rows.append(list(to_img(sample(load_model(path), sch, y8))))
            labels.append(f"{torch.load(path, map_location='cpu')['step']} steps")
    grid(rows, [CLASS_NAMES[c] for c in y8.tolist()], labels, OUT / "training_progress.png")

    train, _ = load_split(args.data, "train")
    test, _ = load_split(args.data, "test")
    gen = torch.cat([x, sample(model, sch, torch.arange(N_CLASSES, device=DEVICE).repeat(48))])[:256]
    d_gen, d_test = nearest_train_distance(gen, train), nearest_train_distance(test[fixed_subset(len(test), 256)], train)
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.hist(d_test.cpu(), bins=30, alpha=0.6, label="real test images")
    ax.hist(d_gen.cpu(), bins=30, alpha=0.6, label="generated images")
    ax.set(xlabel="distance to nearest training image", ylabel="count")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "nearest_neighbours.png", dpi=120)
    save_results({"part3": {"median_nn_generated": d_gen.median().item(), "median_nn_test": d_test.median().item()}})


def part4(args):
    model, sch = load_model(args.ckpt), make_schedule("cosine", T)
    x, y, noisy_set = load_repair(args.data)
    res = {}
    torch.manual_seed(SEED)
    rows = []
    for sigma in SIGMAS:
        noisy = noisy_set[sigma]
        rep = denoise(model, sch, noisy, sigma, y)
        res[f"noise_sigma={sigma}"] = {"noisy": psnr(x, noisy).mean().item(), "diffusion": psnr(x, rep).mean().item()}
        rows += [[to_img(v[i:i + 1])[0] for v in (x, noisy, rep)] for i in range(2)]
    grid(rows, ["original", "noisy", "diffusion"],
         [f"sigma={s}" for s in (0.1, 0.1, 0.3, 0.3, 0.6, 0.6)], OUT / "denoising.png")
    save_results({"part4": res})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["test", "1", "2", "3", "4"])
    ap.add_argument("--data", default="galaxy64", help="folder with train/, val/ and test/")
    ap.add_argument("--ckpt", default=str(CKPT_DIR / "ddpm.pt"), help="model for parts 3 and 4")
    ap.add_argument("--steps", type=int, default=TRAIN_STEPS, help="do not change for your submission")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    {"test": lambda a: run_tests(), "1": part1, "2": part2, "3": part3, "4": part4}[args.part](args)
