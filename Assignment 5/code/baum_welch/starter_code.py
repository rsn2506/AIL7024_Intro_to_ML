"""
AIL 722 -- Baum-Welch question (8 x 8 "Sailing Away" grid) -- STARTER CODE

Submit your completed copy as  code/baum_welch/starter_code.py  (keep the file name).

What is GIVEN (do not change its behaviour):
    * the model constants, the true sensor model and the coverage masks
    * HMM.__init__, create_sensor_symbol, create_B, create_T, sample, set_* helpers
    * avg_kl_T, avg_kl_B (the KL formulas of the question) and small helpers
What YOU implement (search for "TODO"):
    * HMM.forward, HMM.backward, HMM.e_step
    * HMM.m_step_T, HMM.m_step_B, HMM.m_step_B_sensors
    * HMM.baum_welch and the plotting / reporting in main()

Conventions (important -- they are different from the order of Eq. (1) in the text):
    * Grid is N x N with N = 8; a state is (x, y) with 1 <= x, y <= N.
    * State index   s = (y - 1) * N + (x - 1)   (x varies fastest).  The start state (1, 1) is s = 0.
      => moving right is s+1, left is s-1, up is s+N, down is s-N.
      => vec.reshape(N, N)[y-1, x-1] gives the value at (x, y); use origin='lower' in imshow.
    * T_prob = [p_right, p_left, p_up, p_down, p_same]   (this order is used everywhere).
    * Direction index d = 0, 1, 2, 3  <->  right, left, up, down.
    * Observation symbol (0..15) = 8*o1 + 4*o2 + 2*o3 + o4   (sensor 1 is the most significant bit).
    * Only numpy (and matplotlib for plots) are allowed.
"""
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# ----------------------------------------------------------------------------------------------
# Global configuration (do not change)
# ----------------------------------------------------------------------------------------------
GRID_SIZE = 8
T_PROB_TRUE = [0.4, 0.1, 0.3, 0.1, 0.1]   # [right, left, up, down, same]
R_TRAIN = 10_000                          # number of observation trajectories
T_LEN = 20                                # length of every trajectory
N_ITERS = 20                              # Baum-Welch iterations
DATA_SEED = 722                           # seed of the training data (same for everybody)
EPS = 1e-10                               # floor used inside the KL formulas
OUT_DIR = os.path.join("outputs", "baum_welch")


# ----------------------------------------------------------------------------------------------
# Sensor model (GIVEN)
# ----------------------------------------------------------------------------------------------
def true_sensor_probs(N=GRID_SIZE):
    """True detection probabilities P(o^i = 1 | s) of the four corner sensors.

    Returns a list of 4 numpy arrays, each of shape [N*N] (state-index order, see header).
    Sensor i covers a K x K block at its corner (K = N//2 + 1 = 5 for N = 8) and the detection
    probability decays linearly with the Manhattan distance to the sensor:
        P = (D - dist) / D,   D = 2K = 10,   and 0 outside the block.
    """
    K = N // 2 + 1
    D = 2 * K
    x = np.ones((N, 1)) * np.arange(1, N + 1)[None, :]   # x varies along columns
    y = np.arange(1, N + 1)[:, None] * np.ones((1, N))   # y varies along rows
    s1 = np.where((x <= K) & (y <= K), (D - (x - 1) - (y - 1)) / D, 0.0)                 # sensor at (1, 1)
    s2 = np.where((x <= K) & (y >= N - K + 1), (D - (x - 1) + (y - N)) / D, 0.0)         # sensor at (1, N)
    s3 = np.where((x >= N - K + 1) & (y >= N - K + 1), (D + (x - N) + (y - N)) / D, 0.0) # sensor at (N, N)
    s4 = np.where((x >= N - K + 1) & (y <= K), (D + (x - N) - (y - 1)) / D, 0.0)         # sensor at (N, 1)
    return [s.reshape(-1) for s in (s1, s2, s3, s4)]


def coverage_masks(N=GRID_SIZE):
    """mask_i[s] = 1 if sensor i can detect the boat in state s (P(o^i = 1 | s) > 0), else 0."""
    return [(b > 0).astype(float) for b in true_sensor_probs(N)]


# ----------------------------------------------------------------------------------------------
# KL divergences (GIVEN) -- Eq. (6) and Eq. (7) of the question, with 0*log(0) = 0 and a floor EPS
# ----------------------------------------------------------------------------------------------
def _avg_kl(P, Q):
    Q = np.clip(Q, EPS, None)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(P > 0, P * (np.log(P) - np.log(Q)), 0.0)
    return float(terms.sum() / P.shape[0])


def avg_kl_T(T_true, T_hat):
    """AvgKL(T, T_hat); both are [n, n] row-stochastic matrices."""
    return _avg_kl(T_true, T_hat)


def avg_kl_B(B_true, B_hat):
    """AvgKL(B, B_hat); both are [n, 16] row-stochastic matrices."""
    return _avg_kl(B_true, B_hat)


# ----------------------------------------------------------------------------------------------
# Small helpers (GIVEN)
# ----------------------------------------------------------------------------------------------
def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def vec_to_grid(vec, N=GRID_SIZE):
    """[N*N] state vector -> [N, N] array indexed [y-1, x-1] (use imshow(..., origin='lower'))."""
    return np.asarray(vec).reshape(N, N)


# ----------------------------------------------------------------------------------------------
# The HMM
# ----------------------------------------------------------------------------------------------
class HMM:

    def __init__(self, N, T_prob, B_list):
        """
        Args:
            N:      grid side length
            T_prob: [p_right, p_left, p_up, p_down, p_same]
            B_list: list of 4 numpy arrays of shape [N*N]; B_list[i][s] = P(o^i = 1 | s)
                    (sensor order S1, S2, S3, S4)
        """
        assert N > 0
        assert len(T_prob) == 5 and abs(sum(T_prob) - 1.0) < 1e-9
        assert len(B_list) == 4
        for b in B_list:
            assert b.shape[0] == N * N

        self.N = N
        self.n = N * N                                   # number of states
        self.rho = np.zeros(self.n)                      # the boat always starts at (1, 1) -> index 0
        self.rho[0] = 1.0
        self.sensor_symbol = self.create_sensor_symbol() # [16, 4] bits of every symbol

        # helpers for the factored transition model:
        #   feasible[d, s] = True  iff a move in direction d from state s stays inside the grid
        #   target[d, s]   = index of the state reached by moving d from s (= s if not feasible)
        idx = np.arange(self.n)
        x, y = idx % N, idx // N
        self.feasible = np.stack([x < N - 1, x > 0, y < N - 1, y > 0])          # right, left, up, down
        step = np.array([1, -1, N, -N])
        self.target = np.where(self.feasible, idx[None, :] + step[:, None], idx[None, :])

        self.set_T_prob(T_prob)                          # builds self.T_prob, self.T   [n, n]
        self.set_B_list(B_list)                          # builds self.B_list, self.B   [n, 16]

    # ---- parameter setters (GIVEN) ------------------------------------------------------------
    def set_T_prob(self, T_prob):
        self.T_prob = [float(p) for p in T_prob]
        self.T = self.create_T(self.T_prob)

    def set_B_list(self, B_list):
        """Set the four sensor-specific Bernoulli maps and rebuild the joint emission matrix."""
        self.B_list = [np.array(b, dtype=float) for b in B_list]
        self.B = self.create_B(self.B_list)

    def set_B(self, B):
        """Set a full joint emission matrix [n, 16] directly (used in the joint-B part)."""
        assert B.shape == (self.n, 16)
        self.B = np.array(B, dtype=float)
        self.B_list = None                               # no sensor-wise factorisation any more

    # ---- model construction (GIVEN) -----------------------------------------------------------
    def create_sensor_symbol(self):
        """sensor_symbol[k] = [o1, o2, o3, o4] bits of symbol k (o1 = most significant bit)."""
        sensor_symbol = []
        for s in range(16):
            symbol = []
            for i in range(4):
                symbol.append(s // int(2 ** (4 - i - 1)))
                s = s % int(2 ** (4 - i - 1))
            sensor_symbol.append(symbol)
        return np.array(sensor_symbol)

    def create_B(self, B_list):
        """B_list: 4 arrays [n]  ->  joint emission matrix B [n, 16], B[s, k] = P(symbol k | s),
        using the sensor-independence assumption of Eq. (10)."""
        B = np.ones((self.n, 16))
        for j in range(16):
            bits = self.sensor_symbol[j]
            for i, k in enumerate(bits):
                B[:, j] *= k * B_list[i] + (1 - k) * (1 - B_list[i])
        return B

    def create_T(self, T_prob):
        """T_prob = [p_right, p_left, p_up, p_down, p_same]  ->  transition matrix T [n, n].
        A move that would leave the grid is replaced by staying in place (probability is added to
        the diagonal), exactly as in the text."""
        N = self.N
        pr, pl, pu, pd, ps = T_prob
        T = np.zeros((self.n, self.n))
        for i in range(self.n):
            x = (i % N) + 1
            y = (i // N) + 1
            T[i, i] = ps
            if x + 1 <= N:
                T[i, i + 1] = pr
            else:
                T[i, i] += pr
            if x - 1 > 0:
                T[i, i - 1] = pl
            else:
                T[i, i] += pl
            if y + 1 <= N:
                T[i, i + N] = pu
            else:
                T[i, i] += pu
            if y - 1 > 0:
                T[i, i - N] = pd
            else:
                T[i, i] += pd
        return T

    # ---- data generation (GIVEN) --------------------------------------------------------------
    def sample(self, R, T, seed=0, return_states=False):
        """Sample R independent trajectories of length T from this HMM (start state = index 0).

        Returns obs, an int array [R, T] of observation symbols in 0..15
        (and the hidden states [R, T] if return_states=True -- do NOT use them for learning).
        """
        rng = np.random.default_rng(seed)
        cdf = np.cumsum(self.T, axis=1)                       # [n, n]
        states = np.zeros((R, T), dtype=int)
        for t in range(1, T):
            u = rng.random(R)
            nxt = (u[:, None] > cdf[states[:, t - 1]]).sum(axis=1)   # inverse-cdf sampling
            states[:, t] = np.minimum(nxt, self.n - 1)
        obs = np.zeros((R, T), dtype=int)
        for i in range(4):
            u = rng.random((R, T))
            bit = (u < self.B_list[i][states]).astype(int)
            obs += bit << (3 - i)
        return (obs, states) if return_states else obs

    # ==========================================================================================
    # Implementation of the TODO parts
    # ==========================================================================================
    def forward(self, obs):
        """Scaled forward pass. Returns alpha [R, T, n] and scaling factors c [R, T]."""
        R, T = obs.shape
        alpha = np.zeros((R, T, self.n))
        c = np.zeros((R, T))
        a = self.rho[None, :] * self.B[:, obs[:, 0]].T          # [R, n]
        c[:, 0] = a.sum(axis=1)
        alpha[:, 0] = a / c[:, 0:1]
        for t in range(1, T):
            a = (alpha[:, t - 1] @ self.T) * self.B[:, obs[:, t]].T
            c[:, t] = a.sum(axis=1)
            alpha[:, t] = a / c[:, t:t + 1]
        return alpha, c

    def backward(self, obs, c):
        """Scaled backward pass using the scaling factors of forward()."""
        R, T = obs.shape
        beta = np.ones((R, T, self.n))
        for t in range(T - 2, -1, -1):
            w = self.B[:, obs[:, t + 1]].T * beta[:, t + 1]        # [R, n]
            beta[:, t] = (w @ self.T.T) / c[:, t + 1:t + 2]
        return beta

    def e_step(self, obs):
        """Returns gamma [R,T,n], xi_move [4,n] (aggregated on the fly), mean log-likelihood."""
        R, T = obs.shape
        alpha, c = self.forward(obs)
        beta = self.backward(obs, c)
        gamma = alpha * beta
        idx = np.arange(self.n)
        # T_move[d, s] = T[s, target_d(s)]  (only meaningful where feasible)
        T_move = np.stack([self.T[idx, self.target[d]] for d in range(4)])
        xi_move = np.zeros((4, self.n))
        for t in range(T - 1):
            w = self.B[:, obs[:, t + 1]].T * beta[:, t + 1] / c[:, t + 1:t + 2]   # [R, n]
            for d in range(4):
                xi_move[d] += (alpha[:, t] * T_move[d][None, :] * w[:, self.target[d]]).sum(axis=0)
        xi_move *= self.feasible
        loglik = float(np.log(c).sum() / R)
        return gamma, xi_move, loglik

    def m_step_T(self, xi_move, gamma):
        """Eq. (9): P_d = sum_{s in S_d} xi_move / sum_{s in S_d} sum_{r,t<T} gamma."""
        occ = gamma[:, :-1, :].sum(axis=(0, 1))                 # [n], t = 1..T-1
        P = []
        for d in range(4):
            f = self.feasible[d]
            P.append(xi_move[d][f].sum() / occ[f].sum())
        P.append(1.0 - sum(P))
        return P

    def m_step_B(self, obs, gamma):
        """Eq. (10): joint emission matrix."""
        occ = gamma.sum(axis=(0, 1))                            # [n]
        B_new = np.zeros((self.n, 16))
        for o in range(16):
            B_new[:, o] = gamma[obs == o].sum(axis=0)
        keep = occ < 1e-8
        B_new = B_new / np.where(keep, 1.0, occ)[:, None]
        B_new[keep] = self.B[keep]
        return B_new

    def m_step_B_sensors(self, obs, gamma):
        """Eq. (11): masked Bernoulli maps."""
        masks = coverage_masks(self.N)
        occ = gamma.sum(axis=(0, 1))
        keep = occ < 1e-8
        out = []
        for i in range(4):
            bit = self.sensor_symbol[obs][..., i]               # [R, T]
            num = (gamma * bit[..., None]).sum(axis=(0, 1))
            p = num / np.where(keep, 1.0, occ)
            p = masks[i] * p
            p[keep] = self.B_list[i][keep]
            out.append(p)
        return out

    def baum_welch(self, obs, mode, n_iters=N_ITERS, true_hmm=None):
        hist = {"loglik": [], "kl_T": [], "kl_B": []}
        for _ in range(n_iters):
            gamma, xi_move, ll = self.e_step(obs)
            hist["loglik"].append(ll)
            T_new = self.m_step_T(xi_move, gamma)
            if mode == "TB":
                B_new = self.m_step_B(obs, gamma)
            elif mode == "TBs":
                B_new = self.m_step_B_sensors(obs, gamma)
            self.set_T_prob(T_new)
            if mode == "TB":
                self.set_B(B_new)
            elif mode == "TBs":
                self.set_B_list(B_new)
            hist["kl_T"].append(avg_kl_T(true_hmm.T, self.T))
            hist["kl_B"].append(avg_kl_B(true_hmm.B, self.B) if mode != "T" else 0.0)
        return hist


# ----------------------------------------------------------------------------------------------
# Plot helpers + main
# ----------------------------------------------------------------------------------------------
def plot_kl(hist, part, mode):
    plt.figure(figsize=(6, 4))
    it = np.arange(1, len(hist["kl_T"]) + 1)
    plt.semilogy(it, hist["kl_T"], "o-", label="AvgKL(T, T_hat)")
    if mode != "T":
        plt.semilogy(it, np.maximum(hist["kl_B"], 1e-16), "s-", label="AvgKL(B, B_hat)")
    plt.xlabel("Iteration"); plt.ylabel("Average KL (log scale)")
    plt.title(f"Part ({part}): KL vs iteration"); plt.legend(); plt.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, f"part_{part}_kl.png"), dpi=150); plt.close()


def plot_ll(hist, part):
    plt.figure(figsize=(6, 4))
    plt.plot(np.arange(1, len(hist["loglik"]) + 1), hist["loglik"], "o-")
    plt.xlabel("Iteration"); plt.ylabel("Avg log-likelihood per trajectory")
    plt.title(f"Part ({part}): log-likelihood"); plt.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, f"part_{part}_loglik.png"), dpi=150); plt.close()


def plot_maps(true_list, learned_list, path):
    fig, ax = plt.subplots(2, 4, figsize=(13, 6.5))
    for i in range(4):
        for r, (lst, name) in enumerate(((true_list, "True"), (learned_list, "Learned"))):
            im = ax[r, i].imshow(vec_to_grid(lst[i]), origin="lower", vmin=0, vmax=1,
                                 extent=[0.5, GRID_SIZE + 0.5, 0.5, GRID_SIZE + 0.5], cmap="viridis")
            ax[r, i].set_title(f"{name} P(o^{i+1}=1|s)")
            ax[r, i].set_xlabel("x"); ax[r, i].set_ylabel("y")
    fig.colorbar(im, ax=ax, fraction=0.02, pad=0.02)
    plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()


def monotone(ll):
    d = np.diff(ll)
    return bool(np.all(d >= -1e-9)), float(d.min())


def main():
    import json
    ensure_dir(OUT_DIR)
    N, n = GRID_SIZE, GRID_SIZE * GRID_SIZE
    res = {}

    true_hmm = HMM(N, T_PROB_TRUE, true_sensor_probs(N))
    obs = true_hmm.sample(R_TRAIN, T_LEN, seed=DATA_SEED)

    # ---- Task 1/2 ----
    gamma, xi_move, ll = true_hmm.e_step(obs)
    gerr = float(np.abs(gamma.sum(axis=2) - 1).max())
    xi_bytes = R_TRAIN * (T_LEN - 1) * n * n * 8
    print(f"[Task1] avg loglik (true params) = {ll:.6f}; max|sum_s gamma-1| = {gerr:.3e}")
    print(f"[Task2] full xi tensor would need {xi_bytes} bytes = {xi_bytes/1e9:.3f} GB (float64)")
    res["task1"] = {"avg_loglik": ll, "max_gamma_dev": gerr, "xi_bytes": xi_bytes}

    # ---- Part (a) ----
    learner = HMM(N, [0.2] * 5, true_sensor_probs(N))
    h = learner.baum_welch(obs, "T", N_ITERS, true_hmm)
    plot_kl(h, "a", "T"); plot_ll(h, "a")
    print(f"[a] final KL_T = {h['kl_T'][-1]:.3e}, T_prob = {np.round(learner.T_prob, 4)}, loglik monotone: {monotone(h['loglik'])}")
    res["a"] = {"kl_T": h["kl_T"][-1], "T_prob": learner.T_prob, "loglik": h["loglik"], "monotone": monotone(h["loglik"])}

    # ---- Part (b) ----
    learner = HMM(N, [0.2] * 5, true_sensor_probs(N))
    learner.set_B(np.full((n, 16), 1.0 / 16))
    h = learner.baum_welch(obs, "TB", N_ITERS, true_hmm)
    plot_kl(h, "b", "TB"); plot_ll(h, "b")
    print(f"[b] final KL_T = {h['kl_T'][-1]:.3e}, KL_B = {h['kl_B'][-1]:.3e}, T_prob = {np.round(learner.T_prob, 4)}, monotone: {monotone(h['loglik'])}")
    res["b"] = {"kl_T": h["kl_T"][-1], "kl_B": h["kl_B"][-1], "T_prob": learner.T_prob, "loglik": h["loglik"], "monotone": monotone(h["loglik"])}

    # ---- Part (c) ----
    masks = coverage_masks(N)
    learner = HMM(N, [0.2] * 5, [0.5 * m for m in masks])
    h = learner.baum_welch(obs, "TBs", N_ITERS, true_hmm)
    plot_kl(h, "c", "TBs"); plot_ll(h, "c")
    plot_maps(true_sensor_probs(N), learner.B_list, os.path.join(OUT_DIR, "part_c_sensor_maps.png"))
    print(f"[c] final KL_T = {h['kl_T'][-1]:.3e}, KL_B = {h['kl_B'][-1]:.3e}, T_prob = {np.round(learner.T_prob, 4)}, monotone: {monotone(h['loglik'])}")
    res["c"] = {"kl_T": h["kl_T"][-1], "kl_B": h["kl_B"][-1], "T_prob": learner.T_prob, "loglik": h["loglik"], "monotone": monotone(h["loglik"])}

    # parameter counts (Task 6 ii)
    res["param_counts"] = {"a": 4, "b": 4 + n * 15, "c": 4 + int(sum(m.sum() for m in masks))}
    print("[params]", res["param_counts"])
    with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
        json.dump(res, f, indent=2, default=float)


if __name__ == "__main__":
    main()
