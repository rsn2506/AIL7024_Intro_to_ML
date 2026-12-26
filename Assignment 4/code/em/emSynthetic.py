# OVERVIEW:
# This is the helper file that implements an Expectation-Maximization (EM) algorithm for fitting # a  Gaussian Mixture Model (GMM) to high-dimensional data with Missing Completely At
# Random (MCAR) values. It then visualizes the convergence via GIF animations and
# compares the imputed data against model-generated samples using t-SNE.
#
# MATHEMATICAL FRAMEWORK:
# The GMM density is:
#   p(x | θ) = Σ_{k=1}^{K} π_k · N(x | μ_k, Σ_k)
# where:
#   π_k = mixing weight for component k (Σ π_k = 1, π_k ≥ 0)
#   μ_k ∈ ℝ^D = mean vector of component k
#   Σ_k ∈ ℝ^{D×D} = covariance matrix of component k (symmetric, positive-definite)
#   θ = {π_k, μ_k, Σ_k}_{k=1}^K = full parameter set
#
# The EM algorithm iterates:
#   E-step: γ_{ik} = P(z_i = k | x_i, θ) = π_k · N(x_i | μ_k, Σ_k) / Σ_j π_j · N(x_j | μ_j, Σ_j)
#   M-step: π_k = (1/N) Σ_i γ_{ik}
#           μ_k = (1/N_k) Σ_i γ_{ik} · x_i
#           Σ_k = (1/N_k) Σ_i γ_{ik} · (x_i - μ_k)(x_i - μ_k)^T
#
# For MISSING DATA (MCAR):
#   The E-step uses the CONDITIONAL distribution of observed features:
#     x_obs | z_i=k ~ N(μ_k,obs, Σ_k,obs)
#   The M-step imputes missing features via the CONDITIONAL EXPECTATION:
#     E[x_miss | x_obs, z_i=k] = μ_k,miss + Σ_k,miss,obs · Σ_k,obs^{-1} · (x_obs - μ_k,obs)
#   And adds the CONDITIONAL VARIANCE to the covariance update:
#     Var[x_miss | x_obs, z_i=k] = Σ_k,miss - Σ_k,miss,obs · Σ_k,obs^{-1} · Σ_k,obs,miss
#
# ==============================================================================

import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Ellipse
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

np.set_printoptions(precision=3, suppress=True)

# Optional command-line overrides (defaults = the assignment setting). Used for Discussion Questions 2 and 4:
#   python emSynthetic.py --missing_frac 0.5 --no_gif        python emSynthetic.py --mean_scale 0.5 --no_gif
_ap = argparse.ArgumentParser()
_ap.add_argument("--missing_frac", type=float, default=0.15)
_ap.add_argument("--mean_scale", type=float, default=2.0)
_ap.add_argument("--out_dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "outputs", "em"))
_ap.add_argument("--no_gif", action="store_true", help="skip generating the GIFs (fast sweeps)")
_args, _ = _ap.parse_known_args()
OUT_DIR = os.path.abspath(_args.out_dir)
os.makedirs(OUT_DIR, exist_ok=True)

# Seed the global random number generator for reproducibility
rng = np.random.default_rng(42)

# ------------------------------------------------------------------------------
# 1. Data generation
# ------------------------------------------------------------------------------
D = 10              # Feature dimensionality: x_i ∈ ℝ^10
N = 500             # Number of samples: i = 1, ..., 300
K = 3               # Number of Gaussian components: k = 1, ..., K
MISSING_FRAC = _args.missing_frac # 15% of entries are MCAR (Missing Completely At Random)
MEAN_SCALE = _args.mean_scale # ||μ_k|| ≈ 2 → clusters are well-separated in ℝ^D
MEAN_JITTER = 0.5   # Small random offset to avoid degenerate symmetric configurations
VAR_LOW = 0.7       # Minimum eigenvalue of Σ_k (ensures non-degenerate covariance)
VAR_HIGH = 1.6      # Maximum eigenvalue of Σ_k (controls anisotropy)
MAX_ITER = 200      # Hard cap on EM iterations
TOL = 1e-6          # Relative convergence criterion for log-likelihood

# --- Generate true cluster means μ_k ∈ ℝ^D ---
# Step 1: Draw K random vectors from N(0, I_D)
# Step 2: Normalize to unit length: μ_k ← μ_k / ||μ_k||
# Step 3: Scale to desired separation: μ_k ← MEAN_SCALE · μ_k
# Step 4: Add small jitter: μ_k ← μ_k + N(0, MEAN_JITTER²·I_D)
# This ensures clusters are roughly MEAN_SCALE apart but not perfectly symmetric.
true_means = rng.normal(0, 1, size=(K, D))
true_means = true_means / np.linalg.norm(true_means, axis=1, keepdims=True)
true_means *= MEAN_SCALE
true_means += rng.normal(0, MEAN_JITTER, size=(K, D))

# --- Generate true covariance matrices Σ_k ∈ ℝ^{D×D} ---
# Construction: Σ_k = Q · diag(λ_1, ..., λ_D) · Q^T + ε·I
# where:
#   Q ∈ ℝ^{D×D} is a random orthogonal matrix (from QR decomposition of a Gaussian matrix)
#   λ_j ~ Uniform(VAR_LOW, VAR_HIGH) are eigenvalues (variances along principal axes)
#   ε = 1e-4 is a small ridge term ensuring strict positive-definiteness
# This produces anisotropic, rotated ellipsoidal distributions.
true_covariances = np.empty((K, D, D), dtype=float)
for k in range(K):
    A = rng.normal(0, 1, size=(D, D))       # Random Gaussian matrix
    Q, _ = np.linalg.qr(A)                   # Q is orthogonal: Q^T Q = I
    eigvals = rng.uniform(VAR_LOW, VAR_HIGH, size=D)  # Eigenvalues λ_j ∈ [VAR_LOW, VAR_HIGH]
    true_covariances[k] = Q @ np.diag(eigvals) @ Q.T + np.eye(D) * 1e-4

# --- Generate true cluster labels z_i ∈ {0, ..., K-1} ---
# Uniform prior: P(z_i = k) = 1/K for all k
true_labels = rng.choice(K, size=N, p=[1 / K] * K)

# --- Generate data X ∈ ℝ^{N×D} from the true GMM ---
# For each component k, sample from N(μ_k, Σ_k) using Cholesky factorization:
#   Σ_k = L_k · L_k^T  (L_k is lower-triangular)
#   x_i = μ_k + L_k · z,  where z ~ N(0, I_D)
# Equivalently: x_i = μ_k + z^T · L_k^T (row-vector convention)
X = np.empty((N, D), dtype=float)
for k in range(K):
    idx = true_labels == k                    # Indices of samples belonging to cluster k
    L = np.linalg.cholesky(true_covariances[k])  # Σ_k = L · L^T
    Z = rng.normal(0, 1, size=(idx.sum(), D))    # Standard normal draws z ~ N(0, I_D)
    X[idx] = true_means[k] + Z @ L.T             # x_i = μ_k + L·z (transposed for row vectors)

# --- Introduce MCAR (Missing Completely At Random) missingness ---
# mask_obs[i, j] = True  → x_{ij} is OBSERVED
# mask_obs[i, j] = False → x_{ij} is MISSING (set to NaN)
# Each entry is independently missing with probability MISSING_FRAC.
mask_obs = rng.random((N, D)) > MISSING_FRAC

# Safety constraint: ensure at least 2 observed features per sample
# (needed for meaningful conditional imputation: Σ_{obs} must be invertible)
for i in range(N):
    if mask_obs[i].sum() < 2:
        idx = rng.choice(D, size=2, replace=False)
        mask_obs[i, idx] = True

# Create the incomplete dataset: replace missing entries with NaN
X_missing = X.copy()
X_missing[~mask_obs] = np.nan


# ------------------------------------------------------------------------------
# 2. EM-GMM with Missing Data
# ------------------------------------------------------------------------------

def em_gmm_missing_full(
    X,                    # np.ndarray, shape (N, D): incomplete data matrix with NaN for missing
    mask_obs,             # np.ndarray, shape (N, D), bool: True = observed, False = missing
    n_components,         # int: K, number of Gaussian mixture components
    max_iter=200,         # int: maximum EM iterations
    tol=1e-4,             # float: convergence tolerance for relative log-likelihood change
    reg_covar=1e-3,       # float: ridge regularization added to covariance diagonals (prevents singularity)
    random_state=0,       # int: seed for reproducibility of initialization
    record_history=True,  # bool: if True, store per-iteration snapshots for animation
    record_every=1,       # int: record every n-th iteration (1 = every iteration)
    min_weight=1e-4,      # float: minimum allowed mixing weight π_k (prevents component collapse)
):
    """
    Fit a Gaussian Mixture Model to data with MCAR missing values using EM.

    MATHEMATICAL MODEL:
        p(x_i | θ) = Σ_{k=1}^{K} π_k · N(x_i | μ_k, Σ_k)

    E-STEP (with missing data):
        For each sample i and component k, compute the log-responsibility:
            log γ_{ik} = log π_k + log N(x_i^{obs} | μ_k^{obs}, Σ_k^{obs,obs})
        where x_i^{obs} is the sub-vector of observed features.

        The conditional expectation for missing features (used in M-step):
            E[x_i^{miss} | x_i^{obs}, z_i=k] = μ_k^{miss} + Σ_k^{miss,obs} · (Σ_k^{obs,obs})^{-1} · (x_i^{obs} - μ_k^{obs})

    M-STEP (with missing data):
        π_k = (Σ_i γ_{ik}) / N
        μ_k = (Σ_i γ_{ik} · E[x_i | z_i=k]) / N_k
        Σ_k = (Σ_i γ_{ik} · (E[x_i|z_i=k] - μ_k)(E[x_i|z_i=k] - μ_k)^T
              + Σ_i γ_{ik} · Var[x_i^{miss}|x_i^{obs}, z_i=k]) / N_k

    CONVERGENCE CRITERION:
        |ℒ^{(t)} - ℒ^{(t-1)}| < tol · max(1, |ℒ^{(t-1)}|)
        where ℒ = Σ_i log p(x_i^{obs} | θ) is the observed-data log-likelihood.

    RETURNS:
        means       : np.ndarray (K, D) — estimated μ_k
        covariances : np.ndarray (K, D, D) — estimated Σ_k
        weights     : np.ndarray (K,) — estimated π_k
        resp        : np.ndarray (N, K) — final responsibilities γ_{ik}
        loglik      : float — final observed-data log-likelihood
        history     : list of dicts — per-iteration snapshots (if record_history=True)
    """

    record_every = max(1, int(record_every))
    n_samples, n_features = X.shape  # N and D
    rng_em = np.random.default_rng(random_state)  # Local RNG for EM-specific randomness

    # =========================================================================
    # INITIALIZATION
    # =========================================================================
    # Strategy: initialize means by randomly selecting data points, set
    # covariances to identity, and assign uniform weights and random responsibilities.

    # Step 1: Initialize means by randomly selecting K data points (with NaN replaced by 0)
    #   μ_k^{(0)} = x_{i_k} for randomly chosen indices i_k
    init_indices = rng_em.choice(n_samples, size=n_components, replace=False)
    means = np.nan_to_num(X[init_indices], nan=0.0).copy()  # μ_k^{(0)} = selected data points

    # Step 2: Initialize covariances as identity matrices with ridge regularization
    #   Σ_k^{(0)} = I_D + reg_covar·I
    covariances = np.empty((n_components, n_features, n_features), dtype=float)
    for k in range(n_components):
        covariances[k] = np.eye(n_features) + np.eye(n_features) * reg_covar  # Ridge: Σ ← Σ + εI

    # Step 3: Initialize mixing weights uniformly: π_k = 1/K
    weights = np.full(n_components, 1.0 / n_components)

    # Step 4: Initialize responsibilities randomly (soft assignment)
    #   γ_{ik}^{(0)} ~ Uniform(0,1), then normalize: γ_{ik} ← γ_{ik} / Σ_k γ_{ik}
    resp = rng_em.random((n_samples, n_components)) + 1e-12
    resp /= resp.sum(axis=1, keepdims=True)

    # =====================================================================
    # E-STEP: Compute responsibilities and conditional imputations
    # =====================================================================
    def e_step(means, covariances, weights):
        """
        E-STEP: Compute posterior responsibilities and conditional expectations.

        For each sample i and component k:
          1. Compute log-likelihood of OBSERVED features under N(μ_k, Σ_k):
             log N(x_i^{obs} | μ_k^{obs}, Σ_k^{obs,obs})
             = -½ [ n_obs·log(2π) + log|Σ_k^{obs,obs}| + (x_i^{obs} - μ_k^{obs})^T (Σ_k^{obs,obs})^{-1} (x_i^{obs} - μ_k^{obs}) ]

          2. Compute log-responsibility:
             log γ_{ik} = log π_k + log N(x_i^{obs} | μ_k^{obs}, Σ_k^{obs,obs})

          3. Normalize to get γ_{ik} = exp(log γ_{ik}) / Σ_j exp(log γ_{ij})
             (using log-sum-exp trick for numerical stability)

          4. Compute conditional expectation for missing features:
             E[x_i^{miss} | x_i^{obs}, z_i=k] = μ_k^{miss} + Σ_k^{miss,obs} · (Σ_k^{obs,obs})^{-1} · (x_i^{obs} - μ_k^{obs})

        RETURNS:
            resp_new   : np.ndarray (N, K) — normalized responsibilities γ_{ik}
            loglik     : float — total observed-data log-likelihood Σ_i log p(x_i^{obs}|θ)
            X_cond_all : np.ndarray (K, N, D) — conditional expectations E[x_i|z_i=k]
                         (observed features = actual values; missing features = conditional mean)
        """
        log_resp = np.empty((n_samples, n_components), dtype=float)
        X_cond_all = np.zeros((n_components, n_samples, n_features))

        log_w = np.log(weights)
        for i in range(n_samples):
            obs = mask_obs[i]
            mis = ~obs
            n_obs = int(obs.sum())
            x_obs = X[i, obs]
            for k in range(n_components):
                mu_k, Sig_k = means[k], covariances[k]
                S_oo = Sig_k[np.ix_(obs, obs)]
                diff = x_obs - mu_k[obs]
                L = np.linalg.cholesky(S_oo)                       # S_oo = L L^T
                v = np.linalg.solve(L, diff)                       # v^T v = diff^T S_oo^{-1} diff
                log_det = 2.0 * np.log(np.diag(L)).sum()
                log_resp[i, k] = log_w[k] - 0.5 * (n_obs * np.log(2 * np.pi) + log_det + v @ v)
                x_full = X[i].copy()                               # observed entries stay as they are
                if mis.any():
                    S_mo = Sig_k[np.ix_(mis, obs)]
                    x_full[mis] = mu_k[mis] + S_mo @ np.linalg.solve(S_oo, diff)   # E[x_mis | x_obs, z=k]
                X_cond_all[k, i] = x_full

        m = log_resp.max(axis=1, keepdims=True)                    # log-sum-exp
        lse = m[:, 0] + np.log(np.exp(log_resp - m).sum(axis=1))
        loglik = float(lse.sum())
        resp_new = np.exp(log_resp - lse[:, None])
        resp_new /= resp_new.sum(axis=1, keepdims=True)

        return resp_new, loglik, X_cond_all

    # =====================================================================
    # M-STEP: Update parameters given responsibilities and imputations
    # =====================================================================
    def m_step(resp, X_cond_all, means, covariances, weights, mask_obs):
        """
        M-STEP: Maximize expected complete-data log-likelihood.

        Updates:
          π_k = (Σ_i γ_{ik}) / N
          μ_k = (Σ_i γ_{ik} · E[x_i|z_i=k]) / N_k
          Σ_k = (1/N_k) [ Σ_i γ_{ik}·(E[x_i|z_i=k]-μ_k)(E[x_i|z_i=k]-μ_k)^T
                         + Σ_i γ_{ik}·Var[x_i^{miss}|x_i^{obs},z_i=k] ]

        The second term in Σ_k accounts for the UNCERTAINTY in imputed values:
          Var[x^{miss}|x^{obs}, z=k] = Σ_k^{miss,miss} - Σ_k^{miss,obs}·(Σ_k^{obs,obs})^{-1}·Σ_k^{obs,miss}
        """

        # --- Update mixing weights: π_k = N_k / N ---
        Nk = resp.sum(axis=0)  # N_k = Σ_i γ_{ik} (effective count for component k)
        empty = Nk < 1e-8      # Guard against empty components
        if empty.any():
            Nk = Nk.copy()
            Nk[empty] = 1e-8   # Floor to prevent division by zero
        new_w = np.maximum(Nk / Nk.sum(), min_weight)  # Enforce π_k ≥ min_weight
        new_w /= new_w.sum()   # Renormalize: Σ π_k = 1
        weights[:] = new_w

        # --- Update means and covariances for each component ---
        for k in range(n_components):

            r = resp[:, k]
            Xk = X_cond_all[k]                                      # E[x_i | x_i^obs, z_i = k]
            mu_new = (r[:, None] * Xk).sum(axis=0) / Nk[k]
            diff = Xk - mu_new
            S_new = (diff * r[:, None]).T @ diff                    # sum_i gamma_ik (xhat - mu)(xhat - mu)^T

            # + sum_i gamma_ik Var[x_miss | x_obs, z=k]  (uses the OLD Sigma_k, the one the E-step used)
            Sig_old = covariances[k]
            for i in range(n_samples):
                mis = ~mask_obs[i]
                if not mis.any():
                    continue
                obs = mask_obs[i]
                S_oo = Sig_old[np.ix_(obs, obs)]
                S_mo = Sig_old[np.ix_(mis, obs)]
                S_mm = Sig_old[np.ix_(mis, mis)]
                C = S_mm - S_mo @ np.linalg.solve(S_oo, S_mo.T)
                S_new[np.ix_(mis, mis)] += r[i] * C

            means[k] = mu_new
            covariances[k] = S_new / Nk[k] + reg_covar * np.eye(n_features)

            # Enforce symmetry: Σ ← ½(Σ + Σ^T)
            covariances[k] = 0.5 * (covariances[k] + covariances[k].T)

    # =====================================================================
    # HISTORY RECORDING (for animation). Make sure to append these variables to history
    # =====================================================================
    history = []

    def append_history(it, loglik, resp, means, covariances, weights):
        """Store a snapshot of all EM parameters at iteration `it`."""
        history.append({
            "iteration": it,
            "loglik": float(loglik),
            "resp": resp.copy(),
            "means": means.copy(),
            "covariances": covariances.copy(),
            "weights": weights.copy(),
        })

    # =====================================================================
    # MAIN EM LOOP
    # =====================================================================
    prev_loglik = -np.inf
    converged = False

    for it in range(max_iter):
        # E-STEP: compute responsibilities and conditional imputations
        resp, loglik, X_imp = e_step(means, covariances, weights)

        # Record history if requested
        recorded = False
        if record_history and (it % record_every == 0):
            append_history(it, loglik, resp, means, covariances, weights)
            recorded = True

        # CONVERGENCE CHECK:
        #   |ℒ^{(t)} - ℒ^{(t-1)}| < tol · max(1, |ℒ^{(t-1)}|)
        # This is a relative criterion that handles both small and large log-likelihoods.
        if it > 0 and abs(loglik - prev_loglik) < tol * max(1.0, abs(prev_loglik)):
            if record_history and not recorded:
                append_history(it, loglik, resp, means, covariances, weights)
            converged = True
            break

        prev_loglik = loglik

        # M-STEP: update π_k, μ_k, Σ_k
        m_step(resp, X_imp, means, covariances, weights, mask_obs)

    # If max_iter reached without convergence, do one final E-step for reporting
    if not converged:
        resp, loglik, _ = e_step(means, covariances, weights)
        if record_history:
            append_history(max_iter, loglik, resp, means, covariances, weights)

    return means, covariances, weights, resp, loglik, history


# ------------------------------------------------------------------------------
# 3. Run EM (multiple restarts)
# ------------------------------------------------------------------------------
# EM is sensitive to initialization. We run 5 independent restarts with different
# random seeds and keep the solution with the highest log-likelihood.
# This is a standard strategy to escape poor local optima.

best_result = None
best_loglik = -np.inf

for restart in range(5):
    result = em_gmm_missing_full(
        X_missing, mask_obs, n_components=K,
        max_iter=MAX_ITER, tol=TOL, reg_covar=1e-3,
        random_state=restart, record_history=False, record_every=1, min_weight=1e-4,
    )
    if result[4] > best_loglik:  # result[4] = loglik
        best_loglik = result[4]
        best_result = result

# Unpack best solution:
#   means_hat:       estimated μ_k ∈ ℝ^{K×D}
#   covariances_hat: estimated Σ_k ∈ ℝ^{K×D×D}
#   weights_hat:     estimated π_k ∈ ℝ^K
#   resp:            final responsibilities γ_{ik} ∈ ℝ^{N×K}
#   loglik:          final log-likelihood ℒ
means_hat, covariances_hat, weights_hat, resp, loglik, _ = best_result

# Hard assignment: ẑ_i = argmax_k γ_{ik}
labels_hat = resp.argmax(axis=1)

print("EM log-likelihood:", loglik)
# Adjusted Rand Index (ARI): measures agreement between true and predicted labels
# ARI ∈ [-1, 1], where 1 = perfect match, 0 = random, -1 = anti-correlated
print("Adjusted Rand index:", adjusted_rand_score(true_labels, labels_hat))
print("Cluster weights:", weights_hat)

if _args.no_gif:          # fast mode for the sweeps in Discussion Questions 2 and 4: ARI only, no animation
    raise SystemExit(0)


# ------------------------------------------------------------------------------
# 4. Helper functions
# ------------------------------------------------------------------------------
def impute_with_resp(X_missing, mask_obs, resp, means, covariances):
    """
    Impute missing values using the proper conditional expectation 
    under a GMM, utilizing both means and covariance matrices.
    """
    N, D = X_missing.shape
    K = resp.shape[1]
    X_imp = X_missing.copy()
    
    for i in range(N):
        obs_idx = mask_obs[i]      # Boolean mask for observed elements in row i
        mis_idx = ~mask_obs[i]     # Boolean mask for missing elements in row i
        
        # If nothing is missing, no imputation is needed for this row
        if not np.any(mis_idx):
            continue
            
        # If everything is missing, it falls back to the posterior-weighted mean
        if not np.any(obs_idx):
            X_imp[i, mis_idx] = np.sum(resp[i, :, None] * means, axis=0)[mis_idx]
            continue
            
        # Compute E[x_mis | x_obs] for row i
        x_i_obs = X_missing[i, obs_idx]
        cond_exp_i = np.zeros(D)
        
        for k in range(K):
            mu_k = means[k]
            sigma_k = covariances[k]
            
            mu_obs = mu_k[obs_idx]
            mu_mis = mu_k[mis_idx]
            
            sigma_obs_obs = sigma_k[np.ix_(obs_idx, obs_idx)]
            sigma_mis_obs = sigma_k[np.ix_(mis_idx, obs_idx)]
            
            # Linear regression adjustment based on covariance matrix
            # Resolves: sigma_mis_obs @ inv(sigma_obs_obs) @ (x_i_obs - mu_obs)
            adjustment = sigma_mis_obs @ np.linalg.solve(sigma_obs_obs, x_i_obs - mu_obs)
            
            # Expected value for component k
            E_k_mis = mu_mis + adjustment
            
            # Accumulate weighted by responsibility gamma_{ik}
            cond_exp_i[mis_idx] += resp[i, k] * E_k_mis
            
        # Impute the missing values for this row
        X_imp[i, mis_idx] = cond_exp_i[mis_idx]
        
    return X_imp



def covariance_ellipse_2d(cov, mean, pca_model, n_sigma=1.0):
    """
    Project a D-dimensional covariance ellipse onto the 2D PCA plane.

    MATHEMATICS:
        Given PCA projection matrix V ∈ ℝ^{2×D} (rows = top-2 principal components):
            Σ_2D = V · Σ · V^T  ∈ ℝ^{2×2}
        Eigendecompose Σ_2D = U · diag(λ_1, λ_2) · U^T:
            Semi-axis lengths: a = n_sigma · √λ_1, b = n_sigma · √λ_2
            Rotation angle: θ = atan2(U_{2,2}, U_{2,1}) (in degrees)
        Center: y_center = V · μ (projected mean)

    The ellipse represents the 1σ confidence region: {x : (x-μ)^T Σ^{-1} (x-μ) ≤ 1}

    PARAMETERS:
        cov       : np.ndarray (D, D) — full covariance matrix
        mean      : np.ndarray (D,) — mean vector
        pca_model : sklearn PCA object (fitted, n_components=2)
        n_sigma   : float — number of standard deviations for ellipse size

    RETURNS:
        center : np.ndarray (2,) — 2D center of ellipse
        width  : float — semi-axis along major direction
        height : float — semi-axis along minor direction
        angle  : float — rotation angle in degrees
    """
    V = pca_model.components_  # Shape (2, D): top-2 principal directions
    Sigma_2d = V @ cov @ V.T   # Projected 2×2 covariance: Σ_2D = V·Σ·V^T
    eigvals, eigvecs = np.linalg.eigh(Sigma_2d)  # Eigendecomposition
    eigvals = np.maximum(eigvals, 1e-10)         # Floor for numerical safety

    # Semi-axis lengths: a = n_sigma · √λ (eigenvalues sorted ascending by eigh)
    width = n_sigma * np.sqrt(eigvals[1])   # Major axis (larger eigenvalue)
    height = n_sigma * np.sqrt(eigvals[0])  # Minor axis (smaller eigenvalue)

    # Rotation angle of major axis (eigenvector corresponding to eigvals[1])
    angle = np.degrees(np.arctan2(eigvecs[1, 1], eigvecs[1, 0]))

    # Project mean to 2D PCA space
    center = pca_model.transform(mean.reshape(1, -1))[0]

    return center, width, height, angle


# ------------------------------------------------------------------------------
# 5. Re-run EM with history for animation
# ------------------------------------------------------------------------------
# Re-run with record_history=True to capture every iteration for the GIF.
# We use random_state=0 (same as first restart) for consistency.
result_with_history = em_gmm_missing_full(
    X_missing, mask_obs, n_components=K,
    max_iter=MAX_ITER, tol=TOL, reg_covar=1e-3,
    random_state=0, record_history=True, record_every=1, min_weight=1e-4,
)
_, _, _, _, _, history = result_with_history

print(f"Recorded {len(history)} iterations for animation.")
print(f"Converged at iteration: {history[-1]['iteration']}")
print(f"Final log-likelihood: {history[-1]['loglik']:.4f}")

# --- PCA Projection for 2D visualization ---
# PCA finds orthogonal directions of maximum variance:
#   X_centered = X - mean(X)
#   Cov = X_centered^T · X_centered / (N-1)
#   Cov = V · diag(λ) · V^T  (eigendecomposition)
#   Y = X · V_2  (project onto top-2 eigenvectors)
# Explained variance ratio: λ_j / Σ_j λ_j
X_final_imputed = impute_with_resp(X_missing, mask_obs, resp, means_hat, covariances_hat)
pca = PCA(n_components=2, random_state=0)
Y_final = pca.fit_transform(X_final_imputed)  # (N, 2)
Y_means_final = pca.transform(means_hat)      # (K, 2)
print(f"PCA explained variance ratio: {pca.explained_variance_ratio_}")


# ------------------------------------------------------------------------------
# 6. GIF Animation: EM Iteration Progress (Single Panel)
# ------------------------------------------------------------------------------

def create_em_animation(history, X_missing, mask_obs, pca_model,
                        save_path="em_gmm_progress.gif",
                        fps=4, figsize=(14, 7)):
    """
    Create a single-panel GIF showing EM convergence over iterations.

    Each frame displays:
      - Data points (imputed via posterior-weighted means) projected to 2D PCA
      - Cluster means as black stars
      - 1σ covariance ellipses for each component
      - Color intensity reflects assignment confidence: max_k γ_{ik}
      - Title shows iteration number, log-likelihood, and max confidence

    PARAMETERS:
        history   : list of dicts — per-iteration EM snapshots
        X_missing : np.ndarray (N, D) — incomplete data
        mask_obs  : np.ndarray (N, D) bool — observation mask
        pca_model : fitted PCA (n_components=2) — for 2D projection
        save_path : str — output GIF filename
        fps       : int — frames per second
        figsize   : tuple — figure dimensions (width, height) in inches

    RETURNS:
        anim : matplotlib FuncAnimation object
    """
    n_frames = len(history)
    n_components = history[0]["means"].shape[0]

    # Pre-compute all frames (imputation + PCA projection + labels + confidence)
    Y_frames = []
    labels_frames = []
    conf_frames = []
    for snap in history:
        # Impute using current responsibilities and means
        X_imp = impute_with_resp(X_missing, mask_obs, snap["resp"], snap["means"], snap["covariances"])
        Y_frames.append(pca_model.transform(X_imp))       # (N, 2)
        labels_frames.append(snap["resp"].argmax(axis=1))  # Hard assignment
        conf_frames.append(snap["resp"].max(axis=1))       # max_k γ_{ik} ∈ [1/K, 1]

    fig, ax = plt.subplots(1, 1, figsize=figsize)
    cmap = plt.cm.tab10
    gray = np.array([0.7, 0.7, 0.7])

    # Initialize scatter (will be updated each frame)
    sc = ax.scatter(Y_frames[0][:, 0], Y_frames[0][:, 1],
                    s=40, edgecolors="black", linewidths=0.4, alpha=0.8)
    mean_sc = ax.scatter([], [], marker="*", s=500, c="black",
                         edgecolors="white", linewidths=2.5, zorder=5)

    # Initialize covariance ellipses (one per component)
    ellipses = []
    for k in range(n_components):
        e = Ellipse((0, 0), width=1, height=1, angle=0,
                    fill=False, linewidth=2, linestyle="--",
                    color=cmap(k / 10.0))
        ax.add_patch(e)
        ellipses.append(e)

    title_text = ax.set_title("", fontsize=14)

    # Set axis limits from all frames (prevents jumpy rescaling)
    all_Y = np.vstack(Y_frames)
    x_min, x_max = all_Y[:, 0].min() - 1, all_Y[:, 0].max() + 1
    y_min, y_max = all_Y[:, 1].min() - 1, all_Y[:, 1].max() + 1
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel(f"PC1 ({pca_model.explained_variance_ratio_[0]*100:.1f}% var)", fontsize=12)
    ax.set_ylabel(f"PC2 ({pca_model.explained_variance_ratio_[1]*100:.1f}% var)", fontsize=12)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)

    legend_handles = [
        plt.Line2D([0], [0], marker="*", color="black", linestyle="",
                   markersize=18, label="Cluster means"),
        plt.Line2D([0], [0], marker="o", color="gray", linestyle="",
                   markersize=8, label="Data points"),
        plt.Line2D([0], [0], linestyle="--", color="gray",
                   linewidth=2, label="1σ covariance ellipse"),
    ]
    ax.legend(handles=legend_handles, loc="upper right", fontsize=11)

    def update(frame_idx):
        """Update all plot elements for frame `frame_idx`."""
        snap = history[frame_idx]
        Y = Y_frames[frame_idx]
        labels = labels_frames[frame_idx]
        conf = conf_frames[frame_idx]

        # --- Color data points by confidence ---
        # conf_norm = (max_k γ_{ik} - 1/K) / (1 - 1/K) ∈ [0, 1]
        # 0 = uniform (uncertain), 1 = fully assigned (certain)
        base_rgb = np.array([cmap(l % 10 / 10.0)[:3] for l in labels])
        conf_norm = (conf - 1.0 / n_components) / (1.0 - 1.0 / n_components)
        conf_norm = np.clip(conf_norm, 0, 1)
        fc = base_rgb * conf_norm[:, None] + gray[None, :] * (1 - conf_norm[:, None])
        alphas = 0.3 + 0.7 * conf_norm
        fc_rgba = np.column_stack([fc, alphas])
        sc.set_offsets(Y)
        sc.set_facecolors(fc_rgba)

        # --- Update mean markers ---
        Y_means = pca_model.transform(snap["means"])
        mean_sc.set_offsets(Y_means)

        # --- Update covariance ellipses ---
        for k in range(n_components):
            center, width, height, angle = covariance_ellipse_2d(
                snap["covariances"][k], snap["means"][k], pca_model, n_sigma=1.0
            )
            ellipses[k].set_center(center)
            ellipses[k].set_width(2 * width)   # Ellipse width = 2 × semi-axis
            ellipses[k].set_height(2 * height) # Ellipse height = 2 × semi-axis
            ellipses[k].set_angle(angle)

        # --- Update title ---
        it = snap["iteration"]
        ll = snap["loglik"]
        title_text.set_text(
            f"EM-GMM with Missing Data — Iteration {it} | "
            f"logℒ = {ll:.4f} | max(γ) = {conf.max():.3f}"
        )
        return sc, mean_sc, *ellipses, title_text

    # Create animation: calls update(frame_idx) for each frame
    anim = animation.FuncAnimation(
        fig, update, frames=n_frames,
        interval=1000 // fps,  # milliseconds between frames
        blit=False,            # Full redraw (safer with patches)
    )

    # Save GIF using Pillow (no external ffmpeg dependency)
    try:
        writer = animation.PillowWriter(fps=fps, metadata=dict(loop=0))
        anim.save(save_path, writer=writer)
    except Exception as e:
        print(f"PillowWriter failed ({e}), trying FFMpegWriter...")
        writer = animation.FFMpegWriter(fps=fps)
        anim.save(save_path.replace(".gif", ".mp4"), writer=writer)

    plt.close(fig)  # Free memory
    print(f"GIF saved to: {save_path}")
    print(f"  Frames: {n_frames}, FPS: {fps}, Duration: {n_frames/fps:.1f}s")
    return anim


# ------------------------------------------------------------------------------
# 7. GIF Animation: Dual Panel (Imputed vs. Model Samples)
# ------------------------------------------------------------------------------

def create_em_animation_dual(history, X_missing, mask_obs, pca_model,
                             save_path="em_gmm_dual_progress.gif",
                             fps=4, figsize=(22, 8)):
    """
    Create a dual-panel GIF comparing:
      LEFT:  EM-imputed data (posterior-weighted imputation)
      RIGHT: Synthetic samples drawn from the fitted GMM parameters

    This comparison validates that the fitted model reproduces the data structure.
    If the right panel converges to match the left, the model is well-calibrated.

    PARAMETERS:
        history   : list of dicts — per-iteration EM snapshots
        X_missing : np.ndarray (N, D) — incomplete data
        mask_obs  : np.ndarray (N, D) bool — observation mask
        pca_model : fitted PCA (n_components=2)
        save_path : str — output GIF filename
        fps       : int — frames per second
        figsize   : tuple — figure dimensions

    RETURNS:
        anim_dual : matplotlib FuncAnimation object
    """
    n_frames = len(history)
    n_samples = X_missing.shape[0]
    n_components = history[0]["means"].shape[0]
    n_per_cluster = n_samples // n_components  # Equal samples per cluster for comparison

    # --- Pre-compute LEFT panel (imputed data) ---
    Y_left_frames = []
    labels_left_frames = []
    conf_left_frames = []
    for snap in history:
        X_imp = impute_with_resp(X_missing, mask_obs, snap["resp"], snap["means"], snap["covariances"])
        Y_left_frames.append(pca_model.transform(X_imp))
        labels_left_frames.append(snap["resp"].argmax(axis=1))
        conf_left_frames.append(snap["resp"].max(axis=1))

    # --- Pre-compute RIGHT panel (model samples) ---
    # At each iteration, draw fresh samples from N(μ_k, Σ_k) using eigendecomposition:
    #   x = μ_k + V · diag(√λ) · z,  z ~ N(0, I_D)
    Y_right_frames = []
    labels_right_frames = []
    rng_anim = np.random.default_rng(123)  # Fixed seed for reproducible animation
    for snap in history:
        samples_list = []
        labels_list = []
        for k in range(n_components):
            S = 0.5 * (snap["covariances"][k] + snap["covariances"][k].T)
            ev, evec = np.linalg.eigh(S)
            ev = np.maximum(ev, 1e-4)
            Z = rng_anim.normal(0, 1, size=(n_per_cluster, S.shape[0]))
            samples_list.append(snap["means"][k] + Z @ (evec * np.sqrt(ev)))
            labels_list.append(np.full(n_per_cluster, k))
        X_samples = np.vstack(samples_list)
        Y_right_frames.append(pca_model.transform(X_samples))
        labels_right_frames.append(np.concatenate(labels_list))

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=figsize)
    cmap = plt.cm.tab10
    gray = np.array([0.7, 0.7, 0.7])

    # Shared axis limits across both panels
    all_Y_left = np.vstack(Y_left_frames)
    all_Y_right = np.vstack(Y_right_frames)
    all_Y = np.vstack([all_Y_left, all_Y_right])
    x_min, x_max = all_Y[:, 0].min() - 1, all_Y[:, 0].max() + 1
    y_min, y_max = all_Y[:, 1].min() - 1, all_Y[:, 1].max() + 1

    # --- LEFT panel setup ---
    sc_left = ax_left.scatter(Y_left_frames[0][:, 0], Y_left_frames[0][:, 1],
                              s=35, edgecolors="black", linewidths=0.3, alpha=0.8)
    mean_left = ax_left.scatter([], [], marker="*", s=400, c="black",
                                edgecolors="white", linewidths=2, zorder=5)
    ellipses_left = []
    for k in range(n_components):
        e = Ellipse((0, 0), 1, 1, angle=0, fill=False, linewidth=1.8,
                    linestyle="--", color=cmap(k / 10.0))
        ax_left.add_patch(e)
        ellipses_left.append(e)
    ax_left.set_xlim(x_min, x_max)
    ax_left.set_ylim(y_min, y_max)
    ax_left.set_aspect("equal")
    ax_left.set_title("EM-Imputed Data", fontsize=14)
    ax_left.set_xlabel(f"PC1 ({pca_model.explained_variance_ratio_[0]*100:.1f}%)")
    ax_left.set_ylabel(f"PC2 ({pca_model.explained_variance_ratio_[1]*100:.1f}%)")
    ax_left.grid(True, alpha=0.3)

    # --- RIGHT panel setup ---
    sc_right = ax_right.scatter(Y_right_frames[0][:, 0], Y_right_frames[0][:, 1],
                                s=35, edgecolors="black", linewidths=0.3, alpha=0.8)
    mean_right = ax_right.scatter([], [], marker="*", s=400, c="black",
                                  edgecolors="white", linewidths=2, zorder=5)
    ellipses_right = []
    for k in range(n_components):
        e = Ellipse((0, 0), 1, 1, angle=0, fill=False, linewidth=1.8,
                    linestyle="--", color=cmap(k / 10.0))
        ax_right.add_patch(e)
        ellipses_right.append(e)
    ax_right.set_xlim(x_min, x_max)
    ax_right.set_ylim(y_min, y_max)
    ax_right.set_aspect("equal")
    ax_right.set_title("Samples from Fitted Model", fontsize=14)
    ax_right.set_xlabel(f"PC1 ({pca_model.explained_variance_ratio_[0]*100:.1f}%)")
    ax_right.set_ylabel(f"PC2 ({pca_model.explained_variance_ratio_[1]*100:.1f}%)")
    ax_right.grid(True, alpha=0.3)

    fig_title = fig.suptitle("", fontsize=15, y=0.97)

    def update_dual(frame_idx):
        """Update both panels for frame `frame_idx`."""
        snap = history[frame_idx]

        # --- LEFT panel update ---
        Y_l = Y_left_frames[frame_idx]
        labels_l = labels_left_frames[frame_idx]
        conf_l = conf_left_frames[frame_idx]
        base_rgb_l = np.array([cmap(l % 10 / 10.0)[:3] for l in labels_l])
        # Normalize confidence: [1/K, 1] → [0, 1]
        conf_norm_l = np.clip((conf_l - 1.0/n_components) / (1.0 - 1.0/n_components), 0, 1)
        fc_l = base_rgb_l * conf_norm_l[:, None] + gray[None, :] * (1 - conf_norm_l[:, None])
        alphas_l = 0.3 + 0.7 * conf_norm_l
        sc_left.set_offsets(Y_l)
        sc_left.set_facecolors(np.column_stack([fc_l, alphas_l]))
        Y_means = pca_model.transform(snap["means"])
        mean_left.set_offsets(Y_means)
        for k in range(n_components):
            c, w, h, a = covariance_ellipse_2d(snap["covariances"][k], snap["means"][k], pca_model)
            ellipses_left[k].set_center(c)
            ellipses_left[k].set_width(2 * w)
            ellipses_left[k].set_height(2 * h)
            ellipses_left[k].set_angle(a)

        # --- RIGHT panel update ---
        Y_r = Y_right_frames[frame_idx]
        labels_r = labels_right_frames[frame_idx]
        base_rgb_r = np.array([cmap(l % 10 / 10.0)[:3] for l in labels_r])
        sc_right.set_offsets(Y_r)
        sc_right.set_facecolors(np.column_stack([base_rgb_r, np.full(len(labels_r), 0.7)]))
        mean_right.set_offsets(Y_means)  # Same means for both panels
        for k in range(n_components):
            c, w, h, a = covariance_ellipse_2d(snap["covariances"][k], snap["means"][k], pca_model)
            ellipses_right[k].set_center(c)
            ellipses_right[k].set_width(2 * w)
            ellipses_right[k].set_height(2 * h)
            ellipses_right[k].set_angle(a)

        # --- Update suptitle ---
        fig_title.set_text(
            f"EM-GMM Convergence — Iteration {snap['iteration']} | "
            f"logℒ = {snap['loglik']:.4f}"
        )
        return (sc_left, mean_left, *ellipses_left,
                sc_right, mean_right, *ellipses_right, fig_title)

    anim_dual = animation.FuncAnimation(
        fig, update_dual, frames=n_frames,
        interval=1000 // fps, blit=False,
    )

    try:
        writer = animation.PillowWriter(fps=fps, metadata=dict(loop=0))
        anim_dual.save(save_path, writer=writer)
    except Exception as e:
        print(f"PillowWriter failed ({e}), trying FFMpegWriter...")
        writer = animation.FFMpegWriter(fps=fps)
        anim_dual.save(save_path.replace(".gif", ".mp4"), writer=writer)

    plt.close(fig)
    print(f"Dual GIF saved to: {save_path}")
    print(f"  Frames: {n_frames}, FPS: {fps}, Duration: {n_frames/fps:.1f}s")
    return anim_dual


# ------------------------------------------------------------------------------
# 8. Generate the GIFs
# ------------------------------------------------------------------------------
print("\n=== Generating single-panel GIF ===")
anim = create_em_animation(
    history, X_missing, mask_obs,
    pca_model=pca, save_path=os.path.join(OUT_DIR, "em_gmm_progress.gif"),
    fps=5, figsize=(14, 7),
)

print("\n=== Generating dual-panel GIF ===")
anim_dual = create_em_animation_dual(
    history, X_missing, mask_obs,
    pca_model=pca, save_path=os.path.join(OUT_DIR, "em_gmm_dual_progress.gif"),
    fps=5, figsize=(22, 8),
)

