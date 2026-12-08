"""
NLS.py  --  Largest Lyapunov Exponent (LLE) estimator via a single-hidden-layer
neural network fitted with Levenberg-Marquardt (Non-Linear Least Squares).

PRINCIPLE
    1. From a discrete scalar time series x_1..x_T, learn the chaotic map f with
       the neural network (q hidden neurons, m delays of lag L):
           x_hat_t = alpha_0 + sum_{j=1..q} alpha_j * Psi( beta_{0,j} + sum_{i=1..m} beta_{i,j} x_{t-iL} )
       where alpha_0 is the network threshold, A = {alpha_j} the inter-layer
       connections, B = {beta_{i,j}} the connection weights (beta_{0,j} the
       hidden biases) and Psi the activation (tanh by default; logistic available).
       The parameters theta = (m, L, q, A, B) are found by non-linear least
       squares (NLS): minimise the sum of squared errors
           S(theta) = sum_{t=mL+1..T} r_t(theta)^2,   r_t(theta) = x_t - x_hat_t
       with Levenberg-Marquardt and an analytic Jacobian.
    2. Differentiate the network analytically, chain the companion-matrix
       Jacobians along the orbit with QR re-orthogonalisation (Oseledets /
       Eckmann-Ruelle) and average the log growth rates -> lambda per map step.
    3. Convert to a per-physical-time-unit exponent so that signals with
       different sampling intervals are comparable:
           lambda_phy = lambda_step / (L * dt * d) = lambda_step / (L * tau)
       with dt the raw sampling interval, d the decimation factor and
       tau = dt * d the effective sampling interval.

SELECTION OF THE CONFIGURATION (L, m, q)
    The estimate of lambda relies on the derivatives of f, so a network that
    merely reproduces the signal is not enough.  Each (L, m, q) is therefore
    filtered by three successive screenings, then ranked:

    Screening 1 -- out-of-sample reconstruction quality (70/30 cross validation)
        The series is split chronologically (default 70 % train / 30 % validation),
        counted on the TARGET samples x_n.  The network is fitted on the training
        targets only; the validation targets are never seen by the optimiser.
        All configurations share exactly the same validation targets, which makes
        their BIC values comparable.  Two criteria on the validation segment:
            NMSE = ||x - y||^2 / ||x||^2
            BIC  = N_val * ln(NMSE_val) + p * ln(N_val),   p = q * (m + 2) + 1
        A configuration is kept if NMSE_val <= --nmse-rel * min(NMSE_val) AND
        BIC <= (best BIC among the configurations passing the NMSE test) + --bic-delta.
        Default --bic-delta is inf: BIC then does not filter.  --no-bic-screen
        explicitly deactivates the BIC part of the screening (NMSE is kept).  A finite
        value (e.g. 10, the usual "very strong evidence" gap) turns it into a
        filter; beware that on low-noise data ln(NMSE) differences are multiplied
        by N_val, so a small gap keeps only one or two configurations and leaves
        nothing to test the stability on.  BIC also penalises strongly chaotic
        dynamics (it can reject good fits of the first IMFs).

    Screening 2 -- Local Derivative Consistency (DLC)
        For validation states y_t and neighbours y_s (0 < ||y_s - y_t|| <= eps,
        with a Theiler window to discard temporally adjacent points):
            D_obs(t,s) = (x_{s+1} - x_{t+1}) / ||y_s - y_t||          (secant slope)
            D_nn(t,s)  = grad f(y_t) . (y_s - y_t) / ||y_s - y_t||    (network)
        (x_{t+1} denotes the map output of state t, i.e. the target of row t.)
        DLC(eps) = sqrt( sum (D_obs - D_nn)^2 / sum D_obs^2 ) is evaluated for
        several neighbourhood sizes eps (fractions of the attractor size, because
        very small scales are dominated by measurement noise and large scales by
        curvature).  The score is the BEST (minimum) value over scales, i.e. the
        derivatives must agree with the data at the best-resolved scale; kept if
        <= --dlc-max.

    Stability criterion
        Among the survivors, lambda_phy must not change much when L, m or q move
        by one grid step: median over neighbours |lambda_nb - lambda| /
        max(|lambda|, floor) <= --stab-tol.  Configurations with no surviving
        neighbour are rejected unless they have no neighbour in the grid at all
        (e.g. a single fixed (L, m, q), where stability cannot be tested).

    Final choice (--final-choice): among the stable configurations,
        simplest (default): the most parsimonious working configuration, i.e. the
            fewest parameters p = q(m+2)+1, ties broken by smaller m, then q,
            then L, then lower BIC (the literature recommends the simplest model
            that works rather than the BIC optimum);
        bic: the lowest validation BIC;
        stability: the lowest stab_rel (most stable lambda), then the lowest
            restart spread, the lowest DLC, and finally the fewest parameters.
            Non-finite ranking metrics are treated as worse than finite values.
    If no configuration passes everything, the script falls
    back (with a WARNING in the log and a "fallback" flag in the JSON) to the
    best BIC among the survivors of the previous stage, unless --no-fallback.

RANDOM INITIALISATION (one independent start = one call to _rf_init)
    Levenberg-Marquardt is a local optimiser, so the starting point matters.
    For every (L, m, q, start) a dedicated generator
        numpy.random.default_rng(SeedSequence([seed, L, m, q, start]))
    is built: results are therefore reproducible and independent of the
    number of workers or of the scheduling order.  A start is built as a
    "random-features" initialisation:
      1. draw --rf-cand candidate hidden layers.  For each neuron j:
           - direction u_j uniform on the unit sphere (normalised Gaussian),
           - gain g_j log-uniform in [0.3, 3]  ->  (beta_{1,j}..beta_{m,j}) = g_j * u_j,
           - bias beta_{0,j} = -sum_i beta_{i,j} x_ref,i + N(0, 0.1^2), x_ref a
             random TRAINING state, so that the transition region of the neuron
             crosses the data cloud (neurons are not saturated and not wasted);
      2. (alpha_0, A) enter linearly, so they are solved exactly (ridge-regularised
         least squares) for each candidate;
      3. the candidate with the smallest training S is kept as theta_0.
    theta layout: [alpha_0, alpha_1..q, beta_{0,1..q}, beta_{i,j} (row j, col i)]
    -> p = 1 + q*(m+2) parameters.

SEARCH STRATEGY
    --search screen (default): every start is first optimised with a short LM
        budget (--screen-nfev); only the --topk best starts of each (L, m, q)
        are polished with the long budget (--polish-nfev).
    --search full: every start is optimised directly with the long budget
        (exhaustive but slower).

Features:
  1. Single-file OR batch-folder processing via --input (processes every .mat file
     when --input points to a directory).
  2. Orbit-consistent Lyapunov estimator: chains Jacobians along the true L-step
     orbit (rows r, r+L, r+2L, ...) and averages over all L interleaved sub-orbits.
  3. Proper normalization: the per-map-step exponent is divided by L * (dt * decimate)
     so all reported values are per TIME UNIT (or per sample when dt=1, decimate=1).
  4. Optional --auto-dt flag to automatically assign benchmark dt & decimate values
     from filenames (e.g., lorenz_x -> dt=0.02, decimate=5; rossler_x -> dt=0.1,
     decimate=5; discrete maps/noise -> dt=1, decimate=1).
  5. Multi-process parallel computation (screening and polishing stages).
  6. Structured logging (--log-level, --log-file) and a per-configuration table.

Examples:
    # 1. Process an entire folder with a fixed (L, m, q) and automatic dt/decimate
    python NLS.py --input deter_test_sweep --key x --auto-dt \
        --lags 2 --ms 4 --qs 10 --out batch_results

    # 2. Process only chaotic/deterministic files matching a glob pattern
    python NLS.py --input deter_test_sweep --pattern "DET_*.mat" \
        --key x --auto-dt --lags 2 --ms 4 --qs 10 --out det_results.json

    # 3. Single file with explicit dt and decimate, grid search with all screenings
    python NLS.py --input deter_test_sweep/DET_lorenz_x_r02.mat \
        --key x --dt 0.02 --decimate 5 --lags 1 2 --ms 3 4 5 --qs 4 6 8 10

    # 4. Stricter thresholds, BIC used as a filter (gap 50), debug logging to a file
    python NLS.py --input signal.npy --nmse-rel 5 --bic-delta 50 \
        --dlc-max 0.3 --log-level DEBUG --log-file run.log
"""

import os

# One BLAS thread per process: parallelism comes from the process pool.
for _v in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_v] = "1"

import argparse
import csv
import fnmatch
import itertools
import json
import logging
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from types import SimpleNamespace

import numpy as np
import scipy.io

log = logging.getLogger("NLS")

# Per-process global state, filled by _init_worker():
#   _G["x"]   standardised time series
#   _G["cfg"] dict of fit / screening settings (see process_one_file)
_G = {}


# ----------------------------------------------------------------------------
# Logging
# ----------------------------------------------------------------------------
def setup_logging(level="INFO", log_file=None):
    """
    Configure the 'NLS' logger.

    Format: "HH:MM:SS | LEVEL | message".  Messages go to stderr and, optionally,
    to `log_file`.  Worker processes do not log (only the main process does), so
    the output is never interleaved.
    """
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%H:%M:%S")
    log.setLevel(getattr(logging, str(level).upper(), logging.INFO))
    log.handlers.clear()
    log.propagate = False
    handlers = [logging.StreamHandler()]
    if log_file:
        handlers.append(logging.FileHandler(log_file, mode="w", encoding="utf-8"))
    for h in handlers:
        h.setFormatter(fmt)
        log.addHandler(h)


# ----------------------------------------------------------------------------
# Multi-process computation: worker initialisation, tasks and task runner
# ----------------------------------------------------------------------------
def available_cpus():
    """Number of usable CPUs (honours SLURM_CPUS_PER_TASK on clusters)."""
    slurm = os.environ.get("SLURM_CPUS_PER_TASK")
    if slurm and slurm.isdigit():
        return max(1, int(slurm))
    return max(1, os.cpu_count() or 1)


def _init_worker(x, fit_cfg):
    """
    Process-pool initialiser: store the (read-only) series and the settings in
    the module global `_G` so that tasks only need to carry small tuples.
    Also called directly in the main process when running with a single worker.
    """
    _G["x"] = x
    _G["cfg"] = fit_cfg


def _screen_task(task):
    """
    Screening task = ONE random start of ONE (L, m, q) configuration.

    1. Build the delay-embedding problem and keep the TRAINING rows only.
    2. Random-feature initialisation (_rf_init), seeded by (seed, L, m, q, start).
    3. Short Levenberg-Marquardt run (screen_nfev evaluations).
    Returns (L, m, q, start, training S(theta), theta).
    """
    L, m, q, st = task
    cfg = _G["cfg"]
    full = _problem(L, m, q)
    tr, _ = split_train_val(full, cfg["n_split"])
    rng = np.random.default_rng(np.random.SeedSequence([cfg["seed"], L, m, q, st]))
    theta0 = _rf_init(tr, rng, cfg["rf_cand"], cfg["activation"])
    theta, S = run_lm(
        tr, theta0, cfg["screen_nfev"], cfg["screen_tol"], cfg["activation"]
    )
    return L, m, q, st, S, theta


def _polish_task(task):
    """
    Polishing task = refine ONE retained start with the long LM budget, then
    compute every selection metric of that model:
        - training / validation NMSE and validation BIC     (screening 1)
        - local derivative consistency on validation states (screening 2)
        - lambda_phy along the FULL embedded orbit          (train + validation)
    Returns a flat dict (picklable, JSON friendly).
    """
    L, m, q, rank, theta0 = task
    cfg = _G["cfg"]
    psi = cfg["activation"]
    full = _problem(L, m, q)
    tr, va = split_train_val(full, cfg["n_split"])

    theta, S = run_lm(tr, theta0, cfg["polish_nfev"], cfg["polish_tol"], psi)
    out = dict(
        L=L,
        m=m,
        q=q,
        rank=rank,
        S_train=S,
        nmse_train=float("nan"),
        nmse_val=float("nan"),
        bic=float("nan"),
        dlc=float("nan"),
        dlc_scales=[],
        lambda_phy=float("nan"),
    )
    if not np.isfinite(S):
        return out

    out.update(out_of_sample_cross_val(tr, va, theta, psi))
    rng = np.random.default_rng(
        np.random.SeedSequence([cfg["seed"], L, m, q, rank, 7777])
    )
    theiler = cfg["dlc_theiler"] if cfg["dlc_theiler"] is not None else m * L
    out["dlc"], out["dlc_scales"] = local_derivativ_consistency(
        va,
        theta,
        psi,
        scales=cfg["dlc_scales"],
        theiler=theiler,
        max_states=cfg["dlc_max_states"],
        max_pairs=cfg["dlc_max_pairs"],
        min_pairs=cfg["dlc_min_pairs"],
        rng=rng,
    )
    out["lambda_phy"] = lyapunov_phy(full.X, theta, q, psi, L, tau=cfg["tau"])
    return out


def _run_tasks(task_fn, tasks, x, cfg, workers, label, lg):
    """
    Run `task_fn` over `tasks`, in a process pool when workers > 1, otherwise
    sequentially in this process.  Logs progress every ~10 %.  A task that
    raises is skipped (and counted) instead of aborting the whole run.
    """
    total = len(tasks)
    results, failures = [], 0
    t0 = time.time()
    state = {"next_pct": 10}

    def progress(done):
        pct = 100 * done // total
        if pct >= state["next_pct"] or done == total:
            el = time.time() - t0
            eta = el / done * (total - done)
            lg(
                f"{label}: {done}/{total} tasks ({pct}%) | elapsed {el:.1f}s | ETA {eta:.1f}s"
            )
            state["next_pct"] = pct // 10 * 10 + 10

    if workers <= 1 or total <= 1:
        _init_worker(x, cfg)
        for i, t in enumerate(tasks, 1):
            try:
                results.append(task_fn(t))
            except Exception as exc:  # noqa: BLE001
                failures += 1
                log.debug(f"{label}: task {t[:4]} failed: {exc}")
            progress(i)
    else:
        with ProcessPoolExecutor(
            max_workers=min(workers, total), initializer=_init_worker, initargs=(x, cfg)
        ) as ex:
            futs = {ex.submit(task_fn, t): t for t in tasks}
            for i, f in enumerate(as_completed(futs), 1):
                try:
                    results.append(f.result())
                except Exception as exc:  # noqa: BLE001
                    failures += 1
                    log.debug(f"{label}: task {futs[f][:4]} failed: {exc}")
                progress(i)
    if failures:
        log.warning(f"{label}: {failures}/{total} task(s) failed and were skipped")
    return results


# ----------------------------------------------------------------------------
# Data loading, parameter inference & delay embedding
# ----------------------------------------------------------------------------
def load_series(path, key=None, column=0):
    """
    Load a 1-D float64 time series from .mat (v5/v7 or v7.3 HDF5), .npy, or text.

    `key` selects the variable inside a .mat file (optional when the file holds a
    single variable).  2-D data are reduced to the column `column` (the longest
    axis is taken as time).  NaN / Inf values are rejected.
    """
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        data = np.asarray(np.load(path), dtype=np.float64)
    elif ext in (".csv", ".txt", ".dat"):
        data = np.loadtxt(
            path, dtype=np.float64, delimiter="," if ext == ".csv" else None
        )
    else:
        try:
            mat = scipy.io.loadmat(path)
            names = [k for k in mat if not k.startswith("__")]
            if key is None and len(names) == 1:
                key = names[0]
            if key not in mat:
                raise KeyError(
                    f"{path}: variable '{key}' not found; available: {names}"
                )
            data = np.asarray(mat[key], dtype=np.float64)
        except NotImplementedError:
            import h5py  # MATLAB v7.3 files are HDF5

            with h5py.File(path, "r") as f:
                names = list(f.keys())
                if key is None and len(names) == 1:
                    key = names[0]
                if key not in f:
                    raise KeyError(
                        f"{path}: variable '{key}' not found; available: {names}"
                    )
                data = np.asarray(f[key], dtype=np.float64).T

    data = np.squeeze(data)
    if data.ndim == 2:
        if data.shape[0] < data.shape[1]:
            data = data.T
        data = data[:, int(column)]
    if data.ndim != 1:
        raise ValueError(
            f"{path}: cannot reduce variable to 1-D array (shape {data.shape})"
        )
    if not np.all(np.isfinite(data)):
        raise ValueError(f"{path}: series contains NaN or Inf")
    return data.copy()


def infer_dt_decimate(filepath, n_raw):
    """Infer benchmark (dt, decimate) from standard signal names in the filename."""
    name = os.path.basename(filepath).lower()
    if "lorenz" in name:
        return 0.02, 5
    if "rossler" in name:
        return 0.1, 5
    if "linear" in name or "exponential" in name:
        return 1.0 / max(n_raw - 1, 1), 1
    if "quadratic" in name or "polynomial" in name:
        return 2.0 / max(n_raw - 1, 1), 1
    return 1.0, 1


def _problem(L, m, q, x=None):
    """
    Build the delay-embedding regression problem for the map  y_t -> x_{t+mL}.

    Row t of X is  [x_{t+(m-1)L}, x_{t+(m-2)L}, ..., x_t]  (newest sample first),
    the target is  y_t = x_{t+mL},  and there are n = T - m*L rows (T = series length).
    Row t therefore corresponds to the TARGET index n = t + m*L (used for the
    chronological train/validation split).  `x` defaults to the worker's series.
    """
    if x is None:
        x = _G["x"]
    T = len(x)
    n = T - m * L
    if n <= 1:
        raise ValueError(f"Series too short (T={T}) for m={m}, L={L}")
    X = np.column_stack([x[(m - 1 - i) * L : (m - 1 - i) * L + n] for i in range(m)])
    y = x[m * L : m * L + n]
    return SimpleNamespace(L=L, m=m, q=q, X=X, y=y, n=n)


def split_train_val(prob, n_split):
    """
    Chronological split of an embedding problem on the TARGET index.

    Rows whose target index n = t + m*L is < n_split form the training set, the
    others the validation set.  Hence every configuration, whatever (L, m), is
    validated on the very same targets x[n_split:] (T - n_split of them), which
    is what makes BIC values comparable across configurations.  Validation
    inputs may reuse training SAMPLES (as in any one-step-ahead forecast) but the
    validation TARGETS are never used during fitting.
    """
    n_tr = n_split - prob.m * prob.L
    tr = SimpleNamespace(
        L=prob.L, m=prob.m, q=prob.q, X=prob.X[:n_tr], y=prob.y[:n_tr], n=n_tr
    )
    va = SimpleNamespace(
        L=prob.L, m=prob.m, q=prob.q, X=prob.X[n_tr:], y=prob.y[n_tr:], n=prob.n - n_tr
    )
    return tr, va


# ----------------------------------------------------------------------------
# Neural network (BenSaida notation), parameter Jacobian, initialisation, Levenberg-Marquardt
# ----------------------------------------------------------------------------
# Model (m delays of lag L, q hidden neurons, activation Psi = tanh by default):
#   x_hat_t = alpha_0 + sum_{j=1..q} alpha_j * Psi( beta_{0,j} + sum_{i=1..m} beta_{i,j} * x_{t-iL} )
# Parameter vector (flat, size p = q*(m+2) + 1):
#   theta = [ alpha_0 | alpha_1..alpha_q | beta_{0,1}..beta_{0,q} | beta_{i,j} (row j, column i) ]
# In the code: alpha0 = alpha_0 (network threshold), alpha = A = {alpha_j}
# (inter-layer connections), beta0 = {beta_{0,j}} (hidden biases) and
# beta[j-1, i-1] = beta_{i,j}, so B = {beta_{i,j}} is the (q, m) matrix `beta`.
# Column i-1 of X holds x_{t-iL}, i.e. the newest delayed sample comes first.
def n_params(q, m):
    """Number of parameters p = q*(m+2) + 1 of the network (alpha_0, A, beta_{0,j}, B)."""
    return 1 + q * (m + 2)


def _unpack(theta, q, m):
    """Split the flat vector theta into (alpha0, alpha[q], beta0[q], beta[q, m])."""
    alpha0 = theta[0]
    alpha = theta[1 : 1 + q]
    beta0 = theta[1 + q : 1 + 2 * q]
    beta = theta[1 + 2 * q : 1 + q * (m + 2)].reshape(q, m)
    return alpha0, alpha, beta0, beta


def _psi(u, psi):
    """Activation function Psi and its derivative Psi'(u), returned as (Psi(u), Psi'(u))."""
    if psi == "tanh":
        P = np.tanh(u)
        dP = 1.0 - P * P
    elif psi in ("logistic", "sigmoid"):
        P = 1.0 / (1.0 + np.exp(-np.clip(u, -60.0, 60.0)))
        dP = P * (1.0 - P)
    else:
        raise ValueError(f"Unsupported activation '{psi}'")
    return P, dP


def _forward(X, theta, q, psi):
    """Reconstruction x_hat = alpha_0 + Psi(beta_0 + X beta^T) . alpha for every row of X."""
    alpha0, alpha, beta0, beta = _unpack(theta, q, X.shape[1])
    P, _ = _psi(beta0 + X @ beta.T, psi)
    return alpha0 + P @ alpha


def nn_gradient(X, theta, q, psi):
    """
    Analytic gradient of the network w.r.t. its INPUTS, one row per state:
        grad f(x) = sum_j alpha_j * Psi'(beta_{0,j} + sum_i beta_{i,j} x_i) * (beta_{1,j}..beta_{m,j})
    -> shape (K, m).  These are the first rows of the companion Jacobians used
    for the Lyapunov exponent.
    """
    _, alpha, beta0, beta = _unpack(theta, q, X.shape[1])
    _, dP = _psi(beta0 + X @ beta.T, psi)
    return (dP * alpha) @ beta


def _eval_S(prob, theta, psi):
    """Sum of squared errors S(theta) = sum_t r_t(theta)^2 (forward pass only)."""
    r = prob.y - _forward(prob.X, theta, prob.q, psi)
    return float(r @ r)


def _eval_res_and_jac(prob, theta, psi):
    """
    Residuals r_t(theta) = x_t - x_hat_t and their analytic Jacobian J = dr/dtheta,
    shape (n, p).  With u_{t,j} = beta_{0,j} + sum_i beta_{i,j} x_{t-iL}:
        d x_hat/d alpha_0    = 1
        d x_hat/d alpha_j    = Psi(u_j)
        d x_hat/d beta_{0,j} = alpha_j Psi'(u_j)
        d x_hat/d beta_{i,j} = alpha_j Psi'(u_j) x_{t-iL}
    and J is the negative of these (r = x - x_hat).
    """
    X, y, q, m = prob.X, prob.y, prob.q, prob.m
    n = prob.n
    alpha0, alpha, beta0, beta = _unpack(theta, q, m)

    P, dP = _psi(beta0 + X @ beta.T, psi)
    r = y - (alpha0 + P @ alpha)

    J = np.empty((n, n_params(q, m)), dtype=np.float64)
    G = dP * alpha  # (n, q): alpha_j Psi'(u_j)
    J[:, 0] = -1.0
    J[:, 1 : 1 + q] = -P
    J[:, 1 + q : 1 + 2 * q] = -G
    J[:, 1 + 2 * q :] = -(G[:, :, None] * X[:, None, :]).reshape(n, q * m)
    return r, J


def _rf_init(prob, rng, n_cand, psi, ridge=1e-8):
    """
    Random-feature initialisation of theta (see module docstring).

    For each of `n_cand` candidates:
      - hidden weights (beta_{1,j}..beta_{m,j}) = gain_j * u_j with u_j uniform on
        the unit sphere and gain_j log-uniform in [0.3, 3];
      - bias beta_{0,j} = -sum_i beta_{i,j} x_ref,i + N(0, 0.1^2), x_ref a random
        TRAINING state, so each neuron's transition region crosses the data;
      - (alpha_0, alpha_j) solved exactly by ridge least squares on [1, Psi(u)],
        since x_hat is linear in them.
    The candidate with the lowest training S is returned as theta_0.  `rng` is
    the generator of this start only.
    """
    X, y, q, m = prob.X, prob.y, prob.q, prob.m
    n = X.shape[0]
    best_theta, best_S = None, np.inf
    for _ in range(max(1, int(n_cand))):
        U = rng.standard_normal((q, m))
        U /= np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)
        gain = np.exp(rng.uniform(np.log(0.3), np.log(3.0), size=q))
        beta = U * gain[:, None]
        x_ref = X[rng.integers(0, n, size=q)]
        beta0 = -np.sum(beta * x_ref, axis=1) + 0.1 * rng.standard_normal(q)

        P, _ = _psi(beta0 + X @ beta.T, psi)
        A = np.hstack([np.ones((n, 1)), P])
        try:
            sol = np.linalg.solve(A.T @ A + ridge * np.eye(q + 1), A.T @ y)
        except np.linalg.LinAlgError:
            continue
        res = y - A @ sol
        S = float(res @ res)
        if np.isfinite(S) and S < best_S:
            best_S = S
            best_theta = np.concatenate([[sol[0]], sol[1:], beta0, beta.ravel()])
    if best_theta is None:  # extremely unlikely: all candidates were singular
        best_theta = 0.1 * rng.standard_normal(n_params(q, m))
    return best_theta


def run_lm(prob, theta0, max_nfev, tol, psi):
    """
    Damped Levenberg-Marquardt non-linear least squares (analytic Jacobian).

    Minimises S(theta) = sum_t r_t(theta)^2.  Each iteration solves
        (J^T J + mu I) step = -J^T r
    The trial is accepted only if S decreases (then mu is divided by ~3, moving
    towards Gauss-Newton); otherwise mu is multiplied by 5 (moving towards
    gradient descent) and the step is recomputed.
    Stops when ||J^T r||_inf <= tol, when the relative gain of S and the relative
    step are both tiny, when mu explodes (> 1e14), or after `max_nfev` evaluations.
    Returns (theta, S).
    """
    theta = theta0.astype(np.float64, copy=True)
    eye = np.eye(len(theta), dtype=np.float64)

    r, J = _eval_res_and_jac(prob, theta, psi)
    S = float(np.dot(r, r))
    nfev = 1
    mu = 1e-3

    while nfev < max_nfev:
        A = J.T @ J
        g = J.T @ r
        if np.max(np.abs(g)) <= tol:
            break

        accepted = False
        while nfev < max_nfev:
            try:
                step = -np.linalg.solve(A + mu * eye, g)
            except np.linalg.LinAlgError:
                mu *= 10.0
                if mu > 1e14:
                    break
                continue

            theta_try = theta + step
            S_try = _eval_S(prob, theta_try, psi)
            nfev += 1

            if np.isfinite(S_try) and S_try < S:
                rel_imp = (S - S_try) / max(S, 1e-30)
                step_rel = np.linalg.norm(step) / max(np.linalg.norm(theta), 1e-12)
                theta, S = theta_try, S_try
                mu = max(mu * 0.33, 1e-15)
                accepted = True
                if rel_imp < tol and step_rel < math.sqrt(tol):
                    return theta, S
                r, J = _eval_res_and_jac(prob, theta, psi)
                break
            else:
                mu *= 5.0
                if mu > 1e14:
                    break

        if not accepted or mu > 1e14:
            break

    return theta, S


# ----------------------------------------------------------------------------
# Screenings: out-of-sample cross validation, local derivative consistency, stability
# ----------------------------------------------------------------------------
def _eval_nmse(prob, theta, psi):
    """
    Normalised mean squared error of the network on a problem:
        NMSE = sum (x - y)^2 / sum x^2 = ||x - y||_2^2 / ||x||_2^2
    Dividing by the signal power makes the criterion independent of the amplitude.
    Returns NaN if the output is not finite or the signal has no energy.
    """
    r = _forward(prob.X, theta, prob.q, psi) - prob.y
    den = float(prob.y @ prob.y)
    num = float(r @ r)
    if den <= 0.0 or not np.isfinite(num):
        return float("nan")
    return num / den


def _eval_BIC(nmse_val, n_val, p):
    """
    Bayesian (Schwarz) Information Criterion on the validation segment:
        BIC = N_val * ln(NMSE_val) + p * ln(N_val)
    The first term rewards accuracy, the second penalises the p free parameters,
    p = q*(m+2) + 1.  NMSE is floored at 1e-16 so a numerically perfect fit does
    not give -inf.  Lower is better.
    """
    if not np.isfinite(nmse_val) or n_val <= 0:
        return float("nan")
    return float(n_val * math.log(max(nmse_val, 1e-16)) + p * math.log(n_val))


def out_of_sample_cross_val(tr, va, theta, psi):
    """
    Evaluate a fitted network on the training and validation segments
    (70/30 chronological split built by split_train_val).

    A network that memorises noise or produces unstable local oscillations has a
    tiny training error but a poor validation NMSE / BIC.
    Returns {nmse_train, nmse_val, bic, n_val, n_par}.
    """
    p = n_params(tr.q, tr.m)
    nmse_val = _eval_nmse(va, theta, psi)
    return dict(
        nmse_train=_eval_nmse(tr, theta, psi),
        nmse_val=nmse_val,
        bic=_eval_BIC(nmse_val, va.n, p),
        n_val=int(va.n),
        n_par=p,
    )


def local_derivativ_consistency(
    va,
    theta,
    psi,
    scales=(0.05, 0.1, 0.2, 0.4),
    theiler=0,
    max_states=1000,
    max_pairs=20000,
    min_pairs=30,
    rng=None,
):
    """
    Local Derivative Consistency (DLC) of a fitted network on validation states.

    For pairs of validation states (y_t, y_s) closer than eps (0 < ||y_s-y_t|| <= eps,
    |t-s| > theiler so that temporally adjacent samples are excluded):
        D_obs = (x_{s+1} - x_{t+1}) / ||y_s - y_t||            secant slope of the data
        D_nn  = grad f(y_t) . (y_s - y_t) / ||y_s - y_t||      slope predicted by the network
    and, for each eps,
        DLC(eps) = sqrt( sum (D_obs - D_nn)^2 / sum D_obs^2 )  (relative RMS mismatch).

    eps = scale * R, with R the RMS distance of the states to their centroid, for
    each fraction in `scales` -- several sizes because noise corrupts secants at
    very small eps (error ~ noise/eps) while curvature biases them at large eps.  For speed, at most
    `max_states` random states are used and at most `max_pairs` pairs per scale.
    A scale with fewer than `min_pairs` pairs is ignored (NaN).

    Returns (score, per_scale_list) where score = minimum over valid scales
    (NaN if none): the derivatives must be consistent at the best-resolved scale.
    A network whose derivatives disagree with the data at every scale gets a high
    score even though its NMSE is small.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    X, y = va.X, va.y
    n = X.shape[0]
    idx = np.arange(n)
    if n > max_states:
        idx = np.sort(rng.choice(n, size=max_states, replace=False))
    Y, tgt = X[idx], y[idx]
    grads = nn_gradient(Y, theta, va.q, psi)

    sq = np.sum(Y * Y, axis=1)
    D2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * (Y @ Y.T), 0.0)
    D = np.sqrt(D2)
    base = (np.abs(idx[:, None] - idx[None, :]) > theiler) & (D > 1e-6)
    R = math.sqrt(float(np.sum(np.var(Y, axis=0))))

    per_scale = []
    for s in scales:
        ti, si = np.nonzero(base & (D <= s * R))
        if len(ti) < min_pairs:
            per_scale.append(float("nan"))
            continue
        if len(ti) > max_pairs:
            keep = rng.choice(len(ti), size=max_pairs, replace=False)
            ti, si = ti[keep], si[keep]
        dy = Y[si] - Y[ti]
        dist = np.linalg.norm(dy, axis=1)
        d_obs = (tgt[si] - tgt[ti]) / dist
        d_nn = np.einsum("ij,ij->i", grads[ti], dy) / dist
        den = float(np.sum(d_obs**2))
        per_scale.append(
            float(np.sqrt(np.sum((d_obs - d_nn) ** 2) / den))
            if den > 0
            else float("nan")
        )

    valid = [v for v in per_scale if np.isfinite(v)]
    score = float(np.min(valid)) if valid else float("nan")
    return score, per_scale


def lamb_stability(candidates, all_rows, tau, radius=1, tol=0.25, floor=0.05, min_nb=1):
    """
    Stability of the estimated exponent w.r.t. small changes of L, m and q.

    The grid axes are the sorted distinct L, m, q values present in `all_rows`;
    the neighbours of a configuration are all the other configurations within
    `radius` grid steps on each axis (a 3x3x3 box for radius=1).  For each
    candidate (a configuration that passed the earlier screenings):
        dev = median over SURVIVING neighbours |lambda_nb - lambda|
        rel = dev / max(|lambda|, floor / tau)
    (the floor, given per sample, avoids dividing by ~0 for exponents close to 0).
    (the median, not the max, so that one badly fitted neighbour does not veto a
    good configuration; the worst case is also stored as stab_max.)
    A candidate is stable if rel <= tol and it has at least `min_nb` surviving
    neighbours.  A candidate with NO neighbour in the whole grid (single fixed
    L, m, q) cannot be tested and is declared stable.
    Sets stab_dev / stab_max / stab_rel / stab_nb / stab_grid_nb on every candidate and
    returns the list of stable ones.
    """
    axes = [sorted({r[k] for r in all_rows}) for k in ("L", "m", "q")]

    def pos(r):
        return tuple(axes[i].index(r[k]) for i, k in enumerate(("L", "m", "q")))

    in_grid = {pos(r) for r in all_rows}
    surv = {pos(r): r for r in candidates}
    offsets = [
        d
        for d in itertools.product(range(-radius, radius + 1), repeat=3)
        if d != (0, 0, 0)
    ]

    stable = []
    for r in candidates:
        p0 = pos(r)
        nbs, grid_nb = [], 0
        for d in offsets:
            pp = (p0[0] + d[0], p0[1] + d[1], p0[2] + d[2])
            if pp in in_grid:
                grid_nb += 1
            if pp in surv and np.isfinite(surv[pp]["lambda_phy"]):
                nbs.append(surv[pp])
        diffs = [abs(n["lambda_phy"] - r["lambda_phy"]) for n in nbs]
        dev = float(np.median(diffs)) if diffs else float("nan")
        scale = max(abs(r["lambda_phy"]), floor / tau)
        rel = dev / scale if np.isfinite(dev) else float("nan")
        r.update(
            stab_max=max(diffs, default=float("nan")),
            stab_dev=dev,
            stab_rel=rel,
            stab_nb=len(nbs),
            stab_grid_nb=grid_nb,
        )
        if grid_nb == 0 or (len(nbs) >= min_nb and rel <= tol):
            stable.append(r)
    return stable


def screen_and_select(rows, thr, tau, allow_fallback=True, lg=log.info):
    """
    Apply the successive screenings to the per-configuration `rows` and pick the
    final configuration.  Every row receives a "status":
        nofit     non-finite NMSE / BIC / lambda
        nmse      NMSE_val > thr["nmse_rel"]* min(NMSE_val)
        bic       BIC > (best BIC among NMSE survivors) + thr["bic_delta"]
        dlc       DLC score > thr["dlc_max"] (or not computable)
        unstable  lambda not stable under small changes of L, m, q
        ok        passed everything
    The winner is chosen from the surviving pool by thr["final_choice"]:
        "simplest": fewest parameters p, then smaller m, q, L, then BIC;
        "bic": lowest validation BIC;
        "stability": lowest stab_rel, then lower restart spread, lower DLC,
            then fewer parameters p (ties: smaller m, q, L, then BIC).
    Non-finite metrics in the stability ranking sort after finite values. If
    there is no fully stable configuration and `allow_fallback`, the last
    non-empty screening stage is used and flagged ("fallback" key).
    Returns (best_row_or_None, counts_dict).
    """
    fin = np.isfinite
    for r in rows:
        r["status"], r["selected"] = "pending", False

    valid = []
    for r in rows:
        if fin(r["nmse_val"]) and fin(r["bic"]) and fin(r["lambda_phy"]):
            valid.append(r)
        else:
            r["status"] = "nofit"

    nmse_min = min((r["nmse_val"] for r in valid), default=float("nan"))
    nmse_cut = thr["nmse_rel"] * nmse_min
    s1a = []
    for r in valid:
        if r["nmse_val"] > nmse_cut:
            r["status"] = "nmse"
        else:
            s1a.append(r)

    bic_ref = min((r["bic"] for r in s1a), default=float("nan"))
    s1 = []
    for r in s1a:
        if thr.get("use_bic_screen", True) and r["bic"] > bic_ref + thr["bic_delta"]:
            r["status"] = "bic"
        else:
            s1.append(r)

    s2 = []
    for r in s1:
        if not fin(r["dlc"]) or r["dlc"] > thr["dlc_max"]:
            r["status"] = "dlc"
        else:
            s2.append(r)

    stable = lamb_stability(
        s2,
        rows,
        tau,
        radius=thr["stab_radius"],
        tol=thr["stab_tol"],
        floor=thr["stab_floor"],
        min_nb=thr["stab_min_nb"],
    )
    stable_ids = {id(r) for r in stable}
    for r in s2:
        r["status"] = "ok" if id(r) in stable_ids else "unstable"

    counts = dict(
        total=len(rows),
        valid=len(valid),
        nmse_min=nmse_min,
        nmse_cut=nmse_cut,
        nmse_ok=len(s1a),
        bic_ok=len(s1),
        dlc_ok=len(s2),
        stable=len(stable),
        bic_ref=bic_ref,
    )
    lg(
        f"Screening 1a NMSE_val <= {thr['nmse_rel']:g} * min({nmse_min:.2e}) = {nmse_cut:.2e}: "
        f"kept {len(s1a)}/{len(valid)} (valid fits out of {len(rows)} configs)"
    )
    if thr.get("use_bic_screen", True):
        lg(
            f"Screening 1b BIC <= best({bic_ref:.1f}) + {thr['bic_delta']:g}: kept {len(s1)}/{len(s1a)}"
        )
    else:
        lg("Screening 1b BIC: DEACTIVATED (--no-bic-screen)")
    lg(f"Screening 2  DLC <= {thr['dlc_max']:g}: kept {len(s2)}/{len(s1)}")
    lg(
        f"Stability    rel. dev <= {thr['stab_tol']:g} (radius {thr['stab_radius']}, "
        f">= {thr['stab_min_nb']} neighbour): kept {len(stable)}/{len(s2)}"
    )

    pool, flag = stable, None
    if not pool and allow_fallback:
        for cand, name in (
            (s2, "stability"),
            (s1, "dlc"),
            (s1a, "bic"),
            (valid, "nmse"),
        ):
            if cand:
                pool, flag = cand, name
                break
        if pool:
            log.warning(
                f"No configuration passed every screening: FALLBACK to the best BIC "
                f"among the survivors before the '{flag}' stage -> result is less reliable"
            )
    if not pool:
        return None, counts
    choice = thr.get("final_choice", "simplest")
    if choice == "simplest":
        # Most parsimonious: fewest parameters, then smallest m, q, L, then best BIC.
        best = min(pool, key=lambda r: (r["n_par"], r["m"], r["q"], r["L"], r["bic"]))
    elif choice == "stability":
        def finite_score(row, name):
            """Return a sortable score; missing/non-finite metrics rank last."""
            try:
                value = float(row.get(name, float("nan")))
            except (TypeError, ValueError):
                return float("inf")
            return value if math.isfinite(value) else float("inf")

        best = min(
            pool,
            key=lambda r: (
                finite_score(r, "stab_rel"),  # local lambda stability
                finite_score(r, "spread"),    # range across polished restarts
                finite_score(r, "dlc"),       # derivative consistency
                r["n_par"],
                r["m"],
                r["q"],
                r["L"],
                finite_score(r, "bic"),
            ),
        )
    else:  # "bic"
        best = min(pool, key=lambda r: r["bic"])
    best["selected"] = True
    best["fallback"] = flag
    return best, counts


# ----------------------------------------------------------------------------
# Lyapunov exponent estimators (raw per-step + orbit-consistent per-time-unit)
# ----------------------------------------------------------------------------
# The final idea is to be able to compare Lyapunov exponents of different inputs with
# different sampling periods: lambda_phy = lambda_step / (L * tau), tau = dt * decimate.
def lyapunov_step(X, theta, q, psi, stride=1):
    """
    Largest Lyapunov exponent PER MAP STEP along the orbit X[stride-1::stride].

    One map step is  y -> [f(y), y_0, ..., y_{m-2}]  (companion form), whose
    Jacobian is  [grad f(y) ; I_{m-1} | 0].  The Jacobians are multiplied along
    the orbit; a QR factorisation after each product keeps the tangent frame
    orthonormal (avoids overflow and collapse onto the dominant direction).
    The growth rate is the average of ln|R_00| over the K steps (Oseledets).
    `stride` = L selects the rows r, r+L, r+2L, ... i.e. a TRUE orbit of the
    L-step map.
    """
    X_sub = X[stride - 1 :: stride]
    K, m = X_sub.shape
    if K < 2:
        return float("nan")

    grads = nn_gradient(
        X_sub, theta, q, psi
    )  # (K, m): first Jacobian row at each state

    Q = np.eye(m, dtype=np.float64)
    lyap_sum = np.zeros(m, dtype=np.float64)

    for t in range(K):
        if m == 1:
            Z_mat = grads[t, 0] * Q
        else:
            Z_mat = np.vstack((grads[t] @ Q, Q[:-1, :]))

        Q, R = np.linalg.qr(Z_mat)
        diag_R = np.diag(R)
        signs = np.where(diag_R >= 0.0, 1.0, -1.0)
        Q = Q * signs
        lyap_sum += np.log(np.maximum(np.abs(diag_R), 1e-300))

    return float(lyap_sum[0] / K)


def lyapunov_phy(X, theta, q, psi, L, tau=1.0):
    """
    Largest Lyapunov exponent PER PHYSICAL TIME UNIT:
        lambda_phy = (1 / (L * tau)) * mean_{r=0..L-1} lyapunov_step(X[r:], stride=L)
    The average over r = 0..L-1 uses all L interleaved sub-orbits of the L-step
    map (each is a legitimate orbit; together they use every sample), and
    dividing by L * tau (tau = dt * decimate) converts "per map step" into
    "per time unit".
    """
    vals = [lyapunov_step(X[r:], theta, q, psi, stride=L) for r in range(L)]
    if not all(np.isfinite(vals)):
        return float("nan")
    return float(np.mean(vals)) / (L * tau)


# ----------------------------------------------------------------------------
# Grid search, single-file pipeline
# ----------------------------------------------------------------------------
def build_grid(T, n_split, lags, ms, qs, min_val=20):
    """
    List the admissible (L, m, q) combinations.  A combination needs more
    training rows (n_split - m*L) than parameters + 1, and the validation
    segment must contain at least `min_val` targets.  Sorted by decreasing
    number of parameters so the heaviest tasks are scheduled first.
    """
    if T - n_split < min_val:
        return []
    combos = [
        (L, m, q)
        for L in lags
        for m in ms
        for q in qs
        if n_split - m * L > n_params(q, m) + 1
    ]
    combos.sort(key=lambda c: -n_params(c[2], c[1]))
    return combos


def fit_and_estimate(x, combos, cfg, workers, starts, topk, lg=log.info):
    """
    Two-stage fit of every configuration.

    Stage 1 (screening): `starts` random starts per (L, m, q), each with a short
        LM run on the training segment.
    Stage 2 (polishing): the `topk` starts with the lowest training S(theta) of each
        configuration are refined with the long LM budget, and all the
        selection metrics + lambda_phy are computed (see _polish_task).
    Returns {(L, m, q): [result dicts]}.
    """
    topk = max(1, min(topk, starts))

    tasks = [(L, m, q, st) for (L, m, q) in combos for st in range(starts)]
    lg(
        f"Stage 1/2 screening: {len(tasks)} random starts ({starts} x {len(combos)} configs), "
        f"short LM ({cfg['screen_nfev']} evals max), {workers} worker(s)"
    )
    t0 = time.time()
    res = _run_tasks(_screen_task, tasks, x, cfg, workers, "  screening", lg)

    per_combo = {}
    for L, m, q, st, S, theta in res:
        if np.isfinite(S):
            per_combo.setdefault((L, m, q), []).append((S, st, theta))
    ptasks = []
    for (L, m, q), lst in per_combo.items():
        lst.sort(key=lambda v: v[0])
        for rank, (_, _, theta) in enumerate(lst[:topk]):
            ptasks.append((L, m, q, rank, theta))
    ptasks.sort(key=lambda t: -n_params(t[2], t[1]))
    lg(
        f"Stage 1/2 done in {time.time() - t0:.1f}s: {len(per_combo)}/{len(combos)} configs "
        f"with at least one finite start"
    )

    lg(
        f"Stage 2/2 polishing: {len(ptasks)} model(s) (top {topk} per config), "
        f"long LM ({cfg['polish_nfev']} evals max) + NMSE/BIC/DLC/lambda"
    )
    t0 = time.time()
    res2 = _run_tasks(_polish_task, ptasks, x, cfg, workers, "  polishing", lg)
    lg(f"Stage 2/2 done in {time.time() - t0:.1f}s")

    out = {}
    for r in res2:
        out.setdefault((r["L"], r["m"], r["q"]), []).append(r)
    return out


def process_one_file(filepath, args, lags, ms, qs, quiet=False):
    """
    Full pipeline for one series: load -> decimate -> train/val split ->
    standardise (with TRAINING statistics only) -> grid fit -> screenings ->
    stability -> selection.  Returns the full result dictionary (JSON-ready).
    `quiet=True` demotes the detailed stage logs to DEBUG (used in batch mode).
    """
    lg = log.debug if quiet else log.info
    x_raw = load_series(filepath, key=args.key, column=args.column)
    n_raw = len(x_raw)

    if args.auto_dt:
        inferred_dt, inferred_dec = infer_dt_decimate(filepath, n_raw)
    else:
        inferred_dt, inferred_dec = 1.0, 1

    dt = float(args.dt) if args.dt is not None else inferred_dt
    d = max(1, int(args.decimate)) if args.decimate is not None else inferred_dec

    x = x_raw[::d]
    T = len(x)
    n_split = int(round(args.train_frac * T))
    mu, std = float(np.mean(x[:n_split])), float(np.std(x[:n_split]))
    if std == 0.0 or not np.isfinite(std):
        raise ValueError(f"{filepath}: series is constant (std=0)")
    x = (x - mu) / std
    tau = dt * d

    combos = build_grid(T, n_split, lags, ms, qs)
    if not combos:
        raise ValueError(
            f"{filepath}: no valid (L, m, q) combinations fit T={T} points "
            f"(train={n_split}, val={T - n_split})."
        )

    lg(f"Input    : {filepath}")
    lg(f"Series   : T={T} (raw {n_raw}, decimate={d}) | dt={dt:g} | tau=dt*d={tau:g}")
    lg(
        f"Split    : train targets < {n_split} ({n_split / T:.0%}), validation targets "
        f"{T - n_split} ({1 - n_split / T:.0%}); standardised with training mean/std"
    )
    lg(
        f"Grid     : {len(combos)} configs | L={sorted(set(lags))} m={sorted(set(ms))} "
        f"q={sorted(set(qs))} | activation={args.activation}"
    )
    lg(
        f"Init     : random features, {args.rf_cand} candidates/start, {args.starts} starts/config, "
        f"seed={args.seed} (per-start rng = SeedSequence([seed, L, m, q, start]))"
    )

    search_full = args.search == "full"
    starts = args.starts
    topk = starts if search_full else args.topk
    fit_cfg = dict(
        activation=args.activation,
        seed=args.seed,
        rf_cand=args.rf_cand,
        screen_nfev=args.polish_nfev if search_full else args.screen_nfev,
        screen_tol=args.polish_tol if search_full else args.screen_tol,
        polish_nfev=args.polish_nfev,
        polish_tol=args.polish_tol,
        tau=tau,
        n_split=n_split,
        dlc_scales=list(args.dlc_scales),
        dlc_theiler=args.dlc_theiler,
        dlc_max_states=args.dlc_max_states,
        dlc_max_pairs=args.dlc_max_pairs,
        dlc_min_pairs=args.dlc_min_pairs,
    )
    thr = dict(
        nmse_rel=args.nmse_rel,
        bic_delta=args.bic_delta,
        dlc_max=args.dlc_max,
        stab_tol=args.stab_tol,
        stab_floor=args.stab_floor,
        stab_radius=args.stab_radius,
        stab_min_nb=args.stab_min_neighbors,
        use_bic_screen=not args.no_bic_screen,
        final_choice=args.final_choice,
    )

    polished = fit_and_estimate(x, combos, fit_cfg, args.workers, starts, topk, lg=lg)

    # One row per configuration: the restart with the lowest TRAINING SSE is the
    # representative (the validation set is not used to choose between restarts);
    # "spread" = range of lambda_phy over the polished restarts of this config.
    rows = []
    for L, m, q in sorted(combos):
        lst = sorted(
            (v for v in polished.get((L, m, q), []) if np.isfinite(v["S_train"])),
            key=lambda v: v["S_train"],
        )
        if not lst:
            continue
        rep = lst[0]
        lams = [v["lambda_phy"] for v in lst if np.isfinite(v["lambda_phy"])]
        rows.append(
            {
                "L": L,
                "m": m,
                "q": q,
                "n_par": n_params(q, m),
                "S_train": rep["S_train"],
                "nmse_train": rep["nmse_train"],
                "nmse_val": rep["nmse_val"],
                "bic": rep["bic"],
                "dlc": rep["dlc"],
                "dlc_scales": rep["dlc_scales"],
                "lambda_phy": rep["lambda_phy"],
                "spread": (max(lams) - min(lams)) if len(lams) > 1 else float("nan"),
                "n_restarts": len(lst),
            }
        )
    lg(f"Collected {len(rows)}/{len(combos)} configs with a finite fit")

    best, counts = screen_and_select(
        rows, thr, tau, allow_fallback=not args.no_fallback, lg=lg
    )
    if best is not None:
        lg(
            f"Selected : L={best['L']} m={best['m']} q={best['q']} (p={best['n_par']}) | "
            f"lambda_phy={best['lambda_phy']:+.5f} | BIC={best['bic']:.1f} | "
            f"status={best['status']}"
            + (f" (fallback: {best['fallback']})" if best["fallback"] else "")
        )
    else:
        log.warning(f"{os.path.basename(filepath)}: no configuration selected")

    return {
        "input": filepath,
        "file": os.path.basename(filepath),
        "T": T,
        "n_split": n_split,
        "dt": dt,
        "decimate": d,
        "tau": tau,
        "thresholds": thr,
        "counts": counts,
        "selected": best,
        "rows": rows,
    }


def collect_mat_files(folder, pattern="*.mat", recursive=False):
    """Sorted list of files in `folder` matching the glob `pattern` (optionally recursive)."""
    matches = []
    if recursive:
        for root, _, filenames in os.walk(folder):
            for psi in filenames:
                if fnmatch.fnmatch(psi, pattern):
                    matches.append(os.path.join(root, psi))
    else:
        for psi in os.listdir(folder):
            full = os.path.join(folder, psi)
            if os.path.isfile(full) and fnmatch.fnmatch(psi, pattern):
                matches.append(full)
    matches.sort()
    return matches


# ----------------------------------------------------------------------------
# CLI entry point
# ----------------------------------------------------------------------------
def parse_args():
    """Command-line interface (every selection threshold has a default and a help text)."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--input",
        required=True,
        help="Input file (.mat, .npy, .csv, .txt) OR folder containing .mat files",
    )
    p.add_argument(
        "--pattern",
        default="*.mat",
        help="Filename glob filter when --input is a folder (default '*.mat')",
    )
    p.add_argument(
        "--recursive", action="store_true", help="Search sub-folders in batch mode"
    )
    p.add_argument("--key", default=None, help="Variable name inside .mat file")
    p.add_argument(
        "--column", type=int, default=0, help="Column index if 2-D array (default 0)"
    )
    p.add_argument(
        "--auto-dt",
        action="store_true",
        help="Infer dt and decimate from the file name (lorenz, rossler, ...)",
    )
    p.add_argument(
        "--dt",
        type=float,
        default=None,
        help="Sampling interval of input series (default 1.0 unless --auto-dt is set)",
    )
    p.add_argument(
        "--decimate",
        type=int,
        default=None,
        help="Keep every d-theta sample (default 1 unless --auto-dt is set)",
    )

    g = p.add_argument_group("hyperparameter grid")
    g.add_argument(
        "--max-l", type=int, default=2, help="Max lag L if --lags not given (default 2)"
    )
    g.add_argument(
        "--max-m",
        type=int,
        default=4,
        help="Max embedding dim m if --ms not given (default 4)",
    )
    g.add_argument(
        "--max-q",
        type=int,
        default=10,
        help="Max hidden units q if --qs not given (default 10)",
    )
    g.add_argument(
        "--lags", type=int, nargs="+", default=None, help="Explicit list of L values"
    )
    g.add_argument(
        "--ms", type=int, nargs="+", default=None, help="Explicit list of m values"
    )
    g.add_argument(
        "--qs", type=int, nargs="+", default=None, help="Explicit list of q values"
    )
    g.add_argument(
        "--activation", choices=["tanh", "logistic", "sigmoid"], default="tanh"
    )

    o = p.add_argument_group("optimization")
    o.add_argument(
        "--search",
        choices=["screen", "full"],
        default="screen",
        help="screen: short LM on all starts then polish the --topk best (default); "
        "full: long LM on every start (exhaustive, slower)",
    )
    o.add_argument(
        "--starts", type=int, default=10, help="Random starts per (L,m,q) (default 10)"
    )
    o.add_argument(
        "--rf-cand",
        type=int,
        default=30,
        help="Random-feature candidates per start (default 30)",
    )
    o.add_argument(
        "--screen-nfev",
        type=int,
        default=300,
        help="Max LM evals in screening (default 300)",
    )
    o.add_argument("--screen-tol", type=float, default=1e-10)
    o.add_argument(
        "--topk", type=int, default=2, help="Top starts polished per combo (default 2)"
    )
    o.add_argument(
        "--polish-nfev",
        type=int,
        default=2000,
        help="Max LM evals in polishing (default 2000)",
    )
    o.add_argument("--polish-tol", type=float, default=1e-12)
    o.add_argument("--seed", type=int, default=0)
    o.add_argument("--workers", type=int, default=available_cpus())

    s = p.add_argument_group("selection: cross validation, derivatives, stability")
    s.add_argument(
        "--train-frac",
        type=float,
        default=0.7,
        help="Fraction of the series used for training; the rest validates (default 0.7)",
    )
    # s.add_argument(
    #     "--nmse-max",
    #     type=float,
    #     default=0.1,
    #     help="Screening 1: keep configs with validation NMSE <= this (default 0.1)",
    # )
    s.add_argument(
        "--bic-delta",
        type=float,
        default=float("inf"),
        help="Screening 1: keep configs with BIC <= best BIC + this. Default inf = BIC only "
        "ranks the survivors; 10 is the usual 'very strong evidence' gap but is very "
        "selective when N_val is large",
    )
    s.add_argument(
        "--dlc-max",
        type=float,
        default=0.6,
        help="Screening 2: keep configs with derivative-consistency score <= this "
        "(relative RMS mismatch of secant vs network slopes at the best scale; "
        "about 0.02-0.1 on clean data, about 0.6 with 5 percent observation noise; default 0.6)",
    )
    s.add_argument(
        "--dlc-scales",
        type=float,
        nargs="+",
        default=[0.05, 0.1, 0.2, 0.4],
        help="Neighbourhood radii as fractions of the attractor RMS radius "
        "(default 0.05 0.1 0.2 0.4)",
    )
    s.add_argument(
        "--dlc-theiler",
        type=int,
        default=None,
        help="Theiler window in samples excluded around each state (default m*L)",
    )
    s.add_argument(
        "--dlc-max-states",
        type=int,
        default=1000,
        help="Max validation states used (default 1000)",
    )
    s.add_argument(
        "--dlc-max-pairs",
        type=int,
        default=20000,
        help="Max neighbour pairs per scale (default 20000)",
    )
    s.add_argument(
        "--dlc-min-pairs",
        type=int,
        default=30,
        help="Min pairs for a scale to count (default 30)",
    )
    s.add_argument(
        "--stab-tol",
        type=float,
        default=0.25,
        help="Stability: max median relative change of lambda among grid neighbours (default 0.25)",
    )
    s.add_argument(
        "--stab-floor",
        type=float,
        default=0.05,
        help="Stability: lambda floor per sample for the relative change (default 0.05)",
    )
    s.add_argument(
        "--stab-radius",
        type=int,
        default=1,
        help="Stability: neighbourhood radius in grid steps on L, m, q (default 1)",
    )
    s.add_argument(
        "--stab-min-neighbors",
        type=int,
        default=1,
        help="Stability: min surviving neighbours required (default 1)",
    )
    s.add_argument(
        "--no-fallback",
        action="store_true",
        help="Report 'no valid estimate' instead of falling back to a less strictly screened config",
    )

    s.add_argument(
        "--no-bic-screen",
        action="store_true",
        help="Deactivate the BIC part of screening 1 (BIC is still computed and reported)",
    )
    s.add_argument(
        "--final-choice",
        choices=["simplest", "bic", "stability"],
        default="simplest",
        help="Final pick among surviving configs: simplest = fewest parameters p (default); "
        "bic = lowest validation BIC; stability = lowest stab_rel, then lower restart "
        "spread, lower DLC, and finally fewest parameters",
    )
    s.add_argument(
        "--nmse-rel",
        type=float,
        default=10.0,
        help="Screening 1: keep configs with validation NMSE <= this factor times "
        "the best NMSE_val across the grid (default 10.0)",
    )

    r = p.add_argument_group("output & logging")
    r.add_argument(
        "--out",
        default=None,
        help="Output JSON file (single-file or batch summary) OR output directory for batch mode",
    )
    r.add_argument(
        "--resume",
        action="store_true",
        help="In batch directory mode, skip files whose <stem>.json already exists in --out",
    )
    r.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Logging verbosity (default INFO)",
    )
    r.add_argument("--log-file", default=None, help="Also write the log to this file")
    r.add_argument(
        "--table-rows",
        type=int,
        default=40,
        help="Rows of the per-configuration table printed in single-file mode, 0 = all (default 40)",
    )
    return p.parse_args()


def _json_default(o):
    """JSON fallback for numpy scalars."""
    return o.item() if hasattr(o, "item") else str(o)


def _f(v, fmt, width):
    """Right-aligned number formatting that prints 'nan' for None / non-finite values."""
    if v is None or not np.isfinite(v):
        return "nan".rjust(width)
    return format(v, fmt).rjust(width)


def print_table(rows, max_rows=40):
    """
    Print the per-configuration table sorted by validation BIC.
    Columns: orders, parameter count, NMSE (train / val), BIC, DLC score,
    lambda per time unit, spread over restarts, stability (relative deviation and
    number of surviving neighbours) and status (ok / nofit / nmse / bic / dlc /
    unstable; '*' marks the selected configuration).  Per-step lambda is
    intentionally not displayed: only per-time-unit values are reported.
    """
    head = (
        "    L  m  q |  p  | NMSE_train  NMSE_val |      BIC |   DLC | lambda_phy | spread "
        "| stab_rel nb | status"
    )
    print("\n" + head)
    print("-" * len(head))
    key = lambda r: r["bic"] if np.isfinite(r["bic"]) else float("inf")
    ordered = sorted(rows, key=key)
    shown = ordered if max_rows <= 0 else ordered[:max_rows]
    for r in shown:
        mark = "*" if r.get("selected") else " "
        print(
            f"{mark} {r['L']:>2} {r['m']:>2} {r['q']:>2} | {r['n_par']:>3} | "
            f"{_f(r['nmse_train'], '.2e', 10)}  {_f(r['nmse_val'], '.2e', 8)} | "
            f"{_f(r['bic'], '.1f', 8)} | {_f(r['dlc'], '.3f', 5)} | "
            f"{_f(r['lambda_phy'], '+.5f', 10)} | {_f(r['spread'], '.4f', 6)} | "
            f"{_f(r.get('stab_rel'), '.3f', 8)} {r.get('stab_nb', '-'):>2} | {r['status']}"
        )
    if len(ordered) > len(shown):
        print(
            f"... {len(ordered) - len(shown)} more row(s) (use --table-rows 0 or the JSON output)"
        )
    print("-" * len(head))


def run_single(filepath, args, lags, ms, qs):
    """Process one file, print the table + the selected configuration, optionally save JSON."""
    payload = process_one_file(filepath, args, lags, ms, qs, quiet=False)
    rows = payload["rows"]
    best = payload["selected"]

    print_table(rows, args.table_rows)
    if best is not None:
        fb = (
            f"  [FALLBACK: relaxed at '{best['fallback']}' stage]"
            if best["fallback"]
            else ""
        )
        print(
            f"Selected : L={best['L']}, m={best['m']}, q={best['q']} -> "
            f"lambda = {best['lambda_phy']:+.6f} per time unit "
            f"(NMSE_val={best['nmse_val']:.2e}, BIC={best['bic']:.1f}, "
            f"DLC={best['dlc']:.3f}, spread={best['spread']:.4f}){fb}"
        )
    else:
        print("No valid finite Lyapunov estimate produced.")

    if args.out:
        out_dir = os.path.dirname(os.path.abspath(args.out))
        os.makedirs(out_dir, exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(payload, f, indent=2, default=_json_default)
        log.info(f"Saved results to {args.out}")


def run_batch(folder, args, lags, ms, qs):
    """
    Process every matching file of `folder` sequentially (each file itself uses
    the process pool).  One summary line per file; per-file JSONs and
    batch_summary.{json,csv} are written when --out is a directory, a single
    JSON when --out ends with .json.
    """
    files = collect_mat_files(folder, pattern=args.pattern, recursive=args.recursive)
    if not files:
        raise SystemExit(f"No files matching '{args.pattern}' found in '{folder}'.")

    out_is_json = bool(args.out and args.out.lower().endswith(".json"))
    out_dir = None
    if args.out and not out_is_json:
        out_dir = args.out
        os.makedirs(out_dir, exist_ok=True)

    log.info(
        f"Batch mode: {len(files)} file(s) in '{folder}' (pattern='{args.pattern}')"
    )
    log.info("=" * 88)

    t_batch = time.time()
    all_payloads = []
    summary_rows = []

    for idx, fp in enumerate(files, 1):
        fname = os.path.basename(fp)
        stem = os.path.splitext(fname)[0]
        per_file_json = os.path.join(out_dir, f"{stem}.json") if out_dir else None
        tag = f"[{idx:3d}/{len(files)}] {fname:<28}"

        if args.resume and per_file_json and os.path.exists(per_file_json):
            with open(per_file_json) as f:
                payload = json.load(f)
            best = payload.get("selected")
            lam_str = f"{best['lambda_phy']:+10.5f}" if best else "       nan"
            log.info(f"{tag} | RESUMED | lambda_phy={lam_str}")
            all_payloads.append(payload)
            summary_rows.append(_make_summary_row(payload))
            continue

        t0 = time.time()
        try:
            payload = process_one_file(fp, args, lags, ms, qs, quiet=True)
            best = payload["selected"]
            all_payloads.append(payload)
            summary_rows.append(_make_summary_row(payload))

            if per_file_json:
                with open(per_file_json, "w") as f:
                    json.dump(payload, f, indent=2, default=_json_default)

            if best is not None:
                fb = f" FALLBACK({best['fallback']})" if best["fallback"] else ""
                log.info(
                    f"{tag} | tau={payload['tau']:<7g} | "
                    f"({best['L']},{best['m']},{best['q']:>2}) | "
                    f"NMSE_val={best['nmse_val']:.2e} | BIC={best['bic']:9.1f} | "
                    f"DLC={best['dlc']:.3f} | lambda_phy={best['lambda_phy']:+10.5f}"
                    f"{fb} [{time.time() - t0:.1f}s]"
                )
            else:
                log.info(f"{tag} | NO VALID ESTIMATE [{time.time() - t0:.1f}s]")
        except Exception as exc:  # noqa: BLE001
            log.error(f"{tag} | ERROR: {exc}")
            summary_rows.append(
                {
                    "file": fname,
                    "T": None,
                    "dt": None,
                    "decimate": None,
                    "tau": None,
                    "L": None,
                    "m": None,
                    "q": None,
                    "nmse_val": float("nan"),
                    "bic": float("nan"),
                    "dlc": float("nan"),
                    "lambda_phy": float("nan"),
                    "fallback": "",
                    "error": str(exc),
                }
            )

    log.info("=" * 88)
    log.info(f"Batch finished: {len(files)} files in {time.time() - t_batch:.1f}s")

    if args.out:
        if out_is_json:
            parent = os.path.dirname(os.path.abspath(args.out))
            os.makedirs(parent, exist_ok=True)
            with open(args.out, "w") as f:
                json.dump(
                    {
                        "folder": folder,
                        "summary": summary_rows,
                        "results": all_payloads,
                    },
                    f,
                    indent=2,
                    default=_json_default,
                )
            log.info(f"Saved batch JSON to {args.out}")
        else:
            sum_json = os.path.join(out_dir, "batch_summary.json")
            sum_csv = os.path.join(out_dir, "batch_summary.csv")
            with open(sum_json, "w") as f:
                json.dump(summary_rows, f, indent=2, default=_json_default)
            if summary_rows:
                with open(sum_csv, "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
                    w.writeheader()
                    w.writerows(summary_rows)
            log.info(f"Saved per-file JSONs, {sum_json}, and {sum_csv}")


def _make_summary_row(payload):
    """Flatten a per-file payload into one row of the batch summary (selected config only)."""
    best = payload.get("selected")
    nan = float("nan")
    return {
        "file": payload["file"],
        "T": payload["T"],
        "dt": payload["dt"],
        "decimate": payload["decimate"],
        "tau": payload["tau"],
        "L": best["L"] if best else None,
        "m": best["m"] if best else None,
        "q": best["q"] if best else None,
        "nmse_val": best["nmse_val"] if best else nan,
        "bic": best["bic"] if best else nan,
        "dlc": best["dlc"] if best else nan,
        "lambda_phy": best["lambda_phy"] if best else nan,
        "fallback": (best.get("fallback") or "") if best else "",
        "error": "",
    }


def main():
    """Parse arguments, set up logging, and dispatch to single-file or batch mode."""
    args = parse_args()
    setup_logging(args.log_level, args.log_file)
    lags = args.lags if args.lags is not None else list(range(1, args.max_l + 1))
    ms = args.ms if args.ms is not None else list(range(1, args.max_m + 1))
    qs = args.qs if args.qs is not None else list(range(1, args.max_q + 1))

    if os.path.isdir(args.input):
        run_batch(args.input, args, lags, ms, qs)
    elif os.path.isfile(args.input):
        run_single(args.input, args, lags, ms, qs)
    else:
        raise SystemExit(f"Input path does not exist: {args.input}")


if __name__ == "__main__":
    main()
