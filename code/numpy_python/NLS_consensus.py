"""NLS.py -- Largest Lyapunov exponent estimator with consensus-first selection.

The fitting and Lyapunov-estimation pipeline is the same as the original NLS.py:
random-features initialisation, analytic-Jacobian Levenberg--Marquardt fitting,
validation NMSE/BIC, local derivative consistency (DLC), and orbit-consistent QR
Lyapunov estimation.  The default final selection is changed to:

  1. Reconstruction adequacy: NMSE_val <= max(nmse_rel * min_NMSE, nmse_floor).
  2. Derivative adequacy: DLC <= dlc_max.
  3. Within-configuration reproducibility: reject finite restart spread > spread_max.
     A missing spread (only one polished restart) is retained but marked untested.
  4. Cross-configuration consensus: find the largest complete-link group of
     distinct (L,m,q) configurations whose lambda_phy range is <= consensus_tol.
     The tolerance is absolute, in inverse physical-time units.
  5. Parsimony: select the lowest-parameter model in the consensus group;
     ties are broken by DLC, restart spread, distance from consensus median,
     validation NMSE, BIC, then L,m,q.

A consensus must contain at least min_consensus configurations.  Equally large,
separated consensus groups are considered ambiguous; no estimate is forced.

Legacy --final-choice simplest, bic and stability modes remain available for
comparisons, but consensus is the default.

Example:
  python NLS_consensus.py --input logistic_map_r_4.mat --key x \
      --max-l 5 --max-m 6 --max-q 10 --activation tanh \
      --search screen --topk 3 --final-choice consensus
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
import os.path
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from types import SimpleNamespace

import numpy as np
import scipy.io

log = logging.getLogger("NLS")
_G = {}


# ----------------------------------------------------------------------------
# Logging
# ----------------------------------------------------------------------------
def setup_logging(level="INFO", log_file=None):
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
# Multi-process computation
# ----------------------------------------------------------------------------
def available_cpus():
    """Number of usable CPUs (honours SLURM_CPUS_PER_TASK on clusters)."""
    slurm = os.environ.get("SLURM_CPUS_PER_TASK")
    if slurm and slurm.isdigit():
        return max(1, int(slurm))
    return max(1, os.cpu_count() or 1)


def _init_worker(x, fit_cfg):
    _G["x"] = x
    _G["cfg"] = fit_cfg


def _screen_task(task):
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
    total = len(tasks)
    if total == 0:
        return []
    results, failures = [], 0
    t0 = time.time()
    state = {"next_pct": 10}

    def progress(done):
        pct = 100 * done // total
        if pct >= state["next_pct"] or done == total:
            elapsed = time.time() - t0
            eta = elapsed / done * (total - done)
            lg(
                f"{label}: {done}/{total} tasks ({pct}%) | elapsed {elapsed:.1f}s | ETA {eta:.1f}s"
            )
            state["next_pct"] = pct // 10 * 10 + 10

    if workers <= 1 or total <= 1:
        _init_worker(x, cfg)
        for i, task in enumerate(tasks, 1):
            try:
                results.append(task_fn(task))
            except Exception as exc:  # noqa: BLE001
                failures += 1
                log.debug("%s: task %s failed: %s", label, task[:4], exc)
            progress(i)
    else:
        with ProcessPoolExecutor(
            max_workers=min(workers, total), initializer=_init_worker, initargs=(x, cfg)
        ) as ex:
            futs = {ex.submit(task_fn, task): task for task in tasks}
            for i, fut in enumerate(as_completed(futs), 1):
                try:
                    results.append(fut.result())
                except Exception as exc:  # noqa: BLE001
                    failures += 1
                    log.debug("%s: task %s failed: %s", label, futs[fut][:4], exc)
                progress(i)
    if failures:
        log.warning("%s: %d/%d task(s) failed and were skipped", label, failures, total)
    return results


# ----------------------------------------------------------------------------
# Data loading, parameter inference and delay embedding
# ----------------------------------------------------------------------------
def load_series(path, key=None, column=0):
    """Load a finite 1-D float64 series from .mat, .npy, or text files."""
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
            import h5py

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
    n_tr = n_split - prob.m * prob.L
    if n_tr <= 0 or n_tr >= prob.n:
        raise ValueError(
            f"Invalid train/validation split for L={prob.L}, m={prob.m}: n_train={n_tr}, n={prob.n}"
        )
    tr = SimpleNamespace(
        L=prob.L, m=prob.m, q=prob.q, X=prob.X[:n_tr], y=prob.y[:n_tr], n=n_tr
    )
    va = SimpleNamespace(
        L=prob.L, m=prob.m, q=prob.q, X=prob.X[n_tr:], y=prob.y[n_tr:], n=prob.n - n_tr
    )
    return tr, va


# ----------------------------------------------------------------------------
# Neural network, analytic parameter Jacobian, random-features init and LM
# ----------------------------------------------------------------------------
def n_params(q, m):
    return 1 + q * (m + 2)


def _unpack(theta, q, m):
    alpha0 = theta[0]
    alpha = theta[1 : 1 + q]
    beta0 = theta[1 + q : 1 + 2 * q]
    beta = theta[1 + 2 * q : 1 + q * (m + 2)].reshape(q, m)
    return alpha0, alpha, beta0, beta


def _psi(u, psi):
    if psi == "tanh":
        P = np.tanh(u)
        return P, 1.0 - P * P
    if psi in ("logistic", "sigmoid"):
        P = 1.0 / (1.0 + np.exp(-np.clip(u, -60.0, 60.0)))
        return P, P * (1.0 - P)
    raise ValueError(f"Unsupported activation '{psi}'")


def _forward(X, theta, q, psi):
    alpha0, alpha, beta0, beta = _unpack(theta, q, X.shape[1])
    P, _ = _psi(beta0 + X @ beta.T, psi)
    return alpha0 + P @ alpha


def nn_gradient(X, theta, q, psi):
    _, alpha, beta0, beta = _unpack(theta, q, X.shape[1])
    _, dP = _psi(beta0 + X @ beta.T, psi)
    return (dP * alpha) @ beta


def _eval_S(prob, theta, psi):
    r = prob.y - _forward(prob.X, theta, prob.q, psi)
    return float(r @ r)


def _eval_res_and_jac(prob, theta, psi):
    X, y, q, m, n = prob.X, prob.y, prob.q, prob.m, prob.n
    alpha0, alpha, beta0, beta = _unpack(theta, q, m)
    P, dP = _psi(beta0 + X @ beta.T, psi)
    r = y - (alpha0 + P @ alpha)
    J = np.empty((n, n_params(q, m)), dtype=np.float64)
    G = dP * alpha
    J[:, 0] = -1.0
    J[:, 1 : 1 + q] = -P
    J[:, 1 + q : 1 + 2 * q] = -G
    J[:, 1 + 2 * q :] = -(G[:, :, None] * X[:, None, :]).reshape(n, q * m)
    return r, J


def _rf_init(prob, rng, n_cand, psi, ridge=1e-8):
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
        residual = y - A @ sol
        S = float(residual @ residual)
        if np.isfinite(S) and S < best_S:
            best_S = S
            best_theta = np.concatenate([[sol[0]], sol[1:], beta0, beta.ravel()])
    if best_theta is None:
        best_theta = 0.1 * rng.standard_normal(n_params(q, m))
    return best_theta


def run_lm(prob, theta0, max_nfev, tol, psi):
    theta = theta0.astype(np.float64, copy=True)
    eye = np.eye(len(theta), dtype=np.float64)
    r, J = _eval_res_and_jac(prob, theta, psi)
    S = float(r @ r)
    nfev, mu = 1, 1e-3
    while nfev < max_nfev:
        A, g = J.T @ J, J.T @ r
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
            mu *= 5.0
            if mu > 1e14:
                break
        if not accepted or mu > 1e14:
            break
    return theta, S


# ----------------------------------------------------------------------------
# Validation quality and local derivative consistency
# ----------------------------------------------------------------------------
def _eval_nmse(prob, theta, psi):
    residual = _forward(prob.X, theta, prob.q, psi) - prob.y
    den = float(prob.y @ prob.y)
    num = float(residual @ residual)
    if den <= 0.0 or not np.isfinite(num):
        return float("nan")
    return num / den


def _eval_BIC(nmse_val, n_val, p):
    if not np.isfinite(nmse_val) or n_val <= 0:
        return float("nan")
    return float(n_val * math.log(max(nmse_val, 1e-16)) + p * math.log(n_val))


def out_of_sample_cross_val(tr, va, theta, psi):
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
    if rng is None:
        rng = np.random.default_rng(0)
    X, y = va.X, va.y
    n = X.shape[0]
    idx = np.arange(n)
    if n > max_states:
        idx = np.sort(rng.choice(n, size=max_states, replace=False))
    Y, tgt = X[idx], y[idx]
    if len(Y) < 2:
        return float("nan"), [float("nan")] * len(scales)
    grads = nn_gradient(Y, theta, va.q, psi)
    sq = np.sum(Y * Y, axis=1)
    D2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * (Y @ Y.T), 0.0)
    D = np.sqrt(D2)
    base = (np.abs(idx[:, None] - idx[None, :]) > theiler) & (D > 1e-6)
    R = math.sqrt(float(np.sum(np.var(Y, axis=0))))
    per_scale = []
    for scale in scales:
        ti, si = np.nonzero(base & (D <= scale * R))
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
    return (float(np.min(valid)) if valid else float("nan")), per_scale


# ----------------------------------------------------------------------------
# Lyapunov exponent estimators
# ----------------------------------------------------------------------------
def lyapunov_step(X, theta, q, psi, stride=1):
    X_sub = X[stride - 1 :: stride]
    K, m = X_sub.shape
    if K < 2:
        return float("nan")
    grads = nn_gradient(X_sub, theta, q, psi)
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
    vals = [lyapunov_step(X[r:], theta, q, psi, stride=L) for r in range(L)]
    if not all(np.isfinite(vals)):
        return float("nan")
    return float(np.mean(vals)) / (L * tau)


# ----------------------------------------------------------------------------
# Grid stability diagnostic (retained for reporting / legacy selection only)
# ----------------------------------------------------------------------------
def lamb_stability(candidates, all_rows, tau, radius=1, tol=0.25, floor=0.05, min_nb=1):
    """Legacy relative-neighbour diagnostic; not a hard gate in consensus mode."""
    axes = [sorted({r[k] for r in all_rows}) for k in ("L", "m", "q")]

    def pos(row):
        return tuple(axes[i].index(row[k]) for i, k in enumerate(("L", "m", "q")))

    in_grid = {pos(r) for r in all_rows}
    surv = {pos(r): r for r in candidates}
    offsets = [
        d
        for d in itertools.product(range(-radius, radius + 1), repeat=3)
        if d != (0, 0, 0)
    ]
    stable = []
    for row in candidates:
        p0 = pos(row)
        nbs, grid_nb = [], 0
        for d in offsets:
            pp = (p0[0] + d[0], p0[1] + d[1], p0[2] + d[2])
            if pp in in_grid:
                grid_nb += 1
            if pp in surv and np.isfinite(surv[pp]["lambda_phy"]):
                nbs.append(surv[pp])
        diffs = [abs(n["lambda_phy"] - row["lambda_phy"]) for n in nbs]
        dev = float(np.median(diffs)) if diffs else float("nan")
        scale = max(abs(row["lambda_phy"]), floor / tau)
        rel = dev / scale if np.isfinite(dev) else float("nan")
        row.update(
            stab_max=max(diffs, default=float("nan")),
            stab_dev=dev,
            stab_rel=rel,
            stab_nb=len(nbs),
            stab_grid_nb=grid_nb,
        )
        if grid_nb == 0 or (len(nbs) >= min_nb and rel <= tol):
            stable.append(row)
    return stable


# ----------------------------------------------------------------------------
# Consensus construction and model selection
# ----------------------------------------------------------------------------
def _finite(row, key):
    try:
        return math.isfinite(float(row.get(key, float("nan"))))
    except (TypeError, ValueError):
        return False


def _max_consensus_groups(candidates, tolerance):
    """Find all distinct maximum-cardinality complete-link lambda intervals.

    A group is an interval of sorted lambda estimates with max(lambda)-min(lambda)
    <= tolerance. This avoids single-link chaining (A~B and B~C even if A !~ C).
    Distinct configurations count once because rows are already aggregated by
    (L,m,q). Multiple disjoint/equally large groups are retained as ambiguous.
    """
    ordered = sorted(
        candidates, key=lambda r: (r["lambda_phy"], r["L"], r["m"], r["q"])
    )
    windows = {}
    left = 0
    for right in range(len(ordered)):
        while (
            ordered[right]["lambda_phy"] - ordered[left]["lambda_phy"]
            > tolerance + 1e-15
        ):
            left += 1
        group = ordered[left : right + 1]
        if group:
            key = tuple(sorted((r["L"], r["m"], r["q"]) for r in group))
            windows[key] = group
    if not windows:
        return []
    max_size = max(len(g) for g in windows.values())
    return [g for g in windows.values() if len(g) == max_size]


def _candidate_rank(row, median_lambda):
    """Parsimony first; derivative/restart diagnostics resolve complexity ties."""

    def val(key, default=float("inf")):
        return float(row[key]) if _finite(row, key) else default

    return (
        int(row["n_par"]),
        val("dlc"),
        val("spread"),
        abs(float(row["lambda_phy"]) - median_lambda),
        val("nmse_val"),
        val("bic"),
        int(row["L"]),
        int(row["m"]),
        int(row["q"]),
    )


def screen_and_select(rows, thr, tau, allow_fallback=False, lg=log.info):
    """Run adequacy -> reproducibility -> cross-model consensus -> parsimony.

    `allow_fallback` only affects legacy modes. Consensus mode deliberately does
    not force a winner when the evidence is insufficient or tied/ambiguous.
    """
    for row in rows:
        row["status"] = "pending"
        row["selected"] = False
        row["consensus_member"] = False
        row["consensus_distance"] = float("nan")
        row["consensus_support"] = 0
        row["reproducibility"] = "untested"

    valid = [
        r for r in rows if all(_finite(r, k) for k in ("nmse_val", "bic", "lambda_phy"))
    ]
    for row in rows:
        if row not in valid:
            row["status"] = "nofit"

    nmse_min = min((r["nmse_val"] for r in valid), default=float("nan"))
    nmse_cut = (
        max(thr["nmse_rel"] * nmse_min, thr["nmse_floor"]) if valid else float("nan")
    )
    nmse_ok = []
    for row in valid:
        if row["nmse_val"] <= nmse_cut:
            nmse_ok.append(row)
        else:
            row["status"] = "nmse"

    bic_ref = min((r["bic"] for r in nmse_ok), default=float("nan"))
    bic_ok = []
    for row in nmse_ok:
        if thr.get("use_bic_screen", True) and row["bic"] > bic_ref + thr["bic_delta"]:
            row["status"] = "bic"
        else:
            bic_ok.append(row)

    dlc_ok = []
    for row in bic_ok:
        if not _finite(row, "dlc") or row["dlc"] > thr["dlc_max"]:
            row["status"] = "dlc"
        else:
            dlc_ok.append(row)

    reproducible = []
    unknown_spread = 0
    for row in dlc_ok:
        if _finite(row, "spread"):
            if row["spread"] <= thr["spread_max"]:
                row["reproducibility"] = "pass"
                reproducible.append(row)
            else:
                row["reproducibility"] = "fail"
                row["status"] = "spread"
        else:
            # One polished restart cannot establish spread, but also cannot prove
            # excessive instability. Keep it with an explicit untested label.
            row["reproducibility"] = "untested"
            row["status"] = "spread-untested"
            reproducible.append(row)
            unknown_spread += 1

    # Retain the old grid-neighbour statistic as a diagnostic in consensus
    # mode, and as the legacy hard gate for the optional old selection modes.
    stable_pool = (
        lamb_stability(
            reproducible,
            rows,
            tau,
            radius=thr["stab_radius"],
            tol=thr["stab_tol"],
            floor=thr["stab_floor"],
            min_nb=thr["stab_min_nb"],
        )
        if reproducible
        else []
    )
    stable_ids = {id(r) for r in stable_pool}
    if thr.get("final_choice", "consensus") != "consensus":
        for row in reproducible:
            row["status"] = "ok" if id(row) in stable_ids else "unstable"

    counts = dict(
        total=len(rows),
        valid=len(valid),
        nmse_min=nmse_min,
        nmse_cut=nmse_cut,
        nmse_ok=len(nmse_ok),
        bic_ok=len(bic_ok),
        dlc_ok=len(dlc_ok),
        reproducible=len(reproducible),
        spread_untested=unknown_spread,
        consensus=0,
        consensus_groups=0,
        bic_ref=bic_ref,
    )
    lg(
        f"Screening 1a NMSE_val <= max({thr['nmse_rel']:g} * min({nmse_min:.2e}), "
        f"{thr['nmse_floor']:.2e}) = {nmse_cut:.2e}: kept {len(nmse_ok)}/{len(valid)}"
    )
    if thr.get("use_bic_screen", True):
        lg(
            f"Screening 1b BIC <= best({bic_ref:.1f}) + {thr['bic_delta']:g}: kept {len(bic_ok)}/{len(nmse_ok)}"
        )
    else:
        lg("Screening 1b BIC: DEACTIVATED (--no-bic-screen)")
    lg(f"Screening 2  DLC <= {thr['dlc_max']:g}: kept {len(dlc_ok)}/{len(bic_ok)}")
    lg(
        f"Screening 3  restart spread <= {thr['spread_max']:g}: kept {len(reproducible)}/{len(dlc_ok)} "
        f"({unknown_spread} untested because only one finite polished restart)"
    )

    choice = thr.get("final_choice", "consensus")
    flag = None
    if choice == "consensus":
        groups = _max_consensus_groups(reproducible, thr["consensus_tol"])
        counts["consensus_groups"] = len(groups)
        if not groups:
            lg("Consensus: no eligible configurations")
            return None, counts
        max_support = len(groups[0])
        counts["consensus"] = max_support
        if max_support < thr["min_consensus"]:
            lg(
                f"Consensus: largest group has {max_support} configurations; "
                f"minimum required is {thr['min_consensus']} -> no robust estimate"
            )
            for row in reproducible:
                row["status"] = "no-consensus"
            return None, counts
        if len(groups) > 1:
            lg(
                f"Consensus: {len(groups)} distinct groups tie at support={max_support}; "
                "selection is ambiguous -> no forced estimate"
            )
            for row in reproducible:
                row["status"] = "consensus-ambiguous"
            return None, counts

        group = groups[0]
        lambdas = [float(r["lambda_phy"]) for r in group]
        med = float(np.median(lambdas))
        lo, hi = min(lambdas), max(lambdas)
        for row in reproducible:
            if row in group:
                row["consensus_member"] = True
                row["consensus_distance"] = abs(row["lambda_phy"] - med)
                row["consensus_support"] = len(group)
                row["status"] = "consensus"
            else:
                row["status"] = "outside-consensus"
        best = min(group, key=lambda r: _candidate_rank(r, med))
        best.update(
            consensus_lambda_median=med,
            consensus_lambda_min=lo,
            consensus_lambda_max=hi,
            consensus_lambda_range=hi - lo,
            consensus_support=len(group),
            consensus_group=[
                {
                    "L": r["L"],
                    "m": r["m"],
                    "q": r["q"],
                    "n_par": r["n_par"],
                    "lambda_phy": r["lambda_phy"],
                    "nmse_val": r["nmse_val"],
                    "dlc": r["dlc"],
                    "spread": r["spread"],
                }
                for r in sorted(
                    group, key=lambda r: (r["lambda_phy"], r["L"], r["m"], r["q"])
                )
            ],
        )
        best["status"] = "ok"
        best["fallback"] = None
        best["selected"] = True
        counts["consensus_median"] = med
        counts["consensus_min"] = lo
        counts["consensus_max"] = hi
        lg(
            f"Consensus    |lambda_i-lambda_j| <= {thr['consensus_tol']:g}: "
            f"support {len(group)} configs; median={med:+.6f}, range=[{lo:+.6f}, {hi:+.6f}]"
        )
        lg(
            f"Parsimony    selected smallest p={best['n_par']} within consensus "
            f"(L={best['L']}, m={best['m']}, q={best['q']})"
        )
        return best, counts

    # Optional legacy selection modes, kept to make comparisons possible.
    if choice in ("simplest", "bic", "stability"):
        # Preserve the original semantics: legacy modes first require the old
        # grid-neighbour stability test. The fallback sequence is explicit.
        pool = stable_pool
        if not pool and allow_fallback:
            for fallback_pool, fallback_name in (
                (reproducible, "stability"),
                (dlc_ok, "spread"),
                (bic_ok, "dlc"),
                (nmse_ok, "bic"),
                (valid, "nmse"),
            ):
                if fallback_pool:
                    pool, flag = fallback_pool, fallback_name
                    log.warning(
                        "No configuration passed every legacy screening: FALLBACK "
                        "to the previous candidate pool before '%s'",
                        fallback_name,
                    )
                    break

        def sort_metric(row, name):
            return float(row[name]) if _finite(row, name) else float("inf")

        if choice == "simplest":
            best = (
                min(
                    pool,
                    key=lambda r: (
                        r["n_par"],
                        r["m"],
                        r["q"],
                        r["L"],
                        sort_metric(r, "bic"),
                    ),
                )
                if pool
                else None
            )
        elif choice == "bic":
            best = min(pool, key=lambda r: sort_metric(r, "bic")) if pool else None
        else:
            best = (
                min(
                    pool,
                    key=lambda r: (
                        sort_metric(r, "stab_rel"),
                        sort_metric(r, "spread"),
                        sort_metric(r, "dlc"),
                        r["n_par"],
                        r["m"],
                        r["q"],
                        r["L"],
                        sort_metric(r, "bic"),
                    ),
                )
                if pool
                else None
            )
    else:
        raise ValueError(f"Unknown final-choice mode: {choice}")

    if best is None:
        return None, counts
    best["selected"] = True
    best["fallback"] = flag
    best["status"] = "ok" if flag is None else "fallback"
    return best, counts


# ----------------------------------------------------------------------------
# Grid search and single-file processing
# ----------------------------------------------------------------------------
def build_grid(T, n_split, lags, ms, qs, min_val=20):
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
    for (L, m, q), candidates in per_combo.items():
        candidates.sort(key=lambda v: v[0])
        for rank, (_, _, theta) in enumerate(candidates[:topk]):
            ptasks.append((L, m, q, rank, theta))
    ptasks.sort(key=lambda t: -n_params(t[2], t[1]))
    lg(
        f"Stage 1/2 done in {time.time() - t0:.1f}s: {len(per_combo)}/{len(combos)} configs "
        "with at least one finite start"
    )
    lg(
        f"Stage 2/2 polishing: {len(ptasks)} model(s) (top {topk} per config), "
        f"long LM ({cfg['polish_nfev']} evals max) + NMSE/BIC/DLC/lambda"
    )
    t0 = time.time()
    res2 = _run_tasks(_polish_task, ptasks, x, cfg, workers, "  polishing", lg)
    lg(f"Stage 2/2 done in {time.time() - t0:.1f}s")
    out = {}
    for row in res2:
        out.setdefault((row["L"], row["m"], row["q"]), []).append(row)
    return out


def process_one_file(filepath, args, lags, ms, qs, quiet=False):
    lg = log.debug if quiet else log.info
    x_raw = load_series(filepath, key=args.key, column=args.column)
    n_raw = len(x_raw)
    if args.auto_dt:
        inferred_dt, inferred_dec = infer_dt_decimate(filepath, n_raw)
    else:
        inferred_dt, inferred_dec = 1.0, 1
    dt = float(args.dt) if args.dt is not None else inferred_dt
    decimate = max(1, int(args.decimate)) if args.decimate is not None else inferred_dec
    x = x_raw[::decimate]
    T = len(x)
    n_split = int(round(args.train_frac * T))
    if n_split <= 1 or n_split >= T:
        raise ValueError(f"Invalid train fraction {args.train_frac} for T={T}")
    mu, std = float(np.mean(x[:n_split])), float(np.std(x[:n_split]))
    if std == 0.0 or not np.isfinite(std):
        raise ValueError(f"{filepath}: series is constant (std=0)")
    x = (x - mu) / std
    tau = dt * decimate
    combos = build_grid(T, n_split, lags, ms, qs)
    if not combos:
        raise ValueError(
            f"{filepath}: no valid (L,m,q) combinations fit T={T} points "
            f"(train={n_split}, val={T - n_split})."
        )
    lg(f"Input    : {filepath}")
    lg(
        f"Series   : T={T} (raw {n_raw}, decimate={decimate}) | dt={dt:g} | tau=dt*d={tau:g}"
    )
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
        nmse_floor=args.nmse_floor,
        bic_delta=args.bic_delta,
        dlc_max=args.dlc_max,
        spread_max=args.spread_max,
        consensus_tol=args.consensus_tol,
        min_consensus=args.min_consensus,
        stab_tol=args.stab_tol,
        stab_floor=args.stab_floor,
        stab_radius=args.stab_radius,
        stab_min_nb=args.stab_min_neighbors,
        use_bic_screen=not args.no_bic_screen,
        final_choice=args.final_choice,
    )
    polished = fit_and_estimate(x, combos, fit_cfg, args.workers, starts, topk, lg=lg)

    # One row/config: representative is lowest training SSE (never validation SSE).
    # Spread is the range of lambda estimates across polished restarts.
    rows = []
    for L, m, q in sorted(combos):
        lst = sorted(
            (v for v in polished.get((L, m, q), []) if np.isfinite(v["S_train"])),
            key=lambda v: v["S_train"],
        )
        if not lst:
            continue
        rep = lst[0]
        lambdas = [v["lambda_phy"] for v in lst if np.isfinite(v["lambda_phy"])]
        spread = max(lambdas) - min(lambdas) if len(lambdas) > 1 else float("nan")
        rows.append(
            dict(
                L=L,
                m=m,
                q=q,
                n_par=n_params(q, m),
                S_train=rep["S_train"],
                nmse_train=rep["nmse_train"],
                nmse_val=rep["nmse_val"],
                bic=rep["bic"],
                dlc=rep["dlc"],
                dlc_scales=rep["dlc_scales"],
                lambda_phy=rep["lambda_phy"],
                spread=spread,
                n_restarts=len(lst),
            )
        )
    lg(f"Collected {len(rows)}/{len(combos)} configs with a finite fit")
    best, counts = screen_and_select(
        rows, thr, tau, allow_fallback=not args.no_fallback, lg=lg
    )
    if best is not None:
        lg(
            f"Selected : L={best['L']} m={best['m']} q={best['q']} (p={best['n_par']}) | "
            f"lambda_phy={best['lambda_phy']:+.5f} | BIC={best['bic']:.1f} | "
            f"DLC={best['dlc']:.3f} | status={best['status']}"
        )
    else:
        log.warning("%s: no robust configuration selected", os.path.basename(filepath))
    return dict(
        input=filepath,
        file=os.path.basename(filepath),
        T=T,
        n_split=n_split,
        dt=dt,
        decimate=decimate,
        tau=tau,
        thresholds=thr,
        counts=counts,
        selected=best,
        rows=rows,
    )


# ----------------------------------------------------------------------------
# Batch input / output
# ----------------------------------------------------------------------------
def collect_mat_files(folder, pattern="*.mat", recursive=False):
    matches = []
    if recursive:
        for root, _, filenames in os.walk(folder):
            for filename in filenames:
                if fnmatch.fnmatch(filename, pattern):
                    matches.append(os.path.join(root, filename))
    else:
        for filename in os.listdir(folder):
            full = os.path.join(folder, filename)
            if os.path.isfile(full) and fnmatch.fnmatch(filename, pattern):
                matches.append(full)
    return sorted(matches)


def _json_default(obj):
    return obj.item() if hasattr(obj, "item") else str(obj)


def _make_summary_row(payload):
    best = payload.get("selected")
    nan = float("nan")
    return dict(
        file=payload["file"],
        T=payload["T"],
        dt=payload["dt"],
        decimate=payload["decimate"],
        tau=payload["tau"],
        L=best["L"] if best else None,
        m=best["m"] if best else None,
        q=best["q"] if best else None,
        nmse_val=best["nmse_val"] if best else nan,
        bic=best["bic"] if best else nan,
        dlc=best["dlc"] if best else nan,
        lambda_phy=best["lambda_phy"] if best else nan,
        consensus_lambda_median=best.get("consensus_lambda_median", nan)
        if best
        else nan,
        consensus_support=best.get("consensus_support", 0) if best else 0,
        fallback=(best.get("fallback") or "") if best else "",
        error="",
    )


def _format_number(value, fmt, width):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "nan".rjust(width)
    return (format(v, fmt) if math.isfinite(v) else "nan").rjust(width)


def print_table(rows, max_rows=40):
    head = (
        "    L  m  q |  p  | NMSE_train  NMSE_val |      BIC |   DLC | lambda_phy | spread "
        "| stab_rel nb | consensus | status"
    )
    print("\n" + head)
    print("-" * len(head))
    ordered = sorted(
        rows, key=lambda r: r["bic"] if np.isfinite(r["bic"]) else float("inf")
    )
    shown = ordered if max_rows <= 0 else ordered[:max_rows]
    for r in shown:
        mark = "*" if r.get("selected") else " "
        spread = _format_number(r.get("spread"), ".4f", 6)
        stab = _format_number(r.get("stab_rel"), ".3f", 8)
        nb = r.get("stab_nb", "-")
        cons = "yes" if r.get("consensus_member") else "-"
        print(
            f"{mark} {r['L']:>2} {r['m']:>2} {r['q']:>2} | {r['n_par']:>3} | "
            f"{_format_number(r.get('nmse_train'), '.2e', 10)}  "
            f"{_format_number(r.get('nmse_val'), '.2e', 8)} | "
            f"{_format_number(r.get('bic'), '.1f', 8)} | "
            f"{_format_number(r.get('dlc'), '.3f', 5)} | "
            f"{_format_number(r.get('lambda_phy'), '+.5f', 10)} | {spread} | "
            f"{stab} {nb:>2} | {cons:^9s} | {r.get('status', '-')}"
        )
    if len(ordered) > len(shown):
        print(
            f"... {len(ordered) - len(shown)} more row(s) (use --table-rows 0 or JSON output)"
        )
    print("-" * len(head))


def run_single(filepath, args, lags, ms, qs):
    payload = process_one_file(filepath, args, lags, ms, qs, quiet=False)
    print_table(payload["rows"], args.table_rows)
    best = payload["selected"]
    if best is not None:
        print(
            f"Selected : L={best['L']}, m={best['m']}, q={best['q']} -> "
            f"lambda = {best['lambda_phy']:+.6f} per time unit "
            f"(NMSE_val={best['nmse_val']:.2e}, BIC={best['bic']:.1f}, "
            f"DLC={best['dlc']:.3f}, spread={best['spread']:.4f})"
        )
        if args.final_choice == "consensus":
            print(
                f"Consensus : median={best['consensus_lambda_median']:+.6f}, "
                f"range=[{best['consensus_lambda_min']:+.6f}, "
                f"{best['consensus_lambda_max']:+.6f}], "
                f"support={best['consensus_support']}"
            )
    else:
        print("No robust consensus / valid finite Lyapunov estimate produced.")
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, default=_json_default, allow_nan=True)
        log.info("Saved results to %s", args.out)


def run_batch(folder, args, lags, ms, qs):
    files = collect_mat_files(folder, pattern=args.pattern, recursive=args.recursive)
    if not files:
        raise SystemExit(f"No files matching '{args.pattern}' found in '{folder}'.")
    out_is_json = bool(args.out and args.out.lower().endswith(".json"))
    out_dir = None
    if args.out and not out_is_json:
        out_dir = args.out
        os.makedirs(out_dir, exist_ok=True)
    log.info(
        "Batch mode: %d file(s) in '%s' (pattern='%s')",
        len(files),
        folder,
        args.pattern,
    )
    log.info("=" * 88)
    t_batch = time.time()
    all_payloads, summary_rows = [], []
    for idx, fp in enumerate(files, 1):
        fname = os.path.basename(fp)
        stem = os.path.splitext(fname)[0]
        per_file_json = os.path.join(out_dir, f"{stem}.json") if out_dir else None
        tag = f"[{idx:3d}/{len(files)}] {fname:<28}"
        if args.resume and per_file_json and os.path.exists(per_file_json):
            with open(per_file_json, encoding="utf-8") as f:
                payload = json.load(f)
            best = payload.get("selected")
            lam_str = f"{best['lambda_phy']:+10.5f}" if best else "       nan"
            log.info("%s | RESUMED | lambda_phy=%s", tag, lam_str)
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
                with open(per_file_json, "w", encoding="utf-8") as f:
                    json.dump(
                        payload, f, indent=2, default=_json_default, allow_nan=True
                    )
            if best is not None:
                log.info(
                    "%s | tau=%-7g | (%d,%d,%2d) | NMSE_val=%.2e | BIC=%9.1f | "
                    "DLC=%.3f | lambda_phy=%+10.5f [%0.1fs]",
                    tag,
                    payload["tau"],
                    best["L"],
                    best["m"],
                    best["q"],
                    best["nmse_val"],
                    best["bic"],
                    best["dlc"],
                    best["lambda_phy"],
                    time.time() - t0,
                )
            else:
                log.info("%s | NO ROBUST ESTIMATE [%0.1fs]", tag, time.time() - t0)
        except Exception as exc:  # noqa: BLE001
            log.error("%s | ERROR: %s", tag, exc)
            summary_rows.append(
                dict(
                    file=fname,
                    T=None,
                    dt=None,
                    decimate=None,
                    tau=None,
                    L=None,
                    m=None,
                    q=None,
                    nmse_val=float("nan"),
                    bic=float("nan"),
                    dlc=float("nan"),
                    lambda_phy=float("nan"),
                    fallback="",
                    error=str(exc),
                )
            )
    log.info("=" * 88)
    log.info("Batch finished: %d files in %.1fs", len(files), time.time() - t_batch)
    if args.out:
        if out_is_json:
            os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "folder": folder,
                        "summary": summary_rows,
                        "results": all_payloads,
                    },
                    f,
                    indent=2,
                    default=_json_default,
                    allow_nan=True,
                )
            log.info("Saved batch JSON to %s", args.out)
        else:
            sum_json = os.path.join(out_dir, "batch_summary.json")
            sum_csv = os.path.join(out_dir, "batch_summary.csv")
            with open(sum_json, "w", encoding="utf-8") as f:
                json.dump(
                    summary_rows, f, indent=2, default=_json_default, allow_nan=True
                )
            if summary_rows:
                with open(sum_csv, "w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
                    writer.writeheader()
                    writer.writerows(summary_rows)
            log.info("Saved per-file JSONs, %s, and %s", sum_json, sum_csv)


# ----------------------------------------------------------------------------
# Command-line interface
# ----------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--input", required=True, help="Input file (.mat, .npy, .csv, .txt) OR folder"
    )
    p.add_argument(
        "--pattern", default="*.mat", help="Filename glob filter in batch folder mode"
    )
    p.add_argument(
        "--recursive", action="store_true", help="Search sub-folders in batch mode"
    )
    p.add_argument("--key", default=None, help="Variable name inside .mat file")
    p.add_argument(
        "--column", type=int, default=0, help="Column index if 2-D array (default 0)"
    )
    p.add_argument(
        "--auto-dt", action="store_true", help="Infer dt and decimate from filename"
    )
    p.add_argument(
        "--dt",
        type=float,
        default=None,
        help="Sampling interval (default 1 unless --auto-dt)",
    )
    p.add_argument(
        "--decimate", type=int, default=None, help="Keep every d-th sample (default 1)"
    )

    grid = p.add_argument_group("hyperparameter grid")
    grid.add_argument(
        "--max-l", type=int, default=2, help="Max lag L if --lags not given"
    )
    grid.add_argument(
        "--max-m",
        type=int,
        default=4,
        help="Max embedding dimension m if --ms not given",
    )
    grid.add_argument(
        "--max-q", type=int, default=10, help="Max hidden neurons q if --qs not given"
    )
    grid.add_argument(
        "--lags", type=int, nargs="+", default=None, help="Explicit list of L values"
    )
    grid.add_argument(
        "--ms", type=int, nargs="+", default=None, help="Explicit list of m values"
    )
    grid.add_argument(
        "--qs", type=int, nargs="+", default=None, help="Explicit list of q values"
    )
    grid.add_argument(
        "--activation", choices=["tanh", "logistic", "sigmoid"], default="tanh"
    )

    opt = p.add_argument_group("optimization")
    opt.add_argument(
        "--search",
        choices=["screen", "full"],
        default="screen",
        help="screen: short LM then polish top-k starts; full: polish all starts",
    )
    opt.add_argument(
        "--starts", type=int, default=10, help="Random starts per configuration"
    )
    opt.add_argument(
        "--rf-cand", type=int, default=30, help="Random-feature candidates per start"
    )
    opt.add_argument(
        "--screen-nfev", type=int, default=300, help="Max LM evals in screening stage"
    )
    opt.add_argument("--screen-tol", type=float, default=1e-10)
    opt.add_argument(
        "--topk", type=int, default=2, help="Top starts polished per configuration"
    )
    opt.add_argument(
        "--polish-nfev", type=int, default=2000, help="Max LM evals in polishing stage"
    )
    opt.add_argument("--polish-tol", type=float, default=1e-12)
    opt.add_argument("--seed", type=int, default=0)
    opt.add_argument("--workers", type=int, default=available_cpus())

    sel = p.add_argument_group(
        "selection: adequacy, reproducibility and lambda consensus"
    )
    sel.add_argument(
        "--train-frac", type=float, default=0.7, help="Training fraction (default 0.7)"
    )
    sel.add_argument(
        "--nmse-rel",
        type=float,
        default=50.0,
        help="Keep NMSE_val <= max(this * best NMSE_val, --nmse-floor); default 50",
    )
    sel.add_argument(
        "--nmse-floor",
        type=float,
        default=0.0,
        help="Absolute NMSE adequacy floor; cutoff=max(nmse-rel*best, floor). Default 0",
    )
    sel.add_argument(
        "--bic-delta",
        type=float,
        default=float("inf"),
        help="Optional BIC screen: keep BIC <= best BIC + delta; default inf",
    )
    sel.add_argument(
        "--no-bic-screen",
        action="store_true",
        help="Deactivate BIC filter (BIC remains reported)",
    )
    sel.add_argument(
        "--dlc-max",
        type=float,
        default=0.10,
        help="Maximum local derivative consistency score (default 0.10)",
    )
    sel.add_argument(
        "--dlc-scales",
        type=float,
        nargs="+",
        default=[0.05, 0.1, 0.2, 0.4],
        help="Neighbourhood radii as fractions of attractor RMS radius",
    )
    sel.add_argument(
        "--dlc-theiler",
        type=int,
        default=None,
        help="Theiler window in samples (default m*L)",
    )
    sel.add_argument("--dlc-max-states", type=int, default=1000)
    sel.add_argument("--dlc-max-pairs", type=int, default=20000)
    sel.add_argument("--dlc-min-pairs", type=int, default=30)
    sel.add_argument(
        "--spread-max",
        type=float,
        default=0.10,
        help="Reject a configuration when the lambda range across polished restarts exceeds this (default 0.10)",
    )
    sel.add_argument(
        "--consensus-tol",
        type=float,
        default=0.05,
        help="Absolute allowed range of lambda_phy within a consensus group (default 0.05)",
    )
    sel.add_argument(
        "--min-consensus",
        type=int,
        default=3,
        help="Minimum number of distinct configurations required for consensus (default 3)",
    )
    sel.add_argument(
        "--final-choice",
        choices=["consensus", "simplest", "bic", "stability"],
        default="consensus",
        help="consensus (default): largest lambda agreement group then simplest model; "
        "simplest/bic/stability retain legacy selection modes",
    )
    # Legacy neighbour-stability settings are retained for diagnostic columns and
    # optional --final-choice stability; they do not gate consensus selection.
    sel.add_argument("--stab-tol", type=float, default=0.25)
    sel.add_argument("--stab-floor", type=float, default=0.05)
    sel.add_argument("--stab-radius", type=int, default=1)
    sel.add_argument("--stab-min-neighbors", type=int, default=1)
    sel.add_argument(
        "--no-fallback",
        action="store_true",
        help="Legacy modes: do not fall back when their final screen rejects all candidates",
    )

    out = p.add_argument_group("output and logging")
    out.add_argument(
        "--out", default=None, help="Output JSON file or batch output directory"
    )
    out.add_argument(
        "--resume",
        action="store_true",
        help="Batch mode: skip files with existing JSON",
    )
    out.add_argument(
        "--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"], default="INFO"
    )
    out.add_argument("--log-file", default=None, help="Also write log to this file")
    out.add_argument(
        "--table-rows", type=int, default=40, help="Rows in printed table; 0 = all"
    )
    return p.parse_args()


def main():
    args = parse_args()
    setup_logging(args.log_level, args.log_file)
    if args.train_frac <= 0.0 or args.train_frac >= 1.0:
        raise SystemExit("--train-frac must be strictly between 0 and 1")
    if args.nmse_rel <= 0 or args.nmse_floor < 0:
        raise SystemExit("--nmse-rel must be > 0 and --nmse-floor must be >= 0")
    if args.dlc_max < 0 or args.spread_max < 0 or args.consensus_tol < 0:
        raise SystemExit("--dlc-max, --spread-max and --consensus-tol must be >= 0")
    if args.min_consensus < 2:
        raise SystemExit("--min-consensus must be >= 2")
    if args.starts < 1 or args.rf_cand < 1 or args.topk < 1:
        raise SystemExit("--starts, --rf-cand and --topk must be >= 1")
    if args.workers < 1:
        raise SystemExit("--workers must be >= 1")
    lags = args.lags if args.lags is not None else list(range(1, args.max_l + 1))
    ms = args.ms if args.ms is not None else list(range(1, args.max_m + 1))
    qs = args.qs if args.qs is not None else list(range(1, args.max_q + 1))
    if any(v < 1 for v in lags + ms + qs):
        raise SystemExit("All L, m and q grid values must be positive integers")
    if os.path.isdir(args.input):
        run_batch(args.input, args, lags, ms, qs)
    elif os.path.isfile(args.input):
        run_single(args.input, args, lags, ms, qs)
    else:
        raise SystemExit(f"Input path does not exist: {args.input}")


if __name__ == "__main__":
    main()
