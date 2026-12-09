"""
dominant_period.py -- Estimate characteristic timescale / embedding delay of
time series (.mat file or folder of .mat files) and recommend --decimate and
--lags values for NLS_consensus.py / NLS.py.

Two delay-estimation methods are supported:
  --first-zero-crossing : First zero-crossing of the autocorrelation function (ACF).
  --AMI                 : First local minimum of Average Mutual Information (AMI).

If neither flag is passed (or both are passed), both methods are computed and
reported side by side.

Examples:
    # Single .mat file using ACF first zero-crossing
    python dominant_period.py --input frac_alea_EMD_2/IMF_4.mat \
        --key current_imf --first-zero-crossing

    # Single .mat file using Average Mutual Information
    python dominant_period.py --input frac_alea_EMD_2/IMF_4.mat \
        --key current_imf --AMI

    # Entire folder of .mat files, comparing both methods and saving JSON
    python dominant_period.py --input frac_alea_EMD_2 --key current_imf \
        --first-zero-crossing --AMI --out imf_params.json
"""

import argparse
import csv
import fnmatch
import json
import os
import sys

import numpy as np
import scipy.io


# ----------------------------------------------------------------------------
# Data loading (matches NLS.py conventions)
# ----------------------------------------------------------------------------
def load_series(path, key=None, column=0):
    """
    Load a 1-D float64 time series from .mat (v5/v7 or v7.3 HDF5), .npy, or text.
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
            import h5py  # MATLAB v7.3 HDF5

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


def collect_mat_files(folder, pattern="*.mat", recursive=False):
    """Sorted list of files in `folder` matching the glob `pattern`."""
    matches = []
    if recursive:
        for root, _, filenames in os.walk(folder):
            for fn in filenames:
                if fnmatch.fnmatch(fn, pattern):
                    matches.append(os.path.join(root, fn))
    else:
        for fn in os.listdir(folder):
            full = os.path.join(folder, fn)
            if os.path.isfile(full) and fnmatch.fnmatch(fn, pattern):
                matches.append(full)
    matches.sort()
    return matches


# ----------------------------------------------------------------------------
# Delay & dominant period estimators
# ----------------------------------------------------------------------------
def estimate_dominant_period_psd(x):
    """
    Dominant period (in samples) from the peak of the Hann-windowed periodogram.
    Useful as a reference alongside ACF / AMI.
    """
    n = len(x)
    x0 = x - np.mean(x)
    win = np.hanning(n)
    spec = np.abs(np.fft.rfft(x0 * win)) ** 2
    freqs = np.fft.rfftfreq(n, d=1.0)
    if len(spec) < 2:
        return float("nan")
    # Ignore DC (index 0)
    idx = int(np.argmax(spec[1:])) + 1
    f_peak = freqs[idx]
    return float(1.0 / f_peak) if f_peak > 0 else float("nan")


def compute_acf(x, max_lag):
    """Normalized autocorrelation function for lags 0..max_lag via FFT."""
    n = len(x)
    x0 = x - np.mean(x)
    var = float(np.dot(x0, x0))
    if var <= 0.0:
        raise ValueError("Series is constant (zero variance)")
    nfft = 1 << (2 * n - 1).bit_length()
    f = np.fft.rfft(x0, n=nfft)
    acf = np.fft.irfft(f * np.conj(f), n=nfft)[: max_lag + 1]
    acf /= acf[0]
    return acf


def delay_first_zero_crossing(x, max_lag):
    """
    Find the first zero-crossing of the autocorrelation function (ACF).

    Returns a dict with:
      tau       : recommended integer delay (>= 1)
      tau_exact : linearly interpolated zero-crossing lag (float)
      note      : diagnostic note if fallback was needed
    """
    acf = compute_acf(x, max_lag)
    note = ""

    # Look for first index k >= 1 where acf[k] <= 0
    neg = np.flatnonzero(acf[1:] <= 0.0)
    if len(neg) > 0:
        k = int(neg[0]) + 1
        y0, y1 = float(acf[k - 1]), float(acf[k])
        if y0 > 0.0 and y0 != y1:
            tau_exact = (k - 1) + y0 / (y0 - y1)
        else:
            tau_exact = float(k)
        tau = max(1, int(round(tau_exact)))
        return {"tau": tau, "tau_exact": float(tau_exact), "note": note}

    # Fallback 1: 1/e crossing
    e_cross = np.flatnonzero(acf[1:] <= np.exp(-1.0))
    if len(e_cross) > 0:
        k = int(e_cross[0]) + 1
        note = "no zero-crossing within max_lag; used 1/e crossing"
        return {"tau": k, "tau_exact": float(k), "note": note}

    # Fallback 2: first local minimum
    for k in range(1, max_lag):
        if acf[k] < acf[k - 1] and acf[k] <= acf[k + 1]:
            note = "no zero-crossing within max_lag; used first ACF local min"
            return {"tau": k, "tau_exact": float(k), "note": note}

    note = "ACF never crossed zero or reached a local min within max_lag"
    return {"tau": max_lag, "tau_exact": float(max_lag), "note": note}


def compute_ami(x, max_lag, n_bins=32):
    """
    Average Mutual Information I(tau) for lags 0..max_lag using equiprobable
    (quantile) bins, which is robust to skewed or heavy-tailed distributions.
    """
    n = len(x)
    # Quantile edges -> equiprobable bins
    edges = np.quantile(x, np.linspace(0.0, 1.0, n_bins + 1))
    # Ensure strictly increasing interior edges if there are ties
    interior = np.unique(edges[1:-1])
    b = np.digitize(x, interior, right=False)
    actual_bins = int(b.max()) + 1

    ami = np.zeros(max_lag + 1, dtype=np.float64)
    for tau in range(max_lag + 1):
        if tau == 0:
            b0 = b
            b1 = b
        else:
            b0 = b[:-tau]
            b1 = b[tau:]
        m = len(b0)
        if m == 0:
            ami[tau] = np.nan
            continue
        p0 = np.bincount(b0, minlength=actual_bins) / m
        p1 = np.bincount(b1, minlength=actual_bins) / m
        joint = (
            np.bincount(
                b0 * actual_bins + b1, minlength=actual_bins * actual_bins
            ).reshape(actual_bins, actual_bins)
            / m
        )

        nz = joint > 0
        denom = np.outer(p0, p1)
        ami[tau] = float(np.sum(joint[nz] * np.log(joint[nz] / denom[nz])))
    return ami


def delay_ami_first_min(x, max_lag, n_bins=32):
    """
    Find the first local minimum of Average Mutual Information I(tau).

    Returns a dict with:
      tau       : recommended integer delay (>= 1)
      tau_exact : float version of tau
      note      : diagnostic note if fallback was needed
    """
    ami = compute_ami(x, max_lag, n_bins=n_bins)
    note = ""

    # Check if lag 1 is already at the noise floor (e.g., white noise / fast map)
    if ami[0] > 0 and ami[1] < 0.05 * ami[0] and ami[1] <= ami[2]:
        return {"tau": 1, "tau_exact": 1.0, "note": "AMI drops to floor at lag 1"}

    for k in range(1, max_lag):
        if ami[k] < ami[k - 1] and ami[k] <= ami[k + 1]:
            return {"tau": k, "tau_exact": float(k), "note": note}

    # Fallback: 1/e drop from ami[0]
    if ami[0] > 0:
        below = np.flatnonzero(ami[1:] <= ami[0] * np.exp(-1.0))
        if len(below) > 0:
            k = int(below[0]) + 1
            note = "no interior AMI local min; used 1/e drop"
            return {"tau": k, "tau_exact": float(k), "note": note}

    k = int(np.nanargmin(ami[1:])) + 1
    note = "no interior AMI local min; used global min within max_lag"
    return {"tau": k, "tau_exact": float(k), "note": note}


# ----------------------------------------------------------------------------
# Recommendation logic for NLS_consensus.py
# ----------------------------------------------------------------------------
def recommend_nls_params(T, tau_star, target_lag=2, min_samples=500):
    """
    Convert an optimal embedding delay `tau_star` (in raw samples) into
    recommended `--decimate` and `--lags` arguments for NLS_consensus.py.

    Strategy:
      - In NLS.py / NLS_consensus.py, the effective embedding delay is d * L,
        where d = --decimate and L is in --lags.
      - For oversampled signals (large tau_star), decimating by d ≈ tau_star / target_lag
        keeps L compact (around target_lag, e.g. 1..3), avoids diagonal collapse,
        and prevents the relative NMSE filter from favoring L=1 over larger lags.
      - Decimation is capped so that the decimated series still has at least
        `min_samples` points (for 70/30 train/val + DLC).
    """
    tau_int = max(1, int(tau_star))
    max_dec = max(1, T // max(1, int(min_samples)))

    if tau_int <= target_lag:
        decimate = 1
        l_opt = tau_int
    else:
        dec_ideal = max(1, int(round(tau_int / float(target_lag))))
        decimate = min(dec_ideal, max_dec)
        l_opt = max(1, int(round(tau_int / float(decimate))))

    # Build a compact lag grid around l_opt (avoiding L=1 if l_opt >= 3 so
    # 1-step interpolation doesn't dominate a global relative NMSE filter)
    if l_opt == 1:
        lags = [1, 2, 3]
    elif l_opt == 2:
        lags = [1, 2, 3]
    elif l_opt <= 5:
        lags = sorted({max(1, l_opt - 1), l_opt, l_opt + 1})
    else:
        step = max(1, int(round(0.25 * l_opt)))
        lags = sorted({max(1, l_opt - step), l_opt, l_opt + step})

    # Alternative without decimation (--decimate 1)
    if tau_int == 1:
        lags_nodec = [1, 2, 3]
    elif tau_int == 2:
        lags_nodec = [1, 2, 3]
    else:
        step_nd = max(1, int(round(0.25 * tau_int)))
        lags_nodec = sorted({max(1, tau_int - step_nd), tau_int, tau_int + step_nd})

    T_eff = len(range(0, T, decimate))
    return {
        "decimate": int(decimate),
        "lags": lags,
        "l_opt": int(l_opt),
        "T_eff": int(T_eff),
        "lags_no_decimate": lags_nodec,
    }


def analyze_file(
    filepath,
    methods,
    key=None,
    column=0,
    max_lag=None,
    ami_bins=32,
    target_lag=2,
    min_samples=500,
):
    """Run requested delay estimator(s) on one file and return a structured dict."""
    x = load_series(filepath, key=key, column=column)
    T = len(x)
    mlag = max_lag if max_lag is not None else min(500, max(10, T // 10))
    mlag = min(mlag, T - 2)

    period_psd = estimate_dominant_period_psd(x)
    results = {}

    if "acf" in methods:
        info = delay_first_zero_crossing(x, mlag)
        rec = recommend_nls_params(
            T, info["tau"], target_lag=target_lag, min_samples=min_samples
        )
        results["first_zero_crossing"] = {
            **info,
            "est_period_4tau": 4.0 * info["tau_exact"],
            **rec,
        }

    if "ami" in methods:
        info = delay_ami_first_min(x, mlag, n_bins=ami_bins)
        rec = recommend_nls_params(
            T, info["tau"], target_lag=target_lag, min_samples=min_samples
        )
        results["AMI"] = {
            **info,
            "est_period_4tau": 4.0 * info["tau_exact"],
            **rec,
        }

    return {
        "file": os.path.basename(filepath),
        "input": filepath,
        "T": T,
        "period_psd": period_psd,
        "methods": results,
    }


# ----------------------------------------------------------------------------
# CLI formatting & entry point
# ----------------------------------------------------------------------------
def _fmt_lags(lags):
    return " ".join(str(v) for v in lags)


def print_summary_table(records, methods):
    method_keys = []
    if "acf" in methods:
        method_keys.append(("first_zero_crossing", "ACF-0"))
    if "ami" in methods:
        method_keys.append(("AMI", "AMI"))

    header = (
        f"{'file':<24} | {'T':>6} | {'P_psd':>6} | {'method':<6} | "
        f"{'tau*':>5} | {'--decimate':>10} | {'--lags':<12} | {'T_eff':>6} | "
        f"{'alt (--decimate 1 --lags ...)':<28} | note"
    )
    print("\n" + header)
    print("-" * len(header))
    for rec in records:
        if "error" in rec:
            print(f"{rec['file']:<24} | ERROR: {rec['error']}")
            continue
        p_str = f"{rec['period_psd']:.1f}" if np.isfinite(rec["period_psd"]) else "nan"
        for mkey, mlabel in method_keys:
            m = rec["methods"][mkey]
            lags_s = _fmt_lags(m["lags"])
            alt_s = f"--decimate 1 --lags {_fmt_lags(m['lags_no_decimate'])}"
            print(
                f"{rec['file']:<24} | {rec['T']:>6} | {p_str:>6} | {mlabel:<6} | "
                f"{m['tau']:>5} | {m['decimate']:>10} | {lags_s:<12} | {m['T_eff']:>6} | "
                f"{alt_s:<28} | {m['note']}"
            )
    print("-" * len(header))


def print_cli_suggestions(records, methods, key):
    """Print ready-to-run NLS_consensus.py command snippets."""
    key_arg = f" --key {key}" if key else ""
    method_keys = []
    if "acf" in methods:
        method_keys.append(("first_zero_crossing", "ACF first zero-crossing"))
    if "ami" in methods:
        method_keys.append(("AMI", "AMI first local minimum"))

    print("\nSuggested NLS_consensus.py commands:")
    for rec in records:
        if "error" in rec:
            continue
        for mkey, mlabel in method_keys:
            m = rec["methods"][mkey]
            cmd = (
                f"python NLS_consensus.py --input {rec['input']}{key_arg} "
                f"--decimate {m['decimate']} --lags {_fmt_lags(m['lags'])} "
                f"--ms 2 3 4 5 6 --qs 2 3 4 5 6 8 10 "
                f"--activation tanh --search screen --final-choice consensus"
            )
            print(f"  [{rec['file']} | {mlabel}]")
            print(f"    {cmd}")


def parse_args():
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
        "--recursive", action="store_true", help="Search sub-folders in folder mode"
    )
    p.add_argument("--key", default=None, help="Variable name inside .mat file")
    p.add_argument(
        "--column", type=int, default=0, help="Column index if 2-D array (default 0)"
    )

    m = p.add_argument_group("delay estimation method (choose one or both)")
    m.add_argument(
        "--first-zero-crossing",
        action="store_true",
        help="Estimate delay from the first zero-crossing of the autocorrelation function",
    )
    m.add_argument(
        "--AMI",
        action="store_true",
        help="Estimate delay from the first local minimum of Average Mutual Information",
    )

    t = p.add_argument_group("tuning & output")
    t.add_argument(
        "--max-lag",
        type=int,
        default=None,
        help="Maximum lag (in samples) to search (default: min(500, T // 10))",
    )
    t.add_argument(
        "--ami-bins",
        type=int,
        default=32,
        help="Number of quantile bins for AMI calculation (default: 32)",
    )
    t.add_argument(
        "--target-lag",
        type=int,
        default=2,
        help="Desired optimal lag L after decimation (default: 2 -> grid around L=1..3)",
    )
    t.add_argument(
        "--min-samples",
        type=int,
        default=500,
        help="Minimum series length T_eff preserved after decimation (default: 500)",
    )
    t.add_argument(
        "--no-commands",
        action="store_true",
        help="Suppress printing the suggested NLS_consensus.py commands",
    )
    t.add_argument(
        "--out",
        default=None,
        help="Optional output path (.json or .csv) to save the parameter table",
    )
    return p.parse_args()


def save_output(out_path, records):
    out_dir = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(out_dir, exist_ok=True)
    if out_path.lower().endswith(".csv"):
        rows = []
        for rec in records:
            if "error" in rec:
                rows.append({"file": rec["file"], "error": rec["error"]})
                continue
            for mkey, m in rec["methods"].items():
                rows.append(
                    {
                        "file": rec["file"],
                        "input": rec["input"],
                        "T": rec["T"],
                        "period_psd": rec["period_psd"],
                        "method": mkey,
                        "tau": m["tau"],
                        "tau_exact": m["tau_exact"],
                        "decimate": m["decimate"],
                        "lags": _fmt_lags(m["lags"]),
                        "T_eff": m["T_eff"],
                        "lags_no_decimate": _fmt_lags(m["lags_no_decimate"]),
                        "note": m["note"],
                        "error": "",
                    }
                )
        if rows:
            fieldnames = list(rows[0].keys())
            with open(out_path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fieldnames)
                w.writeheader()
                w.writerows(rows)
    else:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2)
    print(f"\nSaved results to {out_path}")


def main():
    args = parse_args()

    methods = []
    if args.first_zero_crossing:
        methods.append("acf")
    if args.AMI:
        methods.append("ami")
    if not methods:
        # Default to running both so the user can compare immediately
        methods = ["acf", "ami"]

    if os.path.isdir(args.input):
        files = collect_mat_files(
            args.input, pattern=args.pattern, recursive=args.recursive
        )
        if not files:
            sys.exit(f"No files matching '{args.pattern}' found in '{args.input}'.")
    elif os.path.isfile(args.input):
        files = [args.input]
    else:
        sys.exit(f"Input path does not exist: {args.input}")

    records = []
    for fp in files:
        try:
            rec = analyze_file(
                fp,
                methods=methods,
                key=args.key,
                column=args.column,
                max_lag=args.max_lag,
                ami_bins=args.ami_bins,
                target_lag=args.target_lag,
                min_samples=args.min_samples,
            )
            records.append(rec)
        except Exception as exc:  # noqa: BLE001
            records.append(
                {"file": os.path.basename(fp), "input": fp, "error": str(exc)}
            )

    print_summary_table(records, methods)
    if not args.no_commands:
        print_cli_suggestions(records, methods, args.key)
    if args.out:
        save_output(args.out, records)


if __name__ == "__main__":
    main()
