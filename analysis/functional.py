"""Functional data processing for the original Ghent, St Louis and es-fMRI releases."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import fftconvolve
from scipy.stats import gamma
from paths import DATA, WORK

MOT = ["trans_x", "trans_y", "trans_z", "rot_x", "rot_y", "rot_z"]


def normalize(x):
    x = x - x.mean(axis=0)
    sd = np.sqrt(np.sum(x * x, axis=0))
    good = sd > 1e-10
    return np.divide(x, sd, out=np.zeros_like(x), where=good), good


def block_fc(raw, seed, block, gsr):
    n = len(raw)
    k = int(np.floor(0.45 * n))
    take = raw[:k] if block == "early" else raw[-k:] if block == "late" else raw
    trend = np.linspace(-1.0, 1.0, len(take))
    design = np.c_[np.ones(len(take)), trend]
    resid = take - design @ np.linalg.lstsq(design, take, rcond=None)[0]
    if gsr:
        norm, _ = normalize(resid)
        extra = (seed[:34] == 0) & (seed[34:] == 0)
        if not np.any(extra):
            return np.full(68, np.nan)
        global_signal = norm[:, np.r_[extra, extra]].mean(axis=1)
        denom = np.dot(global_signal, global_signal)
        if denom > 1e-10:
            resid -= np.outer(global_signal, (global_signal @ resid) / denom)
    norm, valid = normalize(resid)
    y = norm @ seed
    if not valid[seed > 0].all() or np.linalg.norm(y) < 1e-10:
        return np.full(68, np.nan)
    fisher = np.arctanh(np.clip((norm.T @ y) / np.linalg.norm(y), -0.999999, 0.999999))
    fisher[~valid] = np.nan
    return fisher


def nuisance(c, indices, fd=0.5):
    m = c[MOT].fillna(0).to_numpy(dtype=float)
    dx = np.vstack([np.zeros((1, 6)), np.diff(m, axis=0)])
    idx = np.array(indices, int)
    fl = c.framewise_displacement.fillna(0).to_numpy()
    valid = idx[(idx >= 4) & np.isfinite(fl[idx]) & (fl[idx] <= fd)]
    t = np.linspace(-1, 1, len(c))
    design = np.column_stack([np.ones(len(c)), t, t * t, m, dx])
    return valid, design


def regressor(events, n, tr, lag=0.0):
    dt = 0.125
    end = n * tr
    grid = np.arange(0, end + 40, dt)
    # Pulse series, not an assumption that a new site is used at each pulse.
    stim = np.zeros_like(grid)
    ev = events[
        np.isfinite(events.onset)
        & (events.duration > 0)
        & (events.onset >= 0)
        & (events.onset < end)
    ]
    for a, b in ev[["onset", "duration"]].to_numpy():
        first = int(np.floor(a / dt))
        last = int(np.ceil((a + b) / dt))
        for j in range(first, min(len(stim), last)):
            stim[j] += max(0.0, min(a + b, (j + 1) * dt) - max(a, j * dt)) / dt
    htime = np.arange(0, 34, dt)
    hrf = gamma.pdf(htime, 6) - gamma.pdf(htime, 16) / 6
    wave = fftconvolve(stim, hrf)[: len(grid)] * dt
    design = np.interp(np.arange(n) * tr + 0.5 * tr - lag, grid, wave, left=0, right=0)
    if design.max() <= 0:
        return np.zeros(n), 0
    design /= design.max()
    cycles = int(np.sum(np.diff(np.r_[False, design > 0.4].astype(int)) > 0))
    return design, cycles


def estimate(y, cf, design, fd):
    ids, D = nuisance(cf, np.arange(len(y)), fd)
    if len(ids) < max(40, 0.60 * len(y)):
        return np.nan, len(ids), "motion or short run"
    X = D[ids]
    X = X[:, np.r_[True, X[:, 1:].std(0) > 1.0e-10]]
    use = design[ids]
    xr = use - X @ np.linalg.lstsq(X, use, rcond=1.0e-7)[0]
    if xr.std() < 0.08:
        return np.nan, len(ids), "insufficient independent design variation"
    yr = y[ids] - X @ np.linalg.lstsq(X, y[ids], rcond=1.0e-7)[0]
    beta = float(xr @ yr / (xr @ xr))
    return beta, len(ids), "usable"


def extract(
    method,
    source,
    seed_path,
    destination,
    *,
    key=None,
    events=None,
    confounds=None,
    tr=None,
    use_gsr=True,
):
    """Create a local functional endpoint from released time series or from the published stimulation design."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if method in {"ghent", "stl"}:
        if method == "ghent":
            if not key:
                raise ValueError(
                    "Supply the native MATLAB variable, for example PAT01T1_ROIts_DK68"
                )
            times = np.asarray(loadmat(source, variable_names=[key], simplify_cells=True)[key])
        else:
            times = np.load(source, allow_pickle=False)
        if times.ndim != 2 or times.shape[1] != 68:
            raise ValueError("Expected 68 cortical parcel time series")
        seed = np.loadtxt(seed_path, ndmin=1)
        if seed.shape != (68,) or np.any(seed < 0) or not np.isclose(seed.sum(), 1):
            raise ValueError("Expected 68 non-negative normalized baseline weights")
        f = pd.DataFrame({win: block_fc(times, seed, win, use_gsr) for win in ["early", "late"]})
        f.index.name = "parcel_index_zero_based"
        f.to_csv(destination)
    else:
        if events is None or confounds is None or tr is None:
            raise ValueError("Pass BIDS events, confounds and repetition time")
        ev = pd.read_csv(events, sep="\t")
        cf = pd.read_csv(confounds, sep="\t")
        receivers = np.load(source, allow_pickle=False)
        if receivers.ndim == 1:
            receivers = receivers[:, None]
        if len(receivers) != len(cf):
            raise ValueError("Receiver and confound frame counts differ")
        design, cycles = regressor(ev, len(cf), tr)
        rows = []
        for i, y in enumerate(receivers.T):
            if cycles < 2 or not np.isfinite(y).all() or np.median(y) <= 0:
                beta, count, why = np.nan, 0, "insufficient modulation or coverage"
            else:
                beta, count, why = estimate(100 * (y / np.median(y) - 1), cf, design, 0.5)
            rows.append(dict(receiver=i, beta=beta, frames=count, qc=why))
        pd.DataFrame(rows).to_csv(destination, index=False)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("method", choices=["ghent", "stl", "stim"])
    ap.add_argument("source", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--seed", type=Path)
    ap.add_argument("--key")
    ap.add_argument("--events", type=Path)
    ap.add_argument("--confounds", type=Path)
    ap.add_argument("--tr", type=float)
    ap.add_argument("--without-gsr", action="store_true")
    a = ap.parse_args()
    if a.method in {"ghent", "stl"} and not a.seed:
        ap.error("Resting-state analysis requires --seed")
    extract(
        a.method,
        a.source,
        a.seed,
        a.output,
        key=a.key,
        events=a.events,
        confounds=a.confounds,
        tr=a.tr,
        use_gsr=not a.without_gsr,
    )
