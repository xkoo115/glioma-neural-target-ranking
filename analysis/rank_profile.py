"""Functional profile estimation. Region and subject identifiers are never covariates."""

import numpy as np
from scipy.stats import chi2

GRID = [0.0, 0.125, 0.5, 1.0, 2.0, 8.0]
MIX = [0.0, 0.25, 0.5, 0.75, 1.0]


def noise(half1, half2, frames, fallback):
    ok = np.isfinite(half1) & np.isfinite(half2)
    if ok.sum() >= 4:
        variance = np.median((half1[ok] - half2[ok]) ** 2) / (4 * chi2.ppf(0.5, 1))
    else:
        variance = fallback
    return max(float(variance), 1 / max(1, frames - 3))


def combine(early, references, var, multiplier, diagonal=False):
    """Rank the same profile regardless of the menu later offered to the decision rule."""
    early = np.asarray(early, float)
    references = np.asarray(references, float)
    valid = np.isfinite(early) & (np.isfinite(references).sum(axis=0) >= 4)
    out = np.full_like(early, np.nan)
    if not valid.any():
        return out
    if multiplier == 0.0:
        out[valid] = early[valid]
        return out
    observed = references[:, valid]
    known = np.isfinite(observed)
    n = known.sum(axis=0)
    mean = np.nansum(observed, axis=0) / n
    # Columnwise centering and denominator adjustment keep the covariance PSD
    # when reference brains do not cover every receiver.
    centered = np.where(known, observed - mean, 0.0) / np.sqrt(n - 1)
    covariance = centered.T @ centered
    diagonal_var = np.diag(covariance).copy()
    base = np.diag(diagonal_var) if diagonal else (covariance + np.diag(diagonal_var)) / 2.0
    base += np.eye(len(mean)) * 1e-5
    residual = early[valid] - mean
    out[valid] = mean + base @ np.linalg.solve(
        base + multiplier * var * np.eye(len(mean)), residual
    )
    return out


def differences(scores, ref, mask, threshold=0.10):
    valid = np.flatnonzero(mask & np.isfinite(scores) & np.isfinite(ref))
    i, j = np.triu_indices(len(valid), 1)
    i, j = valid[i], valid[j]
    ok = np.abs(ref[i] - ref[j]) > threshold
    return i[ok], j[ok]


def signed(values, tol=1e-10):
    return np.where(np.abs(values) > tol, np.sign(values), 0.0)


def order_credit(pred_delta, truth_delta):
    return (1.0 + signed(pred_delta) * signed(truth_delta)) / 2.0


def loss_at_pick(score, truth, available):
    good = available & np.isfinite(score) & np.isfinite(truth)
    if good.sum() < 2:
        return np.nan
    pred, values = score[good], truth[good]
    return float(values.max() - values[pred >= pred.max() - 1e-10].mean())
