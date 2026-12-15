"""Autocorrelation-robust significance for lagged cross-correlation scans.

``lagged_cross_correlation``'s per-lag p-values (``scipy.stats.pearsonr``)
assume every week is an independent observation. Weekly epidemiological
series are nothing like that: a deseasonalized flu residual that is high this
week is very likely to be high next week too, so 200 weeks of data carry the
information of far fewer independent points. Treating them as independent
makes p-values many orders of magnitude too small (flu wastewater: ~2e-25
naive vs ~1e-9 with an effective-sample-size adjustment), and it lets weak,
slowly-wandering drivers look "significant" by accident. Benjamini-Hochberg
correction (``multiple_comparisons.summarize_scan``) does not fix this -- it
corrects for *how many* tests were run, not for each test being overconfident.

This module provides two complementary corrections:

- **Effective sample size** (Bartlett, 1935 / Bayley & Hammersley, 1946):
  ``n_eff = n / (1 + 2 * sum_k acf_x(k) * acf_y(k))``. A quick analytic
  adjustment for the *single* reported lag; it does not account for the lag
  having been chosen as the best of many.
- **Circular-shift permutation test**: rotate the driver's residual series by
  a random offset (at least ``min_shift`` weeks, so the true alignment is
  destroyed) while keeping its own autocorrelation intact, rescan every lag,
  and record the largest ``|r|``. The p-value is how often a scrambled
  driver's *best* lag beats the real driver's best lag. Because the statistic
  is the max over the whole lag range, this also accounts for lag selection.
  This is the headline robust test; ``robust_scan`` then applies
  Benjamini-Hochberg across drivers on top of it.

The test is exact: every allowed rotation is tried (a series of ``n`` weeks
only has ``n - 2 * min_shift + 1`` of them; very long series are subsampled
to ``n_perm``). The smallest achievable p-value is therefore
``1 / (n_shifts + 1)`` -- about 0.007 for ~200 weeks of wastewater -- and a
result at that floor means "stronger than every shifted copy", not "p = 0".
``null_max`` reports how close the strongest shifted copy came; a real
correlation only a hair above it is a fragile result even at the floor.

Circular shifting assumes the series are roughly stationary, which the
deseasonalized residuals this project tests are. On raw, random-walk-like
series (``deseasonalize=False``) the wrap-around seam makes the test less
reliable -- in simulation it fired ~20% of the time on unrelated near-random
walks, vs ~5% with deseasonalizing on.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from src.analysis.correlate import prepare_pair


@dataclass
class RobustCorrResult:
    """Autocorrelation-robust significance of a driver's best lag."""

    best_lag: int
    best_corr: float
    n: int                 # weeks with both series present at the best lag
    n_eff: float           # effective number of independent weeks at the best lag
    bartlett_pvalue: float  # best lag only, n_eff-adjusted; ignores lag selection
    permutation_pvalue: float  # max-|r| over all lags vs circular-shift null
    n_perm: int            # distinct circular shifts actually tested
    null_max: float        # largest |r| any shifted copy reached (best-lag)


def _acf(z: np.ndarray, k: int) -> float:
    z = z - z.mean()
    denom = float(np.sum(z * z))
    if denom == 0 or k >= len(z):
        return 0.0
    return float(np.sum(z[:-k] * z[k:]) / denom)


def effective_sample_size(x, y, max_acf_lag: int | None = None) -> float:
    """Bartlett effective sample size for the correlation of ``x`` and ``y``.

    ``n_eff = n / (1 + 2 * sum_{k=1..K} acf_x(k) * acf_y(k))``, with ``K``
    defaulting to ``n // 4`` (capped at 26 weeks). Clamped to ``[3, n]`` so a
    negative autocorrelation product can't inflate it past the real ``n``.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    if n != len(y):
        raise ValueError("x and y must be the same length.")
    if max_acf_lag is None:
        max_acf_lag = min(26, n // 4)
    inflation = 1 + 2 * sum(_acf(x, k) * _acf(y, k) for k in range(1, max_acf_lag + 1))
    return float(np.clip(n / max(inflation, 1e-9), 3, n))


def _pvalue_from_r(r: float, n_eff: float) -> float:
    if not np.isfinite(r) or abs(r) >= 1 or n_eff <= 2:
        return float("nan") if not np.isfinite(r) else 0.0
    t = r * np.sqrt((n_eff - 2) / (1 - r * r))
    return float(2 * stats.t.sf(abs(t), n_eff - 2))


def _lagged_corrs(X: np.ndarray, y: np.ndarray, lags: list[int]) -> np.ndarray:
    """Pearson r of each row of ``X`` (driver copies) vs ``y`` at every lag.

    NaN-aware: each (row, lag) uses only the weeks where both sides are
    present. Returns shape ``(len(X), len(lags))``. Same convention as
    ``lagged_cross_correlation``: driver at t vs response at t + lag.
    """
    n = X.shape[1]
    out = np.empty((X.shape[0], len(lags)))
    for j, lag in enumerate(lags):
        xs = X[:, max(0, -lag): n - max(0, lag)]
        ys = np.broadcast_to(y[max(0, lag): n - max(0, -lag)], xs.shape)
        m = ~(np.isnan(xs) | np.isnan(ys))
        cnt = m.sum(axis=1)
        x0, y0 = np.where(m, xs, 0.0), np.where(m, ys, 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            mx = x0.sum(axis=1) / cnt
            my = y0.sum(axis=1) / cnt
            xc = np.where(m, xs - mx[:, None], 0.0)
            yc = np.where(m, ys - my[:, None], 0.0)
            out[:, j] = (xc * yc).sum(axis=1) / np.sqrt((xc * xc).sum(axis=1) * (yc * yc).sum(axis=1))
        out[cnt < 3, j] = np.nan
    return np.nan_to_num(out, nan=0.0)


def robust_lagged_correlation(
    driver: pd.Series,
    response: pd.Series,
    max_lag: int = 8,
    min_lag: int | None = None,
    deseasonalize: bool = True,
    n_perm: int = 2000,
    min_shift: int = 26,
    seed: int = 0,
) -> RobustCorrResult:
    """Autocorrelation-robust counterpart of ``lagged_cross_correlation``.

    Prepares the data exactly as ``lagged_cross_correlation`` does (overlap
    only, then ``seasonal_residual`` on each series), so ``best_lag`` and
    ``best_corr`` match it. ``min_shift`` is the smallest circular rotation
    used for the null; it is reduced automatically for short series (to a
    quarter of the overlap) but must still exceed ``max(|min_lag|, max_lag)``
    so a rotated copy can't simply rediscover the real alignment at a scanned
    lag.
    """
    if min_lag is None:
        min_lag = -max_lag
    if min_lag > max_lag:
        raise ValueError("min_lag must be <= max_lag.")
    widest = max(abs(min_lag), abs(max_lag))
    d, r = prepare_pair(driver, response, deseasonalize, widest)
    x, y = d.to_numpy(), r.to_numpy()
    n = len(x)  # weeks in the overlapping span, gaps included

    lags = list(range(min_lag, max_lag + 1))
    observed = _lagged_corrs(x[None, :], y, lags)[0]
    best_idx = int(np.argmax(np.abs(observed)))
    best_lag, best_corr = lags[best_idx], float(observed[best_idx])

    # Effective-n p-value at the chosen lag, on the same overlapping slice.
    xs = x[max(0, -best_lag): n - max(0, best_lag)]
    ys = y[max(0, best_lag): n - max(0, -best_lag)]
    keep = ~(np.isnan(xs) | np.isnan(ys))
    n_obs = int(keep.sum())
    # Gaps are filled with the series mean (zero after centring) for the
    # autocorrelation estimate only -- a small approximation, and only where
    # a driver is missing weeks.
    n_eff = effective_sample_size(
        np.where(keep, xs - np.nanmean(xs[keep]), 0.0),
        np.where(keep, ys - np.nanmean(ys[keep]), 0.0),
    )
    n_eff = min(n_eff, n_obs)
    bartlett_p = _pvalue_from_r(best_corr, n_eff)

    # Circular-shift null on the max-|r| statistic over the whole lag range.
    shift_lo = min(min_shift, n // 4)
    if shift_lo <= widest or n - shift_lo <= shift_lo:
        raise ValueError(
            f"Series too short ({n} weeks) for a circular-shift test over lags "
            f"{min_lag}..{max_lag}."
        )
    # Only n - 2*shift_lo + 1 *distinct* rotations exist. Use all of them
    # (an exact test) whenever that's within n_perm; only sample, without
    # replacement, for very long series. Drawing more random shifts than
    # exist would just repeat them and fake a finer p-value resolution.
    shifts = np.arange(shift_lo, n - shift_lo + 1)
    if len(shifts) > n_perm:
        shifts = np.random.default_rng(seed).choice(shifts, size=n_perm, replace=False)
    idx = (np.arange(n)[None, :] - shifts[:, None]) % n
    null_max = np.abs(_lagged_corrs(x[idx], y, lags)).max(axis=1)
    perm_p = float((1 + np.sum(null_max >= abs(best_corr))) / (len(shifts) + 1))

    return RobustCorrResult(
        best_lag=best_lag,
        best_corr=best_corr,
        n=n_obs,
        n_eff=n_eff,
        bartlett_pvalue=bartlett_p,
        permutation_pvalue=perm_p,
        n_perm=len(shifts),
        null_max=float(null_max.max()),
    )


def robust_scan(
    aligned: pd.DataFrame,
    response: str,
    drivers: list[str] | None = None,
    max_lag: int = 8,
    min_lag: int | None = None,
    deseasonalize: bool = True,
    n_perm: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> pd.DataFrame:
    """Robust version of ``scan_drivers`` + ``summarize_scan``.

    One row per driver: best lag and correlation, overlap ``n`` and ``n_eff``,
    the Bartlett p-value, the circular-shift permutation p-value (with
    ``null_max``, the strongest shifted copy's |r|, and ``n_shifts``), and that
    permutation p-value Benjamini-Hochberg-corrected across drivers
    (``robust_pvalue``). ``significant`` is ``robust_pvalue < alpha``. Drivers
    too short to test are omitted, as in ``scan_drivers``. Sorted by
    ``robust_pvalue``.
    """
    if drivers is None:
        drivers = [c for c in aligned.columns if c != response]
    rows = []
    for driver in drivers:
        try:
            res = robust_lagged_correlation(
                aligned[driver], aligned[response], max_lag=max_lag, min_lag=min_lag,
                deseasonalize=deseasonalize, n_perm=n_perm, seed=seed,
            )
        except ValueError:
            continue
        rows.append({
            "driver": driver,
            "best_lag": res.best_lag,
            "correlation": res.best_corr,
            "n": res.n,
            "n_eff": res.n_eff,
            "bartlett_pvalue": res.bartlett_pvalue,
            "permutation_pvalue": res.permutation_pvalue,
            "null_max": res.null_max,
            "n_shifts": res.n_perm,
        })
    columns = ["driver", "best_lag", "correlation", "n", "n_eff", "bartlett_pvalue",
               "permutation_pvalue", "null_max", "n_shifts", "robust_pvalue", "significant"]
    if not rows:
        return pd.DataFrame(columns=columns)
    out = pd.DataFrame(rows)
    reject, corrected, _, _ = multipletests(out["permutation_pvalue"], alpha=alpha, method="fdr_bh")
    out["robust_pvalue"] = corrected
    out["significant"] = reject
    return out.sort_values(["robust_pvalue", "driver"]).reset_index(drop=True)[columns]
