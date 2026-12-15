"""Tests for the autocorrelation-robust significance tests (src/analysis/robust.py)
and the persistence baseline (regression.compare_to_persistence)."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.analysis.correlate import WEEKLY, lagged_cross_correlation
from src.analysis.regression import compare_to_persistence
from src.analysis.robust import (
    effective_sample_size,
    robust_lagged_correlation,
    robust_scan,
)


def _weeks(n):
    return pd.date_range("2019-01-05", periods=n, freq=WEEKLY, tz="UTC")


def _ar1(n, phi, rng):
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + rng.normal()
    return x


def test_effective_sample_size_equals_n_for_white_noise_and_shrinks_for_ar1():
    rng = np.random.default_rng(0)
    n = 400
    white = effective_sample_size(rng.normal(size=n), rng.normal(size=n))
    assert white > 0.8 * n
    smooth = effective_sample_size(_ar1(n, 0.9, rng), _ar1(n, 0.9, rng))
    # theory: n * (1 - phi^2) / (1 + phi^2) ~ n / 9.5
    assert smooth < 0.25 * n


def test_independent_smooth_series_look_significant_naively_but_not_robustly():
    """The exact failure mode this module exists for: two unrelated, slowly
    wandering series routinely produce a tiny naive p-value. With the default
    deseasonalizing (how the project always runs it) the robust test should
    fire near its nominal 5% rate instead."""
    naive_hits, robust_hits, trials = 0, 0, 40
    for seed in range(trials):
        rng = np.random.default_rng(seed)
        idx = _weeks(300)
        driver = pd.Series(_ar1(300, 0.95, rng), index=idx)
        response = pd.Series(_ar1(300, 0.95, rng), index=idx)
        naive = lagged_cross_correlation(driver, response)
        robust = robust_lagged_correlation(driver, response)
        naive_hits += naive.best_pvalue < 0.05
        robust_hits += robust.permutation_pvalue < 0.05
    assert naive_hits >= trials // 2   # naive test fires on most null pairs
    assert robust_hits <= 5            # robust test stays near 5% (observed 2/40)


def test_real_relationship_survives_robust_test_at_planted_lag():
    rng = np.random.default_rng(1)
    n = 260
    idx = _weeks(n)
    driver = pd.Series(_ar1(n, 0.6, rng), index=idx)
    response = 0.8 * driver.shift(2).fillna(0) + pd.Series(rng.normal(size=n) * 0.5, index=idx)
    res = robust_lagged_correlation(driver, response, deseasonalize=False)
    assert res.best_lag == 2
    assert res.permutation_pvalue == pytest.approx(1 / (res.n_perm + 1))
    assert res.null_max < abs(res.best_corr)
    assert res.bartlett_pvalue < 1e-6


def test_matches_lagged_cross_correlation_best_lag_and_corr():
    rng = np.random.default_rng(2)
    idx = _weeks(200)
    driver = pd.Series(rng.normal(size=200).cumsum(), index=idx)
    response = driver.shift(-1) + pd.Series(rng.normal(size=200), index=idx)
    a = lagged_cross_correlation(driver, response)
    b = robust_lagged_correlation(driver, response)
    assert a.best_lag == b.best_lag
    assert a.best_corr == pytest.approx(b.best_corr, abs=1e-9)


def test_permutation_is_exact_and_never_claims_more_resolution_than_it_has():
    rng = np.random.default_rng(3)
    idx = _weeks(120)
    s = pd.Series(rng.normal(size=120), index=idx)
    res = robust_lagged_correlation(s, s + rng.normal(size=120) * 0.1, deseasonalize=False, n_perm=5000)
    # 120 weeks, min_shift 26 -> shifts 26..94 = 69 distinct rotations, not 5000
    assert res.n_perm == 69
    assert res.permutation_pvalue >= 1 / 70


def test_gap_is_not_spliced_over():
    """A missing month must not turn 'lag 1' into 'lag 5' across the gap."""
    rng = np.random.default_rng(4)
    n = 200
    idx = _weeks(n)
    base = pd.Series(rng.normal(size=n), index=idx)
    response = base.copy()
    driver = base.shift(1)  # driver lags response by exactly 1 week -> best lag -1
    driver.iloc[100:104] = np.nan  # a 4-week hole in the driver only
    res = lagged_cross_correlation(driver, response, deseasonalize=False)
    assert res.best_lag == -1
    assert res.best_corr == pytest.approx(1.0, abs=1e-9)
    rob = robust_lagged_correlation(driver, response, deseasonalize=False)
    assert rob.best_lag == -1 and rob.best_corr == pytest.approx(1.0, abs=1e-9)


def test_robust_scan_one_row_per_driver_with_bh_column():
    rng = np.random.default_rng(5)
    n = 250
    idx = _weeks(n)
    signal = pd.Series(_ar1(n, 0.5, rng), index=idx)
    aligned = pd.DataFrame({
        "hospital_demand": signal + rng.normal(size=n) * 0.3,
        "real": signal,
        "noise": _ar1(n, 0.9, rng),
        "too_short": [np.nan] * (n - 5) + [1.0] * 5,
    }, index=idx)
    out = robust_scan(aligned, "hospital_demand")
    assert set(out["driver"]) == {"real", "noise"}
    assert out.iloc[0]["driver"] == "real" and bool(out.iloc[0]["significant"])
    assert (out["robust_pvalue"] >= out["permutation_pvalue"] - 1e-12).all()


def test_compare_to_persistence_scores_all_models_on_the_same_weeks():
    """Drivers, baseline and combined models must share test weeks and surge
    labels, or their AUCs aren't comparable."""
    rng = np.random.default_rng(6)
    n = 300
    idx = _weeks(n)
    response = pd.Series(1000 + 200 * _ar1(n, 0.85, rng) + 20, index=idx)
    driver = response + rng.normal(size=n) * 150
    aligned = pd.DataFrame({"hospital_demand": response, "copy": driver})
    cmp = compare_to_persistence(aligned, "hospital_demand", {"copy": 0})
    assert cmp.n_weeks == n - 1
    for model in (cmp.drivers, cmp.baseline, cmp.combined):
        assert 0.0 <= model.mean_out_of_sample_auc <= 1.0
        assert model.fold_n_test == cmp.baseline.fold_n_test  # identical test weeks
    assert cmp.baseline.fold_n_surge_test == cmp.drivers.fold_n_surge_test
    assert isinstance(cmp.drivers_add_to_baseline, bool)


def test_bartlett_pvalue_is_larger_than_naive_for_autocorrelated_data():
    rng = np.random.default_rng(7)
    idx = _weeks(300)
    common = _ar1(300, 0.9, rng)
    driver = pd.Series(common + _ar1(300, 0.9, rng), index=idx)
    response = pd.Series(common + _ar1(300, 0.9, rng), index=idx)
    res = robust_lagged_correlation(driver, response, deseasonalize=False)
    naive_p = stats.pearsonr(driver, response)[1]
    assert res.n_eff < 0.5 * res.n
    assert res.bartlett_pvalue > naive_p
