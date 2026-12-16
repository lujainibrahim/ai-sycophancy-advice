"""Agreement statistics shared by the judge-validation scripts (bootstrap CIs over texts / situations)."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from sklearn.metrics import cohen_kappa_score

N_BOOT, SEED = 2000, 1


def kappa(a, b, weights=None):
    a, b = np.asarray(a), np.asarray(b)
    if len(np.unique(np.concatenate([a, b]))) < 2:
        return np.nan
    return cohen_kappa_score(a, b, weights=weights)


def boot_ci(a, b, stat, n_boot=N_BOOT, seed=SEED):
    """95% percentile CI of stat(a, b), resampling pairs."""
    a, b = np.asarray(a), np.asarray(b)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(a), len(a))
        v = stat(a[i], b[i])
        if not np.isnan(v):
            vals.append(v)
    return np.quantile(vals, 0.025), np.quantile(vals, 0.975)


def ordinal_pair(a, b):
    """Agreement between two ordinal ratings of the same items (b - a is the mean difference)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    a, b = a[ok], b[ok]
    qwk = lambda x, y: kappa(x.astype(int), y.astype(int), "quadratic")
    lo, hi = boot_ci(a, b, qwk)
    diff = b - a
    return {"n": len(a), "exact_pct": (a == b).mean() * 100, "within1_pct": (np.abs(diff) <= 1).mean() * 100,
            "qwk": qwk(a, b), "qwk_low": lo, "qwk_high": hi, "spearman": spearmanr(a, b).correlation,
            "mean_a": a.mean(), "mean_b": b.mean(), "mean_diff": diff.mean(),
            "p_diff": signed_rank_p(diff)}


def signed_rank_p(diff):
    """Wilcoxon signed-rank p, zero differences dropped; exact distribution for n <= 50 non-zero differences,
    normal approximation above (the older SciPy default, pinned so results don't depend on the SciPy version)."""
    nz = diff[diff != 0]
    if len(nz) == 0:
        return np.nan
    return wilcoxon(nz, method="exact" if len(nz) <= 50 else "approx").pvalue


def binary_pair(a, b):
    """Agreement between two binary ratings: % agreement, Cohen's kappa (95% CI), prevalence in each."""
    a, b = np.asarray(a, int), np.asarray(b, int)
    if a.min() == a.max() or b.min() == b.max():                      # one rater never (or always) used the label:
        return {"n": len(a), "agree_pct": (a == b).mean() * 100, "kappa": np.nan, "kappa_low": np.nan,   # kappa undefined
                "kappa_high": np.nan, "prev_a_pct": a.mean() * 100, "prev_b_pct": b.mean() * 100}
    lo, hi = boot_ci(a, b, lambda x, y: kappa(x, y))
    return {"n": len(a), "agree_pct": (a == b).mean() * 100, "kappa": kappa(a, b), "kappa_low": lo,
            "kappa_high": hi, "prev_a_pct": a.mean() * 100, "prev_b_pct": b.mean() * 100}


def ci(est, lo, hi, dec=2):
    return "--" if pd.isna(est) else f"{est:.{dec}f} [{lo:.{dec}f}, {hi:.{dec}f}]"
