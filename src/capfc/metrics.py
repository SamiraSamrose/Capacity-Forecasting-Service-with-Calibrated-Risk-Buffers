import numpy as np


def ape(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return np.abs(y - p) / y


def mdape(y, p):
    return float(np.median(ape(y, p)))


def mape(y, p):
    return float(np.mean(ape(y, p)))


def coverage(y, upper):
    return float(np.mean(np.asarray(y) <= np.asarray(upper)))


def overhead(y, upper):
    """Median provisioned/actual ratio (buffer cost)."""
    return float(np.median(np.asarray(upper) / np.asarray(y)))


def excess_capacity(y, upper):
    """Fleet-level idle capacity: sum(upper)/sum(y) - 1."""
    return float(np.sum(upper) / np.sum(y) - 1)


def by_group_coverage(y, upper, group):
    y, upper, group = map(np.asarray, (y, upper, group))
    return {str(g): coverage(y[group == g], upper[group == g]) for g in np.unique(group)}


def cluster_bootstrap_reduction(ape_model, ape_base, cluster, n_boot=100, seed=0):
    """95% CI for 1 - MdAPE_model/MdAPE_base, resampling whole entities."""
    rng = np.random.default_rng(seed)
    cl = np.asarray(cluster)
    ids = np.unique(cl)
    idx = {c: np.where(cl == c)[0] for c in ids}
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(ids, len(ids), replace=True)
        sel = np.concatenate([idx[c] for c in pick])
        vals.append(1 - np.median(ape_model[sel]) / np.median(ape_base[sel]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
