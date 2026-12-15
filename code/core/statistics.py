"""Statistics prescribed by Main_Manuscript Methods, 15 December 2026."""
import numpy as np
from scipy import stats


def holm(values):
    p = np.asarray(values, dtype=float)
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Finite probabilities are required for a complete Holm family")
    order = np.argsort(p, kind="stable")
    result = np.empty_like(p)
    result[order] = np.minimum(1, np.maximum.accumulate(
        p[order] * (len(p)-np.arange(len(p)))))
    return result


def bh(values):
    p = np.asarray(values, dtype=float)
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Finite probabilities are required for a complete BH family")
    order = np.argsort(p, kind="stable")
    result = np.empty_like(p)
    result[order] = np.minimum(1, np.minimum.accumulate(
        (p[order]*len(p)/np.arange(1, len(p)+1))[::-1])[::-1])
    return result


def percentile_ci(values, resamples=10000, seed=20261215):
    """Resample subjects, using the same indices across condition/outcome columns."""
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all() or len(values) < 2 or resamples < 1:
        raise ValueError("Finite subject-level values and positive resamples required")
    rng = np.random.default_rng(seed)
    means = []
    for start in range(0, resamples, 250):
        index = rng.integers(0, len(values), (min(250, resamples-start), len(values)))
        means.append(values[index].mean(axis=1))
    return np.percentile(np.concatenate(means), [2.5, 97.5], axis=0)


def signflip_mean(differences, n_flips=99999, seed=20261215, signs=None):
    """Two-sided Monte Carlo sign flip, absolute mean statistic, plus-one P."""
    delta = np.asarray(differences, dtype=float)
    if delta.ndim == 1:
        delta = delta[:, None]
    if delta.ndim != 2 or len(delta) < 2 or not np.isfinite(delta).all():
        raise ValueError("A finite participant-by-comparison matrix is required")
    if signs is not None:
        signs = np.asarray(signs)
        if signs.ndim != 2 or signs.shape[1] != len(delta) or not np.isin(signs, [-1, 1]).all():
            raise ValueError("Sign vectors must have one +/-1 entry per participant")
        n_flips = len(signs)
    if n_flips < 1:
        raise ValueError("At least one sign flip is required")
    rng = np.random.default_rng(seed)
    observed = np.abs(delta.mean(axis=0))
    exceed = np.zeros(delta.shape[1], dtype=np.int64)
    for start in range(0, n_flips, 500):
        count = min(500, n_flips-start)
        draw = (signs[start:start+count] if signs is not None
                else rng.choice([-1., 1.], size=(count, len(delta))))
        permuted = np.abs(draw @ delta / len(delta))
        exceed += np.sum(permuted >= observed-1e-15, axis=0)
    return (exceed+1)/(n_flips+1)
