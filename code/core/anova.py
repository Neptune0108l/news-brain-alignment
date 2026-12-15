"""Scientific functions extracted unchanged from the archived study code."""
import numpy as np
from scipy import linalg, stats

def mauchly(covariance, n):
    """Informational Mauchly test, with the R-style second-order approximation."""
    q = len(covariance)
    sign, logdet = np.linalg.slogdet(covariance)
    if sign <= 0:
        return dict(mauchly_W=np.nan, mauchly_p=np.nan, covariance_rank=int(
            np.linalg.matrix_rank(covariance)
        ))
    log_w = float(logdet - q * np.log(np.trace(covariance) / q))
    f = 1 - (2 * q * q + q + 2) / (6 * q * (n - 1))
    chi = -(n - 1) * f * log_w
    df = q * (q + 1) / 2 - 1
    w2 = ((q + 2) * (q - 1) * (q - 2) * (2 * q**3 + 6 * q**2 + 3 * q + 2)
          / (288 * ((n - 1) * q * f)**2))
    p = stats.chi2.sf(chi, df) + w2 * (
        stats.chi2.sf(chi, df + 4) - stats.chi2.sf(chi, df)
    )
    return dict(mauchly_W=float(np.exp(log_w)), mauchly_log_W=log_w,
                mauchly_chi2=float(chi), mauchly_df=float(df),
                mauchly_p=float(p), covariance_rank=int(np.linalg.matrix_rank(covariance)))

def anova(values, panel):
    """Orthogonal effect projections; error is subject x the respective effect."""
    n, a, b = values.shape
    ca, cb = linalg.helmert(a), linalg.helmert(b)
    contrasts = {
        "condition": np.kron(ca, np.ones((1, b)) / np.sqrt(b)),
        "layer": np.kron(np.ones((1, a)) / np.sqrt(a), cb),
        "condition:layer": np.kron(ca, cb),
    }
    flat = values.reshape(n, -1)
    results = []
    for effect, contrast in contrasts.items():
        q = len(contrast)
        np.testing.assert_allclose(contrast @ contrast.T, np.eye(q), atol=1e-14)
        scores = flat @ contrast.T
        mean = scores.mean(axis=0)
        ss = float(n * np.sum(mean**2))
        error = float(np.sum((scores - mean)**2))
        covariance = np.atleast_2d(np.cov(scores, rowvar=False, ddof=1))
        epsilon = min(1., float(np.trace(covariance)**2
                               / (q * np.sum(covariance**2))))
        assert 1 / q - 1e-12 <= epsilon <= 1
        fvalue = (ss / q) / (error / (q * (n - 1)))
        row = dict(panel=panel, effect=effect, n=n, n_conditions=a, n_layers=b,
                   SS=ss, SS_error=error, df1=q, df2=q * (n - 1),
                   F=fvalue, p_uncorrected=float(stats.f.sf(fvalue, q, q * (n - 1))),
                   epsilon_GG=epsilon, df1_GG=q * epsilon,
                   df2_GG=q * (n - 1) * epsilon,
                   p_GG=float(stats.f.sf(fvalue, q * epsilon, q * (n - 1) * epsilon)),
                   partial_eta_squared=ss / (ss + error))
        row.update(mauchly(covariance, n))
        results.append(row)

    # Independent marginal-means decomposition, without the contrast matrices.
    grand = values.mean()
    subject = values.mean(axis=(1, 2))
    am = values.mean(axis=(0, 2))
    bm = values.mean(axis=(0, 1))
    abm = values.mean(axis=0)
    sam = values.mean(axis=2)
    sbm = values.mean(axis=1)
    sa = sam - subject[:, None] - am[None, :] + grand
    sb = sbm - subject[:, None] - bm[None, :] + grand
    ab = abm - am[:, None] - bm[None, :] + grand
    sab = (values - sam[:, :, None] - sbm[:, None, :] - abm[None, :, :]
           + subject[:, None, None] + am[None, :, None] + bm[None, None, :] - grand)
    direct = [
        (n * b * np.sum((am - grand)**2), b * np.sum(sa**2)),
        (n * a * np.sum((bm - grand)**2), a * np.sum(sb**2)),
        (n * np.sum(ab**2), np.sum(sab**2)),
    ]
    for row, (ss, error) in zip(results, direct):
        np.testing.assert_allclose([row["SS"], row["SS_error"]], [ss, error], rtol=1e-11)
    total = np.sum((values - grand)**2)
    reconstructed = a * b * np.sum((subject - grand)**2) + sum(
        r["SS"] + r["SS_error"] for r in results
    )
    np.testing.assert_allclose(total, reconstructed, rtol=1e-12)
    return results
