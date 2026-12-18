"""
PCA and Dynamic PCA (DPCA) fault detectors with Hotelling T^2 and SPE (Q) statistics.

Fit only on normal data. The detector is never told which fault is present: it
outputs one alarm flag per sample, whatever the fault.
"""
import numpy as np
from scipy import stats


def lag_matrix(X, lags):
    """Stack [x(k), x(k-1), ..., x(k-l)] row-wise. Returns (n-l) x m(l+1)."""
    if lags == 0:
        return X
    n = X.shape[0]
    return np.hstack([X[lags - j:n - j] for j in range(lags + 1)])


class PCADetector:
    def __init__(self, lags=0, cpv=0.90, alpha=0.99):
        self.lags, self.cpv, self.alpha = lags, cpv, alpha

    # ---------- training ----------
    def fit(self, X_train):
        Xl = lag_matrix(X_train, self.lags)
        self.mu = Xl.mean(0)
        self.sd = Xl.std(0, ddof=1)
        self.sd[self.sd < 1e-8] = 1.0                 # constant columns
        Z = (Xl - self.mu) / self.sd
        U, s, Vt = np.linalg.svd(Z, full_matrices=False)
        lam = s**2 / (Z.shape[0] - 1)                  # eigenvalues of the covariance
        self.a = int(np.searchsorted(np.cumsum(lam) / lam.sum(), self.cpv) + 1)
        self.P = Vt[:self.a].T                         # loadings, m x a
        self.lam_a = lam[:self.a]
        self.lam_res = lam[self.a:]
        n = Z.shape[0]
        a = self.a
        # theoretical limits (for reference)
        self.T2_theory = a * (n - 1) * (n + 1) / (n * (n - a)) * stats.f.ppf(self.alpha, a, n - a)
        th1, th2, th3 = (np.sum(self.lam_res**k) for k in (1, 2, 3))
        h0 = 1 - 2 * th1 * th3 / (3 * th2**2)
        c = stats.norm.ppf(self.alpha)
        self.SPE_theory = th1 * (c * np.sqrt(2 * th2 * h0**2) / th1 + 1 +
                                 th2 * h0 * (h0 - 1) / th1**2) ** (1 / h0)
        self.T2_lim, self.SPE_lim = self.T2_theory, self.SPE_theory
        return self

    def calibrate(self, X_val):
        """Set limits as the alpha-quantile of the statistics on independent normal data."""
        T2, SPE = self.statistics(X_val)
        self.T2_lim = np.nanquantile(T2, self.alpha)
        self.SPE_lim = np.nanquantile(SPE, self.alpha)
        # combined rule (T2 OR SPE): split the false alarm budget between the two
        # statistics (Bonferroni) so the combined alarm keeps about the same FAR
        ac = 1 - (1 - self.alpha) / 2
        self.T2_lim_c = np.nanquantile(T2, ac)
        self.SPE_lim_c = np.nanquantile(SPE, ac)
        return self

    # ---------- monitoring ----------
    def statistics(self, X):
        Z = (lag_matrix(X, self.lags) - self.mu) / self.sd
        t = Z @ self.P
        T2 = np.sum(t**2 / self.lam_a, axis=1)
        E = Z - t @ self.P.T
        SPE = np.sum(E**2, axis=1)
        pad = np.full(self.lags, np.nan)             # keep same length as X
        return np.r_[pad, T2], np.r_[pad, SPE]

    def alarms(self, X):
        T2, SPE = self.statistics(X)
        with np.errstate(invalid="ignore"):
            a_t2, a_spe = T2 > self.T2_lim, SPE > self.SPE_lim
            comb = (T2 > self.T2_lim_c) | (SPE > self.SPE_lim_c)
        return dict(T2=a_t2, SPE=a_spe, Combined=comb), T2, SPE
