# sscore.py
# SScoreModel: regression of token returns on the two factors, Ornstein-Uhlenbeck fit of the
# cumulative residuals (Appendix A of Avellaneda and Lee 2010) and the s-score of equation (15).

import numpy as np


class SScoreResult:

    # One entry per token
    # beta:     3 x n regression coefficients (beta_0, beta_1, beta_2)
    # a, b:     AR(1) coefficients of X_{l+1} = a + b X_l + eta_{l+1}
    # kappa, m, sigma, sigma_eq: OU parameters
    # x_last:   X at the end of the window
    # s:        s-score; NaN where b is not in (0, 1) and the OU model does not apply
    def __init__(self, beta, a, b, kappa, m, sigma, sigma_eq, x_last, s):
        self.beta = beta
        self.a = a
        self.b = b
        self.kappa = kappa
        self.m = m
        self.sigma = sigma
        self.sigma_eq = sigma_eq
        self.x_last = x_last
        self.s = s


class SScoreModel:

    # dt is one hour in years
    def __init__(self, dt=1.0 / 8760):
        self.dt = dt

    # Least squares fit of R = beta_0 + beta_1 F_1 + beta_2 F_2 + eps for all tokens at once.
    # returns: M x n, factors: M x 2. Gives the 3 x n coefficients and the M x n residuals.
    @staticmethod
    def factor_regression(returns, factors):
        X = np.column_stack([np.ones(len(factors)), factors])
        beta = np.linalg.lstsq(X, returns, rcond=None)[0]
        return beta, returns - X @ beta

    # X_l = eps_{t-M} + ... + eps_{t-M+l}, l = 0, ..., M-1
    @staticmethod
    def cumulative_residuals(residuals):
        return np.cumsum(residuals, axis=0)

    # Least squares fit of X_{l+1} = a + b X_l + eta_{l+1} for every column.
    # Gives a, b and the variance of eta.
    @staticmethod
    def ar1(X):
        x = X[:-1]
        y = X[1:]
        x_mean = x.mean(axis=0)
        y_mean = y.mean(axis=0)
        sxx = ((x - x_mean) ** 2).sum(axis=0)
        sxy = ((x - x_mean) * (y - y_mean)).sum(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            b = sxy / sxx
        a = y_mean - b * x_mean
        eta = y - a - b * x
        return a, b, eta.var(axis=0)

    # Equation (A1): b = exp(-kappa dt), a = m (1 - b), var(eta) = sigma^2 (1 - b^2) / (2 kappa)
    def ou_parameters(self, a, b, var_eta):
        valid = (b > 0) & (b < 1)
        kappa = np.full(b.shape, np.nan)
        m = np.full(b.shape, np.nan)
        sigma = np.full(b.shape, np.nan)
        sigma_eq = np.full(b.shape, np.nan)
        bv = b[valid]
        kappa[valid] = -np.log(bv) / self.dt
        m[valid] = a[valid] / (1 - bv)
        sigma[valid] = np.sqrt(var_eta[valid] * 2 * kappa[valid] / (1 - bv ** 2))
        sigma_eq[valid] = np.sqrt(var_eta[valid] / (1 - bv ** 2))
        return kappa, m, sigma, sigma_eq

    # Equation (15): s = (X(t) - m) / sigma_eq
    @staticmethod
    def score(x_last, m, sigma_eq):
        return (x_last - m) / sigma_eq

    def estimate(self, returns, factors):
        beta, residuals = self.factor_regression(returns, factors)
        X = self.cumulative_residuals(residuals)
        a, b, var_eta = self.ar1(X)
        kappa, m, sigma, sigma_eq = self.ou_parameters(a, b, var_eta)
        x_last = X[-1]
        s = self.score(x_last, m, sigma_eq)
        return SScoreResult(beta, a, b, kappa, m, sigma, sigma_eq, x_last, s)
