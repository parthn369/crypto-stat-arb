# factors.py
# EigenPortfolioModel: PCA of the empirical correlation matrix over a window of M hours
# and the two eigenportfolio risk factors (section 2.1 of Avellaneda and Lee 2010).

import numpy as np


class FactorFit:

    # Result of one fit at hour t
    # tokens:    the N tokens used in the PCA
    # columns:   their column numbers in MarketData
    # mean, std: mean and standard deviation of each token's hourly return over the window
    # eigval:    the two largest eigenvalues
    # vectors:   N x 2 matrix of the matching eigenvectors v(1), v(2)
    # weights:   N x 2 matrix of eigenportfolio weights Q(j) = v(j) / std
    # returns:   M x N hourly returns of the window, k = t-M, ..., t-1
    # factors:   M x 2 factor returns F_{j,k} over the window
    # factor_now: factor returns F_{j,t} at hour t
    def __init__(self, t, tokens, columns, mean, std, eigval, vectors, returns, factors, factor_now):
        self.t = t
        self.tokens = tokens
        self.columns = columns
        self.mean = mean
        self.std = std
        self.eigval = eigval
        self.vectors = vectors
        self.weights = vectors / std[:, None]
        self.returns = returns
        self.factors = factors
        self.factor_now = factor_now

    # Weights as a dictionary {token: weight} for eigenportfolio j (0 or 1)
    def weight_dict(self, j):
        return dict(zip(self.tokens, self.weights[:, j]))

    # Eigenvector j (0 or 1) as a dictionary {token: entry}
    def vector_dict(self, j):
        return dict(zip(self.tokens, self.vectors[:, j]))


class EigenPortfolioModel:

    def __init__(self, market, window=240, min_valid=0.8):
        self.market = market
        self.window = window
        self.min_valid = min_valid
        self.previous = None

    # Tokens of hour t that have at least min_valid of their prices in the window
    def select_tokens(self, i):
        names = self.market.members[i]
        columns = np.array([self.market.column[x] for x in names])
        share = self.market.valid_share(i, self.window, columns)
        keep = share >= self.min_valid
        return [x for x, k in zip(names, keep) if k], columns[keep]

    # Correlation matrix of the normalized returns Y = (R - mean) / std
    @staticmethod
    def correlation(returns):
        mean = returns.mean(axis=0)
        std = returns.std(axis=0, ddof=1)
        Y = (returns - mean) / std
        corr = Y.T @ Y / (returns.shape[0] - 1)
        return corr, mean, std

    # Top two eigenvalues and eigenvectors, largest first
    @staticmethod
    def top_two(corr):
        values, vectors = np.linalg.eigh(corr)
        order = np.argsort(values)[::-1][:2]
        return values[order], vectors[:, order].copy()

    # An eigenvector is only defined up to its sign. The first one is turned so that its
    # weights add up to a positive number. The second one is turned to agree with the
    # previous hour on the tokens the two hours share, so its sign does not flip from
    # hour to hour.
    def fix_signs(self, tokens, vectors):
        if vectors[:, 0].sum() < 0:
            vectors[:, 0] = -vectors[:, 0]
        overlap = 0.0
        if self.previous is not None:
            before = self.previous
            overlap = sum(v * before[x] for x, v in zip(tokens, vectors[:, 1]) if x in before)
        if overlap < 0 or (overlap == 0 and vectors[:, 1].sum() < 0):
            vectors[:, 1] = -vectors[:, 1]
        return vectors

    def fit(self, i):
        tokens, columns = self.select_tokens(i)
        returns = self.market.window_returns(i, self.window, columns)

        # A token whose price did not move in the window has no defined normalized return
        moving = returns.std(axis=0, ddof=1) > 0
        tokens = [x for x, k in zip(tokens, moving) if k]
        columns = columns[moving]
        returns = returns[:, moving]

        corr, mean, std = self.correlation(returns)
        eigval, vectors = self.top_two(corr)
        vectors = self.fix_signs(tokens, vectors)
        self.previous = dict(zip(tokens, vectors[:, 1]))

        weights = vectors / std[:, None]
        factors = returns @ weights
        factor_now = self.market.returns_at(i, columns) @ weights
        return FactorFit(self.market.index[i], tokens, columns, mean, std, eigval, vectors,
                         returns, factors, factor_now)
