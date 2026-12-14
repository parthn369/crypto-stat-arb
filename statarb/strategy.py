# strategy.py
# SignalRule: opening and closing rules of equation (16) in Avellaneda and Lee 2010.
# Backtest: runs the factor model, s-scores and signals hour by hour and records the
# positions and portfolio returns.

import numpy as np
import pandas as pd


class SignalRule:

    def __init__(self, s_bo=1.25, s_so=1.25, s_bc=0.75, s_sc=0.5):
        self.s_bo = s_bo
        self.s_so = s_so
        self.s_bc = s_bc
        self.s_sc = s_sc

    # Position after hour t given the position before (1 long, -1 short, 0 none) and the
    # s-score. A long position is closed when s > -s_sc and a short position when s < s_bc.
    # With no position, a long is opened when s < -s_bo and a short when s > s_so.
    # Without an s-score the token is not traded and any position is closed.
    def next_position(self, position, s):
        if np.isnan(s):
            return 0
        if position == 1 and s > -self.s_sc:
            position = 0
        elif position == -1 and s < self.s_bc:
            position = 0
        if position == 0:
            if s < -self.s_bo:
                position = 1
            elif s > self.s_so:
                position = -1
        return position


class BacktestResult:

    # times:      hours of the testing period
    # vectors:    two lists (one per eigenvalue) of {token: eigenvector entry} for every hour
    # weights:    two lists (one per eigenportfolio) of {token: weight} for every hour
    # eigen_returns: hourly returns of the two eigenportfolios, BTC and ETH
    # scores:     {token: s-score} for every hour
    # signals:    {token: position} for every hour, tokens of that hour's universe
    # returns:    hourly portfolio returns of the strategy
    # equal_returns: hourly returns if every position had the same dollar size
    # trades:     number of position changes in each hour
    def __init__(self, times, vectors, weights, eigen_returns, scores, signals, returns, equal_returns,
                 trades):
        self.times = times
        self.vectors = vectors
        self.weights = weights
        self.eigen_returns = eigen_returns
        self.scores = scores
        self.signals = signals
        self.returns = returns
        self.equal_returns = equal_returns
        self.trades = trades

    # Rows indexed by hour, one column per token; empty where the token has no value
    def table(self, rows):
        frame = pd.DataFrame(rows, index=self.times)
        frame.index.name = "startTime"
        return frame.reindex(columns=sorted(frame.columns))


class Backtest:

    # extra: tokens whose s-score is also computed when they are not in the universe
    def __init__(self, market, factor_model, score_model, rule, extra=("BTC", "ETH")):
        self.market = market
        self.factor_model = factor_model
        self.score_model = score_model
        self.rule = rule
        self.extra = extra

    # s-scores of the PCA tokens, plus the extra tokens when they have enough prices
    def scores_at(self, i, fit):
        result = self.score_model.estimate(fit.returns, fit.factors)
        scores = dict(zip(fit.tokens, result.s))
        window = self.factor_model.window
        for token in self.extra:
            if token in scores:
                continue
            column = np.array([self.market.column[token]])
            if self.market.valid_share(i, window, column)[0] < self.factor_model.min_valid:
                continue
            returns = self.market.window_returns(i, window, column)
            scores[token] = self.score_model.estimate(returns, fit.factors).s[0]
        return scores

    # Return over hour t of the positions held since hour t-1, with 1 share of each token.
    # The dollar profit is divided by the dollar value of the positions at t-1.
    def portfolio_return(self, i, positions):
        held = [x for x, q in positions.items() if q != 0]
        if not held:
            return 0.0, 0.0
        columns = np.array([self.market.column[x] for x in held])
        q = np.array([positions[x] for x in held], dtype=float)
        price = self.market.price_at(i - 1, columns)
        r = self.market.returns_at(i, columns)
        share_return = np.sum(q * price * r) / np.sum(np.abs(q) * price)
        equal_return = np.sum(q * r) / np.sum(np.abs(q))
        return share_return, equal_return

    def run(self, start, end):
        rows = self.market.hours_between(start, end)
        btc = self.market.column["BTC"]
        eth = self.market.column["ETH"]

        vectors = ([], [])
        weights = ([], [])
        eigen = {"Eigenportfolio 1": [], "Eigenportfolio 2": [], "BTC": [], "ETH": []}
        scores, signals, returns, equal_returns, trades = [], [], [], [], []
        positions = {}

        for i in rows:
            # Returns over hour t of the positions chosen at t-1
            r, r_equal = self.portfolio_return(i, positions)
            returns.append(r)
            equal_returns.append(r_equal)

            fit = self.factor_model.fit(i)
            vectors[0].append(fit.vector_dict(0))
            vectors[1].append(fit.vector_dict(1))
            weights[0].append(fit.weight_dict(0))
            weights[1].append(fit.weight_dict(1))

            # Eigenportfolio returns over hour t, weights scaled to a gross size of 1
            r_t = self.market.returns_at(i, fit.columns)
            for j, name in enumerate(["Eigenportfolio 1", "Eigenportfolio 2"]):
                w = fit.weights[:, j]
                eigen[name].append(np.sum(w * r_t) / np.sum(np.abs(w)))
            eigen["BTC"].append(self.market.returns_at(i, np.array([btc]))[0])
            eigen["ETH"].append(self.market.returns_at(i, np.array([eth]))[0])

            s = self.scores_at(i, fit)
            scores.append(s)

            # Tokens that left the universe are closed; the rest follow the signal rule
            new_positions = {}
            for token in self.market.members[i]:
                new_positions[token] = self.rule.next_position(positions.get(token, 0),
                                                               s.get(token, np.nan))
            changed = sum(1 for x in set(positions) | set(new_positions)
                          if positions.get(x, 0) != new_positions.get(x, 0))
            trades.append(changed)
            signals.append(new_positions)
            positions = new_positions

        times = self.market.index[rows]
        eigen = pd.DataFrame(eigen, index=times)
        return BacktestResult(times, vectors, weights, eigen, scores, signals,
                              pd.Series(returns, index=times), pd.Series(equal_returns, index=times),
                              pd.Series(trades, index=times))
