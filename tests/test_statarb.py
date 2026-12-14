# test_statarb.py
# Unit tests for the classes in the statarb package.
# Run from the project folder with: python3 -m unittest -v

import unittest

import numpy as np
import pandas as pd

from statarb.data import MarketData
from statarb.factors import EigenPortfolioModel
from statarb.sscore import SScoreModel
from statarb.strategy import SignalRule, Backtest
from statarb.performance import Performance


# Small market of random prices; token D has no prices for the first 30 hours.
# Prices from hour change_from on are doubled when change_from is given.
def make_market(hours=60, seed=0, change_from=None):
    rng = np.random.default_rng(seed)
    index = pd.date_range("2021-01-01", periods=hours, freq="h", tz="UTC")
    names = ["BTC", "ETH", "C", "D"]
    returns = rng.normal(0, 0.01, size=(hours, len(names)))
    prices = pd.DataFrame(100 * np.exp(np.cumsum(returns, axis=0)), index=index, columns=names)
    prices.iloc[:30, 3] = 0.0
    if change_from is not None:
        prices.iloc[change_from:] *= 2
    universe = pd.DataFrame([names] * hours, index=index)
    return MarketData(prices, universe)


class TestMarketData(unittest.TestCase):

    def test_zero_price_is_missing_and_returns(self):
        market = make_market()
        self.assertTrue(np.isnan(market.raw["D"].iloc[0]))
        p = market.filled["BTC"]
        self.assertAlmostEqual(market.returns["BTC"].iloc[5], p.iloc[5] / p.iloc[4] - 1)

    def test_valid_share_and_window(self):
        market = make_market()
        columns = np.array([0, 3])
        share = market.valid_share(40, 20, columns)
        self.assertEqual(share[0], 1.0)
        self.assertEqual(share[1], 0.5)
        window = market.window_returns(40, 20, columns)
        self.assertEqual(window.shape, (20, 2))
        self.assertFalse(np.isnan(window).any())


class TestEigenPortfolioModel(unittest.TestCase):

    def test_pca_matches_numpy_correlation(self):
        market = make_market()
        model = EigenPortfolioModel(market, window=20, min_valid=0.8)
        fit = model.fit(25)
        # D has no prices in hours 5 to 24, so it is left out
        self.assertEqual(fit.tokens, ["BTC", "ETH", "C"])
        corr = np.corrcoef(fit.returns.T)
        values = np.sort(np.linalg.eigvalsh(corr))[::-1]
        np.testing.assert_allclose(fit.eigval, values[:2])
        np.testing.assert_allclose(corr @ fit.vectors, fit.vectors * fit.eigval, atol=1e-10)

    def test_weights_and_factor_returns(self):
        market = make_market()
        fit = EigenPortfolioModel(market, window=20).fit(45)
        np.testing.assert_allclose(fit.weights, fit.vectors / fit.std[:, None])
        np.testing.assert_allclose(fit.factors, fit.returns @ fit.weights)
        self.assertGreater(fit.vectors[:, 0].sum(), 0)

    def test_second_vector_keeps_its_sign(self):
        market = make_market()
        model = EigenPortfolioModel(market, window=20)
        first = model.fit(40)
        second = model.fit(41)
        overlap = sum(first.weight_dict(1)[x] * v for x, v in second.weight_dict(1).items()
                      if x in first.weight_dict(1))
        self.assertGreaterEqual(overlap, 0)

    # Changing prices from hour t on leaves the weights and window factors of hour t unchanged
    def test_no_lookahead(self):
        before = EigenPortfolioModel(make_market(), window=20).fit(45)
        after = EigenPortfolioModel(make_market(change_from=45), window=20).fit(45)
        np.testing.assert_allclose(before.weights, after.weights)
        np.testing.assert_allclose(before.factors, after.factors)
        s_before = SScoreModel().estimate(before.returns, before.factors).s
        s_after = SScoreModel().estimate(after.returns, after.factors).s
        np.testing.assert_allclose(s_before, s_after)


class TestSScoreModel(unittest.TestCase):

    def test_residuals_sum_to_zero(self):
        rng = np.random.default_rng(1)
        factors = rng.normal(size=(240, 2))
        returns = 0.001 + factors @ np.array([[0.5, 1.0], [0.2, -0.3]]) + rng.normal(0, 0.1, (240, 2))
        beta, residuals = SScoreModel.factor_regression(returns, factors)
        np.testing.assert_allclose(beta[1:, 0], [0.5, 0.2], atol=0.05)
        np.testing.assert_allclose(residuals.sum(axis=0), 0, atol=1e-10)
        np.testing.assert_allclose(factors.T @ residuals, 0, atol=1e-10)

    def test_ar1_and_ou_parameters(self):
        rng = np.random.default_rng(2)
        a, b, sd = 0.3, 0.9, 0.05
        x = np.zeros(20001)
        for l in range(20000):
            x[l + 1] = a + b * x[l] + rng.normal(0, sd)
        a_hat, b_hat, var = SScoreModel.ar1(x[:, None])
        self.assertAlmostEqual(b_hat[0], b, delta=0.01)
        model = SScoreModel(dt=1.0 / 8760)
        kappa, m, sigma, sigma_eq = model.ou_parameters(a_hat, b_hat, var)
        self.assertAlmostEqual(kappa[0], -np.log(b_hat[0]) * 8760)
        self.assertAlmostEqual(m[0], a / (1 - b), delta=0.1)
        self.assertAlmostEqual(sigma_eq[0], sd / np.sqrt(1 - b ** 2), delta=0.01)
        self.assertAlmostEqual(sigma[0], sigma_eq[0] * np.sqrt(2 * kappa[0]))

    def test_score_and_invalid_b(self):
        model = SScoreModel()
        self.assertAlmostEqual(model.score(0.0, 0.5, 0.25), -2.0)
        kappa, m, sigma, sigma_eq = model.ou_parameters(np.array([0.1, 0.1]), np.array([1.2, -0.1]),
                                                        np.array([1.0, 1.0]))
        self.assertTrue(np.isnan(kappa).all() and np.isnan(sigma_eq).all())


class TestSignalRule(unittest.TestCase):

    def test_opening_and_closing(self):
        rule = SignalRule(1.25, 1.25, 0.75, 0.5)
        self.assertEqual(rule.next_position(0, -1.3), 1)
        self.assertEqual(rule.next_position(0, 1.3), -1)
        self.assertEqual(rule.next_position(0, 1.0), 0)
        self.assertEqual(rule.next_position(1, -0.8), 1)
        self.assertEqual(rule.next_position(1, -0.4), 0)
        self.assertEqual(rule.next_position(-1, 1.0), -1)
        self.assertEqual(rule.next_position(-1, 0.7), 0)
        self.assertEqual(rule.next_position(1, 1.5), -1)
        self.assertEqual(rule.next_position(-1, np.nan), 0)


class TestBacktest(unittest.TestCase):

    def test_portfolio_return_with_one_share(self):
        market = make_market()
        backtest = Backtest(market, EigenPortfolioModel(market, 20), SScoreModel(), SignalRule())
        i = 50
        p0 = market.filled.iloc[i - 1]
        p1 = market.filled.iloc[i]
        r, r_equal = backtest.portfolio_return(i, {"BTC": 1, "ETH": -1, "C": 0})
        expected = ((p1["BTC"] - p0["BTC"]) - (p1["ETH"] - p0["ETH"])) / (p0["BTC"] + p0["ETH"])
        self.assertAlmostEqual(r, expected)
        expected_equal = ((p1["BTC"] / p0["BTC"] - 1) - (p1["ETH"] / p0["ETH"] - 1)) / 2
        self.assertAlmostEqual(r_equal, expected_equal)
        self.assertEqual(backtest.portfolio_return(i, {"BTC": 0}), (0.0, 0.0))

    def test_run_records_every_hour(self):
        market = make_market()
        backtest = Backtest(market, EigenPortfolioModel(market, 20), SScoreModel(), SignalRule())
        result = backtest.run(market.index[30], market.index[59])
        self.assertEqual(len(result.times), 30)
        self.assertEqual(result.returns.iloc[0], 0.0)
        signals = result.table(result.signals)
        self.assertTrue(signals.isin([-1, 0, 1]).all().all())
        # The saved eigenvectors have length 1 in every hour
        for j in range(2):
            norms = np.sqrt((result.table(result.vectors[j]) ** 2).sum(axis=1))
            np.testing.assert_allclose(norms, 1.0)


class TestPerformance(unittest.TestCase):

    def test_sharpe_and_drawdown(self):
        returns = pd.Series([0.1, -0.5, 0.2, 0.1])
        perf = Performance(returns, periods=4)
        self.assertAlmostEqual(perf.sharpe_ratio(), returns.mean() / returns.std() * 2)
        # Wealth 1.1, 0.55, 0.66, 0.726: the largest drop is from 1.1 to 0.55
        self.assertAlmostEqual(perf.max_drawdown(), 0.5)
        self.assertAlmostEqual(perf.total_return(), 1.1 * 0.5 * 1.2 * 1.1 - 1)

    def test_drawdown_from_start(self):
        perf = Performance(pd.Series([-0.1, -0.1]))
        self.assertAlmostEqual(perf.max_drawdown(), 1 - 0.81)


if __name__ == "__main__":
    unittest.main()
