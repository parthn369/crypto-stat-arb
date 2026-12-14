# main.py
# Runs the statistical arbitrage strategy over the testing period and produces the csv files
# and figures of Tasks 1 to 4.
# Usage: python3 main.py [data folder] [output folder]

import os
import sys
import time

import pandas as pd

from statarb.data import MarketData
from statarb.factors import EigenPortfolioModel
from statarb.sscore import SScoreModel
from statarb.strategy import SignalRule, Backtest
from statarb.performance import Performance
from statarb.plots import Plotter

# Names of the data files as given with the project, then as written in the project description
PRICE_FILES = ["coin_all_prices_full.csv", "coins_all_prices.csv"]
UNIVERSE_FILES = ["coin_universe_150K_40.csv", "coins_universe_150K_40.csv"]

TEST_START = "2021-09-26 00:00:00+00:00"
TEST_END = "2022-09-25 23:00:00+00:00"
WINDOW = 240
MIN_VALID = 0.8
THRESHOLDS = {"s_bo": 1.25, "s_so": 1.25, "s_bc": 0.75, "s_sc": 0.5}

WEIGHT_TIMES = ["2021-09-26 12:00:00+00:00", "2022-04-15 20:00:00+00:00"]
SCORE_START = "2021-09-26 00:00:00+00:00"
SCORE_END = "2021-10-25 23:00:00+00:00"


class FinalProject:

    def __init__(self, data_folder, output_folder):
        self.data_folder = data_folder
        self.output_folder = output_folder
        self.plotter = Plotter(output_folder)
        self.market = None
        self.rule = SignalRule(**THRESHOLDS)
        self.result = None

    # First of the given file names that exists in the data folder
    def find_file(self, names):
        for name in names:
            path = os.path.join(self.data_folder, name)
            if os.path.exists(path):
                return path
        raise FileNotFoundError("None of %s was found in the folder %s."
                                % (", ".join(names), self.data_folder))

    def load(self):
        start = time.time()
        self.market = MarketData.from_csv(self.find_file(PRICE_FILES),
                                          self.find_file(UNIVERSE_FILES))
        print("Loaded %d hours of prices for %d tokens in %.0f seconds."
              % (len(self.market.index), len(self.market.tokens), time.time() - start))

    def run_backtest(self):
        start = time.time()
        factor_model = EigenPortfolioModel(self.market, WINDOW, MIN_VALID)
        backtest = Backtest(self.market, factor_model, SScoreModel(), self.rule)
        self.result = backtest.run(TEST_START, TEST_END)
        print("Ran the strategy over %d hours, from %s to %s, in %.0f seconds."
              % (len(self.result.times), self.result.times[0], self.result.times[-1],
                 time.time() - start))

    def write_csv(self, frame, name):
        path = os.path.join(self.output_folder, name)
        frame.to_csv(path, date_format="%Y-%m-%dT%H:%M:%S+00:00")
        return path

    # Eigenportfolios: eigenvectors of the two largest eigenvalues in every hour and cumulative
    # returns of four assets
    def task1(self):
        for j in range(2):
            frame = self.result.table(self.result.vectors[j])
            self.write_csv(frame, "task1a_%d.csv" % (j + 1))
        print("Eigenportfolios: wrote the eigenvectors of the largest and second-largest eigenvalues to "
              "task1a_1.csv and task1a_2.csv (%d hours, %d tokens)." % (len(frame), frame.shape[1]))

        # Eigenportfolio weights Q = v / std of every hour
        for j in range(2):
            frame = self.result.table(self.result.weights[j])
            self.write_csv(frame, "eigenportfolio_weights_%d.csv" % (j + 1))
        print("Eigenportfolios: wrote the eigenportfolio weights to eigenportfolio_weights_1.csv and "
              "eigenportfolio_weights_2.csv.")

        curves = Performance(self.result.eigen_returns.iloc[:, 0]).cumulative_return().to_frame()
        for column in self.result.eigen_returns.columns[1:]:
            curves[column] = Performance(self.result.eigen_returns[column]).cumulative_return()
        self.plotter.cumulative_returns(curves, "task1b_cumulative_returns.png")
        last = curves.iloc[-1]
        print("Eigenportfolios: cumulative return over the testing period is %.1f%% for eigenportfolio 1, "
              "%.1f%% for eigenportfolio 2, %.1f%% for BTC and %.1f%% for ETH."
              % tuple(100 * last[c] for c in curves.columns))

    # Weights: sorted eigenportfolio weights at two hours
    def task2(self):
        for n, t in enumerate(WEIGHT_TIMES):
            k = self.result.times.get_loc(pd.Timestamp(t))
            weights = [pd.Series(self.result.weights[j][k]) for j in range(2)]
            label = pd.Timestamp(t).strftime("%Y-%m-%dT%H:%M:%S+00:00")
            self.plotter.eigen_weights(weights, label, "task2_weights_%d.png" % (n + 1))
            print("Weights: plotted the eigenportfolio weights at %s (%d tokens)."
                  % (label, len(weights[0])))

    # S-scores: s-scores of BTC and ETH over the first 30 days
    def task3(self):
        scores = self.result.table(self.result.scores)
        part = scores.loc[pd.Timestamp(SCORE_START):pd.Timestamp(SCORE_END)]
        for token in ["BTC", "ETH"]:
            self.plotter.s_score(part[token], token, self.rule, "task3_sscore_%s.png" % token)
            print("S-scores: plotted the s-score of %s over %d hours; it ranges from %.2f to %.2f."
                  % (token, part[token].notna().sum(), part[token].min(), part[token].max()))

    # Backtest: trading signals, strategy returns, Sharpe ratio and maximum drawdown
    def task4(self):
        signals = self.result.table(self.result.signals)
        self.write_csv(signals, "trading_signal.csv")
        print("Backtest: wrote the trading signals to trading_signal.csv (%d hours, %d tokens)."
              % signals.shape)

        perf = Performance(self.result.returns)
        self.plotter.strategy_return(perf.cumulative_return(), "cumulative_return.png")
        self.plotter.return_histogram(self.result.returns, "hist_return.png")
        stats = perf.summary()
        print("Backtest: the strategy made %d position changes; its total return is %.2f%%."
              % (self.result.trades.sum(), 100 * stats["total_return"]))
        print("Backtest: Sharpe ratio %.4f, maximum drawdown %.2f%%."
              % (stats["sharpe_ratio"], 100 * stats["max_drawdown"]))
        return stats

    def run(self):
        start = time.time()
        self.load()
        self.run_backtest()
        self.task1()
        self.task2()
        self.task3()
        self.task4()
        print("Finished in %.0f seconds. Output files are in the %s folder."
              % (time.time() - start, self.output_folder))


if __name__ == "__main__":
    data_folder = sys.argv[1] if len(sys.argv) > 1 else "data"
    output_folder = sys.argv[2] if len(sys.argv) > 2 else "output"
    FinalProject(data_folder, output_folder).run()
