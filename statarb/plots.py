# plots.py
# Plotter: figures for the four project tasks.

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt


class Plotter:

    def __init__(self, folder):
        self.folder = folder
        os.makedirs(folder, exist_ok=True)

    # Readable date labels on a time axis
    @staticmethod
    def date_axis(ax, days=None):
        locator = mdates.DayLocator(interval=days) if days else mdates.MonthLocator()
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d" if days else "%Y-%m"))

    def save(self, fig, name):
        path = os.path.join(self.folder, name)
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return path

    # Eigenportfolios: cumulative returns of the two eigenportfolios, BTC and ETH
    def cumulative_returns(self, curves, name):
        fig, ax = plt.subplots(figsize=(10, 5))
        styles = {"Eigenportfolio 1": ("black", "-"), "Eigenportfolio 2": ("black", "--"),
                  "BTC": ("dimgray", "-."), "ETH": ("darkgray", "-")}
        for column in curves.columns:
            color, line = styles[column]
            ax.plot(curves.index, curves[column], color=color, linestyle=line, linewidth=1.2,
                    label=column)
        ax.axhline(0, color="black", linewidth=0.5)
        self.date_axis(ax)
        ax.set_title("Cumulative return, 2021-09-26 to 2022-09-25")
        ax.set_xlabel("Time (UTC)")
        ax.set_ylabel("Cumulative return")
        ax.legend()
        return self.save(fig, name)

    # Weights: weights of the two eigenportfolios at one hour, sorted from largest to smallest
    def eigen_weights(self, weights, t, name):
        fig, axes = plt.subplots(2, 1, figsize=(12, 8))
        for j, ax in enumerate(axes):
            w = weights[j].sort_values(ascending=False)
            ax.bar(range(len(w)), w.values, color="dimgray", edgecolor="black", linewidth=0.5)
            ax.set_xticks(range(len(w)))
            ax.set_xticklabels(w.index, rotation=90, fontsize=8)
            ax.axhline(0, color="black", linewidth=0.5)
            ax.set_xlim(-0.7, len(w) - 0.3)
            ax.set_title("Eigenportfolio %d weights at %s" % (j + 1, t))
            ax.set_xlabel("Token")
            ax.set_ylabel("Weight Q = v / std")
        return self.save(fig, name)

    # S-scores: s-score of one token with the trading thresholds
    def s_score(self, scores, token, rule, name):
        fig, ax = plt.subplots(figsize=(10, 4.5))
        ax.plot(scores.index, scores.values, color="black", linewidth=1)
        levels = [(rule.s_so, "sell to open (+%.2f)" % rule.s_so, "--"),
                  (rule.s_bc, "close short (+%.2f)" % rule.s_bc, ":"),
                  (-rule.s_sc, "close long (-%.2f)" % rule.s_sc, "-."),
                  (-rule.s_bo, "buy to open (-%.2f)" % rule.s_bo, (0, (5, 1)))]
        for level, label, line in levels:
            ax.axhline(level, color="dimgray", linestyle=line, linewidth=1, label=label)
        self.date_axis(ax, days=4)
        ax.set_title("s-score of %s, 2021-09-26 to 2021-10-25" % token)
        ax.set_xlabel("Time (UTC)")
        ax.set_ylabel("s-score")
        ax.legend(fontsize=8, loc="upper right")
        return self.save(fig, name)

    # Backtest: cumulative return of the strategy
    def strategy_return(self, cumulative, name):
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(cumulative.index, cumulative.values, color="black", linewidth=1.2)
        ax.axhline(0, color="black", linewidth=0.5)
        self.date_axis(ax)
        ax.set_title("Cumulative return of the strategy, 2021-09-26 to 2022-09-25")
        ax.set_xlabel("Time (UTC)")
        ax.set_ylabel("Cumulative return")
        return self.save(fig, name)

    # Backtest: histogram of the hourly returns of the strategy
    def return_histogram(self, returns, name):
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(returns.values, bins=100, color="dimgray", edgecolor="black", linewidth=0.3)
        ax.set_title("Hourly returns of the strategy, 2021-09-26 to 2022-09-25")
        ax.set_xlabel("Hourly return")
        ax.set_ylabel("Number of hours")
        return self.save(fig, name)
