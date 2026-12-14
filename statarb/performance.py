# performance.py
# Performance: Sharpe ratio, maximum drawdown and other measures of an hourly return series.

import numpy as np
import pandas as pd


class Performance:

    # returns: hourly returns; periods: number of hours in a year
    def __init__(self, returns, periods=8760, risk_free=0.0):
        self.returns = pd.Series(returns, dtype=float)
        self.periods = periods
        self.risk_free = risk_free

    # Value of 1 dollar invested at the start, compounded hourly
    def wealth(self):
        return (1 + self.returns).cumprod()

    def cumulative_return(self):
        return self.wealth() - 1

    def total_return(self):
        return self.wealth().iloc[-1] - 1

    def annual_return(self):
        return (1 + self.total_return()) ** (self.periods / len(self.returns)) - 1

    def annual_volatility(self):
        return self.returns.std(ddof=1) * np.sqrt(self.periods)

    # Mean hourly excess return over its standard deviation, scaled by sqrt(8760)
    def sharpe_ratio(self):
        excess = self.returns - self.risk_free / self.periods
        return excess.mean() / excess.std(ddof=1) * np.sqrt(self.periods)

    # Drop from the highest earlier value, as a fraction of that value; the starting
    # value of 1 counts as a peak
    def drawdown(self):
        wealth = self.wealth()
        peak = np.maximum(wealth.cummax(), 1.0)
        return 1 - wealth / peak

    def max_drawdown(self):
        return self.drawdown().max()

    def summary(self):
        return {
            "total_return": self.total_return(),
            "annual_return": self.annual_return(),
            "annual_volatility": self.annual_volatility(),
            "sharpe_ratio": self.sharpe_ratio(),
            "max_drawdown": self.max_drawdown(),
            "best_hour": self.returns.max(),
            "worst_hour": self.returns.min(),
            "share_positive_hours": (self.returns > 0).sum() / (self.returns != 0).sum(),
        }
