# data.py
# MarketData: hourly token prices and the 40-token universe of each hour.

import numpy as np
import pandas as pd


class MarketData:

    # prices: DataFrame indexed by UTC hour, one column per token
    # universe: DataFrame indexed by the same hours, columns 0..39 holding token names
    def __init__(self, prices, universe):
        if not prices.index.equals(universe.index):
            raise ValueError("Price and universe files must have the same hours.")
        if not prices.index.is_monotonic_increasing or prices.index.has_duplicates:
            raise ValueError("Hours must be increasing and unique.")

        # A price of 0 in the file means no price, as for a token that is not listed yet
        self.raw = prices.astype(float).where(prices > 0)
        # Forward fill only carries past prices forward, so no future data is used
        self.filled = self.raw.ffill()
        # R_k = (S_k - S_{k-1}) / S_{k-1}
        self.returns = self.filled.pct_change(fill_method=None)

        self.index = prices.index
        self.tokens = list(prices.columns)
        self.column = {token: j for j, token in enumerate(self.tokens)}

        self.raw_values = self.raw.values
        self.filled_values = self.filled.values
        self.return_values = self.returns.values

        # Token list of every hour; some early hours have fewer than 40 names
        self.members = []
        for row in universe.values:
            names = [x for x in row if isinstance(x, str)]
            missing = [x for x in names if x not in self.column]
            if missing:
                raise ValueError("Universe tokens with no price column: " + ", ".join(missing))
            self.members.append(names)

    @classmethod
    def from_csv(cls, price_file, universe_file):
        prices = pd.read_csv(price_file)
        universe = pd.read_csv(universe_file)
        hours = pd.DatetimeIndex(pd.to_datetime(prices["startTime"], utc=True), name="startTime")
        prices = prices.drop(columns=["startTime", "time"])
        universe = universe.drop(columns=["startTime", "time"])
        prices.index = hours
        universe.index = hours
        return cls(prices, universe)

    # Row number of an hour
    def position(self, t):
        return self.index.get_loc(pd.Timestamp(t))

    def universe(self, t):
        return self.members[self.position(t)]

    # Row numbers of every hour from start to end, both included
    def hours_between(self, start, end):
        first = self.index.searchsorted(pd.Timestamp(start))
        last = self.index.searchsorted(pd.Timestamp(end), side="right")
        return np.arange(first, last)

    # Share of hours k = t-M, ..., t-1 in which each token has a price in the file
    def valid_share(self, i, M, columns):
        block = self.raw_values[i - M:i, columns]
        return np.mean(~np.isnan(block), axis=0)

    # Hourly returns R_k for k = t-M, ..., t-1 (M rows). A return that cannot be
    # computed because the token had no earlier price is set to 0.
    def window_returns(self, i, M, columns):
        block = self.return_values[i - M:i, columns]
        return np.nan_to_num(block, nan=0.0)

    # Returns R_t of hour t for the given columns, 0 where not available
    def returns_at(self, i, columns):
        return np.nan_to_num(self.return_values[i, columns], nan=0.0)

    def price_at(self, i, columns):
        return self.filled_values[i, columns]
