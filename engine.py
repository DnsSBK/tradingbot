from dataclasses import dataclass

import numpy as np
import pandas as pd

import config as C


@dataclass
class Run:
    dates: np.ndarray
    pos: np.ndarray      # days x checks, in {-1, 0, 1}
    slot: np.ndarray     # price change over each slot / day's open
    fill: np.ndarray     # fill price at each check / day's open
    last: np.ndarray     # session close / day's open
    weight: np.ndarray   # share of equity committed that day
    hold: np.ndarray     # close-to-close return of just holding

    def since(self, date):
        k = self.dates >= np.datetime64(date)
        return Run(*(getattr(self, f)[k] for f in self.__dataclass_fields__))


def _past_mean(a, n, min_periods):
    return pd.DataFrame(a).rolling(n, min_periods=min_periods).mean().shift(1).to_numpy(copy=True)


def simulate(b, lookback=C.LOOKBACK_DAYS, mult=C.BAND_MULTIPLIER,
             max_leverage=C.MAX_LEVERAGE, vol_target=C.VOL_TARGET_DAILY):
    checks = np.arange(C.CHECK_EVERY_MIN, 390, C.CHECK_EVERY_MIN)
    n = len(b.dates)
    day_open = b.open[:, 0]
    day_close = b.close[np.arange(n), b.length - 1]
    prev_close = np.r_[np.nan, day_close[:-1]]
    price = b.close[:, checks - 1]                      # last closed bar
    active = checks[None, :] < b.length[:, None]

    # Noise band. Half days have no afternoon values, so allow a few gaps in the average.
    move = np.abs(price / day_open[:, None] - 1)
    sigma = _past_mean(move, lookback, lookback - 4)
    sigma[:lookback] = np.nan
    upper = np.fmax(day_open, prev_close)[:, None] * (1 + mult * sigma)
    lower = np.fmin(day_open, prev_close)[:, None] * (1 - mult * sigma)

    typical = np.nan_to_num((b.high + b.low + b.close) / 3)
    vwap = (np.cumsum(typical * b.volume, 1) /
            np.maximum(np.cumsum(b.volume, 1), 1e-12))[:, checks - 1]

    pos = np.where((price > upper) & (price > vwap), 1,
                   np.where((price < lower) & (price < vwap), -1, 0))
    pos = np.where(active, pos, 0)

    fill = np.where(active, b.open[:, checks], day_close[:, None]) / day_open[:, None]
    last = day_close / day_open
    slot = np.diff(np.column_stack([fill, last]), axis=1)

    hold = day_close / prev_close - 1
    rv = (pd.Series(hold).rolling(lookback).std().shift(1)).to_numpy()
    weight = np.nan_to_num(np.minimum(max_leverage, vol_target / rv))
    ready = ~np.isnan(rv)
    return Run(*(x[ready] for x in (b.dates, pos, slot, fill, last, weight, hold)))


def turnover(pos, fill, last):
    flat = np.zeros((len(pos), 1))
    change = np.abs(np.diff(np.column_stack([flat, pos, flat]), axis=1))
    return (change * np.column_stack([fill, last])).sum(1)


def daily_returns(r, cost_bps, pos=None):
    pos = r.pos if pos is None else pos
    gross = (pos * r.slot).sum(1)
    return r.weight * (gross - turnover(pos, r.fill, r.last) * cost_bps / 1e4)


def trades(r):
    times = [f"{(570 + m) // 60:02d}:{(570 + m) % 60:02d}"
             for m in range(C.CHECK_EVERY_MIN, 390, C.CHECK_EVERY_MIN)] + ["close"]
    out = []
    for d in range(len(r.pos)):
        p = np.r_[0, r.pos[d], 0]
        px = np.r_[r.fill[d], r.last[d]]
        start = None
        for k in range(len(px)):
            if p[k + 1] != p[k]:
                if p[k]:
                    out.append((r.dates[d], times[start], times[k], p[k], r.weight[d],
                                p[k] * (px[k] - px[start]) * r.weight[d] * 1e4))
                start = k
    return pd.DataFrame(out, columns=["date", "entry", "exit", "side", "weight", "gross_bps"])
