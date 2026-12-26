# Is the Nasdaq noise-band momentum edge real?

A pre-registered, out-of-sample test of the intraday momentum rule from Zarattini, Aziz and
Barbon, *Beat the Market* (May 2024), applied to QQQ.

**Status:** code tested on simulated markets. No real-data result yet.

## The rule
- For each half hour, average how far price had moved from the open by that time over the
  last 14 days. That gives a noise band around the open, widened to include any overnight gap.
- Every 30 minutes from 10:00 to 15:30: long above both the band and VWAP, short below both,
  otherwise flat. Always flat by the close.
- Position size targets 2% daily volatility, capped at 1x. QQQ is usually calmer than that,
  so the position is normally 1x and shrinks only in volatile periods.

## Setup
Python 3.10 or later.

    pip install -r requirements.txt
    cp .env.example .env        # then paste in your Alpaca paper keys
    python -m pytest

## Run, in this order
    python run.py synthetic               # simulated market with no edge
    python run.py synthetic --trend 0.015 # simulated market with a realistic edge
    python run.py download                # 2016 to 24 Dec 2026, several minutes, resumable
    python run.py insample                # 2016 to April 2024
    python run.py insample --paper        # the paper's 4x cap and roughly its costs
    python run.py freeze                  # locks the rules; commit frozen.json
    python run.py holdout                 # May 2024 on, once only

To compare with the paper's SPY results, run `download --symbol SPY`, then
`insample --symbol SPY --paper`. The paper starts in 2007, so expect a similar result, not an
identical one.

`download` saves the holdout data too, but `insample` cuts it off before any calculation.
The lock is there to keep you honest. It can be bypassed by deleting files, so the public
commit of `frozen.json` is the real evidence.

## How the backtest avoids fooling itself
- **No lookahead:** a 10:00 decision uses the 09:59 bar's close and fills at the next bar's
  open. A test scrambles all later prices and checks that no decision changes.
- **Checked twice:** a separately written minute-by-minute loop gives the same daily returns.
- **Random timing:** each day is given another random day's trades. This keeps the number and
  length of trades and breaks only the link to that day's prices.
- **Decision rule:** set in `PREREGISTRATION.md` before opening the holdout.

## What the test can and can't detect
200 simulated markets per row, each about as long as the holdout, 1 bp cost per side:

| Average Sharpe after costs | Share passing | Share failing |
|---|---|---|
| -0.50 (no edge) | 4.5% | 78% |
| 0.57 | 55% | 14% |
| 1.00 | 80% | 4% |
| 1.32 | 91% | 0.5% |

The rest are inconclusive. Simulated markets are tidier than real ones, so treat these
detection rates as optimistic.

## Limits
- Random timing tests whether the signal picks its moments. A pass can still come with a 95%
  Sharpe range that includes zero, so report both.
- Costs are a flat assumption, with no market impact and no borrowing cost for shorts.
- Sharpe ratios are not adjusted for interest on cash, which flatters buy-and-hold.
- Prices are adjusted for splits and dividends.
- Half days are listed by hand in `data.py`, up to the end of 2026.

Research project on paper money. Not investment advice.
