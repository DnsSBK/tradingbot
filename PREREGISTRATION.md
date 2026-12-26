# Decision rule, written before the holdout is opened

**Question:** does the intraday noise-band momentum rule published in May 2024 still make
money on QQQ, after costs, on data its authors could not have used?

**Rules:** the values in `config.py`, taken from the paper. The one deliberate change is a
1x leverage cap in place of 4x.

**Holdout:** 1 May 2024 to 24 December 2026, run once.

| Verdict | Condition |
|---|---|
| Pass | Sharpe after costs is above 0, random-timing p is below 0.05, and the break-even cost is at least twice the assumed cost |
| Inconclusive | Sharpe after costs is above 0, but either of the other two fails |
| Fail | Sharpe after costs is 0 or below |

All three outcomes get written up.
