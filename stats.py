import numpy as np

import config as C
from engine import daily_returns, turnover

YEAR = 252


def sharpe(x, axis=-1):
    s = x.std(axis=axis, ddof=1)
    return np.where(s > 0, x.mean(axis=axis) / np.where(s > 0, s, 1), 0) * np.sqrt(YEAR)


def drawdown(x):
    eq = np.r_[1, np.cumprod(1 + x)]
    return float((eq / np.maximum.accumulate(eq) - 1).min())


def bootstrap_ci(x, n=C.N_BOOTSTRAP, block=C.BLOCK_DAYS, seed=C.SEED):
    rng = np.random.default_rng(seed)
    blocks = int(np.ceil(len(x) / block))
    out = np.empty(n)
    for i in range(n):
        s = rng.integers(0, len(x), blocks)
        idx = (s[:, None] + np.arange(block)).ravel()[:len(x)] % len(x)
        out[i] = sharpe(x[idx])
    return [float(q) for q in np.percentile(out, [2.5, 97.5])]


def random_timing(r, cost_bps, n=C.N_PERMUTATIONS, seed=C.SEED):
    rng = np.random.default_rng(seed)
    out = np.empty(n)
    for i in range(n):
        out[i] = sharpe(daily_returns(r, cost_bps, r.pos[rng.permutation(len(r.pos))]))
    return out


def report(r, cost_bps=C.COST_BPS, n_perm=C.N_PERMUTATIONS, n_boot=C.N_BOOTSTRAP):
    x = daily_returns(r, cost_bps)
    gross = daily_returns(r, 0)
    traded = r.weight * turnover(r.pos, r.fill, r.last)
    years = len(x) / YEAR
    rand = random_timing(r, cost_bps, n_perm)
    s = float(sharpe(x))
    hold = np.nan_to_num(r.hold)
    beta = float(np.cov(x, hold)[0, 1] / hold.var(ddof=1))
    return {
        "first_day": str(r.dates[0]), "last_day": str(r.dates[-1]), "days": len(x),
        "cost_bps_per_side": cost_bps,
        "sharpe_net": s,
        "sharpe_95_range": bootstrap_ci(x, n_boot),
        "sharpe_gross": float(sharpe(gross)),
        "annual_return_net": float(np.prod(1 + x) ** (1 / years) - 1),
        "annual_vol": float(x.std(ddof=1) * np.sqrt(YEAR)),
        "max_drawdown": drawdown(x),
        "breakeven_cost_bps": float(gross.sum() / traded.sum() * 1e4) if traded.sum() else 0.0,
        "trades": int((np.diff(np.column_stack([np.zeros(len(r.pos)), r.pos]), axis=1) != 0)
                      [r.pos != 0].sum()),
        "days_traded": float((r.pos != 0).any(1).mean()),
        "average_weight": float(r.weight.mean()),
        "random_timing_mean_sharpe": float(rand.mean()),
        "random_timing_p": float((1 + (rand >= s).sum()) / (1 + len(rand))),
        "beta_to_index": beta,
        "buy_hold_sharpe": float(sharpe(hold)),
        "buy_hold_annual_return": float(np.prod(1 + hold) ** (1 / years) - 1),
        "buy_hold_max_drawdown": drawdown(hold),
        "sharpe_by_cost": {str(c): float(sharpe(daily_returns(r, c))) for c in C.COST_GRID_BPS},
        "return_by_year": {str(y): float(np.prod(1 + x[r.dates.astype("datetime64[Y]") == y]) - 1)
                           for y in np.unique(r.dates.astype("datetime64[Y]"))},
    }


def verdict(s):
    if s["sharpe_net"] <= 0:
        return "FAIL: loses money after costs"
    if s["random_timing_p"] < 0.05 and s["breakeven_cost_bps"] >= 2 * s["cost_bps_per_side"]:
        return "PASS: beats random timing and survives double the assumed cost"
    return "INCONCLUSIVE: positive after costs, but not clearly better than luck"
