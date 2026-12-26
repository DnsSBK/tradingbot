import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import config as C
import data
import stats
from engine import daily_returns, simulate, trades

ROOT = Path(__file__).parent
OUT = ROOT / "results"
FROZEN = ROOT / "frozen.json"
HOLDOUT_LOG = ROOT / "holdout_runs.json"
RULE_FILES = ["config.py", "data.py", "engine.py", "stats.py", "PREREGISTRATION.md"]


def fingerprint():
    h = hashlib.sha256()
    for f in RULE_FILES:
        h.update((ROOT / f).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def chart(r, s, name, title):
    cost = s["cost_bps_per_side"]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, soft, grid, blue, orange = "#191919", "#666666", "#e4e4e4", "#257de0", "#f47230"
    plt.rcParams.update({"font.size": 10, "text.color": ink, "axes.labelcolor": soft,
                         "xtick.color": soft, "ytick.color": soft})
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.6), width_ratios=[1.7, 1],
                               layout="constrained")
    x = daily_returns(r, cost)
    d = r.dates.astype("datetime64[D]")
    for y, col, lab in [(np.cumprod(1 + x), blue, "Strategy, after costs"),
                        (np.cumprod(1 + np.nan_to_num(r.hold)), orange, "Buy and hold")]:
        a.plot(d, y, color=col, lw=2, label=lab)
    a.legend(frameon=False, loc="upper left")
    a.set_title("Growth of $1", loc="left", fontsize=11)
    costs = [float(k) for k in s["sharpe_by_cost"]]
    b.plot(costs, list(s["sharpe_by_cost"].values()), color=blue, lw=2, marker="o", ms=6)
    b.axhline(0, color=soft, lw=1)
    b.axvline(cost, color=soft, lw=1, ls=":")
    b.annotate("assumed cost", (cost, 1), xycoords=("data", "axes fraction"),
               xytext=(5, -12), textcoords="offset points", color=soft, fontsize=9)
    b.set_xlabel("Cost per side (basis points)")
    b.set_title("Sharpe at different trading costs", loc="left", fontsize=11)
    for ax in (a, b):
        ax.grid(axis="y", color=grid, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(grid)
        ax.tick_params(length=0)
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.savefig(OUT / f"{name}.png", dpi=150)
    plt.close(fig)


def show(s):
    lo, hi = s["sharpe_95_range"]
    print(f"""
{s['first_day']} to {s['last_day']}, {s['days']} days, {s['trades']} trades, {s['cost_bps_per_side']} bp per side
  Sharpe after costs     {s['sharpe_net']:6.2f}   (95% range {lo:.2f} to {hi:.2f})
  Sharpe before costs    {s['sharpe_gross']:6.2f}
  Annual return          {s['annual_return_net']:6.1%}   volatility {s['annual_vol']:.1%}, worst drawdown {s['max_drawdown']:.1%}
  Break-even cost        {s['breakeven_cost_bps']:6.2f}   bp per side
  Random timing          {s['random_timing_mean_sharpe']:6.2f}   average Sharpe, p = {s['random_timing_p']:.4f}
  Beta to the index      {s['beta_to_index']:6.2f}
  Buy and hold           {s['buy_hold_sharpe']:6.2f}   Sharpe, {s['buy_hold_annual_return']:.1%} a year, drawdown {s['buy_hold_max_drawdown']:.1%}
""")


def finish(r, name, title, cost=C.COST_BPS):
    OUT.mkdir(exist_ok=True)
    s = stats.report(r, cost)
    show(s)
    (OUT / f"{name}.json").write_text(json.dumps(s, indent=2))
    trades(r).to_csv(OUT / f"{name}_trades.csv", index=False)
    chart(r, s, name, title)
    print(f"Saved results/{name}.json, {name}_trades.csv and {name}.png")
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["synthetic", "download", "insample", "freeze", "holdout"])
    ap.add_argument("--symbol", default=C.SYMBOL, help="insample/download only, e.g. SPY")
    ap.add_argument("--paper", action="store_true",
                    help="insample only: the paper's 4x leverage cap and roughly its costs")
    ap.add_argument("--trend", type=float, default=0.0, help="synthetic only: size of planted edge")
    a = ap.parse_args()

    if a.command == "synthetic":
        kind = f"planted edge {a.trend}" if a.trend else "no edge"
        finish(simulate(data.synthetic(trend=a.trend)), "synthetic", f"SIMULATED market, {kind}")

    elif a.command == "download":
        data.download(a.symbol, C.DATA_START, C.HOLDOUT_END)

    elif a.command == "insample":
        bars = data.load(a.symbol).until(C.INSAMPLE_END)
        name, title = f"insample_{a.symbol}", f"{a.symbol} in-sample, 2016 to April 2024"
        if a.paper:
            finish(simulate(bars, max_leverage=4.0), name + "_paper",
                   title + ", paper settings", cost=0.15)
        else:
            finish(simulate(bars), name, title)

    elif a.command == "freeze":
        if HOLDOUT_LOG.exists():
            raise SystemExit("The holdout has already been opened, so it is too late to freeze.")
        FROZEN.write_text(json.dumps({"fingerprint": fingerprint(),
                                      "frozen_at": datetime.now(timezone.utc).isoformat()}, indent=2))
        print("Rules frozen. Commit frozen.json to GitHub now, so the date is public.")

    elif a.command == "holdout":
        if a.symbol != C.SYMBOL or a.paper:
            raise SystemExit("The holdout runs only on the frozen settings.")
        if not FROZEN.exists():
            raise SystemExit("Run `python run.py freeze` first.")
        if json.loads(FROZEN.read_text())["fingerprint"] != fingerprint():
            raise SystemExit("The rules changed after freezing. Undo the change to run the holdout.")
        if HOLDOUT_LOG.exists():
            raise SystemExit("The holdout has already been run once. See holdout_runs.json.")
        bars = data.load(C.SYMBOL).until(C.HOLDOUT_END)
        if bars.dates[-1] < np.datetime64(C.HOLDOUT_END):
            raise SystemExit(f"Data ends {bars.dates[-1]}, before {C.HOLDOUT_END}. "
                             "Delete the last month's file and download again.")
        s = finish(simulate(bars).since(C.HOLDOUT_START), "holdout", f"{C.SYMBOL} holdout, May 2024 on")
        v = stats.verdict(s)
        HOLDOUT_LOG.write_text(json.dumps({"run_at": datetime.now(timezone.utc).isoformat(),
                                           "fingerprint": fingerprint(), "verdict": v,
                                           "sharpe_net": s["sharpe_net"]}, indent=2))
        print("\n" + v)


if __name__ == "__main__":
    main()
