import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
import config as C
import data
import stats
from engine import daily_returns, simulate, trades


def with_half_days(b, rows=(60, 100)):
    for i in rows:
        b.length[i] = 210
        for a in (b.open, b.high, b.low, b.close):
            a[i, 210:] = np.nan
        b.volume[i, 210:] = 0
    return b


def slow_reference(b, cost_bps):
    """The same rules written independently as a plain minute-by-minute loop."""
    out = {}
    closes, moves = [], []
    for d in range(len(b.dates)):
        n = int(b.length[d])
        op = b.open[d, 0]
        band = {}
        for m in range(30, n, 30):
            past = [x[m] for x in moves[-14:] if m in x]
            band[m] = sum(past) / len(past) if len(moves) >= 14 and len(past) >= 10 else None
        rets = [closes[i] / closes[i - 1] - 1 for i in range(max(1, len(closes) - 14), len(closes))]
        w = min(C.MAX_LEVERAGE, C.VOL_TARGET_DAILY / np.std(rets, ddof=1)) if len(rets) == 14 else None
        pos = cash = pv = vol = 0.0
        today = {}
        for m in range(n):
            if m and m % 30 == 0:
                px = b.close[d, m - 1]
                today[m] = abs(px / op - 1)
                want = 0
                if band[m] is not None:
                    up = max(op, closes[-1]) * (1 + band[m])
                    dn = min(op, closes[-1]) * (1 - band[m])
                    if px > max(up, pv / vol):
                        want = 1
                    elif px < min(dn, pv / vol):
                        want = -1
                f = b.open[d, m]
                cash -= (want - pos) * f + abs(want - pos) * f * cost_bps / 1e4
                pos = want
            pv += (b.high[d, m] + b.low[d, m] + b.close[d, m]) / 3 * b.volume[d, m]
            vol += b.volume[d, m]
        end = b.close[d, n - 1]
        cash += pos * end - abs(pos) * end * cost_bps / 1e4
        if w is not None:
            out[b.dates[d]] = w * cash / op
        closes.append(end)
        moves.append(today)
    return out


def test_matches_independent_loop():
    b = with_half_days(data.synthetic(200, seed=3, trend=0.1))
    r = simulate(b)
    ref = slow_reference(b, 1.0)
    assert list(ref) == list(r.dates)
    np.testing.assert_allclose(daily_returns(r, 1.0), list(ref.values()), atol=1e-12)


def test_no_lookahead():
    """Scrambling everything after a check must not change any decision up to it."""
    b = data.synthetic(80, seed=1, trend=0.1)
    before = simulate(b)
    d, k = 70, 5                      # day 70, sixth check = minute 180
    m = 30 * (k + 1)
    rng = np.random.default_rng(0)
    for a in (b.open, b.high, b.low, b.close, b.volume):
        a[d, m:] *= rng.uniform(0.5, 1.5, 390 - m)
        a[d + 1:] *= rng.uniform(0.5, 1.5, a[d + 1:].shape)
    after = simulate(b)
    i = int(np.where(before.dates == b.dates[d])[0][0])
    np.testing.assert_array_equal(before.pos[:i], after.pos[:i])
    np.testing.assert_array_equal(before.pos[i, :k + 1], after.pos[i, :k + 1])
    np.testing.assert_array_equal(before.weight[:i + 1], after.weight[:i + 1])


def test_trade_list_adds_up():
    r = simulate(with_half_days(data.synthetic(200, seed=3, trend=0.1)))
    assert trades(r)["gross_bps"].sum() / 1e4 == pytest.approx(daily_returns(r, 0).sum())
    assert len(trades(r)) == stats.report(r, n_perm=10, n_boot=10)["trades"]


def raw(day, minutes, tz="America/New_York", price=100.0):
    t = pd.Timestamp(day, tz=tz) + pd.to_timedelta(np.asarray(minutes) + 570, unit="m")
    c = price + np.arange(len(t)) * 0.01
    return pd.DataFrame({"t": t.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ"),
                         "o": c, "h": c + .1, "l": c - .1, "c": c, "v": 100})


def test_cleaning():
    ext = range(-60, 450)                                  # includes pre and post market
    gap = [m for m in ext if m != 50]
    df = pd.concat([raw("2024-03-08", ext), raw("2024-03-11", gap),  # clocks change between
                    raw("2024-07-03", ext), raw("2024-07-05", range(0, 200))])
    b = data.clean(df, verbose=False)
    assert [str(x) for x in b.dates] == ["2024-03-08", "2024-03-11", "2024-07-03"]
    assert list(b.length) == [390, 390, 210]               # last day dropped as incomplete
    assert b.open[0, 0] == b.open[2, 0] == pytest.approx(100.6)   # 09:30 bar, not pre-market
    assert b.close[1, 50] == b.close[1, 49] and b.volume[1, 50] == 0
    assert np.isnan(b.close[2, 210:]).all()


def test_download_follows_pages(tmp_path, monkeypatch):
    import requests
    calls = []

    class Reply:
        status_code, text = 200, ""

        def __init__(self, tok):
            self.tok = tok

        def json(self):
            bar = {"t": "2024-01-02T14:30:00Z", "o": 1, "h": 1, "l": 1, "c": 1, "v": 1, "n": 1, "vw": 1}
            return {"bars": [bar], "next_page_token": None if self.tok else "abc"}

    def get(url, headers, params, timeout):
        calls.append(dict(params))
        return Reply(params.get("page_token"))

    monkeypatch.setattr(requests, "get", get)
    monkeypatch.setattr(data, "DATA_DIR", tmp_path)
    monkeypatch.setenv("ALPACA_KEY_ID", "x")
    monkeypatch.setenv("ALPACA_SECRET_KEY", "x")
    data.download("QQQ", "2024-01-01", "2024-02-10")
    assert [(c["start"][:10], c["end"][:10], c.get("page_token")) for c in calls] == [
        ("2024-01-01", "2024-02-01", None), ("2024-01-01", "2024-02-01", "abc"),
        ("2024-02-01", "2024-02-11", None), ("2024-02-01", "2024-02-11", "abc")]
    data.download("QQQ", "2024-01-01", "2024-02-10")
    assert len(calls) == 4                                 # second run uses the cache


def test_holdout_is_guarded(tmp_path, monkeypatch):
    import run
    for f in run.RULE_FILES:
        (tmp_path / f).write_bytes((run.ROOT / f).read_bytes())
    monkeypatch.setattr(run, "ROOT", tmp_path)
    monkeypatch.setattr(run, "OUT", tmp_path / "results")
    monkeypatch.setattr(run, "FROZEN", tmp_path / "frozen.json")
    monkeypatch.setattr(run, "HOLDOUT_LOG", tmp_path / "holdout_runs.json")
    fake = data.synthetic(900, start="2023-08-01")
    fake.dates = pd.bdate_range(end="2026-12-24", periods=900).to_numpy().astype("datetime64[D]")
    monkeypatch.setattr(data, "load", lambda s: fake)

    def go(cmd):
        monkeypatch.setattr(sys, "argv", ["run.py", cmd])
        run.main()

    with pytest.raises(SystemExit, match="freeze"):
        go("holdout")
    go("freeze")
    text = (tmp_path / "config.py").read_text()
    (tmp_path / "config.py").write_text(text.replace("LOOKBACK_DAYS = 14", "LOOKBACK_DAYS = 90"))
    with pytest.raises(SystemExit, match="changed"):
        go("holdout")
    (tmp_path / "config.py").write_text(text)
    go("holdout")
    with pytest.raises(SystemExit, match="already"):
        go("holdout")
