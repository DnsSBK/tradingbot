import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

MINUTES = 390  # 09:30 to 16:00 New York
URL = "https://data.alpaca.markets/v2/stocks/{symbol}/bars"
DATA_DIR = Path(__file__).parent / "data"

# NYSE/Nasdaq 13:00 closes. Listed by hand because after-hours trading carries on past
# 13:00 on these days, so the bars alone look like a normal session.
HALF_DAYS = np.array([
    "2016-11-25", "2017-07-03", "2017-11-24", "2018-07-03", "2018-11-23", "2018-12-24",
    "2019-07-03", "2019-11-29", "2019-12-24", "2020-11-27", "2020-12-24", "2021-11-26",
    "2022-11-25", "2023-07-03", "2023-11-24", "2024-07-03", "2024-11-29", "2024-12-24",
    "2025-07-03", "2025-11-28", "2025-12-24", "2026-11-27", "2026-12-24"],
    dtype="datetime64[D]")


@dataclass
class Bars:
    dates: np.ndarray    # datetime64[D], one per day
    open: np.ndarray     # days x 390
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    length: np.ndarray   # session length in minutes: 390, or 210 on half days

    def until(self, date):
        k = self.dates <= np.datetime64(date)
        return Bars(*(getattr(self, f)[k] for f in self.__dataclass_fields__))


# ---------------------------------------------------------------- download

def load_env(path=Path(__file__).parent / ".env"):
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip("\"'"))


def download(symbol, start, end, url=URL):
    import requests
    load_env()
    try:
        headers = {"APCA-API-KEY-ID": os.environ["ALPACA_KEY_ID"],
                   "APCA-API-SECRET-KEY": os.environ["ALPACA_SECRET_KEY"]}
    except KeyError as e:
        raise SystemExit(f"Missing {e}. Copy .env.example to .env and fill in your keys.")
    folder = DATA_DIR / symbol
    folder.mkdir(parents=True, exist_ok=True)
    end = pd.Timestamp(end) + pd.Timedelta(days=1)
    for month in pd.date_range(pd.Timestamp(start).replace(day=1), end, freq="MS"):
        stop = min(month + pd.offsets.MonthBegin(1), end)
        out = folder / f"{month:%Y-%m}.csv.gz"
        if out.exists() or month >= stop:
            continue
        params = {"timeframe": "1Min", "start": f"{month:%Y-%m-%d}T00:00:00Z",
                  "end": f"{stop:%Y-%m-%d}T00:00:00Z", "limit": 10000,
                  "feed": "sip", "adjustment": "all", "sort": "asc"}
        rows = []
        while True:
            for attempt in range(6):
                r = requests.get(url.format(symbol=symbol), headers=headers,
                                 params=params, timeout=60)
                if r.status_code != 429 and r.status_code < 500:
                    break
                time.sleep(2 ** attempt)
            if r.status_code != 200:
                raise SystemExit(f"Alpaca returned {r.status_code}: {r.text[:300]}")
            page = r.json()
            rows += page.get("bars") or []
            if not page.get("next_page_token"):
                break
            params["page_token"] = page["next_page_token"]
            time.sleep(0.31)  # stay under 200 calls a minute
        if not rows:
            raise SystemExit(f"No bars returned for {month:%Y-%m}")
        df = pd.DataFrame(rows)[["t", "o", "h", "l", "c", "v"]]
        tmp = out.with_suffix(".tmp")
        df.to_csv(tmp, index=False, compression="gzip")
        tmp.rename(out)
        print(f"  {month:%Y-%m}: {len(df):,} bars")


def load(symbol):
    files = sorted((DATA_DIR / symbol).glob("*.csv.gz"))
    if not files:
        raise SystemExit("No data yet. Run: python run.py download")
    return clean(pd.concat([pd.read_csv(f) for f in files], ignore_index=True))


# ---------------------------------------------------------------- cleaning

def clean(df, max_missing=0.05, verbose=True):
    t = pd.to_datetime(df["t"], utc=True).dt.tz_convert("America/New_York")
    minute = (t.dt.hour * 60 + t.dt.minute - 570).to_numpy()
    day = t.dt.tz_localize(None).dt.normalize()
    keep = (minute >= 0) & (minute < MINUTES)
    d = pd.DataFrame({"day": day, "m": minute, **{k: df[k] for k in "ohlcv"}})[keep]
    d = d.drop_duplicates(["day", "m"])
    grid = {k: d.pivot(index="day", columns="m", values=k).reindex(columns=range(MINUTES))
            for k in "ohlcv"}
    close = grid["c"].to_numpy()
    have = ~np.isnan(close)

    dates = grid["c"].index.to_numpy().astype("datetime64[D]")
    length = np.where(np.isin(dates, HALF_DAYS), 210, MINUTES)
    inside = np.arange(MINUTES)[None, :] < length[:, None]
    missing = 1 - (have & inside).sum(1) / length
    ok = (missing <= max_missing) & have[:, 0]
    if verbose and (~ok).any():
        print("Dropped days with missing data:",
              [str(x.date()) for x in grid["c"].index[~ok]])

    filled = pd.DataFrame(close).ffill(axis=1).to_numpy()
    prev = np.column_stack([close[:, 0], filled[:, :-1]])
    arr = {k: np.where(np.isnan(grid[k].to_numpy()), prev, grid[k].to_numpy()) for k in "ohlc"}
    vol = np.nan_to_num(grid["v"].to_numpy())
    for a in arr.values():
        a[~inside] = np.nan
    vol[~inside] = 0
    return Bars(dates[ok], *(arr[k][ok] for k in "ohlc"), vol[ok], length[ok])


# ---------------------------------------------------------------- synthetic

def synthetic(n_days=700, seed=0, trend=0.0, start="2018-01-01"):
    rng = np.random.default_rng(seed)
    x = np.linspace(-1, 1, MINUTES)
    shape = 0.7 + 0.9 * x ** 2
    shape /= np.sqrt((shape ** 2).sum())
    logv = np.zeros(n_days)
    for i in range(1, n_days):
        logv[i] = 0.95 * logv[i - 1] + 0.12 * rng.standard_normal()
    vol = 0.011 * np.exp(logv)
    steps = rng.standard_t(5, (n_days, MINUTES)) / np.sqrt(5 / 3) * shape * vol[:, None]
    if trend:
        move = np.zeros(n_days)
        drift = np.zeros(n_days)
        for m in range(MINUTES):
            if m and m % 30 == 0:
                drift = trend * move / 30
            steps[:, m] += drift
            move += steps[:, m]
    gaps = rng.standard_normal(n_days) * vol * 0.6 + 0.0003
    base = np.cumsum(gaps + np.r_[0, steps.sum(1)[:-1]])
    c = 300 * np.exp(base[:, None] + np.cumsum(steps, 1))
    o = np.column_stack([300 * np.exp(base), c[:, :-1]])
    wick = np.abs(rng.standard_normal((2, n_days, MINUTES))) * vol[:, None] * shape * 0.3
    h = np.maximum(o, c) * (1 + wick[0])
    l = np.minimum(o, c) * (1 - wick[1])
    v = rng.lognormal(10, 0.5, (n_days, MINUTES)) * (shape / shape.mean())
    dates = pd.bdate_range(start, periods=n_days).to_numpy().astype("datetime64[D]")
    return Bars(dates, o, h, l, c, v, np.full(n_days, MINUTES))
