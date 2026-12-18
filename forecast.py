"""Can we forecast tomorrow's Jakarta PM2.5? Load data, build features, backtest against simple baselines."""
import argparse
import json
import re
import urllib.request
from datetime import date, datetime
from pathlib import Path

import duckdb
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).parent
SQL_DIR = ROOT / "sql"
BUCKET = "https://openaq-data-archive.s3.amazonaws.com"
STATIONS = {8637: "Jakarta Central", 8320: "Jakarta South"}  # US Embassy monitors via AirNow
WEATHER_URL = (
    "https://archive-api.open-meteo.com/v1/archive?latitude=-6.2&longitude=106.82"
    "&start_date={a}&end_date={b}&timezone=Asia%2FBangkok"
    "&hourly=temperature_2m,precipitation,wind_speed_10m,relative_humidity_2m,boundary_layer_height"
)
WEATHER_COLS = ["temperature_2m", "precipitation", "wind_speed_10m", "relative_humidity_2m", "boundary_layer_height"]

AIR_FEATURES = ["location_id", "pm_today", "pm_mean7", "month", "dow"]
LINEAR_AIR_FEATURES = ["pm_today", "pm_mean7", "month_sin", "month_cos"]  # month as a circle, not a 1-12 line
WEATHER_FEATURES = ["rain_tomorrow", "wind_tomorrow", "rh_tomorrow", "blh_tomorrow", "temp_tomorrow",
                    "rain_today", "wind_today"]
LIMIT = 55  # Indonesia's 24-hour PM2.5 limit, µg/m³ (PP 22/2021)
FIRST_TEST_YEAR = 2019
MIN_TRAIN_ROWS = 100


# ---------- loading ----------

def list_files(station: int, start: date, end: date) -> list[str]:
    """Ask the S3 archive which daily files exist (some days are missing)."""
    urls = []
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        prefix = f"records/csv.gz/locationid={station}/year={y}/month={m:02d}/"
        with urllib.request.urlopen(f"{BUCKET}/?list-type=2&prefix={prefix}&max-keys=1000") as r:
            keys = re.findall(r"<Key>([^<]+)</Key>", r.read().decode())
        for k in keys:
            day = datetime.strptime(re.search(r"-(\d{8})\.csv\.gz$", k).group(1), "%Y%m%d").date()
            if start <= day <= end:
                urls.append(f"{BUCKET}/{k}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return urls


def load_air(con, start: date, end: date) -> None:
    urls = [u for s in STATIONS for u in list_files(s, start, end)]
    print(f"{len(urls)} daily air files")
    con.execute("INSTALL httpfs; LOAD httpfs;")
    con.execute("CREATE OR REPLACE TABLE bronze_air (location_id BIGINT, datetime TIMESTAMPTZ, "
                "parameter VARCHAR, value DOUBLE)")
    # Batches of 30: opening hundreds of web files in one query runs DuckDB out of memory.
    for i in range(0, len(urls), 30):
        con.execute("INSERT INTO bronze_air SELECT location_id, datetime, parameter, value "
                    "FROM read_csv(?, union_by_name=true) WHERE parameter = 'pm25'", [urls[i:i + 30]])


def load_weather(con, start: date, end: date) -> None:
    con.execute("CREATE OR REPLACE TABLE bronze_weather (time TIMESTAMP, temperature_2m DOUBLE, "
                "precipitation DOUBLE, wind_speed_10m DOUBLE, relative_humidity_2m DOUBLE, "
                "boundary_layer_height DOUBLE)")
    for year in range(start.year, end.year + 1):  # one request per year keeps the answers small
        a, b = max(start, date(year, 1, 1)), min(end, date(year, 12, 31))
        with urllib.request.urlopen(WEATHER_URL.format(a=a, b=b)) as r:
            h = json.load(r)["hourly"]
        con.execute("INSERT INTO bronze_weather SELECT unnest(?::TIMESTAMP[]), unnest(?::DOUBLE[]), "
                    "unnest(?::DOUBLE[]), unnest(?::DOUBLE[]), unnest(?::DOUBLE[]), unnest(?::DOUBLE[])",
                    [h["time"]] + [h[c] for c in WEATHER_COLS])


def build_tables(con) -> None:
    for f in ("01_air_daily.sql", "02_weather_daily.sql", "03_features.sql"):
        con.execute((SQL_DIR / f).read_text())


# ---------- backtest ----------

def read_features(con):
    """Return (rows as dicts of floats/strings). Missing values become NaN."""
    cols = ["day", "target_day"] + list(dict.fromkeys(AIR_FEATURES + LINEAR_AIR_FEATURES + WEATHER_FEATURES)) + ["target"]
    sel = ", ".join(f"CAST({c} AS VARCHAR)" if c in ("day", "target_day") else c for c in cols)
    rows = con.execute(f"SELECT {sel} FROM features ORDER BY day, location_id").fetchall()
    days = np.array([r[0] for r in rows], dtype="datetime64[D]")
    target_days = np.array([r[1] for r in rows], dtype="datetime64[D]")
    num = np.array([[np.nan if v is None else float(v) for v in r[2:]] for r in rows])
    return days, target_days, {c: num[:, i] for i, c in enumerate(cols[2:])}


def split(days, target_days, year: int):
    """Train on rows whose target is known before the test year starts; test on rows dated in that year."""
    start, end = np.datetime64(f"{year}-01-01"), np.datetime64(f"{year + 1}-01-01")
    train = target_days < start
    test = (days >= start) & (days < end)
    if train.any() and test.any():  # leak guard: nothing the model learns from may be as new as the test rows
        assert target_days[train].max() <= days[test].min()
    return train, test


def boosted_trees():
    return HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_depth=4,
                                         min_samples_leaf=20, random_state=0)


def ridge():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10))


# name -> (features, model factory). Settings were fixed up front, not tuned on the test years.
MODELS = {
    "boosted trees, air only": (AIR_FEATURES, boosted_trees),
    "boosted trees, air + weather": (AIR_FEATURES + WEATHER_FEATURES, boosted_trees),
    "ridge, air only": (LINEAR_AIR_FEATURES, ridge),
    "ridge, air + weather": (LINEAR_AIR_FEATURES + WEATHER_FEATURES, ridge),
}


def scores(actual, predicted) -> dict:
    """Average error, plus how well 'tomorrow is above the limit' was called."""
    hit = (actual > LIMIT)
    call = (predicted > LIMIT)
    tp = int((hit & call).sum())
    return {"mae": float(np.abs(actual - predicted).mean()),
            "limit_days": int(hit.sum()), "caught": tp, "false_alarms": int((~hit & call).sum())}


def gain_interval(gain, test_days, n=1000) -> dict:
    """Average error saved per day versus 'same as today', with a 95% range.
    Resamples whole weeks, because neighbouring days are not independent."""
    week = test_days.astype("datetime64[D]").astype(int) // 7
    groups = [gain[week == w] for w in np.unique(week)]
    rng = np.random.default_rng(0)
    means = [np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))]).mean()
             for _ in range(n)]
    low, high = np.percentile(means, [2.5, 97.5])
    return {"mean": float(gain.mean()), "low": float(low), "high": float(high)}


def backtest(con) -> dict:
    days, target_days, c = read_features(con)
    y = c["target"]
    per_year, test_days, pooled = [], [], {k: ([], []) for k in ("same as today", "monthly average", *MODELS)}
    for year in range(FIRST_TEST_YEAR, int(str(days.max())[:4]) + 1):
        train, test = split(days, target_days, year)
        if train.sum() < MIN_TRAIN_ROWS or not test.any():
            continue
        preds = {"same as today": c["pm_today"][test]}
        month_mean = {m: y[train][c["month"][train] == m].mean() for m in range(1, 13) if (c["month"][train] == m).any()}
        train_mean = y[train].mean()
        preds["monthly average"] = np.array([month_mean.get(m, train_mean) for m in c["month"][test]])
        for name, (feats, make) in MODELS.items():
            X = np.column_stack([c[f] for f in feats])
            preds[name] = make().fit(X[train], y[train]).predict(X[test])
        row = {"year": year, "train_rows": int(train.sum()), "test_rows": int(test.sum())}
        for k, p in preds.items():
            row[k] = scores(y[test], p)
            pooled[k][0].append(y[test]); pooled[k][1].append(p)
        per_year.append(row)
        test_days.append(days[test])
    overall = {k: scores(np.concatenate(a), np.concatenate(p)) for k, (a, p) in pooled.items()}
    test_days = np.concatenate(test_days)
    today_err = np.abs(np.concatenate(pooled["same as today"][0]) - np.concatenate(pooled["same as today"][1]))
    for k, (a, p) in pooled.items():
        overall[k]["gain_vs_today"] = gain_interval(today_err - np.abs(np.concatenate(a) - np.concatenate(p)), test_days)
    return {"limit": LIMIT, "test_rows": int(sum(r["test_rows"] for r in per_year)),
            "per_year": per_year, "overall": overall}


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("load", "backtest"):
        s = sub.add_parser(name)
        s.add_argument("--db", default="jakarta_pm25.duckdb")
    sub.choices["load"].add_argument("--start", type=date.fromisoformat, default=date(2017, 1, 1))
    sub.choices["load"].add_argument("--end", type=date.fromisoformat, default=date(2025, 11, 5))
    a = p.parse_args()

    con = duckdb.connect(a.db)
    if a.cmd == "load":
        load_air(con, a.start, a.end)
        load_weather(con, a.start, a.end)
        build_tables(con)
        print(con.execute("SELECT count(*) FROM silver_daily").fetchone()[0], "valid station-days,",
              con.execute("SELECT count(*) FROM features").fetchone()[0], "training pairs")
    else:
        result = backtest(con)
        (ROOT / "results.json").write_text(json.dumps(result, indent=2))
        for k, v in result["overall"].items():
            g = v["gain_vs_today"]
            print(f"{k:30s} MAE {v['mae']:5.1f}   saves {g['mean']:+.2f} per day vs today "
                  f"(95%: {g['low']:+.2f} to {g['high']:+.2f})   caught {v['caught']}/{v['limit_days']} limit days, "
                  f"{v['false_alarms']} false alarms")


if __name__ == "__main__":
    main()
