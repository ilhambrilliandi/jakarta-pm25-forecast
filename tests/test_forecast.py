"""Tests run on small made-up data, so they need no network. Run: uv run pytest"""
import duckdb
import numpy as np
import pytest

import forecast


def air_table(con, rows_sql: str) -> None:
    con.execute("CREATE TABLE bronze_air (location_id BIGINT, datetime TIMESTAMPTZ, parameter VARCHAR, value DOUBLE)")
    con.execute(f"INSERT INTO bronze_air {rows_sql}")


def weather_table(con, first="2017-01-01", last="2021-12-31") -> None:
    con.execute("CREATE TABLE bronze_weather (time TIMESTAMP, temperature_2m DOUBLE, precipitation DOUBLE, "
                "wind_speed_10m DOUBLE, relative_humidity_2m DOUBLE, boundary_layer_height DOUBLE)")
    con.execute(f"""INSERT INTO bronze_weather
        SELECT t, 28, (epoch(t) / 3600) % 5, 10 + (epoch(t) / 3600) % 7, 70, 800
        FROM generate_series(TIMESTAMP '{first}', TIMESTAMP '{last} 23:00', INTERVAL 1 HOUR) AS g(t)""")


def make_synthetic():
    """Two stations, 2017-2021, hourly PM2.5 with a yearly wave, ~1 day in 10 missing."""
    con = duckdb.connect()
    air_table(con, """
        SELECT s, timezone('Asia/Jakarta', t), 'pm25',
               40 + 20 * sin(epoch(t) / 86400 / 58) + (hash(t::VARCHAR || s) % 7)
        FROM generate_series(TIMESTAMP '2017-01-01', TIMESTAMP '2021-12-31 23:00', INTERVAL 1 HOUR) AS g(t),
             (VALUES (8637), (8320)) AS st(s)
        WHERE hash(CAST(t AS DATE)::VARCHAR || s) % 10 <> 0""")
    weather_table(con)
    return con


@pytest.fixture(scope="module")
def synthetic():
    con = make_synthetic()
    forecast.build_tables(con)
    return con


def test_day_needs_18_hours():
    con = duckdb.connect()
    air_table(con, """
        SELECT 1, timezone('Asia/Jakarta', TIMESTAMP '2020-01-01' + to_hours(h)), 'pm25', 30.0 FROM range(18) t(h)
        UNION ALL
        SELECT 1, timezone('Asia/Jakarta', TIMESTAMP '2020-01-02' + to_hours(h)), 'pm25', 30.0 FROM range(17) t(h)""")
    weather_table(con, "2020-01-01", "2020-01-03")
    forecast.build_tables(con)
    assert con.execute("SELECT CAST(day AS VARCHAR) FROM silver_daily").fetchall() == [("2020-01-01",)]


def test_no_reading_markers_and_impossible_values_are_dropped():
    con = duckdb.connect()
    air_table(con, """
        SELECT 1, timezone('Asia/Jakarta', TIMESTAMP '2020-01-01' + to_hours(h)), 'pm25',
               CASE WHEN h < 18 THEN 30.0 WHEN h < 21 THEN -999.0 ELSE 5000.0 END
        FROM range(24) t(h)""")
    weather_table(con, "2020-01-01", "2020-01-03")
    forecast.build_tables(con)
    assert con.execute("SELECT count(*), max(pm25) FROM silver_daily").fetchone() == (1, 30.0)


def test_features_only_pair_consecutive_valid_days(synthetic):
    bad = synthetic.execute("""SELECT count(*) FROM features f
        WHERE NOT EXISTS (SELECT 1 FROM silver_daily s WHERE s.location_id = f.location_id AND s.day = f.target_day)
           OR f.target_day <> f.day + 1""").fetchone()[0]
    assert bad == 0
    assert synthetic.execute("SELECT count(*) FROM features").fetchone()[0] > 1000


def test_split_never_trains_on_the_test_period(synthetic):
    days, target_days, _ = forecast.read_features(synthetic)
    for year in (2019, 2020, 2021):
        train, test = forecast.split(days, target_days, year)
        assert train.any() and test.any()
        assert not (train & test).any()
        assert target_days[train].max() < np.datetime64(f"{year}-01-01")
        assert days[test].min() >= np.datetime64(f"{year}-01-01")


def test_scores_count_limit_days():
    actual = np.array([60.0, 70.0, 20.0, 30.0])
    predicted = np.array([65.0, 40.0, 58.0, 30.0])
    s = forecast.scores(actual, predicted)
    assert s["mae"] == pytest.approx((5 + 30 + 38 + 0) / 4)
    assert (s["limit_days"], s["caught"], s["false_alarms"]) == (2, 1, 1)


def test_baseline_score_matches_hand_calculation(synthetic):
    result = forecast.backtest(synthetic)
    days, _, c = forecast.read_features(synthetic)
    test = days >= np.datetime64(f"{forecast.FIRST_TEST_YEAR}-01-01")
    by_hand = np.abs(c["target"][test] - c["pm_today"][test]).mean()
    assert result["overall"]["same as today"]["mae"] == pytest.approx(by_hand)


def rounded(x):
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    return round(x, 6) if isinstance(x, float) else x


def test_changing_the_future_does_not_change_earlier_years(synthetic):
    """If the model peeked at later data, wrecking 2020-2021 would move the 2019 result."""
    before = forecast.backtest(synthetic)["per_year"][0]
    con = make_synthetic()
    con.execute("UPDATE bronze_air SET value = value * 10 WHERE datetime >= TIMESTAMPTZ '2020-02-01 00:00+07'")
    forecast.build_tables(con)
    after = forecast.backtest(con)["per_year"][0]
    assert before["year"] == after["year"] == 2019
    assert rounded(before) == rounded(after)  # rounding hides float noise, a real leak would be far bigger


def test_gain_interval_is_tight_when_every_day_gains_the_same():
    days = np.arange("2020-01-01", "2020-03-01", dtype="datetime64[D]")
    g = forecast.gain_interval(np.full(len(days), 2.0), days)
    assert g == {"mean": 2.0, "low": 2.0, "high": 2.0}
