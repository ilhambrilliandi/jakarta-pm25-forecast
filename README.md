# Can we forecast tomorrow's Jakarta PM2.5?

A backtest that asks one question: given today's air and weather, can a model predict tomorrow's PM2.5 in Jakarta better than just repeating today's value?

**Answer: barely.** The best model saves 0.4 µg/m³ a day against "same as today", and the 95% range (-0.2 to +1.0) includes zero. That is a tie.

[Results page](https://ilhambrilliandi.github.io/jakarta-pm25-forecast/) with a hoverable chart.

![Results page preview](docs/preview.png)

## Results (2019 to 2025, 2,387 test days)

| Model | Average error (µg/m³) | Saved per day vs today (95% range) | Verdict |
|---|---|---|---|
| Same as today | 12.7 | baseline | Baseline |
| Monthly average | 18.5 | -5.77 (-7.23 to -4.37) | Worse |
| Boosted trees, air only | 14.7 | -2.06 (-3.21 to -0.97) | Worse |
| Boosted trees, air + weather | 16.3 | -3.65 (-5.56 to -1.95) | Worse |
| Ridge, air only | 12.3 | +0.37 (-0.21 to +0.98) | Tie |
| Ridge, air + weather | 12.3 | +0.41 (-0.16 to +1.07) | Tie |

Numbers come from `results.json`. Per-year results and the limit-day catch rates are in there and on the results page.

## How it works

- **Air data:** two US Embassy monitors in Jakarta from the [OpenAQ archive](https://openaq.org), cleaned with the same rules as [jakarta-air-duckdb](https://github.com/ilhambrilliandi/jakarta-air-duckdb). A day needs 18 valid hours.
- **Weather:** rain, wind, humidity, mixing height and temperature from [Open-Meteo](https://open-meteo.com) (CC BY 4.0).
- **Each row:** today's PM2.5, the 7-day average, the calendar, and weather, with tomorrow's PM2.5 as the answer. Only days where both today and tomorrow have valid data are used.
- **Backtest:** walk forward by year. Each round trains only on rows whose answer is known before the test year starts, then scores that year. A test checks that nothing from the future leaks in.
- **Models:** two baselines (same as today, monthly average), boosted trees and ridge regression, each with and without weather. Settings were fixed up front, not tuned on the test years.
- **Uncertainty:** the 95% range resamples whole weeks, because neighbouring days are alike.

## Run it

```bash
uv sync
uv run python forecast.py load       # about 12 minutes: downloads air and weather into DuckDB
uv run python forecast.py backtest   # prints the table and writes results.json
uv run pytest                        # no network needed
```

## What I learned

- Today's and tomorrow's PM2.5 are only moderately linked (correlation 0.58), so a lot of the day-to-day change is not predictable from these inputs.
- The tree model lost first. With 1,000 to 3,000 rows it fits noise. I then added a simple linear model, which ties the baseline. I report both.
- Averages on a few thousand rows move between runs because of floating-point order. Rounding the daily values to the sensor's precision made the results repeatable.

## Limits

- Tomorrow's weather is what actually happened, a stand-in for a perfect weather forecast. A real forecast would be worse.
- One weather point (central Jakarta) stands in for both monitors.
- Test years differ in size (70 to 654 days), so single years are noisy.
- The OpenAQ archive stops on 5 November 2025, so there is no live forecast.
- The limit used for "caught" and "false alarms" is Indonesia's 24-hour PM2.5 limit of 55 µg/m³.
