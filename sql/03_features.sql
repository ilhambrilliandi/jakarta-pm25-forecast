-- One row per station-day where both today and tomorrow have a valid PM2.5 day.
-- Question the model answers: given today's air, what will tomorrow's PM2.5 be?
-- Tomorrow's weather uses observed values as a stand-in for a perfect weather forecast.
CREATE OR REPLACE TABLE features AS
WITH a AS (
    SELECT location_id, day, pm25,
           round(avg(pm25) OVER (PARTITION BY location_id ORDER BY day
                                 RANGE BETWEEN INTERVAL 6 DAYS PRECEDING AND CURRENT ROW), 1) AS pm_mean7
    FROM silver_daily
)
SELECT a.location_id, a.day, n.day AS target_day,
       a.pm25 AS pm_today, a.pm_mean7,
       month(n.day) AS month, dayofweek(n.day) AS dow,
       round(sin(2 * pi() * month(n.day) / 12), 4) AS month_sin, round(cos(2 * pi() * month(n.day) / 12), 4) AS month_cos,
       wt.rain_mm AS rain_tomorrow, wt.wind_kmh AS wind_tomorrow, wt.rh AS rh_tomorrow,
       wt.blh_m AS blh_tomorrow, wt.temp_c AS temp_tomorrow,
       w0.rain_mm AS rain_today, w0.wind_kmh AS wind_today,
       n.pm25 AS target
FROM a
JOIN silver_daily n ON n.location_id = a.location_id AND n.day = a.day + 1
LEFT JOIN weather_daily wt ON wt.day = n.day
LEFT JOIN weather_daily w0 ON w0.day = a.day;
