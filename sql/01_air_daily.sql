-- Daily PM2.5 per station from the raw hourly archive (bronze_air).
-- Same rules as jakarta-air-duckdb: pm25 only, drop -999 markers and impossible values,
-- Jakarta time (WIB), one value per station-hour, a day needs 18 of 24 hours.
CREATE OR REPLACE TABLE silver_daily AS
WITH hourly AS (
    SELECT location_id,
           date_trunc('hour', datetime AT TIME ZONE 'Asia/Jakarta') AS hr,
           avg(value) AS v
    FROM bronze_air
    WHERE parameter = 'pm25' AND value >= 0 AND value <= 1000
    GROUP BY 1, 2
)
-- Rounded to 0.1 µg/m³ (the sensors' precision) so tiny float differences can't change results.
SELECT location_id, CAST(hr AS DATE) AS day, round(avg(v), 1) AS pm25
FROM hourly
GROUP BY 1, 2
HAVING count(*) >= 18;
