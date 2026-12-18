-- Daily weather for Jakarta from the hourly Open-Meteo table (bronze_weather, local time).
CREATE OR REPLACE TABLE weather_daily AS
SELECT CAST(time AS DATE) AS day,
       round(sum(precipitation), 2) AS rain_mm,
       round(avg(wind_speed_10m), 2) AS wind_kmh,
       round(avg(relative_humidity_2m), 2) AS rh,
       round(avg(boundary_layer_height), 2) AS blh_m,
       round(avg(temperature_2m), 2) AS temp_c
FROM bronze_weather
GROUP BY 1;
