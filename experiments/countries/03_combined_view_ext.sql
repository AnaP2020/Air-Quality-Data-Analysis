-- experiments/countries/03_combined_view_ext.sql
-- Purpose: Combined PM2.5 + weather + BLH for the extended 12-country dataset.
-- Joins:
--   - pm25_monthly_ext   (PM2.5 + station metadata)
--   - weather_era5_ext    (extended ERA5 weather)
--   - weather_blh_ext     (extended BLH)
--
-- Run from MySQL client: source experiments/countries/03_combined_view_ext.sql;

DROP VIEW IF EXISTS pm25_with_weather_ext;

CREATE VIEW pm25_with_weather_ext AS
SELECT
    p.station_id,
    p.country,
    p.region,
    p.year,
    p.month,
    p.pm25,
    p.station_type,
    p.station_area,
    p.latitude,
    p.longitude,
    w.temp_mean,
    w.dewpoint_mean,
    w.wind_mean,
    w.pressure_mean,
    w.precip_sum,
    b.blh_mean
FROM pm25_monthly_ext p
INNER JOIN weather_era5_ext w
    ON  p.station_id = w.station_id
    AND p.year       = w.year
    AND p.month      = w.month
INNER JOIN weather_blh_ext b
    ON  p.station_id = b.station_id
    AND p.year       = b.year
    AND p.month      = b.month;