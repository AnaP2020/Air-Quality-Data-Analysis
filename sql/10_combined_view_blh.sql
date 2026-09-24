-- sql/10_combined_view_blh.sql
-- Purpose: Combined PM2.5 + weather + boundary layer height.
--          Extends pm25_with_weather with blh_mean.

DROP VIEW IF EXISTS pm25_with_weather_blh;

CREATE VIEW pm25_with_weather_blh AS
SELECT
    p.station_id, p.country, p.region, p.year, p.month,
    p.pm25,
    p.station_type, p.station_area, p.latitude, p.longitude,
    p.temp_mean, p.dewpoint_mean, p.wind_mean, p.pressure_mean, p.precip_sum,
    b.blh_mean
FROM pm25_with_weather p
INNER JOIN weather_blh b
    ON  p.station_id = b.station_id
    AND p.year       = b.year
    AND p.month      = b.month;