-- sql/10_combined_view_blh.sql
-- Purpose: Combined PM2.5 + weather + boundary layer height.
--          Used for the extended feature set model.

DROP VIEW IF EXISTS pm25_with_weather_blh;

CREATE VIEW pm25_with_weather_blh AS
SELECT
    p.station_id, p.country, p.region, p.year, p.month,
    p.pm25, p.pm10, p.no2, p.o3, p.so2,
    p.station_type, p.station_area, p.latitude, p.longitude,
    w.temp_mean, w.dewpoint_mean, w.wind_mean, w.pressure_mean, w.precip_sum,
    b.blh_mean
FROM pm25_with_weather p
INNER JOIN weather_blh b
    ON  p.station_id = b.station_id
    AND p.year       = b.year
    AND p.month      = b.month;