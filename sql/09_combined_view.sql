-- sql/09_combined_view.sql
-- Purpose: Join PM2.5 with ERA5 weather data for modeling.
-- Combines:
--   - pm25_monthly (PM2.5 + station metadata)
--   - weather_era5  (ERA5 weather interpolated to station coordinates)

DROP VIEW IF EXISTS pm25_with_weather;

CREATE VIEW pm25_with_weather AS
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
    -- Weather features
    w.temp_mean,
    w.dewpoint_mean,
    w.wind_mean,
    w.pressure_mean,
    w.precip_sum
FROM pm25_monthly p
INNER JOIN weather_era5 w
    ON  p.station_id = w.station_id
    AND p.year       = w.year
    AND p.month      = w.month;