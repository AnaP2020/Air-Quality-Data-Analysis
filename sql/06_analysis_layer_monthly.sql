-- sql/06_analysis_layer_monthly.sql
-- Purpose: Analysis-ready monthly view.
-- Filters: 4 focus countries, >= 75% coverage for that month.
-- Adds region column.

DROP VIEW IF EXISTS pm25_monthly;

CREATE VIEW pm25_monthly AS
SELECT
    station_id,
    country,
    CASE
        WHEN country IN ('ES', 'PT') THEN 'Iberia'
        WHEN country IN ('FR', 'DE') THEN 'Central Europe'
    END                 AS region,
    year,
    month,
    pm25,
    pm10,
    no2,
    o3,
    so2,
    cov_pm25,
    station_type,
    station_area,
    longitude,
    latitude
FROM monthly_raw
WHERE country IN ('ES', 'PT', 'FR', 'DE')
  AND pm25 IS NOT NULL
  AND cov_pm25 >= 0.75;