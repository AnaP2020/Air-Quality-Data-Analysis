-- sql/03_analysis_layer.sql
-- Purpose: Create the analysis-ready view.
-- Filters:
--   - Four focus countries: ES, PT, FR, DE
--   - Mainland Europe only (excludes Canary Islands, Azores, Caribbean, Réunion)
--   - Station-years with >= 75% PM2.5 data coverage
-- Adds:
--   - region: 'Iberia' (ES, PT) or 'Central Europe' (FR, DE)

DROP VIEW IF EXISTS pm25_analysis;

CREATE VIEW pm25_analysis AS
SELECT
    station_id,
    country,
    CASE
        WHEN country IN ('ES', 'PT') THEN 'Iberia'
        WHEN country IN ('FR', 'DE') THEN 'Central Europe'
    END                 AS region,
    year,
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
FROM annual_raw
WHERE country IN ('ES', 'PT', 'FR', 'DE')
  AND pm25 IS NOT NULL
  AND cov_pm25 >= 0.75
  AND latitude BETWEEN 35 AND 60
  AND longitude BETWEEN -10 AND 30;