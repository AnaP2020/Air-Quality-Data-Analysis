-- sql/03_analysis_layer.sql
-- Purpose: Create the annual analysis-ready view.
-- Filters:
--   - 8 focus countries across 5 European regions
--   - Mainland Europe (excludes overseas territories)
--   - Station-years with >= 75% PM2.5 data coverage
-- Adds:
--   - region: 'Iberia', 'Central Europe', 'Southern Europe',
--             'Eastern Europe', or 'Nordics'

DROP VIEW IF EXISTS pm25_analysis;

CREATE VIEW pm25_analysis AS
SELECT
    station_id,
    country,
    CASE
        WHEN country IN ('ES', 'PT') THEN 'Iberia'
        WHEN country IN ('FR', 'DE') THEN 'Central Europe'
        WHEN country = 'IT'          THEN 'Southern Europe'
        WHEN country = 'PL'          THEN 'Eastern Europe'
        WHEN country IN ('SE', 'FI') THEN 'Nordics'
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
WHERE country IN ('ES', 'PT', 'FR', 'DE', 'IT', 'PL', 'SE', 'FI')
  AND pm25 IS NOT NULL
  AND cov_pm25 >= 0.75
  AND latitude BETWEEN 35 AND 70
  AND longitude BETWEEN -10 AND 30;