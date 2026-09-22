-- sql/06_analysis_layer_monthly.sql
-- Purpose: Analysis-ready monthly view.
-- Filters:
--   - 4 focus countries
--   - mainland Europe only
--   - monthly coverage >= 75%
--   - station must also appear in the annual view (consistency check)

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
  AND cov_pm25 >= 0.75
  AND latitude BETWEEN 35 AND 60
  AND longitude BETWEEN -10 AND 30
  AND station_id IN (SELECT station_id FROM pm25_analysis);