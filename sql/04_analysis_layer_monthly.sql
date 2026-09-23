-- sql/06_analysis_layer_monthly.sql
-- Purpose: Create the monthly analysis-ready view.
-- Filters: same as pm25_analysis (8 countries, 5 regions, mainland, >=75% coverage)
-- Also requires the station to appear in the annual view for consistency.

DROP VIEW IF EXISTS pm25_monthly;

CREATE VIEW pm25_monthly AS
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
WHERE country IN ('ES', 'PT', 'FR', 'DE', 'IT', 'PL', 'SE', 'FI')
  AND pm25 IS NOT NULL
  AND cov_pm25 >= 0.75
  AND latitude BETWEEN 35 AND 70
  AND longitude BETWEEN -10 AND 30
  AND station_id IN (SELECT station_id FROM pm25_analysis);