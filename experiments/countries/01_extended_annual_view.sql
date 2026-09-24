-- experiments/countries/01_extended_annual_view.sql
-- Purpose: Extended annual analysis view for the country-expansion experiment.
-- Adds BE and NL to Western Europe (alongside GB).
-- 14 countries total, 7 regions.

DROP VIEW IF EXISTS pm25_analysis_ext;

CREATE VIEW pm25_analysis_ext AS
SELECT
    station_id,
    country,
    CASE
        WHEN country IN ('ES', 'PT')            THEN 'Iberia'
        WHEN country IN ('FR', 'DE')            THEN 'Central Europe'
        WHEN country IN ('GB', 'BE', 'NL')      THEN 'Western Europe'
        WHEN country = 'IT'                     THEN 'Southern Europe'
        WHEN country IN ('PL', 'RO')            THEN 'Eastern Europe'
        WHEN country IN ('SE', 'FI', 'NO')      THEN 'Nordics'
        WHEN country = 'TR'                     THEN 'Southeastern Europe'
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
WHERE country IN ('ES', 'PT', 'FR', 'DE', 'IT', 'PL', 'SE', 'FI',
                  'NO', 'GB', 'RO', 'TR', 'BE', 'NL')
  AND pm25 IS NOT NULL
  AND cov_pm25 >= 0.75
  AND latitude BETWEEN 35 AND 72
  AND longitude BETWEEN -10 AND 46;