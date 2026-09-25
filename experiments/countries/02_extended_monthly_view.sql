-- experiments/countries/02_extended_monthly_view.sql
-- Purpose: Extended monthly analysis view — 22 countries, 8 regions.

DROP VIEW IF EXISTS pm25_monthly_ext;

CREATE VIEW pm25_monthly_ext AS
SELECT
    station_id,
    country,
    CASE
        WHEN country IN ('ES', 'PT')                    THEN 'Iberia'
        WHEN country IN ('FR', 'DE', 'CZ', 'SK', 'AT')  THEN 'Central Europe'
        WHEN country IN ('GB', 'BE', 'NL')              THEN 'Western Europe'
        WHEN country IN ('IT', 'GR')                    THEN 'Southern Europe'
        WHEN country IN ('PL', 'RO')                    THEN 'Eastern Europe'
        WHEN country IN ('SE', 'FI', 'NO')              THEN 'Nordics'
        WHEN country = 'TR'                             THEN 'Southeastern Europe'
        WHEN country IN ('BA', 'MK', 'RS', 'XK')        THEN 'Western Balkans'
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
WHERE country IN ('ES', 'PT', 'FR', 'DE', 'IT', 'PL', 'SE', 'FI',
                  'NO', 'GB', 'RO', 'TR', 'BE', 'NL',
                  'CZ', 'SK', 'AT', 'GR', 'BA', 'MK', 'RS', 'XK')
  AND pm25 IS NOT NULL
  AND cov_pm25 >= 0.75
  AND latitude BETWEEN 35 AND 72
  AND longitude BETWEEN -10 AND 46
  AND station_id IN (SELECT station_id FROM pm25_analysis_ext);