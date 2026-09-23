-- sql/06_trend_analysis.sql
-- Purpose: Analyze year-over-year PM2.5 trends by region.
-- Key concern: Station composition may change over time and bias the trend.
-- Method: Compare all-station averages with a consistent-station subset.

-- ------------------------------------------------------------
-- Query 1: Yearly average PM2.5 by region (all stations)
-- ------------------------------------------------------------
-- Finding: CE fell 36% (13.23 → 8.47), Iberia fell 11% (9.67 → 8.61).
-- The gap narrowed from +3.56 to −0.14 µg/m³ over 9 years.

SELECT 
    region, year,
    ROUND(AVG(pm25), 2) AS avg_pm25,
    COUNT(*) AS n
FROM pm25_analysis
GROUP BY region, year
ORDER BY region, year;


-- ------------------------------------------------------------
-- Query 2: Yearly average restricted to stations present in all 9 years
-- ------------------------------------------------------------
-- Purpose: Control for station composition changes over time.
-- Finding: CE fell 34% (13.29 → 8.81), Iberia fell 16% (9.93 → 8.32).
--          The convergence is more nuanced than the all-station average:
--          CE remains slightly higher in 2023 (+0.49, not −0.14).
--          Both regions show a 2022 rebound, likely post-COVID recovery
--          and the 2022 European energy crisis.

WITH station_years AS (
    SELECT station_id, region, COUNT(DISTINCT year) AS years_present
    FROM pm25_analysis
    GROUP BY station_id, region
),
consistent_stations AS (
    SELECT station_id, region
    FROM station_years
    WHERE years_present = 9
)
SELECT 
    a.region, a.year,
    ROUND(AVG(a.pm25), 2) AS avg_pm25,
    COUNT(*) AS n
FROM pm25_analysis a
JOIN consistent_stations cs 
    ON a.station_id = cs.station_id AND a.region = cs.region
GROUP BY a.region, a.year
ORDER BY a.region, a.year;