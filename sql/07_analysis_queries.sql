-- sql/07_analysis_queries.sql
-- Purpose: Exploratory queries on pm25_monthly and pm25_analysis views.
-- Findings guide the dashboard and modeling decisions.

-- ------------------------------------------------------------
-- Query 1: PM2.5 by region and station type
-- ------------------------------------------------------------
-- Finding: The regional gap holds within every station type.
-- Central Europe's background stations (10.12) are already higher
-- than Iberia's (8.52), suggesting a region-scale effect rather
-- than a station-composition artifact.

SELECT 
    region, station_type,
    COUNT(*) AS n_rows,
    ROUND(AVG(pm25), 2) AS avg_pm25,
    ROUND(STDDEV(pm25), 2) AS std_pm25
FROM pm25_monthly
WHERE station_type IS NOT NULL
GROUP BY region, station_type
ORDER BY region, station_type;


-- ------------------------------------------------------------
-- Query 2: PM2.5 by region and station area
-- ------------------------------------------------------------
-- Finding: Clear urban > suburban > rural gradient in both regions.
-- Central Europe's urban (10.87) exceeds Iberia's urban (9.52).
-- Both regions show clean remote/rural values near 7 µg/m³.

SELECT 
    region, station_area,
    COUNT(*) AS n_rows,
    ROUND(AVG(pm25), 2) AS avg_pm25
FROM pm25_monthly
WHERE station_area IS NOT NULL
GROUP BY region, station_area
ORDER BY region, station_area;


-- ------------------------------------------------------------
-- Query 3: Seasonal cycle by region
-- ------------------------------------------------------------
-- Finding: Two distinct pollution regimes.
-- Central Europe peaks in winter (Feb 14.2) and drops in summer
-- (Jul 8.0) — a classic heating/traffic signature.
-- Iberia is flatter (7.8–11.6) and exceeds Central Europe in
-- Jul–Aug, consistent with Saharan dust intrusions.

SELECT 
    region, month,
    ROUND(AVG(pm25), 2) AS avg_pm25
FROM pm25_monthly
GROUP BY region, month
ORDER BY region, month;