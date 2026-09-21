-- sql/09_dust_signature.sql
-- Purpose: Detect mineral dust contribution by comparing PM10/PM2.5 ratio.
-- Rationale: Anthropogenic pollution has ratio ~1.0–1.5 (fine particles dominate).
--            Mineral dust has ratio >2.0 (coarse particles dominate).

-- ------------------------------------------------------------
-- Query: PM10/PM2.5 ratio by region and month
-- ------------------------------------------------------------
-- Finding: Iberia's ratio (2.19–2.67) is ~1.5x higher than CE's (1.40–1.94)
--          across all months, indicating a persistent mineral dust contribution.
--          Iberia peaks in summer (Aug: 2.67) — consistent with Saharan dust.
--          CE peaks mildly in summer (Aug: 1.94) and is lowest in winter (1.40),
--          confirming anthropogenic winter sources (heating, traffic).

SELECT 
    region,
    month,
    ROUND(AVG(pm10 / NULLIF(pm25, 0)), 2) AS pm10_pm25_ratio,
    COUNT(*) AS n
FROM pm25_monthly
WHERE pm10 IS NOT NULL AND pm25 IS NOT NULL
GROUP BY region, month
ORDER BY region, month;