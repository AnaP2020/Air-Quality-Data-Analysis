-- sql/09_dust_signature.sql
-- Purpose: Detect mineral dust contribution by comparing PM10/PM2.5 ratio.
-- Rationale: Anthropogenic pollution has ratio ~1.0–1.5 (fine particles dominate).
--            Mineral dust has ratio >2.0 (coarse particles dominate).

-- ------------------------------------------------------------
-- Query: PM10/PM2.5 ratio by region and month
-- ------------------------------------------------------------
-- Finding (mainland Europe, 2015–2023):
--   - Iberia's ratio (1.68–2.32) is consistently higher than Central Europe's
--     (1.38–1.99) across all months. Annual average: Iberia 2.06, CE 1.67 —
--     a ~1.23× ratio, indicating a persistent mineral dust contribution.
--   - Iberia peaks in summer (Aug: 2.32) — consistent with Saharan dust
--     transport during the dry season.
--   - CE peaks mildly in summer (Jul: 1.99), likely soil resuspension,
--     and drops to its lowest in winter (Jan/Dec: 1.38) — the signature
--     of anthropogenic fine-particle sources (heating, traffic).

SELECT 
    region,
    month,
    ROUND(AVG(pm10 / NULLIF(pm25, 0)), 2) AS pm10_pm25_ratio,
    COUNT(*) AS n
FROM pm25_monthly
WHERE pm10 IS NOT NULL AND pm25 IS NOT NULL
GROUP BY region, month
ORDER BY region, month;