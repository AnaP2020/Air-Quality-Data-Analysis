-- sql/07_dust_signature.sql
-- Purpose: Detect mineral dust contribution by comparing PM10/PM2.5 ratio.
-- Rationale: Anthropogenic pollution has ratio ~1.0–1.5 (fine particles dominate).
--            Mineral dust has ratio >2.0 (coarse particles dominate).

-- ------------------------------------------------------------
-- Query: PM10/PM2.5 ratio by region and month
-- ------------------------------------------------------------
-- Finding (mainland Europe, 2015–2023, 8 regions):
--   - Three regions cross the 2.0 dust threshold annually:
--     Southeastern Europe (2.58), Nordics (2.29), Iberia (2.06).
--   - Nordics peaks in April (3.63) — spring road dust from studded
--     tires and winter sand, not pollution.
--   - Iberia peaks in summer (Aug: 2.32) — Saharan dust transport.
--   - Southeastern Europe stays 2.0–3.0 most of the year — local soil
--     resuspension on top of coal combustion.
--   - Western Balkans stays below 2.0 (max 1.95) despite being Europe's
--     most polluted region — the fingerprint of fine-particle coal
--     combustion, not dust.
--   - Central and Eastern Europe sit at ~1.5, the combustion baseline.

SELECT 
    region,
    month,
    ROUND(AVG(pm10 / NULLIF(pm25, 0)), 2) AS pm10_pm25_ratio,
    COUNT(*) AS n
FROM pm25_monthly
WHERE pm10 IS NOT NULL AND pm25 IS NOT NULL
GROUP BY region, month
ORDER BY region, month;