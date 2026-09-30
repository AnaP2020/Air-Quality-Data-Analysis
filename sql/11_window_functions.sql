-- sql/11_window_functions.sql
-- Purpose: Advanced SQL using window functions. Three analyses that
--          require row-level context rather than simple aggregation:
--            1. Rank stations within their region (top hotspots)
--            2. Year-over-year change per station (who improved / worsened)
--            3. Rolling 3-month average per station (sustained vs spike)
--
-- Depends on:
--   - pm25_analysis_ext  (annual, 22 countries / 8 regions)
--   - pm25_monthly_ext   (monthly, 22 countries / 8 regions)


-- ------------------------------------------------------------
-- Query 1: Rank stations within each region by mean PM2.5
-- ------------------------------------------------------------
-- Purpose: Identify the worst stations in each region — the ones a
--          policy team would prioritize for local intervention.
-- Technique: RANK() OVER (PARTITION BY region ORDER BY ...)
--            A subquery is needed because MySQL doesn't allow a
--            window function in a WHERE clause directly.
--
-- Finding: The dirtiest station in Europe is TR0049A (Turkey, 60.39 µg/m³),
--          followed by the Western Balkans cluster (all five stations above 41).
--          Within each region, the top stations are dominated by a single country —
--          Czechia in Central Europe, Poland in Eastern Europe, Spain in Iberia —
--          confirming that regional pollution has a national signature. Caveat:
--          several top-ranked stations have n_years ≤ 3, so their averages rest on
--          limited data.

WITH station_means AS (
    SELECT
        station_id,
        region,
        country,
        ROUND(AVG(pm25), 2) AS mean_pm25,
        COUNT(*)            AS n_years
    FROM pm25_analysis_ext
    GROUP BY station_id, region, country
),
ranked AS (
    SELECT
        station_id,
        region,
        country,
        mean_pm25,
        n_years,
        RANK() OVER (PARTITION BY region ORDER BY mean_pm25 DESC) AS rank_in_region
    FROM station_means
)
SELECT
    region,
    rank_in_region,
    station_id,
    country,
    mean_pm25,
    n_years
FROM ranked
WHERE rank_in_region <= 5
ORDER BY region, rank_in_region;


-- ------------------------------------------------------------
-- Query 2: Year-over-year change per station
-- ------------------------------------------------------------
-- Purpose: Which stations improved most, and which got worse?
--          Directly policy-relevant: interventions that worked, and
--          places where air quality is deteriorating.
-- Technique: LAG() OVER (PARTITION BY station_id ORDER BY year)
--            pulls the previous year's value into the current row.
--
-- Finding: 2023 saw broad improvement across Europe — Polish and Spanish
--          stations account for 15 of the top 20 reductions, with year-over-year
--          drops of 4–8 µg/m³. Macedonia shows the largest Western Balkan
--          improvement (−6.96). Note: this query shows only the most improved
--          stations; a symmetric query (ORDER BY yoy_change DESC) would reveal
--          where air quality deteriorated.

WITH yearly AS (
    SELECT
        station_id,
        region,
        country,
        year,
        ROUND(AVG(pm25), 2) AS mean_pm25
    FROM pm25_analysis_ext
    GROUP BY station_id, region, country, year
),
with_prev AS (
    SELECT
        station_id,
        region,
        country,
        year,
        mean_pm25,
        LAG(mean_pm25) OVER (PARTITION BY station_id ORDER BY year) AS prev_year_pm25
    FROM yearly
)
SELECT
    region,
    country,
    station_id,
    year,
    prev_year_pm25,
    mean_pm25,
    ROUND(mean_pm25 - prev_year_pm25, 2) AS yoy_change
FROM with_prev
WHERE prev_year_pm25 IS NOT NULL
  AND year = 2023
ORDER BY yoy_change ASC
LIMIT 20;


-- ------------------------------------------------------------
-- Query 3: Rolling 3-month average per station
-- ------------------------------------------------------------
-- Purpose: Distinguish a one-off spike from a sustained episode.
--          A single month at 60 µg/m³ is a weather event; three
--          consecutive months above 40 is a systemic problem.
-- Technique: AVG() OVER (PARTITION BY station_id ORDER BY year, month
--                        ROWS BETWEEN 2 PRECEDING AND CURRENT ROW)
--            computes a trailing 3-month window ending at each row.
--
-- Finding: Western Balkans winter episodes are sustained, not spiky.
--          Bosnian stations show 3–5 consecutive months (Nov–Mar) with rolling
--          averages above 40 µg/m³, dropping to single digits in summer. BA0032A
--          peaked at 103.46 µg/m³ in January 2022. The rolling window distinguishes
--          systemic winter pollution from one-off events — a distinction a simple
--          monthly view cannot make.

WITH monthly_by_station AS (
    SELECT
        station_id,
        region,
        year,
        month,
        ROUND(AVG(pm25), 2) AS monthly_pm25
    FROM pm25_monthly_ext
    GROUP BY station_id, region, year, month
)
SELECT
    station_id,
    region,
    year,
    month,
    monthly_pm25,
    ROUND(
        AVG(monthly_pm25) OVER (
            PARTITION BY station_id
            ORDER BY year, month
            ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
        ), 2
    ) AS rolling_3mo_avg
FROM monthly_by_station
WHERE region = 'Western Balkans'
  AND year = 2022
ORDER BY station_id, month
LIMIT 30;


-- ------------------------------------------------------------
-- Query 4: Year-over-year change per station — deteriorations
-- ------------------------------------------------------------
-- Purpose: The mirror of Query 2. Where did air quality get worse?
--          A complete picture of 2023's changes needs both
--          directions: improvements AND deteriorations.
-- Technique: Same window function as Query 2 (LAG over station_id),
--            sorted the other way. The symmetry is the point — one
--            CTE, two views of the same data.
--
-- Finding: Deteriorations in 2023 are smaller and more scattered than
--          improvements. The worst increase was +4.6 µg/m³ (ES1827A), compared to
--          −7.9 for the best improvement. Spain dominates the deterioration list
--          (15 of 20 stations) but also features heavily in improvements (7 of 20)
--          — high year-to-year variability rather than a systematic worsening.
--          The pattern suggests convergence: high-pollution stations in Poland and
--          Macedonia dropped sharply, while low-pollution Spanish stations drifted
--          slightly upward.

WITH yearly AS (
    SELECT
        station_id,
        region,
        country,
        year,
        ROUND(AVG(pm25), 2) AS mean_pm25
    FROM pm25_analysis_ext
    GROUP BY station_id, region, country, year
),
with_prev AS (
    SELECT
        station_id,
        region,
        country,
        year,
        mean_pm25,
        LAG(mean_pm25) OVER (PARTITION BY station_id ORDER BY year) AS prev_year_pm25
    FROM yearly
)
SELECT
    region,
    country,
    station_id,
    year,
    prev_year_pm25,
    mean_pm25,
    ROUND(mean_pm25 - prev_year_pm25, 2) AS yoy_change
FROM with_prev
WHERE prev_year_pm25 IS NOT NULL
  AND year = 2023
ORDER BY yoy_change DESC
LIMIT 20;