-- sql/12_extended_weather_tables.sql
-- Purpose: Document the DDL for the extended (22-country) weather tables.
--
-- ⚠️  DO NOT RUN against the live air_quality database.
--     The DROP statements will delete existing tables.
--     Run the Python loaders in experiments/countries/ to populate data.

-- The weather_era5_ext and weather_blh_ext tables were originally created
-- by pandas.to_sql() from Python loaders in experiments/countries/
-- (load_weather_ext.py, load_blh_ext.py). Those loaders defined the
-- schema implicitly. This file captures the same DDL explicitly, so the
-- sql/ folder tells a complete schema story without needing to read the
-- Python code.
--
-- Structure matches the 8-country weather tables (scripts 08 for weather_era5,
-- and the corresponding BLH table), just populated for the extended set of
-- 22 countries instead of 8. Composite primary keys on
-- (station_id, year, month) prevent duplicates and keep joins predictable.
--
-- Data loading is NOT performed here. To load the data, run:
--   python -m experiments.countries.load_weather_ext
--   python -m experiments.countries.load_blh_ext


-- ------------------------------------------------------------
-- Table: weather_era5_ext
-- ------------------------------------------------------------
-- ERA5 monthly weather interpolated to the coordinates of every PM2.5
-- station in the extended (22-country) analysis set.
-- Source: ECMWF ERA5 reanalysis via Copernicus CDS.
-- Variables: 2m temperature, 2m dewpoint, 10m wind, surface pressure,
--            total precipitation.

DROP TABLE IF EXISTS weather_era5_ext;

CREATE TABLE weather_era5_ext (
    station_id      VARCHAR(20)  NOT NULL,
    year            SMALLINT     NOT NULL,
    month           TINYINT      NOT NULL,
    temp_mean       DOUBLE,
    dewpoint_mean   DOUBLE,
    wind_mean       DOUBLE,
    pressure_mean   DOUBLE,
    precip_sum      DOUBLE,
    PRIMARY KEY (station_id, year, month)
);


-- ------------------------------------------------------------
-- Table: weather_blh_ext
-- ------------------------------------------------------------
-- ERA5 boundary layer height interpolated to station coordinates.
-- Kept as a separate table because BLH is a distinct physical quantity
-- and was added as a feature in a later experiment (see
-- experiments/blh/ and notebooks/04_modeling_experiments.ipynb).

DROP TABLE IF EXISTS weather_blh_ext;

CREATE TABLE weather_blh_ext (
    station_id      VARCHAR(20)  NOT NULL,
    year            SMALLINT     NOT NULL,
    month           TINYINT      NOT NULL,
    blh_mean        DOUBLE,
    PRIMARY KEY (station_id, year, month)
);