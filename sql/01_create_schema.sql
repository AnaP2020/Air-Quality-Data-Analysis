-- sql/01_create_schema.sql
-- Purpose: Define the raw annual air quality table.
-- Matches the column structure of data/processed/annual_raw.csv

DROP TABLE IF EXISTS annual_raw;

CREATE TABLE annual_raw (
    station_id      VARCHAR(20)     NOT NULL,
    country         VARCHAR(5)      NOT NULL,
    year            SMALLINT        NOT NULL,
    no2             DOUBLE,
    o3_max8h        DOUBLE,
    o3              DOUBLE,
    pm10            DOUBLE,
    pm10_p90        DOUBLE,
    pm25            DOUBLE,
    so2             DOUBLE,
    cov_no2         DOUBLE,
    cov_o3_max8h    DOUBLE,
    cov_o3          DOUBLE,
    cov_pm10        DOUBLE,
    cov_pm10_p90    DOUBLE,
    cov_pm25        DOUBLE,
    cov_so2         DOUBLE,
    station_type    VARCHAR(20),
    station_area    VARCHAR(20),
    longitude       DOUBLE,
    latitude        DOUBLE,
    PRIMARY KEY (station_id, country, year)
);