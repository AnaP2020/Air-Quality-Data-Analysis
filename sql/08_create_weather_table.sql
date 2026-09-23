-- sql/08_create_weather_table.sql
-- Purpose: Store ERA5 monthly weather data, interpolated to PM2.5 station
--          coordinates. Covers 2015–2023 for the 686 mainland European stations.

DROP TABLE IF EXISTS weather_era5;

CREATE TABLE weather_era5 (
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