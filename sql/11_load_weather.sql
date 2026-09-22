-- sql/11_load_weather.sql
-- Purpose: Load the ERA5-derived weather CSV into MySQL.

LOAD DATA LOCAL INFILE '/home/ricci-preto/IronHack/Final Project/data/processed/weather_era5.csv'
INTO TABLE weather_era5
FIELDS TERMINATED BY ','
OPTIONALLY ENCLOSED BY '"'
LINES TERMINATED BY '\n'
IGNORE 1 LINES
(station_id, year, month, temp_mean, dewpoint_mean, wind_mean, pressure_mean, precip_sum);