-- sql/02_load_data.sql
-- Purpose: Load the CSV into annual_raw.
-- Uses LOCAL INFILE so the client sends the file, not the server.

LOAD DATA LOCAL INFILE '/home/ricci-preto/IronHack/Final Project/data/processed/annual_raw.csv'
INTO TABLE annual_raw
FIELDS TERMINATED BY ','
OPTIONALLY ENCLOSED BY '"'
LINES TERMINATED BY '\n'
IGNORE 1 LINES
(station_id, country, year, no2, o3_max8h, o3, pm10, pm10_p90, pm25, so2,
 cov_no2, cov_o3_max8h, cov_o3, cov_pm10, cov_pm10_p90, cov_pm25, cov_so2,
 station_type, station_area, longitude, latitude);