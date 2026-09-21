-- sql/05_load_monthly.sql
-- Purpose: Load the monthly CSV into monthly_raw.

LOAD DATA LOCAL INFILE '/home/ricci-preto/IronHack/Final Project/data/processed/monthly_raw.csv'
INTO TABLE monthly_raw
FIELDS TERMINATED BY ','
OPTIONALLY ENCLOSED BY '"'
LINES TERMINATED BY '\n'
IGNORE 1 LINES
(station_id, country, year, month, no2, o3_max8h, o3, pm10, pm10_p90, pm25, so2,
 cov_no2, cov_o3_max8h, cov_o3, cov_pm10, cov_pm10_p90, cov_pm25, cov_so2,
 station_type, station_area, longitude, latitude);