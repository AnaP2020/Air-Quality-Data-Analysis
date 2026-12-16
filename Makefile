SQL_FILES = sql/01_create_schema.sql \
            sql/02_analysis_layer.sql \
            sql/03_create_schema_monthly.sql \
            sql/04_analysis_layer_monthly.sql \
            sql/08_create_weather_table.sql \
            sql/09_combined_view.sql \
            sql/10_combined_view_blh.sql \
            sql/12_extended_weather_tables.sql \
            experiments/countries/01_extended_annual_view.sql \
            experiments/countries/02_extended_monthly_view.sql \
            experiments/countries/03_combined_view_ext.sql

.PHONY: setup data sql model app

setup:
	pip install -r requirements.txt

data:
	@echo "See data/README.md for full download instructions."
	@echo ""
	@echo "Expected files in data/raw/:"
	@echo "  annual.parquet      ← EEA, https://zenodo.org/records/17085064"
	@echo "  monthly.parquet     ← EEA, https://zenodo.org/records/17085064"
	@echo "  era5_meteo.nc       ← ERA5, https://cds.climate.copernicus.eu"
	@echo "  era5_precip.nc      ← ERA5, https://cds.climate.copernicus.eu"
	@echo "  era5_blh.nc         ← ERA5, https://cds.climate.copernicus.eu"
	@echo ""
	@ls data/raw/ 2>/dev/null || echo "(data/raw/ not present — create it and download the files above)"

sql:
	@set -a; . ./.env; set +a; \
	for f in $(SQL_FILES); do \
	    echo "Running $$f"; \
	    mysql -h "$$MYSQL_HOST" -P "$$MYSQL_PORT" -u "$$MYSQL_USER" -p"$$MYSQL_PASSWORD" "$$MYSQL_DB" < "$$f" || exit 1; \
	done

model:
	jupyter nbconvert --to notebook --execute --inplace notebooks/03_modeling_pm25.ipynb

app:
	streamlit run app.py