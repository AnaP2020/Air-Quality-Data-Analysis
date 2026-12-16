# --- Schema files (destructive: drop and recreate tables) ---
SCHEMA_FILES = sql/01_create_schema.sql \
               sql/03_create_schema_monthly.sql \
               sql/08_create_weather_table.sql \
               sql/12_extended_weather_tables.sql

# --- View files (safe to re-run; each drops/recreates its view) ---
VIEW_FILES = sql/02_analysis_layer.sql \
             sql/04_analysis_layer_monthly.sql \
             sql/09_combined_view.sql \
             sql/10_combined_view_blh.sql \
             experiments/countries/01_extended_annual_view.sql \
             experiments/countries/02_extended_monthly_view.sql \
             experiments/countries/03_combined_view_ext.sql

# --- Data loaders (run after schema; populates tables from CSVs) ---
LOAD_MODULES = src.load_annual_to_mysql \
               src.load_monthly_to_mysql \
               experiments.countries.load_weather_ext \
               experiments.countries.load_blh_ext

.PHONY: setup data schema views load db-init model app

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

schema:
	@set -a; . ./.env; set +a; \
	for f in $(SCHEMA_FILES); do \
	    echo "Running $$f"; \
	    mysql -h "$$MYSQL_HOST" -P "$$MYSQL_PORT" -u "$$MYSQL_USER" -p"$$MYSQL_PASSWORD" "$$MYSQL_DB" < "$$f" || exit 1; \
	done

views:
	@set -a; . ./.env; set +a; \
	for f in $(VIEW_FILES); do \
	    echo "Running $$f"; \
	    mysql -h "$$MYSQL_HOST" -P "$$MYSQL_PORT" -u "$$MYSQL_USER" -p"$$MYSQL_PASSWORD" "$$MYSQL_DB" < "$$f" || exit 1; \
	done

load:
	@for mod in $(LOAD_MODULES); do \
	    echo "Loading $$mod"; \
	    python -m $$mod || exit 1; \
	done

db-init: schema views load
	@echo "Database initialized."

model:
	jupyter nbconvert --to notebook --execute --inplace notebooks/03_modeling_pm25.ipynb

app:
	streamlit run app.py