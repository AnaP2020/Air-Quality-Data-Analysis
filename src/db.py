# src/db.py
# Purpose: Provide a reusable SQLAlchemy engine for the air_quality database.
# Credentials loaded from .env (never committed).

import os
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine

# Load .env from project root
load_dotenv(Path(__file__).parent.parent / ".env")


def get_engine() -> Engine:
    """Return a SQLAlchemy engine connected to the air_quality MySQL database."""
    user = os.environ["MYSQL_USER"]
    password = os.environ["MYSQL_PASSWORD"]
    host = os.environ["MYSQL_HOST"]
    port = os.environ["MYSQL_PORT"]
    database = os.environ["MYSQL_DB"]
    return create_engine(
        f"mysql+pymysql://{user}:{password}@{host}:{port}/{database}"
    )