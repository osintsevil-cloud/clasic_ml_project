"""Пути к данным относительно корня репозитория."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
PREPARED_DIR = PROJECT_ROOT / "prepared_data"
TARGET_PATH = PREPARED_DIR / "target.csv"
GROUPS_PATH = PREPARED_DIR / "groups.csv"
WEATHER_PATH = DATA_DIR / "weather.csv"
GROUPS_PATH = PREPARED_DIR / "groups.csv"