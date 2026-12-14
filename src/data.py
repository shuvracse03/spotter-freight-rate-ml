"""Data loading helpers shared by every stage of the pipeline."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

EARTH_RADIUS_MI = 3958.8


def load_train() -> pd.DataFrame:
    return pd.read_csv(C.TRAIN_CSV, parse_dates=["date"])


def load_validation() -> pd.DataFrame:
    return pd.read_csv(C.VALID_CSV, parse_dates=["date"])


def haversine_miles(lat1, lon1, lat2, lon2) -> np.ndarray:
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return EARTH_RADIUS_MI * 2 * np.arcsin(np.sqrt(a))
