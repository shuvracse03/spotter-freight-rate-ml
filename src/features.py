"""Phase 5: feature engineering with switchable feature groups (so each group can be ablated).

No month / day-of-year features on purpose: the training data spans only Jan-Oct, so calendar position cannot be learned
for Nov/Dec. Market state is carried by market_index instead, which is observed in the validation features.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import haversine_miles

EQUIPMENT = ["Dry Van", "Flatbed", "Reefer"]

GROUPS: dict[str, list[str]] = {
    "base": ["distance", "log_distance", "inv_distance", "weight", "market_index", "equipment"],
    "flags": ["weight_missing", "weight_was_negative", "market_index_missing"],
    "geo": [
        "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "haversine", "road_factor",
        "dlat", "dlon", "bearing", "mid_lat", "mid_lon",
    ],
    "interact": ["weight_x_distance", "weight_per_mile_k"],
    "dow": ["dow", "is_weekend"],
    "quote": ["quote_signal", "quote_dev"],
    "daily": ["market_index_day", "market_index_day_dev", "quote_signal_day"],
    # market_index split into its slow level (7-day centred mean) and its stable weekly component
    "midev": ["market_index_day_dev"],
    "mi_split": ["mi_level7", "mi_week"],
}


def daily_signals(df: pd.DataFrame) -> pd.DataFrame:
    """Per-date mean of market_index / quote_signal over all loads on that date (feature-only aggregate, no labels).

    Pass a frame covering the dates of interest plus neighbouring days (e.g. train + validation) so the 7-day window is
    complete at the edges.
    """
    daily = df.groupby("date").agg(market_index_day=("market_index", "mean"), quote_signal_day=("quote_signal", "mean"))
    daily["mi_level7"] = daily["market_index_day"].rolling(7, center=True, min_periods=4).mean()
    daily["mi_week"] = daily["market_index_day"] - daily["mi_level7"]
    return daily


def make_features(df: pd.DataFrame, groups: list[str], daily: pd.DataFrame | None = None) -> pd.DataFrame:
    """Build the model matrix. `df` must already be passed through clean_features()."""
    daily = daily_signals(df) if daily is None else daily
    X = pd.DataFrame(index=df.index)
    X["distance"] = df["distance"]
    X["log_distance"] = np.log(df["distance"])
    X["inv_distance"] = 1000.0 / df["distance"]
    X["weight"] = df["weight"]
    X["market_index"] = df.get("market_index", np.nan)  # absent for the December chart rows
    X["equipment"] = pd.Categorical(df["equipment"], categories=EQUIPMENT)

    for col in ("weight_missing", "weight_was_negative", "market_index_missing"):
        X[col] = df.get(col, 0)

    hav = haversine_miles(df["pickup_lat"], df["pickup_lon"], df["delivery_lat"], df["delivery_lon"])
    X["pickup_lat"], X["pickup_lon"] = df["pickup_lat"], df["pickup_lon"]
    X["delivery_lat"], X["delivery_lon"] = df["delivery_lat"], df["delivery_lon"]
    X["haversine"] = hav
    X["road_factor"] = df["distance"] / np.maximum(hav, 1.0)
    X["dlat"] = df["delivery_lat"] - df["pickup_lat"]
    X["dlon"] = df["delivery_lon"] - df["pickup_lon"]
    X["bearing"] = np.degrees(np.arctan2(X["dlon"], X["dlat"]))
    X["mid_lat"] = (df["pickup_lat"] + df["delivery_lat"]) / 2
    X["mid_lon"] = (df["pickup_lon"] + df["delivery_lon"]) / 2

    X["weight_x_distance"] = df["weight"] * df["distance"] / 1e6
    X["weight_per_mile_k"] = df["weight"] / 1e3

    X["dow"] = df["date"].dt.dayofweek
    X["is_weekend"] = (X["dow"] >= 5).astype(int)

    X["quote_signal"] = df.get("quote_signal", np.nan)
    d = daily.reindex(df["date"])
    X["market_index_day"] = d["market_index_day"].to_numpy()
    X["quote_signal_day"] = d["quote_signal_day"].to_numpy()
    X["mi_level7"] = d["mi_level7"].to_numpy()
    X["mi_week"] = d["mi_week"].to_numpy()
    X["market_index_day_dev"] = X["market_index"] - X["market_index_day"]
    X["quote_dev"] = X["quote_signal"] - X["quote_signal_day"]

    cols = [c for g in groups for c in GROUPS[g]]
    return X[list(dict.fromkeys(cols))]
