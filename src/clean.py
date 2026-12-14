"""Phase 3: cleaning rules.

Feature cleaning is deterministic / row-local (or uses same-date, feature-only aggregates), so the exact same function
is applied to train and validation. Label-noise flagging only ever touches *training* rows.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

NOISE_HI, NOISE_LO = 1.7, 0.6  # clean rows are within ~0.79-1.23x of the peer median; corrupted rows are >2.2x or <0.5x
N_DISTANCE_BINS = 30


def clean_features(df: pd.DataFrame, weight_fill: float | None = None) -> tuple[pd.DataFrame, dict]:
    """Repair weight and market_index. Returns the cleaned frame (same rows, same order) and an audit dict."""
    out = df.copy()
    audit: dict = {}

    neg = out["weight"] < 0
    out["weight_was_negative"] = neg.astype(int)
    out["weight"] = out["weight"].abs()  # negatives mirror the positive distribution -> sign error
    audit["weight_negative_abs"] = int(neg.sum())

    out["weight_missing"] = out["weight"].isna().astype(int)
    audit["weight_missing"] = int(out["weight_missing"].sum())
    fill = float(out["weight"].median()) if weight_fill is None else weight_fill
    out["weight"] = out["weight"].fillna(fill).clip(C.WEIGHT_MIN, C.WEIGHT_MAX)
    audit["weight_fill_value"] = fill

    out["market_index_missing"] = out["market_index"].isna().astype(int)
    audit["market_index_missing"] = int(out["market_index_missing"].sum())
    daily_median = out.groupby("date")["market_index"].transform("median")
    out["market_index"] = out["market_index"].fillna(daily_median)
    still = out["market_index"].isna()
    if still.any():  # a date with no observed index at all: interpolate across days
        by_day = out.groupby("date")["market_index"].median().interpolate(limit_direction="both")
        out.loc[still, "market_index"] = out.loc[still, "date"].map(by_day)
    audit["market_index_unfilled_after_repair"] = int(out["market_index"].isna().sum())
    return out, audit


def flag_label_noise(train: pd.DataFrame) -> pd.Series:
    """True for rows whose rate/mile is wildly off the equipment x distance-bucket median (multiplicative corruption)."""
    rpm = train[C.TARGET] / train["distance"]
    bins = pd.qcut(train["distance"], N_DISTANCE_BINS, duplicates="drop")
    peer = rpm.groupby([train["equipment"], bins], observed=True).transform("median")
    rel = rpm / peer
    return (rel > NOISE_HI) | (rel < NOISE_LO)


def audit_report(train: pd.DataFrame, valid: pd.DataFrame) -> dict:
    tc, ta = clean_features(train)
    vc, va = clean_features(valid, weight_fill=ta["weight_fill_value"])
    noisy = flag_label_noise(tc)
    return {
        "train_feature_cleaning": ta,
        "validation_feature_cleaning": va,
        "label_noise_flagged_train_rows": int(noisy.sum()),
        "label_noise_share": round(float(noisy.mean()), 4),
        "rows_in_vs_out": {
            "train": [len(train), len(tc)],
            "validation": [len(valid), len(vc)],
        },
        "nan_after_cleaning": {
            "train": int(tc[["weight", "market_index"]].isna().sum().sum()),
            "validation": int(vc[["weight", "market_index"]].isna().sum().sum()),
        },
        "weight_range_after": {
            "train": [float(tc.weight.min()), float(tc.weight.max())],
            "validation": [float(vc.weight.min()), float(vc.weight.max())],
        },
    }


if __name__ == "__main__":
    import json

    from .data import load_train, load_validation

    result = audit_report(load_train(), load_validation())
    (C.REPORT_DIR / "cleaning_audit.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
