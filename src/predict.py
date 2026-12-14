"""Phase 7/8: fit the final model on all labelled data, then write the 12,000 validation predictions and the December chart.

Usage: python -m src.predict
Outputs: validation_predictions.csv (load_id,predicted_rate), data/december_chart_inputs.csv (filled), models/final_model.joblib
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from . import config as C
from .clean import clean_features, flag_label_noise
from .data import load_train, load_validation
from .dayeffect import DayEffectModel, DayEffectSpec
from .features import daily_signals

SPEC = DayEffectSpec()  # same configuration that was cross-validated in src.evaluate_final


def december_frame(train: pd.DataFrame) -> pd.DataFrame:
    """Rows of data/december_chart_inputs.csv plus the lane coordinates (taken from training rows of the same cities)."""
    chart = pd.read_csv(C.DECEMBER_CSV, parse_dates=["date"]).drop(columns=["predicted_rate"], errors="ignore")
    coords = {}
    for role in ("pickup", "delivery"):
        for city in chart[role].unique():
            row = train.loc[train[role] == city, [f"{role}_lat", f"{role}_lon"]].iloc[0]
            coords[(role, city)] = row
    for role in ("pickup", "delivery"):
        chart[f"{role}_lat"] = chart[role].map(lambda c: coords[(role, c)][f"{role}_lat"])
        chart[f"{role}_lon"] = chart[role].map(lambda c: coords[(role, c)][f"{role}_lon"])
    return chart


def main() -> None:
    train_raw, valid_raw = load_train(), load_validation()
    train, audit = clean_features(train_raw)
    valid, _ = clean_features(valid_raw, weight_fill=audit["weight_fill_value"])
    train["noisy"] = flag_label_noise(train)

    # Feature-only daily market signals over train + validation dates (no labels): gives the 7-day window context at the
    # Oct/Nov boundary and covers every December date used by the chart.
    daily = daily_signals(pd.concat([train, valid], ignore_index=True))

    model = DayEffectModel(SPEC).fit(train, daily)
    C.MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": model, "daily": daily, "spec": SPEC}, C.MODEL_DIR / "final_model.joblib")

    # ---- 12,000 validation loads
    valid["predicted_rate"] = model.predict(valid, daily)
    template = pd.read_csv(C.TEMPLATE_CSV)
    out = template[["load_id"]].merge(valid[["load_id", "predicted_rate"]], on="load_id", how="left")
    assert len(out) == 12_000 and out["load_id"].is_unique and out["load_id"].tolist() == template["load_id"].tolist()
    assert out["predicted_rate"].notna().all() and np.isfinite(out["predicted_rate"]).all() and (out["predicted_rate"] > 0).all()
    out["predicted_rate"] = out["predicted_rate"].round(2)
    out.to_csv(C.PREDICTIONS_CSV, index=False)

    # ---- December chart (fixed lane, only the date changes)
    chart = december_frame(train)
    chart["predicted_rate"] = model.predict(chart, daily).round(2)
    chart_out = pd.read_csv(C.DECEMBER_CSV).drop(columns=["predicted_rate"], errors="ignore")
    chart_out["predicted_rate"] = chart["predicted_rate"].to_numpy()
    chart_out.to_csv(C.DECEMBER_CSV, index=False)

    rpm = valid["predicted_rate"] / valid["distance"]
    train_rpm = (train["posted_rate"] / train["distance"])[~train["noisy"]]
    summary = {
        "model_alpha_local_level": model.alpha_,
        "model_beta_week": model.beta_week_,
        "validation_pred_rate_per_mile_median_by_equipment": rpm.groupby(valid["equipment"]).median().round(3).to_dict(),
        "train_sep_oct_clean_rate_per_mile_median_by_equipment": train_rpm[train["date"] >= "2025-09-01"]
        .groupby(train["equipment"]).median().round(3).to_dict(),
        "predicted_rate_describe": out["predicted_rate"].describe().round(2).to_dict(),
        "december_chart": chart_out.set_index("date")["predicted_rate"].to_dict(),
    }
    (C.REPORT_DIR / "prediction_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
