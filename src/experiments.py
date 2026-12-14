"""Phase 5/6 experiments: feature-group ablations, target/objective/noise-handling choices, hyper-parameter search.

Usage: python -m src.experiments ablation | choices | tune
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

from . import config as C
from .clean import clean_features, flag_label_noise
from .data import load_train
from .dayeffect import DayEffectSpec
from .dayeffect import make_fit_predict as make_dayeffect_fit_predict
from .model import ModelSpec, build_matrix, make_fit_predict
from .features import daily_signals
from .validate import evaluate, month_holdout_fold, rolling_folds, summarise, unseen_city_forward_folds, temporal_folds, unseen_city_folds


def prepare() -> tuple[pd.DataFrame, pd.Series]:
    raw = load_train().sort_values(["date", "load_id"]).reset_index(drop=True)
    df, _ = clean_features(raw)
    df["noisy"] = flag_label_noise(df)
    return df, df["noisy"]


def run(df: pd.DataFrame, noisy: pd.Series, specs: dict[str, ModelSpec], with_cities: bool = True) -> pd.DataFrame:
    folds = {"temporal": temporal_folds(df), "aug_neutral": month_holdout_fold(df, 8)}
    if with_cities:
        folds["unseen_city"] = unseen_city_folds(df)
    rows = []
    for name, spec in specs.items():
        t0 = time.time()
        X = build_matrix(df, spec)
        fit_predict = make_fit_predict(spec, X)
        for split, fl in folds.items():
            s = summarise(evaluate(df, fl, fit_predict, noisy))
            rows.append({"config": name, "split": split, **{f"{sub}_{m}": s.loc[sub, m] for sub in ("all", "clean") for m in ("MAE", "MAPE", "RMSE")}})
        print(f"  {name}: {time.time() - t0:.0f}s", flush=True)
    return pd.DataFrame(rows)


def show(res: pd.DataFrame) -> None:
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_colwidth", 60)
    print(res.round(3).to_string(index=False))


def ablation(df, noisy):
    B = ["base"]
    specs = {
        "base": ModelSpec(B),
        "base+flags": ModelSpec(B + ["flags"]),
        "base+geo": ModelSpec(B + ["geo"]),
        "base+interact": ModelSpec(B + ["interact"]),
        "base+dow": ModelSpec(B + ["dow"]),
        "base+quote": ModelSpec(B + ["quote"]),
        "base+daily": ModelSpec(B + ["daily"]),
        "all": ModelSpec(B + ["flags", "geo", "interact", "dow", "quote", "daily"]),
    }
    res = run(df, noisy, specs)
    res.to_csv(C.REPORT_DIR / "ablation_features.csv", index=False)
    show(res)


def stage2(df, noisy):
    G = ["base", "geo", "daily"]
    specs = {
        "geo+daily": ModelSpec(G),
        "geo+daily+cityprem": ModelSpec(G + ["cityprem"]),
        "geo+daily+cityprem+quote": ModelSpec(G + ["cityprem", "quote"]),
        "geo+daily+quote": ModelSpec(G + ["quote"]),
        "base+daily+cityprem (no geo)": ModelSpec(["base", "daily", "cityprem"]),
        "cityprem+geo+daily+interact+flags+dow": ModelSpec(G + ["cityprem", "interact", "flags", "dow"]),
    }
    res = run(df, noisy, specs)
    res.to_csv(C.REPORT_DIR / "ablation_stage2.csv", index=False)
    show(res)


def stage3(df, noisy):
    G = ["base", "geo"]
    no_mi = ["market_index"]
    specs = {
        "geo+market_index(row)": ModelSpec(G),
        "geo+mi_split": ModelSpec(G + ["mi_split"]),
        "geo+mi_split (row mi dropped)": ModelSpec(G + ["mi_split"], drop_cols=no_mi),
        "geo+mi_week only": ModelSpec(G + ["mi_split"], drop_cols=no_mi + ["mi_level7"]),
        "geo, no market at all": ModelSpec(G, drop_cols=no_mi),
        "geo+mi_split + recency 60d": ModelSpec(G + ["mi_split"], recency_halflife_days=60),
        "geo+mi_week only + recency 60d": ModelSpec(G + ["mi_split"], drop_cols=no_mi + ["mi_level7"], recency_halflife_days=60),
        "geo+mi_week only + recency 30d": ModelSpec(G + ["mi_split"], drop_cols=no_mi + ["mi_level7"], recency_halflife_days=30),
    }
    res = run(df, noisy, specs, with_cities=False)
    res.to_csv(C.REPORT_DIR / "ablation_stage3.csv", index=False)
    show(res)


def stage4(df, noisy):
    """Plain GBM (best so far) vs two-stage day-effect model on rolling-origin and final-holdout folds."""
    daily = daily_signals(df)
    folds = {"rolling6": rolling_folds(df), "temporal3": temporal_folds(df)}
    candidates = {
        "GBM geo+market_index(row)": make_fit_predict(ModelSpec(["base", "geo"]), build_matrix(df, ModelSpec(["base", "geo"]))),
        "DayEffect K=56 beta=0.10": make_dayeffect_fit_predict(DayEffectSpec(), daily),
        "DayEffect K=28 beta=0.10": make_dayeffect_fit_predict(DayEffectSpec(persist_days=28), daily),
        "DayEffect K=56 beta=0.00": make_dayeffect_fit_predict(DayEffectSpec(beta_level=0.0), daily),
        "DayEffect K=56 beta=0.20": make_dayeffect_fit_predict(DayEffectSpec(beta_level=0.2), daily),
    }
    rows = []
    for name, fp in candidates.items():
        t0 = time.time()
        for split, fl in folds.items():
            s = summarise(evaluate(df, fl, fp, noisy))
            rows.append({"config": name, "split": split, **{f"{sub}_{m}": s.loc[sub, m] for sub in ("all", "clean") for m in ("MAE", "MAPE", "RMSE")}})
        print(f"  {name}: {time.time() - t0:.0f}s", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(C.REPORT_DIR / "ablation_stage4.csv", index=False)
    show(res)


def stage5(df, noisy):
    """Tune the static stage / noise handling of the day-effect model (rolling-origin folds only)."""
    daily = daily_signals(df)
    G = ["base", "geo"]
    candidates = {
        "default (L2, 31 leaves, drop noise)": DayEffectSpec(),
        "num_leaves=15": DayEffectSpec(params=dict(num_leaves=15)),
        "num_leaves=63": DayEffectSpec(params=dict(num_leaves=63, min_child_samples=30)),
        "+market_index_day_dev": DayEffectSpec(groups=G + ["midev"]),
        "+interact+flags": DayEffectSpec(groups=G + ["interact", "flags"]),
        "L1, drop noise": DayEffectSpec(objective="l1"),
        "huber, keep noise": DayEffectSpec(objective="huber", drop_noise=False, params=dict(alpha=0.1)),
        "L2, keep noise": DayEffectSpec(drop_noise=False),
    }
    rows = []
    for name, spec in candidates.items():
        t0 = time.time()
        s = summarise(evaluate(df, rolling_folds(df), make_dayeffect_fit_predict(spec, daily), noisy))
        rows.append({"config": name, **{f"{sub}_{m}": s.loc[sub, m] for sub in ("all", "clean") for m in ("MAE", "MAPE", "RMSE")}})
        print(f"  {name}: {time.time() - t0:.0f}s", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(C.REPORT_DIR / "ablation_stage5.csv", index=False)
    show(res)


def stage6(df, noisy):
    """New cities + future dates together (the real task's situation)."""
    daily = daily_signals(df)
    gbm = ModelSpec(["base", "geo"])
    cands = {
        "GBM direct": make_fit_predict(gbm, build_matrix(df, gbm)),
        "DayEffect (final)": make_dayeffect_fit_predict(DayEffectSpec(), daily),
    }
    rows = []
    for name, fp in cands.items():
        s = summarise(evaluate(df, unseen_city_forward_folds(df), fp, noisy))
        rows.append({"config": name, **{f"{sub}_{m}": s.loc[sub, m] for sub in ("all", "clean") for m in ("MAE", "MAPE", "RMSE")}})
        print(" ", name, flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(C.REPORT_DIR / "ablation_stage6.csv", index=False)
    show(res)


def main() -> None:
    df, noisy = prepare()
    {"ablation": ablation, "stage2": stage2, "stage3": stage3, "stage4": stage4, "stage5": stage5, "stage6": stage6}[sys.argv[1]](df, noisy)


if __name__ == "__main__":
    main()
