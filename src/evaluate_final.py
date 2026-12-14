"""Phase 6: final evaluation of the chosen model versus baselines, slices and diagnostics.

Writes reports/final_cv_folds.csv, reports/final_cv_summary.csv, reports/final_slices.csv and figures 09/10.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as C
from .dayeffect import DayEffectModel, DayEffectSpec
from .dayeffect import make_fit_predict as dayeffect_fit_predict
from .experiments import prepare
from .features import daily_signals
from .model import ModelSpec, build_matrix, make_fit_predict
from .validate import BASELINES, evaluate, metrics, random_folds, summarise, temporal_folds, unseen_city_folds, unseen_city_forward_folds

SPEC = DayEffectSpec()  # chosen configuration (see assignment-plan.md / report)


def main() -> None:
    df, noisy = prepare()
    daily = daily_signals(df)
    gbm_spec = ModelSpec(["base", "geo"])
    models = {
        **BASELINES,
        "GBM direct (LightGBM, market_index per load)": make_fit_predict(gbm_spec, build_matrix(df, gbm_spec)),
        "Day-effect LightGBM (final)": dayeffect_fit_predict(SPEC, daily),
    }
    splits = {
        "temporal (3 forward folds)": temporal_folds(df),
        "unseen-city, shuffled in time (8 folds)": unseen_city_folds(df),
        "unseen-city + forward in time (8 folds)": unseen_city_forward_folds(df),
    }
    fold_rows = []
    for split, folds in splits.items():
        for name, fn in models.items():
            if split.startswith("unseen") and name in list(BASELINES)[:1]:
                continue
            fold_rows.append(evaluate(df, folds, fn, noisy).assign(split=split, model=name))
            print(split, name, flush=True)
    # negative example: random K-fold with the direct GBM
    fold_rows.append(
        evaluate(df, random_folds(df), models["GBM direct (LightGBM, market_index per load)"], noisy).assign(
            split="random 5-fold (negative example)", model="GBM direct (LightGBM, market_index per load)"
        )
    )
    folds_df = pd.concat(fold_rows, ignore_index=True)
    folds_df.to_csv(C.REPORT_DIR / "final_cv_folds.csv", index=False)

    rows = []
    for (split, model), g in folds_df.groupby(["split", "model"], sort=False):
        for subset, vals in summarise(g).iterrows():
            rows.append({"split": split, "model": model, "subset": subset, **vals.round(3).to_dict()})
    summary = pd.DataFrame(rows)
    summary.to_csv(C.REPORT_DIR / "final_cv_summary.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_colwidth", 60)
    print(summary.to_string(index=False))

    # ---- final holdout (train Jan-Aug, predict Sep-Oct) slices + diagnostics for the chosen model
    fold = temporal_folds(df)[-1]
    train, test = df.iloc[fold.train_idx], df.iloc[fold.test_idx].copy()
    fitted = DayEffectModel(SPEC).fit(train, daily)
    test["pred"] = fitted.predict(test, daily)
    test["bucket"] = pd.cut(test["distance"], [0, 400, 800, 1500, 2500, 4000])
    slices = []
    for col in ("equipment", "bucket"):
        for key, g in test.groupby(col, observed=True):
            slices.append({"slice": f"{col}={key}", "n": len(g), **metrics(g[C.TARGET], g["pred"])})
    for key, g in test.groupby(test.date.dt.month):
        slices.append({"slice": f"month={key}", "n": len(g), **metrics(g[C.TARGET], g["pred"])})
    clean = test[~test["noisy"]]
    slices.append({"slice": "clean labels only", "n": len(clean), **metrics(clean[C.TARGET], clean["pred"])})
    slices.append({"slice": "noisy labels only", "n": int(test.noisy.sum()), **metrics(test[test.noisy][C.TARGET], test[test.noisy]["pred"])})
    slices.append({"slice": "ALL", "n": len(test), **metrics(test[C.TARGET], test["pred"])})
    pd.DataFrame(slices).round(3).to_csv(C.REPORT_DIR / "final_slices.csv", index=False)
    print(pd.DataFrame(slices).round(3).to_string(index=False))

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
    c = clean.sample(min(6000, len(clean)), random_state=C.SEED)
    ax[0].scatter(c[C.TARGET], c["pred"], s=2, alpha=0.3)
    lim = [c[C.TARGET].min(), c[C.TARGET].max()]
    ax[0].plot(lim, lim, "r", lw=0.8)
    ax[0].set(title="Sep-Oct holdout: predicted vs actual (clean labels)", xlabel="actual", ylabel="predicted", xscale="log", yscale="log")
    ratio = np.log(clean["pred"] / clean[C.TARGET])
    ax[1].scatter(clean["distance"], ratio, s=2, alpha=0.25)
    ax[1].axhline(0, color="r", lw=0.8)
    ax[1].set(title="log(pred/actual) vs distance", xlabel="distance (mi)", ylim=(-0.2, 0.2))
    daily_err = ratio.groupby(clean["date"]).mean()
    ax[2].plot(daily_err)
    ax[2].axhline(0, color="r", lw=0.8)
    ax[2].set(title="Daily mean log(pred/actual): residual day-level error", ylim=(-0.1, 0.1))
    ax[2].tick_params(axis="x", rotation=30)
    plt.tight_layout()
    plt.savefig(C.FIG_DIR / "09_holdout_diagnostics.png", dpi=130)
    plt.close()

    # ---- what the final day-effect model learned
    h = fitted.day_effects_
    wk = daily.reindex(h.index)["mi_week"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    ax[0].plot(h, label="estimated day effect (train)")
    pred_days = pd.Series(fitted.day_effect(pd.Series(daily.index), daily), index=daily.index)
    ax[0].plot(pred_days["2025-09-01":"2025-10-31"], label="forecast for Sep-Oct", color="C3")
    ax[0].set(title="Day-level effect h_t on log rate/mile")
    ax[0].legend()
    imp = pd.Series(fitted.static_.booster_.feature_importance("gain"), index=fitted.columns_).sort_values()
    (imp / imp.sum()).tail(12).plot.barh(ax=ax[1])
    ax[1].set(title="Static LightGBM: gain importance")
    plt.tight_layout()
    plt.savefig(C.FIG_DIR / "10_day_effect_and_importance.png", dpi=130)
    plt.close()
    print("beta_week", round(fitted.beta_week_, 4), "alpha", round(fitted.alpha_, 4))


if __name__ == "__main__":
    main()
