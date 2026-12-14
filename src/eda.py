"""Phase 2: exploratory data analysis. Writes figures to reports/figures and numbers to reports/eda_summary.json."""
from __future__ import annotations

import json

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict

from . import config as C
from .data import haversine_miles, load_train, load_validation

DIST_BINS = [0, 200, 400, 700, 1000, 1500, 2000, 2500, 4000]
NOISE_HI, NOISE_LO = 1.7, 0.6  # clean rows stay within ~0.8-1.3x; corrupted rows are >2.2x or <0.5x


def savefig(name: str) -> None:
    plt.tight_layout()
    plt.savefig(C.FIG_DIR / name, dpi=130)
    plt.close()


def main() -> None:
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    t, v = load_train(), load_validation()
    out: dict = {}

    out["rows"] = {"train": len(t), "validation": len(v)}
    out["date_range"] = {
        "train": [str(t.date.min().date()), str(t.date.max().date())],
        "validation": [str(v.date.min().date()), str(v.date.max().date())],
    }
    out["missing_train"] = t.isna().sum()[lambda s: s > 0].to_dict()
    out["missing_validation"] = v.isna().sum()[lambda s: s > 0].to_dict()
    out["negative_weight"] = {"train": int((t.weight < 0).sum()), "validation": int((v.weight < 0).sum())}
    out["duplicate_ids"] = int(t.load_id.duplicated().sum())

    unseen_p = set(v.pickup) - set(t.pickup)
    unseen_d = set(v.delivery) - set(t.delivery)
    unseen = unseen_p | unseen_d
    out["unseen_cities"] = sorted(unseen)
    out["validation_rows_with_unseen_city"] = float((v.pickup.isin(unseen) | v.delivery.isin(unseen)).mean())
    train_lanes = set(zip(t.pickup, t.delivery))
    out["validation_rows_with_unseen_lane"] = float(
        np.mean([(p, d) not in train_lanes for p, d in zip(v.pickup, v.delivery)])
    )

    t["rpm"] = t.posted_rate / t.distance
    t["dist_bin"] = pd.cut(t.distance, DIST_BINS)
    base = t.groupby(["equipment", "dist_bin"], observed=True).rpm.transform("median")
    t["rel"] = t.rpm / base
    t["noisy_label"] = (t.rel > NOISE_HI) | (t.rel < NOISE_LO)
    out["label_noise"] = {
        "high_gt_1.7x": int((t.rel > NOISE_HI).sum()),
        "low_lt_0.6x": int((t.rel < NOISE_LO).sum()),
        "share": float(t.noisy_label.mean()),
        "largest_clean_rel": float(t.loc[~t.noisy_label, "rel"].max()),
        "smallest_clean_rel": float(t.loc[~t.noisy_label, "rel"].min()),
    }
    out["median_rpm_by_equipment"] = t.groupby("equipment").rpm.median().round(3).to_dict()

    # distance consistency within a lane (not corrupted) vs haversine ratio (coordinates are approximate)
    lane_med = t.groupby(["pickup", "delivery"]).distance.transform("median")
    out["distance_over_lane_median"] = (t.distance / lane_med).describe(percentiles=[0.01, 0.99]).round(3).to_dict()
    out["distance_floor_70_rows"] = int((t.distance <= 70).sum())

    clean = t[~t.noisy_label]
    out["clean_corr_with_relative_rate"] = {
        c: round(float(clean[[c, "rel"]].corr().iloc[0, 1]), 3)
        for c in ["weight", "market_index", "quote_signal", "distance"]
    }

    # drift: can a classifier tell validation apart from train? (features only, no date)
    feats = ["distance", "weight", "market_index", "quote_signal", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]
    both = pd.concat([t[feats].assign(y=0), v[feats].assign(y=1)], ignore_index=True)
    model = lgb.LGBMClassifier(n_estimators=150, learning_rate=0.05, verbose=-1, random_state=C.SEED)
    pred = cross_val_predict(model, both[feats], both.y, cv=3, method="predict_proba")[:, 1]
    out["adversarial_auc_no_date"] = round(float(roc_auc_score(both.y, pred)), 4)
    out["single_feature_drift_auc"] = {
        f: round(float(roc_auc_score(both.y, both[f].fillna(both[f].median()))), 3) for f in feats
    }
    allrows = pd.concat([t, v])
    monthly_mi = allrows.groupby(allrows.date.dt.to_period("M")).market_index.mean()
    out["market_index_mean_by_month"] = {str(k): round(float(x), 3) for k, x in monthly_mi.items()}

    # ---- figures
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].hist(t.posted_rate, bins=100)
    ax[0].set(title="posted_rate", xlabel="USD")
    ax[1].hist(np.log10(t.posted_rate), bins=100)
    ax[1].set(title="log10 posted_rate", xlabel="log10 USD")
    savefig("01_target_distribution.png")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for eq, g in t.groupby("equipment"):
        ax[0].scatter(g.distance, g.posted_rate, s=1, alpha=0.25, label=eq)
    ax[0].set(title="Rate vs distance", xlabel="distance (mi)", ylabel="posted_rate (USD)")
    ax[0].legend(markerscale=8)
    med = t.groupby(["dist_bin", "equipment"], observed=True).rpm.median().unstack()
    med.plot(ax=ax[1], marker="o")
    ax[1].set(title="Median rate per mile by distance bucket", ylabel="USD / mile")
    ax[1].tick_params(axis="x", rotation=30)
    savefig("02_rate_vs_distance.png")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].hist(np.log(t.rel), bins=200)
    ax[0].set(title="log(rate-per-mile / bucket median): bimodal tails = label noise", xlabel="log ratio", yscale="log")
    t.groupby(t.date.dt.to_period("M")).noisy_label.mean().mul(100).plot.bar(ax=ax[1])
    ax[1].set(title="Share of noisy labels by month (%)", xlabel="")
    savefig("03_label_noise.png")

    daily = pd.concat([t.assign(s="train"), v.assign(s="validation")]).groupby(["date", "s"])[
        ["market_index", "quote_signal"]
    ].mean().reset_index()
    fig, ax = plt.subplots(2, 1, figsize=(12, 6.5), sharex=True)
    for s, g in daily.groupby("s"):
        ax[0].plot(g.date, g.market_index, label=s)
        ax[1].plot(g.date, g.quote_signal, label=s)
    ax[0].set(title="Daily mean market_index (validation continues beyond train)")
    ax[1].set(title="Daily mean quote_signal")
    ax[0].legend()
    savefig("04_daily_market_signals.png")

    monthly = t.groupby(t.date.dt.to_period("M")).agg(rpm=("rpm", "median"), mi=("market_index", "mean"))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(monthly.index.astype(str), monthly.rpm, marker="o", label="median rate/mile")
    ax2 = ax.twinx()
    ax2.plot(monthly.index.astype(str), monthly.mi, marker="s", color="C1", label="mean market_index")
    ax.set(title="Monthly rate per mile vs market_index")
    savefig("05_monthly_rate_vs_market.png")

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    c = clean.sample(8000, random_state=C.SEED)
    ax[0].scatter(c.weight, c.rel, s=2, alpha=0.3)
    ax[0].set(title="Relative rate vs weight (clean rows)", xlabel="weight", ylabel="rate/mile ÷ bucket median")
    ax[1].scatter(c.market_index, c.rel, s=2, alpha=0.3)
    ax[1].set(title="Relative rate vs market_index", xlabel="market_index")
    ax[2].scatter(c.quote_signal, c.rel, s=2, alpha=0.3)
    ax[2].set(title="Relative rate vs quote_signal", xlabel="quote_signal")
    savefig("06_weight_market_quote_vs_rate.png")

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].hist(t.weight.dropna(), bins=100, alpha=0.6, label="train")
    ax[0].hist(v.weight.dropna(), bins=100, alpha=0.6, label="validation")
    ax[0].set(title="Weight incl. negative sign errors")
    ax[0].legend()
    ax[1].bar(["pickup", "delivery"], [len(unseen_p), len(unseen_d)])
    ax[1].set(title=f"Cities in validation but not train ({len(unseen)} distinct)")
    miss = pd.DataFrame({"train": t.isna().mean(), "validation": v.isna().mean()}).loc[["weight", "market_index"]] * 100
    miss.plot.bar(ax=ax[2])
    ax[2].set(title="Missing values (%)")
    savefig("07_data_quality.png")

    (C.REPORT_DIR / "eda_summary.json").write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
