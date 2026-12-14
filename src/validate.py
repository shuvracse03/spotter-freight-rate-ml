"""Phase 4: validation design (temporal folds, unseen-city folds, metrics, baselines).

Real task: train on Jan-Oct 2025, predict Nov-Dec 2025 (2 months ahead) with ~12% of rows touching cities never seen in
training. Therefore model selection uses forward-chaining folds with a 2-month horizon, plus a group-by-city stress test.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from . import config as C

# (train_end_exclusive, test_start_inclusive, test_end_exclusive) - expanding window, 2-month horizon like the real task
TEMPORAL_FOLDS = [
    ("2025-05-01", "2025-05-01", "2025-07-01"),
    ("2025-07-01", "2025-07-01", "2025-09-01"),
    ("2025-09-01", "2025-09-01", "2025-11-01"),  # final holdout: closest to Nov-Dec
]


@dataclass
class Fold:
    name: str
    train_idx: np.ndarray
    test_idx: np.ndarray
    held_cities: tuple = ()


def temporal_folds(df: pd.DataFrame) -> list[Fold]:
    folds = []
    for train_end, test_start, test_end in TEMPORAL_FOLDS:
        train_idx = np.flatnonzero(df["date"] < pd.Timestamp(train_end))
        test_idx = np.flatnonzero((df["date"] >= pd.Timestamp(test_start)) & (df["date"] < pd.Timestamp(test_end)))
        folds.append(Fold(f"{test_start[:7]}..{test_end[:7]}", train_idx, test_idx))
    return folds


def rolling_folds(df: pd.DataFrame, origins=("2025-04-01", "2025-05-01", "2025-06-01", "2025-07-01", "2025-08-01", "2025-09-01")) -> list[Fold]:
    """More forward-chained origins (monthly step, 2-month test windows, overlapping) for a steadier model comparison."""
    folds = []
    for o in origins:
        start, end = pd.Timestamp(o), pd.Timestamp(o) + pd.DateOffset(months=2)
        folds.append(
            Fold(f"roll {o[:7]}", np.flatnonzero(df["date"] < start), np.flatnonzero((df["date"] >= start) & (df["date"] < end)))
        )
    return folds


def unseen_city_folds(df: pd.DataFrame, n_folds: int = 8, seed: int = C.SEED) -> list[Fold]:
    """Hold out a group of cities; test rows touch a held-out city, training rows touch none (mimics the 8 new cities)."""
    cities = np.array(sorted(set(df["pickup"]) | set(df["delivery"])))
    rng = np.random.default_rng(seed)
    rng.shuffle(cities)
    folds = []
    for i, held in enumerate(np.array_split(cities, n_folds)):
        touches = (df["pickup"].isin(held) | df["delivery"].isin(held)).to_numpy()
        folds.append(Fold(f"cities#{i}", np.flatnonzero(~touches), np.flatnonzero(touches), tuple(held)))
    return folds


def unseen_city_forward_folds(df: pd.DataFrame, n_folds: int = 8, cutoff: str = "2025-09-01", seed: int = C.SEED) -> list[Fold]:
    """Closest mimic of the real task: train on earlier dates without the held-out cities, test on later dates for loads
    that touch a held-out city (new cities AND a future period at once)."""
    base = unseen_city_folds(df, n_folds, seed)
    before, after = (df["date"] < pd.Timestamp(cutoff)).to_numpy(), (df["date"] >= pd.Timestamp(cutoff)).to_numpy()
    out = []
    for f in base:
        touches = np.zeros(len(df), bool)
        touches[f.test_idx] = True
        out.append(Fold(f"fwd-{f.name}", np.flatnonzero(~touches & before), np.flatnonzero(touches & after), f.held_cities))
    return out


def month_holdout_fold(df: pd.DataFrame, month: int = 8) -> list[Fold]:
    """Stress test (not forward-looking): hold out one month. August is the only month whose quote_signal regime is
    'neutral' (daily mean ~2.05), which is what November-December look like."""
    test = (df["date"].dt.month == month).to_numpy()
    return [Fold(f"month-{month}-holdout", np.flatnonzero(~test), np.flatnonzero(test))]


def random_folds(df: pd.DataFrame, n_folds: int = 5, seed: int = C.SEED) -> list[Fold]:
    """Negative example only: shuffled K-fold ignores time and is optimistic for this task."""
    idx = np.random.default_rng(seed).permutation(len(df))
    return [Fold(f"random#{i}", np.setdiff1d(idx, part), np.sort(part)) for i, part in enumerate(np.array_split(idx, n_folds))]


def metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    err = y_pred - y_true
    ape = np.abs(err) / y_true
    ss_res, ss_tot = np.sum(err**2), np.sum((y_true - y_true.mean()) ** 2)
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "MAPE": float(np.mean(ape) * 100),
        "MedAPE": float(np.median(ape) * 100),
        "WAPE": float(np.sum(np.abs(err)) / np.sum(y_true) * 100),
        "R2": float(1 - ss_res / ss_tot),
    }


FitPredict = Callable[[pd.DataFrame, pd.DataFrame], np.ndarray]


def evaluate(df: pd.DataFrame, folds: list[Fold], fit_predict: FitPredict, noisy: pd.Series) -> pd.DataFrame:
    """Run fit_predict(train_df, test_df) per fold. Scores are reported on all test rows (the hidden labels are probably
    noisy too) and on the label-clean subset (a fairer view of model quality)."""
    rows = []
    for fold in folds:
        train, test = df.iloc[fold.train_idx], df.iloc[fold.test_idx]
        pred = fit_predict(train, test)
        y = test[C.TARGET].to_numpy()
        clean = ~noisy.iloc[fold.test_idx].to_numpy()
        rows.append({"fold": fold.name, "subset": "all", "n": len(test), **metrics(y, pred)})
        rows.append({"fold": fold.name, "subset": "clean", "n": int(clean.sum()), **metrics(y[clean], pred[clean])})
    return pd.DataFrame(rows)


def summarise(results: pd.DataFrame) -> pd.DataFrame:
    """Row-weighted mean over folds, per subset."""
    cols = ["MAE", "RMSE", "MAPE", "MedAPE", "WAPE", "R2"]
    return pd.DataFrame(
        {s: {c: np.average(g[c], weights=g["n"]) for c in cols} for s, g in results.groupby("subset")}
    ).T


# ----------------------------------------------------------------- baselines
def _dist_bins(distance: pd.Series, edges: np.ndarray) -> pd.Series:
    return pd.cut(distance, edges, include_lowest=True)


def baseline_global_rpm(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    return (train[C.TARGET] / train["distance"]).median() * test["distance"].to_numpy()


def baseline_bucket_rpm(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    edges = np.unique(np.r_[0, train["distance"].quantile(np.linspace(0, 1, 21)).to_numpy()[1:-1], 1e9])
    keys = lambda d: pd.DataFrame(  # noqa: E731
        {"equipment": d["equipment"].to_numpy(), "bucket": _dist_bins(d["distance"], edges).cat.codes.to_numpy()}
    )
    rpm = (train[C.TARGET] / train["distance"]).to_numpy()
    table = keys(train).assign(rpm=rpm).groupby(["equipment", "bucket"], as_index=False).rpm.median()
    fallback = float(np.median(rpm))
    looked_up = keys(test).merge(table, on=["equipment", "bucket"], how="left").rpm.fillna(fallback).to_numpy()
    return looked_up * test["distance"].to_numpy()


def baseline_linear(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    from sklearn.linear_model import HuberRegressor

    def design(d: pd.DataFrame) -> np.ndarray:
        ld = np.log(d["distance"])
        cols = [ld, ld**2, d["weight"] / 1e4, d["market_index"]]
        cols += [(d["equipment"] == e).astype(float) for e in ("Flatbed", "Reefer")]
        return np.column_stack(cols)

    model = HuberRegressor(max_iter=500).fit(design(train), np.log(train[C.TARGET]))
    return np.exp(model.predict(design(test)))


BASELINES: dict[str, FitPredict] = {
    "B0 global rate/mile x distance": baseline_global_rpm,
    "B1 equipment x distance-bucket rate/mile": baseline_bucket_rpm,
    "B2 Huber log-linear (distance, weight, market_index, equipment)": baseline_linear,
}


def check_folds(df: pd.DataFrame) -> None:
    """Integrity: no train/test overlap, temporal folds never train on the future, city folds never leak a held-out city."""
    for fold in temporal_folds(df):
        assert not set(fold.train_idx) & set(fold.test_idx)
        assert df["date"].iloc[fold.train_idx].max() < df["date"].iloc[fold.test_idx].min()
    for fold in unseen_city_folds(df):
        assert not set(fold.train_idx) & set(fold.test_idx)
        train = df.iloc[fold.train_idx]
        assert not (train["pickup"].isin(fold.held_cities) | train["delivery"].isin(fold.held_cities)).any()


def plot_split_design(path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    origin = pd.Timestamp("2025-01-01")
    day = lambda x: (pd.Timestamp(x) - origin).days  # noqa: E731
    rows = [(f"CV fold {i + 1}", tr_end, ts, te) for i, (tr_end, ts, te) in enumerate(TEMPORAL_FOLDS)]
    rows.append(("Real task", "2025-11-01", "2025-11-01", "2026-01-01"))

    fig, ax = plt.subplots(figsize=(10, 3.4))
    for y, (name, train_end, test_start, test_end) in enumerate(reversed(rows)):
        ax.barh(y, day(train_end), left=0, color="#064A56", label="train" if y == 0 else None)
        ax.barh(y, day(test_end) - day(test_start), left=day(test_start), color="#E08A1E", label="test / predict" if y == 0 else None)
    ax.set_yticks(range(len(rows)), [r[0] for r in reversed(rows)])
    months = pd.date_range("2025-01-01", "2026-01-01", freq="MS")
    ax.set_xticks([day(m) for m in months], [m.strftime("%b") for m in months])
    ax.set_xlim(0, day("2026-01-01"))
    ax.set_title("Forward-chaining validation (expanding window, 2-month horizon)")
    ax.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()


def main() -> None:
    from .clean import clean_features, flag_label_noise
    from .data import load_train

    raw = load_train().sort_values(["date", "load_id"]).reset_index(drop=True)
    df, _ = clean_features(raw)
    noisy = flag_label_noise(df)
    check_folds(df)
    plot_split_design(C.FIG_DIR / "08_split_design.png")

    all_results = []
    for split_name, folds in [
        ("temporal", temporal_folds(df)),
        ("unseen_city", unseen_city_folds(df)),
        ("random (negative example)", random_folds(df)),
    ]:
        for name, fn in BASELINES.items():
            res = evaluate(df, folds, fn, noisy).assign(split=split_name, model=name)
            all_results.append(res)
    result = pd.concat(all_results, ignore_index=True)
    result.to_csv(C.REPORT_DIR / "baseline_fold_results.csv", index=False)

    rows = []
    for (split, model), g in result.groupby(["split", "model"], sort=False):
        for subset, vals in summarise(g).iterrows():
            rows.append({"split": split, "model": model, "subset": subset, **vals.round(3).to_dict()})
    summary = pd.DataFrame(rows)
    summary.to_csv(C.REPORT_DIR / "baseline_summary.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_colwidth", 70)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
