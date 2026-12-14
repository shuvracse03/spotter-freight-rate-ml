"""Two-stage day-effect model.

Rate-per-mile = static structure (distance, equipment, weight, geography) x a day-level market effect h_t.
EDA / CV showed that (a) h_t carries most of the forward-looking error (sd ~3% vs ~1.8% within-day noise), (b) tree
models that see day-level market features memorise per-day levels that do not transfer forward, and (c) only the weekly
component of market_index has a stable effect on h_t, while the slow level effect is unstable.

Stage 1 - static LightGBM, trained on log(rate/mile) minus the (backfitted) day effect, with no market features.
Stage 2 - day-level effect for any date = local intercept (persistence of the last K training days, net of the
          market terms) + beta_week * weekly_component + beta_level * slow_level.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from . import config as C
from .features import make_features

STATIC_GROUPS = ["base", "geo"]
MARKET_COLS = ["market_index"]

STATIC_PARAMS = dict(
    n_estimators=500, learning_rate=0.04, num_leaves=31, min_child_samples=40, subsample=0.8, subsample_freq=1,
    colsample_bytree=0.8, reg_lambda=1.0, random_state=C.SEED, n_jobs=-1, verbose=-1,
)


@dataclass
class DayEffectSpec:
    groups: list[str] = field(default_factory=lambda: list(STATIC_GROUPS))
    persist_days: int = 56
    beta_level: float = 0.10
    n_backfit: int = 2
    oof_folds: int = 3
    objective: str = "regression"
    drop_noise: bool = True  # False keeps corrupted labels (use with a robust objective; day effects then use medians)
    params: dict = field(default_factory=dict)


def _static_matrix(df: pd.DataFrame, groups: list[str], daily: pd.DataFrame) -> pd.DataFrame:
    X = make_features(df, groups, daily)
    return X.drop(columns=[c for c in MARKET_COLS if c in X.columns])


class DayEffectModel:
    def __init__(self, spec: DayEffectSpec | None = None):
        self.spec = spec or DayEffectSpec()

    def _lgb(self) -> lgb.LGBMRegressor:
        return lgb.LGBMRegressor(**{**STATIC_PARAMS, **self.spec.params, "objective": self.spec.objective})

    def fit(self, train: pd.DataFrame, daily: pd.DataFrame) -> "DayEffectModel":
        """`train`: cleaned rows with a boolean `noisy` column. `daily`: daily_signals() covering the train dates."""
        spec = self.spec
        clean = train[~train["noisy"]] if spec.drop_noise else train
        y = np.log(clean[C.TARGET] / clean["distance"]).to_numpy()
        X = _static_matrix(clean, spec.groups, daily)
        dates = clean["date"].reset_index(drop=True)

        h = pd.Series(0.0, index=dates.unique())  # day effects, backfitted against out-of-fold static predictions
        for _ in range(spec.n_backfit):
            target = y - dates.map(h).to_numpy()
            oof = np.zeros(len(y))
            for tr, te in KFold(spec.oof_folds, shuffle=True, random_state=C.SEED).split(X):
                oof[te] = self._lgb().fit(X.iloc[tr], target[tr]).predict(X.iloc[te])
            by_day = pd.Series(y - oof).groupby(dates.to_numpy())
            h = by_day.mean() if spec.drop_noise else by_day.median()

        target = y - dates.map(h).to_numpy()
        self.static_ = self._lgb().fit(X, target)
        self.columns_ = list(X.columns)

        days = daily.reindex(h.index)
        wk = days["mi_week"].to_numpy()
        ok = ~np.isnan(wk)
        self.beta_week_ = float(np.polyfit(wk[ok], h.to_numpy()[ok], 1)[0])
        recent = days.assign(h=h).sort_index().iloc[-spec.persist_days :]
        self.alpha_ = float(
            (recent["h"] - self.beta_week_ * recent["mi_week"] - spec.beta_level * recent["mi_level7"]).mean()
        )
        self.day_effects_ = h
        return self

    def day_effect(self, dates: pd.Series, daily: pd.DataFrame) -> np.ndarray:
        d = daily.reindex(dates)
        return self.alpha_ + self.beta_week_ * d["mi_week"].to_numpy() + self.spec.beta_level * d["mi_level7"].to_numpy()

    def predict(self, df: pd.DataFrame, daily: pd.DataFrame) -> np.ndarray:
        static = self.static_.predict(_static_matrix(df, self.spec.groups, daily)[self.columns_])
        return np.exp(static + self.day_effect(df["date"], daily)) * df["distance"].to_numpy()


def make_fit_predict(spec: DayEffectSpec, daily_all: pd.DataFrame):
    """fit_predict(train_df, test_df) for src.validate.evaluate; daily_all is computed once from feature columns only."""

    def fit_predict(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
        return DayEffectModel(spec).fit(train, daily_all).predict(test, daily_all)

    return fit_predict
