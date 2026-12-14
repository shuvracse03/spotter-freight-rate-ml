"""LightGBM pipeline used for experiments (Phase 5/6) and for the final model."""
from __future__ import annotations

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import config as C
from .features import make_features
from .regional import CityPremium

DEFAULT_PARAMS = dict(
    n_estimators=600,
    learning_rate=0.03,
    num_leaves=31,
    min_child_samples=40,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    random_state=C.SEED,
    n_jobs=-1,
    verbose=-1,
)


@dataclass
class ModelSpec:
    groups: list[str] = field(default_factory=lambda: ["base"])  # feature groups; "cityprem" adds the fitted city premium
    target: str = "logrpm"  # "log" = log(rate); "logrpm" = log(rate / distance)
    objective: str = "regression"  # regression (L2) | huber | l1
    drop_noise: bool = True  # drop flagged corrupted labels from the *training* rows
    params: dict = field(default_factory=dict)
    recency_halflife_days: float | None = None
    drop_cols: list[str] = field(default_factory=list)  # feature columns to remove after the groups are expanded

    @property
    def feature_groups(self) -> list[str]:
        return [g for g in self.groups if g != "cityprem"]

    @property
    def use_cityprem(self) -> bool:
        return "cityprem" in self.groups


def _target(y: pd.Series, distance: pd.Series, mode: str) -> np.ndarray:
    return np.log(y / distance).to_numpy() if mode == "logrpm" else np.log(y).to_numpy()


def _inverse(pred: np.ndarray, distance: pd.Series, mode: str) -> np.ndarray:
    return np.exp(pred) * (distance.to_numpy() if mode == "logrpm" else 1.0)


class FittedModel:
    """Fitted pipeline: [CityPremium] + LightGBM. `train` must be a cleaned frame carrying a boolean `noisy` column."""

    def __init__(self, spec: ModelSpec):
        self.spec = spec

    def _matrix(self, df: pd.DataFrame, X: pd.DataFrame) -> pd.DataFrame:
        return X.join(self.premium_.transform(df)) if self.spec.use_cityprem else X

    def fit(self, train: pd.DataFrame, X: pd.DataFrame) -> "FittedModel":
        spec = self.spec
        keep = ~train["noisy"].to_numpy() if spec.drop_noise else np.ones(len(train), bool)
        if spec.use_cityprem:
            self.premium_ = CityPremium().fit(train[~train["noisy"].to_numpy()])
        weights = None
        if spec.recency_halflife_days:
            age = (train["date"].max() - train["date"]).dt.days.to_numpy()
            weights = (0.5 ** (age / spec.recency_halflife_days))[keep]
        y = _target(train[C.TARGET], train["distance"], spec.target)
        Xt = self._matrix(train, X)
        self.columns_ = list(Xt.columns)
        self.model_ = lgb.LGBMRegressor(**{**DEFAULT_PARAMS, **spec.params, "objective": spec.objective})
        self.model_.fit(Xt[keep], y[keep], sample_weight=weights)
        return self

    def predict(self, df: pd.DataFrame, X: pd.DataFrame) -> np.ndarray:
        pred = self.model_.predict(self._matrix(df, X)[self.columns_])
        return _inverse(pred, df["distance"], self.spec.target)


def make_fit_predict(spec: ModelSpec, X_all: pd.DataFrame):
    """fit_predict(train_df, test_df) for src.validate.evaluate; X_all is aligned to the full cleaned frame."""

    def fit_predict(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
        fitted = FittedModel(spec).fit(train, X_all.loc[train.index])
        return fitted.predict(test, X_all.loc[test.index])

    return fit_predict


def build_matrix(df: pd.DataFrame, spec: ModelSpec, daily: pd.DataFrame | None = None) -> pd.DataFrame:
    X = make_features(df, spec.feature_groups, daily)
    return X.drop(columns=spec.drop_cols)
