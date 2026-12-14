"""City premium: a regional rate factor per city, estimated from training rows only.

EDA showed that pickup and delivery city effects are nearly identical (corr 0.99) and that geography predicts them
(out-of-fold R2 ~0.9), so one premium per city is estimated with a ridge on "city touched by the lane" dummies, fitted on
the log rate-per-mile residual of a simple parametric model. Cities never seen in training fall back to a k-NN estimate
from latitude / longitude, which is what happens for the 8 new validation cities.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor

from . import config as C


def _design(df: pd.DataFrame) -> np.ndarray:
    ld = np.log(df["distance"])
    return np.column_stack(
        [np.ones(len(df)), ld, ld**2, ld**3, df["equipment"].eq("Flatbed"), df["equipment"].eq("Reefer"),
         df["weight"] / 1e4, df["market_index"]]
    ).astype(float)


class CityPremium:
    def __init__(self, alpha: float = 5.0, k: int = 3):
        self.alpha, self.k = alpha, k

    def fit(self, train: pd.DataFrame) -> "CityPremium":
        y = np.log(train[C.TARGET] / train["distance"]).to_numpy()
        A = _design(train)
        self.beta_ = np.linalg.lstsq(A, y, rcond=None)[0]
        resid = y - A @ self.beta_
        self.cities_ = sorted(set(train["pickup"]) | set(train["delivery"]))
        self.index_ = {c: i for i, c in enumerate(self.cities_)}
        ridge = Ridge(alpha=self.alpha, fit_intercept=True).fit(self._dummies(train), resid)
        self.premium_ = pd.Series(ridge.coef_, index=self.cities_)

        coords = pd.concat(
            [
                train[["pickup", "pickup_lat", "pickup_lon"]].set_axis(["city", "lat", "lon"], axis=1),
                train[["delivery", "delivery_lat", "delivery_lon"]].set_axis(["city", "lat", "lon"], axis=1),
            ]
        ).groupby("city").first()
        self.coords_ = coords.reindex(self.cities_)
        self.knn_ = KNeighborsRegressor(n_neighbors=min(self.k, len(self.cities_)), weights="distance").fit(
            self.coords_[["lat", "lon"]].to_numpy(), self.premium_.to_numpy()
        )
        return self

    def _dummies(self, df: pd.DataFrame) -> sparse.csr_matrix:
        n, m = len(df), len(self.cities_)
        rows = np.r_[np.arange(n), np.arange(n)]
        cols = np.r_[df["pickup"].map(self.index_).to_numpy(), df["delivery"].map(self.index_).to_numpy()]
        return sparse.csr_matrix((np.ones(2 * n), (rows, cols)), shape=(n, m))

    def _premium(self, city: pd.Series, lat: pd.Series, lon: pd.Series) -> np.ndarray:
        known = city.map(self.premium_)
        missing = known.isna().to_numpy()
        out = known.to_numpy(dtype=float)
        if missing.any():
            out[missing] = self.knn_.predict(np.column_stack([lat[missing], lon[missing]]))
        return out

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        p = self._premium(df["pickup"], df["pickup_lat"], df["pickup_lon"])
        d = self._premium(df["delivery"], df["delivery_lat"], df["delivery_lon"])
        return pd.DataFrame(
            {"city_prem_sum": p + d, "city_prem_pickup": p, "city_prem_delivery": d},
            index=df.index,
        )
