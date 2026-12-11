"""Deterministic day-ahead energy price profile for the shared charging auction.

p_spot(t) = profile[day type(t), hour(t)]    2 x 24 trimmed hourly means (EUR/kWh)

The profile is fitted once from a SMARD day-ahead CSV (EUR/MWh): quarter-hour
values are averaged to hours, grouped by weekday/weekend and hour of day, the
lowest and highest `trim` share of each group is cut off, the rest is averaged.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from simulation.helper.time import SimulationTimeConverter

if TYPE_CHECKING:
    from pathlib import Path

    from simulation.helper.configuration.configuration import EnergyPriceConfig

HOURS_PER_DAY = 24


class EnergyPriceModel:
    """Two deterministic hourly price curves (weekday, weekend).

    Parameters
    ----------
    profile : np.ndarray
        Spot price in EUR/kWh, shape (2, 24): row 0 weekday, row 1 weekend.
    """

    __slots__ = ("_profile",)

    def __init__(self, profile: np.ndarray) -> None:
        if profile.shape != (2, HOURS_PER_DAY):
            raise ValueError(f"profile must have shape (2, 24), got {profile.shape}")
        self._profile = profile

    @classmethod
    def from_file(
        cls,
        path: Path,
        trim: float = 0.05,
        price_column: str | None = None,
    ) -> EnergyPriceModel:
        """Fit the profile from a SMARD CSV (sep ';', decimal ',', EUR/MWh)."""
        raw = pd.read_csv(path, sep=";", decimal=",", thousands=".", na_values=["-"])
        col = price_column or next(c for c in raw.columns if "Deutschland/Luxemburg" in c)
        time = pd.to_datetime(raw.iloc[:, 0], format="%d.%m.%Y %H:%M")
        price = pd.to_numeric(raw[col], errors="coerce")

        hourly = (
            pd.DataFrame({"t": time.dt.floor("h"), "p": price})
            .dropna()
            .groupby("t")["p"]
            .mean()
        )
        weekend = (hourly.index.dayofweek >= 5).astype(int)
        hour = hourly.index.hour

        profile = np.zeros((2, HOURS_PER_DAY))
        for we in (0, 1):
            for h in range(HOURS_PER_DAY):
                v = hourly.to_numpy()[(weekend == we) & (hour == h)]
                lo, hi = np.quantile(v, [trim, 1 - trim])
                profile[we, h] = v[(v >= lo) & (v <= hi)].mean() / 1000  # EUR/MWh -> EUR/kWh
        return cls(profile)

    @classmethod
    def from_config(cls, cfg: EnergyPriceConfig, project_dir: Path) -> EnergyPriceModel:
        """Build the model from EnergyPriceConfig; a relative FILE is resolved against project_dir."""
        path = cfg.FILE if cfg.FILE.is_absolute() else project_dir / cfg.FILE
        return cls.from_file(path, trim=cfg.TRIM, price_column=cfg.PRICE_COLUMN)

    @staticmethod
    def _cell(time: float) -> tuple[int, int]:
        weekend = int(SimulationTimeConverter.convert_to_day_of_week_bucket(time))
        return weekend, SimulationTimeConverter.hour_of_day(time)

    def spot_price(self, time: float) -> float:
        """p_spot(h) in EUR/kWh for the hour containing simulation time `time`."""
        return float(self._profile[self._cell(time)])

    @property
    def profile(self) -> pd.DataFrame:
        """Spot price profile in EUR/kWh (index: hour, columns: weekday, weekend)."""
        return pd.DataFrame(self._profile.T, columns=["weekday", "weekend"])