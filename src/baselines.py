"""Прогнозы по истории потребления каждой группы."""

import pandas as pd

BASELINE_COLUMNS = {
    "Сутки назад": "lag_24h",
    "Неделя назад": "lag_168h",
    "Медиана за 4 недели": "median_4w",
}


def add_baseline_forecasts(target):
    """Возвращает целевой ряд с суточным, недельным и медианным прогнозами."""
    target = target.copy()
    target["time"] = pd.to_datetime(target["time"])
    history = target.set_index(["group_id", "time"])["target"]

    def lag_hours(hours):
        past_windows = pd.MultiIndex.from_arrays(
            [target["group_id"], target["time"] - pd.Timedelta(hours=hours)],
            names=["group_id", "time"],
        )
        return pd.Series(history.reindex(past_windows).to_numpy(), index=target.index)

    target["lag_24h"] = lag_hours(24)
    target["lag_168h"] = lag_hours(168)

    weekly_lags = pd.concat(
        [target["lag_168h"], lag_hours(2 * 168), lag_hours(3 * 168), lag_hours(4 * 168)],
        axis=1,
    )
    target["median_4w"] = weekly_lags.median(axis=1, skipna=False)
    return target
