"""Признаки для прогноза шестичасового потребления группы зданий."""

import numpy as np
import pandas as pd

from .baselines import add_baseline_forecasts


_USAGE_AREA_SHARE_COLUMNS = {
    "Education": "usage_area_share_education",
    "Entertainment/public assembly": "usage_area_share_entertainment_public_assembly",
    "Food sales and service": "usage_area_share_food_sales_and_service",
    "Healthcare": "usage_area_share_healthcare",
    "Lodging/residential": "usage_area_share_lodging_residential",
    "Manufacturing/industrial": "usage_area_share_manufacturing_industrial",
    "Office": "usage_area_share_office",
    "Other": "usage_area_share_other",
    "Parking": "usage_area_share_parking",
    "Public services": "usage_area_share_public_services",
    "Religious worship": "usage_area_share_religious_worship",
    "Retail": "usage_area_share_retail",
    "Services": "usage_area_share_services",
    "Technology/science": "usage_area_share_technology_science",
    "Utility": "usage_area_share_utility",
    "Warehouse/storage": "usage_area_share_warehouse_storage",
}


# Нумерация соответствует итоговому разбиению в 01_data_exploration.ipynb.
_USAGE_CLUSTERS = (
    ("Education", "Entertainment/public assembly", "Lodging/residential",
     "Office", "Other", "Warehouse/storage"),
    ("Healthcare", "Manufacturing/industrial", "Public services", "Technology/science"),
    ("Parking", "Religious worship", "Services"),
    ("Food sales and service",),
    ("Utility",),
    ("Retail",),
)


def add_metadata_features(target, groups, metadata, *, method="category"):
    """Добавляет доли общей площади по назначениям или их кластерам.

    method="category" даёт 16 отдельных долей, method="cluster" — 6 долей
    по зафиксированному разбиению. Площадь без назначения входит в знаменатель.
    """
    if method == "category":
        feature_by_usage = _USAGE_AREA_SHARE_COLUMNS
    elif method == "cluster":
        feature_by_usage = {
            usage: f"usage_cluster_area_share_{cluster_id}"
            for cluster_id, usages in enumerate(_USAGE_CLUSTERS, start=1)
            for usage in usages
        }
    else:
        raise ValueError('method должен быть "category" или "cluster"')

    buildings = groups[["group_id", "site_id", "building_id"]].merge(
        metadata[["building_id", "site_id", "sqm", "primaryspaceusage"]],
        on=["site_id", "building_id"], how="left", validate="one_to_one",
    )
    total_area = buildings.groupby("group_id")["sqm"].sum(min_count=1)
    feature_names = buildings["primaryspaceusage"].map(feature_by_usage).rename("feature")
    area_by_feature = buildings.groupby(["group_id", feature_names])["sqm"].sum()
    area_by_feature = area_by_feature.unstack(fill_value=0).reindex(
        index=total_area.index, columns=list(dict.fromkeys(feature_by_usage.values())),
        fill_value=0,
    )
    features = area_by_feature.div(total_area.where(total_area > 0), axis="index")

    result = target.copy()
    result[features.columns] = features.reindex(target["group_id"]).to_numpy()
    return result


def add_weather_features(target, groups, weather):
    """Возвращает копию target с погодой площадки за шестичасовое окно."""
    hourly = weather[["site_id", "airTemperature", "dewTemperature", "windSpeed"]].copy()
    hourly["time"] = pd.to_datetime(weather["timestamp"]).dt.floor("6h")
    air = hourly["airTemperature"]
    dew = hourly["dewTemperature"]
    # Формула Магнуса для температуры в °C. Усредняем уже рассчитанную влажность.
    hourly["relative_humidity_pct"] = (
        100 * np.exp(17.625 * (dew / (243.04 + dew) - air / (243.04 + air)))
    ).clip(0, 100)
    windows = hourly.groupby(["site_id", "time"]).mean()
    temperature = windows["airTemperature"]
    for days in (1, 7):
        previous = temperature.rename_axis(["site_id", "time"]).reset_index()
        previous["time"] += pd.Timedelta(days=days)
        windows[f"temperature_change_{days}d"] = temperature - previous.set_index(
            ["site_id", "time"]
        )["airTemperature"]
    sites = groups[["group_id", "site_id"]].drop_duplicates().set_index("group_id")
    weather_keys = pd.MultiIndex.from_arrays(
        [target["group_id"].map(sites["site_id"]), pd.to_datetime(target["time"])], names=["site_id", "time"]
    )
    result = target.copy()
    result[windows.columns] = windows.reindex(weather_keys).to_numpy()
    return result
