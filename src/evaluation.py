"""Общая разметка выборок и метрики для сравнения прогнозов."""

import numpy as np
import pandas as pd

SERVICE_COLS = ['group_id', 'time', 'target', 'known_share', 'known_share_hours', 'is_holdout', 'period']


def mark_evaluation_periods(target, groups, *, min_site_groups=3, min_full_windows=50, seed=42):
    """Возвращает копии целевого ряда и состава групп с разметкой проверки."""
    target = target.copy()
    groups = groups.copy()

    # сколько полностью измеренных окон у каждой группы в каждом квартале 2017 года
    full = target[(target['time'].dt.year == 2017) & target['target'].notna()
                  & (target['known_share_hours'] == 1)]
    full_per_quarter = (full.groupby(['group_id', full['time'].dt.quarter]).size()
                            .unstack(fill_value=0)
                            .reindex(columns=[1, 2, 3, 4], fill_value=0))
    enough = full_per_quarter[(full_per_quarter >= min_full_windows).all(axis=1)].index

    # с каждой подходящей площадки — одна случайная группа среди тех, у кого хватает данных
    rng = np.random.default_rng(seed)
    holdout = []
    for _, g in groups.groupby('site_id'):
        site_groups = sorted(g['group_id'].unique())
        if len(site_groups) < min_site_groups:
            continue
        candidates = [gid for gid in site_groups if gid in enough]
        if candidates:
            holdout.append(rng.choice(candidates))

    groups['is_holdout'] = groups['group_id'].isin(holdout)
    print(f'Отложено {len(holdout)} групп: {", ".join(holdout)}')

    # разметка целевого ряда
    target['is_holdout'] = target['group_id'].isin(holdout)
    target['period'] = np.where(target['time'].dt.year == 2016, '2016',
                                '2017Q' + target['time'].dt.quarter.astype(str))
    return target, groups


def split(data, quarter, feature_cols=None, train_min_known=0.9, gap_days=7, verbose=True):
    """Делит данные на обучение и проверку для одного шага скользящего окна.

    data            — целевой ряд с признаками и столбцом is_holdout
    quarter         — квартал 2017 года, на котором проверяем (1, 2, 3 или 4)
    feature_cols    — список признаков; если не задан, берутся все столбцы, кроме служебных
    train_min_known — минимальный known_share для строк обучения
    gap_days        — сколько дней перед проверкой не используем в обучении

    Возвращает X_train, y_train, X_test, y_test и test_is_holdout
    (отметку отложенных групп в проверке, чтобы считать метрику отдельно).
    """
    if quarter not in (1, 2, 3, 4):
        raise ValueError('quarter должен быть 1, 2, 3 или 4')

    if feature_cols is None:
        feature_cols = [c for c in data.columns if c not in SERVICE_COLS]
    leaked = [c for c in feature_cols if c in SERVICE_COLS]
    if leaked:
        raise ValueError(f'Служебные столбцы нельзя использовать как признаки: {leaked}')

    start = pd.Timestamp(f'2017-{3 * quarter - 2:02d}-01')    # начало квартала проверки
    end = start + pd.DateOffset(months=3)
    has_target = data['target'].notna()

    train_mask = (~data['is_holdout'] & has_target                        # только знакомые группы
                  & (data['known_share'] >= train_min_known)              # target почти не досчитан пропорцией
                  & (data['time'] < start - pd.Timedelta(days=gap_days))) # прошлое минус зазор
    test_mask = (has_target & (data['known_share_hours'] == 1)            # только полностью измеренные окна
                 & (data['time'] >= start) & (data['time'] < end))        # знакомые и отложенные группы

    train, test = data[train_mask], data[test_mask]

    if verbose:
        print(f'Квартал {quarter}: обучение — {len(train)} окон до '
              f'{(start - pd.Timedelta(days=gap_days)).date()}; '
              f'проверка — {(~test["is_holdout"]).sum()} окон знакомых групп '
              f'и {test["is_holdout"].sum()} окон отложенных групп.')

    return (train[feature_cols], train['target'],
            test[feature_cols], test['target'],
            test['is_holdout'])


def forecast_metrics(actual, predicted):
    """Возвращает WAPE в процентах и среднюю абсолютную ошибку."""
    abs_error = (actual - predicted).abs()
    total_actual = actual.abs().sum()
    return pd.Series({
        "WAPE, %": 100 * abs_error.sum() / total_actual if total_actual > 0 else np.nan,
        "MAE": abs_error.mean(),
    })


def score_forecasts(actual, predictions, is_holdout):
    """Сравнивает прогнозы на общих окнах с весами 95% и 5% для типов групп.

    predictions содержит по столбцу на прогноз. Индексы соответствуют
    строкам actual и is_holdout из одного квартального разбиения.
    """
    available = actual.notna() & predictions.notna().all(axis=1)
    familiar = available & ~is_holdout
    holdout = available & is_holdout
    scores = {}
    for name, forecast in predictions.items():
        scores[name] = (
            0.95 * forecast_metrics(actual[familiar], forecast[familiar])
            + 0.05 * forecast_metrics(actual[holdout], forecast[holdout])
        )
    return pd.DataFrame.from_dict(scores, orient="index")
