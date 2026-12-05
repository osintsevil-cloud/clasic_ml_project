"""Подготовка шестичасового целевого ряда из почасовых показаний."""

import numpy as np
import pandas as pd


def _group_buildings(metadata, columns, group_size, min_group_size, seed):
    """Делит здания каждой площадки на группы близкого размера."""
    site = metadata.set_index('building_id')['site_id'].reindex(columns)
    rng = np.random.default_rng(seed)
    rows = []
    for site_id, buildings in site.groupby(site):
        shuffled = rng.permutation(buildings.index.values)
        n_groups = max(1, round(len(shuffled) / group_size))     # площадку делим на почти равные части
        for j, part in enumerate(np.array_split(shuffled, n_groups), start=1):
            rows += [(f'{site_id}_{j}', site_id, b) for b in part]
    groups = pd.DataFrame(rows, columns=['group_id', 'site_id', 'building_id'])
    sizes = groups.groupby('group_id').size()
    small = sizes[sizes < min_group_size].index
    groups = groups[~groups['group_id'].isin(small)]
    sizes = groups.groupby('group_id').size()
    print(f'Шаг 2. Убраны маленькие группы: {", ".join(small)}. '
          f'Осталось {len(sizes)} групп, в них от {sizes.min()} до {sizes.max()} зданий.')
    return groups


def _fill_short_gaps(df, max_gap):
    """Восстанавливает короткие пропуски по предыдущим суткам или неделе."""
    isna = df.isna()
    run_id = (isna & ~isna.shift(fill_value=False)).cumsum()
    run_len = run_id.where(isna).apply(lambda col: col.map(col.value_counts()))  # длина дыры, в которой стоит каждый NaN
    short = isna & (run_len <= max_gap)                                          # NaN из дыр до 24 часов

    # Тип дня: будний (Пн–Пт) или выходной (Сб–Вс)
    is_weekend = pd.Series(df.index.dayofweek >= 5, index=df.index)
    same_type_as_yesterday = is_weekend == is_weekend.shift(24)   # вчера был день того же типа (не так в Пн и Сб)

    day_ago  = df.shift(24)     # тот же час сутки назад
    week_ago = df.shift(168)    # тот же час неделю назад (всегда тот же тип дня)

    # если вчера был день того же типа — берём вчера, иначе — неделю назад
    source = day_ago.where(same_type_as_yesterday, week_ago, axis=0)
    # если вчера того же типа, но там пусто — берём неделю назад (тоже тот же тип дня)
    source = source.fillna(week_ago)

    filled = df.where(~short, source)
    print(f'Шаг 3. В дырах до {max_gap} часов {short.values.sum()} пропущенных часов, '
          f'из них заполнено {(short & filled.notna()).values.sum()}. '
          f'Остальные пропуски ({filled.isna().values.sum()} часов) восстановит группа.')
    return filled


def build_target(
    electricity,
    metadata,
    *,
    max_nan_share=0.8,
    group_size=20,
    min_group_size=10,
    max_gap=24,
    min_known=0.5,
    window="6h",
    seed=42,
):
    """Возвращает целевой ряд с показателями полноты и состав групп.

    electricity содержит почасовые показания с временным индексом и
    идентификаторами зданий в столбцах. metadata связывает здания с площадками.
    """
    nan_share = electricity.isna().mean()
    dropped = nan_share[nan_share > max_nan_share].index
    df = electricity.drop(columns=dropped)
    print(f'Шаг 1. Удалено {len(dropped)} зданий, потому что у них пропущено больше '
          f'{max_nan_share:.0%} часов. Осталось {df.shape[1]} зданий.')

    groups = _group_buildings(metadata, df.columns, group_size, min_group_size, seed)
    filled = _fill_short_gaps(df, max_gap)

    # По истории оцениваем долю здания в суммарном потреблении группы.
    measured  = df.notna()                           # где значение реально измерено
    known     = filled.notna()                       # где значение известно после заполнения
    hist_mean = df.expanding().mean().shift(1)       # среднее каждого здания по всем прошлым часам

    # ---------- Шаг 4. Уровень группы: сумма, восстановление пропорцией, 6-часовые окна ----------
    parts = []
    for group_id, g in groups.groupby('group_id'):
        cols = g['building_id'].values
        hm = hist_mean[cols]
        weight = hm.div(hm.sum(axis=1), axis=0)          # доля здания в группе, посчитанная только по прошлому
        known_g = known[cols] & hm.notna()               # значение известно и у здания уже есть история
        known_share = known_g.astype(float).mul(weight).sum(axis=1)   # какую долю обычного потребления группы составляют известные значения
        hour_sum = filled[cols].where(known_g).sum(axis=1)
        # известные значения — это known_share от всей суммы, поэтому сумма группы = hour_sum / known_share
        hour_target = (hour_sum / known_share).where(known_share >= min_known)

        hourly = pd.DataFrame({
            'target': hour_target,
            'known_share': known_share,
            'known_share_hours': measured[cols].mean(axis=1),   # какая часть зданий в этом часе реально измерена
        })
        win = hourly.resample(window).agg({
            'target': lambda v: v.sum() if v.notna().all() else np.nan,  # окно считаем, только если все 6 часов есть
            'known_share': 'mean',          # в среднем за окно
            'known_share_hours': 'mean',    # доля измеренных показаний «здание × час» в окне
        })
        win['group_id'] = group_id
        parts.append(win)

    target = (pd.concat(parts)
                .rename_axis('time').reset_index()
                [['group_id', 'time', 'target', 'known_share', 'known_share_hours']])
    has_target = target['target'].notna()
    print(f'Шаг 4. В целевом ряду {len(target)} окон. Значение target есть в {has_target.mean():.1%} окон. '
          f'Полностью настоящих окон (known_share_hours = 1): '
          f'{(has_target & (target.known_share_hours == 1)).sum()}.')
    target = target.round({'target': 2, 'known_share': 4, 'known_share_hours': 4})
    return target, groups
