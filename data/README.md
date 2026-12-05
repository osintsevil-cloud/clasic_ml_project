# Исходные данные

Скачайте архив Building Data Genome Project 2, распакуйте его и положите перечисленные ниже CSV непосредственно в папку `data/`. [Датасет на Kaggle](https://www.kaggle.com/datasets/claytonmiller/buildingdatagenomeproject2)

## Подготовка целевого ряда и расчёт прогнозов

| Файл | Содержимое |
|---|---|
| `metadata.csv` | Характеристики зданий и идентификаторы площадок |
| `electricity_cleaned.csv` | Почасовые показания электросчётчиков |

## Полное сравнение типов счётчиков

В начале ноутбук сравнивает покрытие и пропуски в `electricity_cleaned.csv` и ещё семи таблицах. Добавьте эти файлы, чтобы воспроизвести сравнение целиком.

| Файл | Тип показаний |
|---|---|
| `hotwater_cleaned.csv` | Горячая вода |
| `gas_cleaned.csv` | Газ |
| `solar_cleaned.csv` | Солнечная энергия |
| `chilledwater_cleaned.csv` | Охлаждённая вода |
| `irrigation_cleaned.csv` | Вода для полива |
| `water_cleaned.csv` | Вода |
| `steam_cleaned.csv` | Пар |

`weather.csv` упоминается в обзоре датасета. Текущие ячейки его не читают.

## Результаты подготовки

[`01_data_exploration.ipynb`](../notebooks/01_data_exploration.ipynb) создаёт `prepared_data/` в корне проекта и сохраняет туда `groups.csv` и `target.csv`. [`02_model_comparison.ipynb`](../notebooks/02_model_comparison.ipynb) добавляет в `target.csv` столбцы с базовыми прогнозами. Эти таблицы и исходные CSV хранятся локально.
