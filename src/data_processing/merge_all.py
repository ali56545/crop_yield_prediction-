import pandas as pd
from pathlib import Path

def merge_soil_prod_yield():
    BASE_DIR = Path(__file__).parent.parent.parent  # crop_yield_prediction/

    # ------------------- Пути к CSV -------------------
    soil_path = BASE_DIR / "data/raw/soil_raw.csv"
    prod_path = BASE_DIR / "data/raw/production.csv"
    yield_path = BASE_DIR / "data/raw/yield.csv"

    # ------------------- Загружаем таблицы -------------------
    df_soil = pd.read_csv(soil_path)
    df_prod = pd.read_csv(prod_path)
    df_yield = pd.read_csv(yield_path)

    # ------------------- Убираем полностью пустые колонки -------------------
    df_prod = df_prod.dropna(axis=1, how='all')
    df_yield = df_yield.dropna(axis=1, how='all')

    # ------------------- Исправляем первую колонку yield -------------------
    df_yield.rename(columns={df_yield.columns[0]: "Продукция"}, inplace=True)

    # ------------------- Производство в long format -------------------
    df_prod_long = df_prod.melt(
        id_vars=["Продукция", "Регион"],
        var_name="Год",
        value_name="Производство"
    )
    df_prod_long["Год"] = pd.to_numeric(df_prod_long["Год"], errors='coerce')
    df_prod_long = df_prod_long.dropna(subset=["Год", "Производство"])
    df_prod_long["Год"] = df_prod_long["Год"].astype(int)
    df_prod_long["Производство"] = pd.to_numeric(df_prod_long["Производство"], errors='coerce')

    # ------------------- Урожайность в long format -------------------
    df_yield_long = df_yield.melt(
        id_vars=["Продукция"],
        var_name="Год",
        value_name="Урожайность"
    )
    df_yield_long = df_yield_long[pd.to_numeric(df_yield_long["Год"], errors='coerce').notnull()]
    df_yield_long["Год"] = df_yield_long["Год"].astype(int)
    df_yield_long["Урожайность"] = pd.to_numeric(df_yield_long["Урожайность"], errors='coerce')

    # ------------------- Merge производство + урожайность -------------------
    df_prod_yield = pd.merge(
        df_prod_long,
        df_yield_long,
        on=["Продукция", "Год"],
        how="left"
    )

    # ------------------- Обработка почвы -------------------
    def parse_range(value):
        if isinstance(value, str) and "–" in value:
            a, b = value.split("–")
            try:
                return (float(a) + float(b)) / 2
            except:
                return None
        try:
            return float(value)
        except:
            return None

    numeric_cols_soil = [
        "%Гумус (0–30 см)",
        "pH (вода)",
        "CEC (смоль(+)/кг)",
        "Текстура (% глина)",
        "%Каменистость",
        "Потенциал урожая пшеницы (ц/га)",
        "Неопределенность (±%)"
    ]

    for col in numeric_cols_soil:
        if col in df_soil.columns:
            df_soil[col] = df_soil[col].apply(parse_range)

    # Обязательно привести Год к int
    df_soil["Год"] = pd.to_numeric(df_soil["Год"], errors='coerce')
    df_soil = df_soil.dropna(subset=["Год"])
    df_soil["Год"] = df_soil["Год"].astype(int)

    # ------------------- Merge всех таблиц -------------------
    df_merged = pd.merge(
        df_prod_yield,
        df_soil,
        left_on=["Регион", "Год"],
        right_on=["Регион / Тип почвы", "Год"],
        how="left"
    )

    # Удаляем лишнюю колонку
    if "Регион / Тип почвы" in df_merged.columns:
        df_merged = df_merged.drop(columns=["Регион / Тип почвы"])

    # ------------------- Категориальные признаки -------------------
    df_final = pd.get_dummies(df_merged, columns=["Продукция", "Регион"], drop_first=True)

    # ------------------- Преобразуем все числовые колонки в float -------------------
    numeric_cols = df_final.select_dtypes(include=["int64", "float64"]).columns
    df_final[numeric_cols] = df_final[numeric_cols].astype(float)

    # ------------------- Заполнение пропусков -------------------
    df_final[numeric_cols] = df_final[numeric_cols].fillna(df_final[numeric_cols].mean())

    return df_final
