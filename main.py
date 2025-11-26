from src.model.train_model import train_catboost_full
from src.data_processing.merge_all import merge_soil_prod_yield

def main():
    # ------------------- Загружаем и объединяем датасет -------------------
    print("Объединяем таблицы...")
    df_final = merge_soil_prod_yield()
    print(f"Датасет готов. Размер: {df_final.shape}")

    # ------------------- Обучаем модель CatBoost -------------------
    model = train_catboost_full(df_final)

    # Модель уже сохраняется внутри train_catboost_full()
    return model


if __name__ == "__main__":
    main()
