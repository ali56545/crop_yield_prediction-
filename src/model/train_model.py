import pandas as pd
from pathlib import Path
from catboost import CatBoostRegressor, Pool
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import numpy as np
from src.data_processing.merge_all import merge_soil_prod_yield


def train_catboost_full(df=None):
    """
    Обучение модели CatBoost на полном датасете.
    Если df не передан, вызываем merge_soil_prod_yield() для получения данных.
    """
    if df is None:
        print("Объединяем таблицы...")
        df = merge_soil_prod_yield()
        print(f"Датасет готов. Размер: {df.shape}")

    if "Урожайность" not in df.columns:
        raise ValueError("В датасете нет колонки 'Урожайность'")

    # ------------------- Определяем категориальные признаки -------------------
    categorical_features = df.select_dtypes(include="object").columns.tolist()
    # Если все категориальные признаки закодированы через get_dummies, можно их убрать:
    # categorical_features = [col for col in categorical_features if col not in ["Регион", "Продукция"]]

    X = df.drop(columns=["Урожайность"])
    y = df["Урожайность"]

    # ------------------- Train/test split -------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # ------------------- Создаём модель CatBoost -------------------
    model = CatBoostRegressor(
        iterations=500,
        depth=6,
        learning_rate=0.1,
        loss_function='RMSE',
        random_seed=42,
        verbose=100
    )

    # ------------------- Обучение с Pool для категориальных признаков -------------------
    train_pool = Pool(X_train, y_train, cat_features=categorical_features)
    test_pool = Pool(X_test, y_test, cat_features=categorical_features)

    print("Обучаем модель CatBoost...")
    model.fit(train_pool, eval_set=test_pool, verbose=100, plot=True)

    # ------------------- Оценка модели -------------------
    y_pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    print(f"RMSE: {rmse:.4f}")
    print(f"R² модели: {r2:.4f}")

    # ------------------- Сохраняем модель -------------------
    BASE_DIR = Path(__file__).parent.parent.parent
    model_path = BASE_DIR / "models/catboost_soil.model"
    joblib.dump(model, model_path)
    print(f"Модель сохранена в {model_path}")

    # ------------------- Важность признаков -------------------
    feature_importances = pd.DataFrame({
        "Feature": X.columns,
        "Importance": model.get_feature_importance(train_pool)
    }).sort_values(by="Importance", ascending=False)
    print("\nТоп-20 важных признаков:")
    print(feature_importances.head(20))

    return model


if __name__ == "__main__":
    train_catboost_full()
