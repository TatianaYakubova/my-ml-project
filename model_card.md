# Model Card: California Housing Price Prediction

## 1. Model Details
*   **Developer:** Tatiana Yakubova
*   **Model type:** [УКАЖИ ТОЧНЫЙ КЛАСС ИЗ `src/ml_project/models/train.py`, например RandomForestRegressor / GradientBoostingRegressor / LinearRegression]
*   **Version:** 1.0
*   **Date:** 2026-10-04
*   **License:** MIT
*   **Framework:** scikit-learn, pandas, numpy

## 2. Intended Use
*   **Task:** Регрессия — предсказание непрерывного числового значения.
*   **Primary use:** Оценка медианной стоимости жилья в Калифорнии по характеристикам квартала (доход, возраст домов, число комнат, население, координаты).
*   **Users:** Аналитики недвижимости, риелторы, учебные/исследовательские сценарии.
*   **Out-of-scope:** Принятие окончательных финансовых решений без проверки человеком; регионы вне Калифорнии; актуальный рынок без переобучения.

## 3. Factors
*   **Features:** `MedInc`, `HouseAge`, `AveRooms`, `AveBedrms`, `Population`, `AveOccup`, `Latitude`, `Longitude` (стандартный датасет California Housing).
*   **Target:** `MedHouseVal` — медианная стоимость дома (в сотнях тысяч долларов).
*   **Sensitive factors:** География (`Latitude`, `Longitude`) и доход (`MedInc`) могут косвенно отражать социально-экономические различия районов.

## 4. Metrics
*   **Metrics:** MAE (Mean Absolute Error), RMSE (Root Mean Squared Error).
*   **Test values:**
    *   **MAE:** ≈ 35 617
    *   **RMSE:** ≈ 52 040
*   **Evaluation:** train/test split, оценка на отложенной тестовой выборке.

## 5. Evaluation Data
*   **Dataset:** California Housing (scikit-learn / статистика переписи).
*   **Split:** train/test, фиксированный `random_state`.
*   **Preprocessing:** выполняется в `src/ml_project/features/preprocess.py`.

## 6. Training Data
*   **Source:** California Housing dataset, загружается через `src/ml_project/data/loader.py`.
*   **Target leakage:** целевая переменная исключается из признаков перед обучением.

## 7. Quantitative Analyses
*   MAE ≈ 35 617 — средняя абсолютная ошибка прогноза.
*   RMSE ≈ 52 040 — штрафует крупные ошибки сильнее; RMSE > MAE указывает на наличие выбросов/дорогих районов.
*   Сравнение с baseline (например, предсказание средним) — [укажи, если считали].

## 8. Ethical Considerations
*   Модель обучена на исторических агрегированных данных и может воспроизводить географическое и доходное неравенство.
*   Не использовать для дискриминационных решений (например, отказ в услугах по адресу).
*   Результат — ориентир, а не окончательная оценка.

## 9. Caveats and Recommendations
*   **Caveats:**
    *   Данные переписи (1990-е), могут быть неактуальны для текущего рынка.
    *   Агрегация по кварталам: не учитываются индивидуальные особенности объекта (ремонт, вид, инфраструктура).
    *   Высокий RMSE говорит о чувствительности к выбросам.
*   **Recommendations:**
    *   Использовать как предварительную оценку + человеческая проверка.
    *   Для продакшна — переобучение на актуальных данных и мониторинг дрифта.
    *   Добавить признаки (расстояние до центра, уровень преступности, транспорт).
