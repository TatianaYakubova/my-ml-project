# Model_BPMN: место ML-модели в процессе проекта

## Схема

```mermaid
flowchart TD
    A[Пользователь / аналитик] -->|Признаки квартала: MedInc, HouseAge, AveRooms, AveBedrms, Population, AveOccup, Latitude, Longitude| B[Точка входа / скрипт предсказания]
    B --> C[loader.py: загрузка данных]
    C --> D[features/preprocess.py: очистка и преобразование признаков]
    D --> E[ML-модель: обучение в models/train.py]
    E -->|Предсказание MedHouseVal| F[Модуль вывода результата]
    F --> G[Пользователь получает оценку стоимости]
    E --> H[(Сохранённая модель: joblib)]
    H -->|Повторные предсказания без переобучения| F
    F --> I[Логи / мониторинг качества и переобучения]
