# Model Placement in the Project Process (California Housing)

## Process Diagram

```mermaid
flowchart TD
    A[Пользователь / аналитик] -->|Параметры объекта: MedInc, HouseAge, AveRooms, ...| B[Интерфейс / скрипт вызова]
    B --> C[loader.py: загрузка данных]
    C --> D[preprocess.py: очистка и преобразование признаков]
    D --> E[ML-модель из train.py]
    E -->|MedHouseVal: предсказанная стоимость| F[Постобработка / вывод результата]
    F --> G[Пользователь получает оценку стоимости]
    E --> H[(Сохранённая модель model.pkl/joblib)]
    F --> I[Логи / метрики]
