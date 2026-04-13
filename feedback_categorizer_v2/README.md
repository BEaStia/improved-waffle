# Feedback Categorizer V2

Сервис для категоризации пользовательского фидбека на основе LLM + ML с поддержкой JTBD (Job To Be Done).

## Особенности

- **LLM-категоризация**: Использует GPT-4o-mini (или другую модель OpenAI) для точной классификации
- **ML-рекомендации**: TF-IDF + KNN для поиска похожих фидбеков и повышения консистентности
- **Иерархия 3 уровней**: Domain > Process > Outcome (как в вашем промпте)
- **Контекст компании**: Учитывает отрасль, бизнес-модель, целевую аудиторию
- **Пакетная обработка**: Обработка множества фидбеков за один вызов
- **Анализ иерархии**: Автоматические рекомендации по улучшению структуры категорий
- **Экспорт результатов**: JSON и CSV форматы

## Установка

```bash
cd /workspace/feedback_categorizer_v2
pip install -r requirements.txt
```

## Быстрый старт

```python
import os
os.environ["OPENAI_API_KEY"] = "your-api-key"

from src import FeedbackCategorizationService, CompanyContext

# Инициализация сервиса
service = FeedbackCategorizationService(
    llm_model="gpt-4o-mini",
    ml_enabled=True
)

# Контекст компании
company_context = CompanyContext(
    company_name="КиноСтрим",
    industry="кинопрокат и стриминг",
    business_model="B2C подписка",
    target_audience="семьи с детьми, молодёжь 16-35"
)

# Категоризация одного фидбека
result = service.categorize(
    text="User оценивает фильм как недостаточно интересный потому что персонажи плоские и сюжет заезженный",
    company_context=company_context,
    customer_language="ru"
)

print(f"Категория: {result.category.to_string()}")
print(f"Эмоция: {result.primary_emotion}")
print(f"Важность: {result.importance.value}")
print(f"Проблема: {result.problem}")
```

## Структура проекта

```
feedback_categorizer_v2/
├── src/
│   ├── __init__.py          # Экспорт основных классов
│   ├── models.py            # Pydantic модели данных
│   ├── categorizer.py       # LLM-категоризатор с промптом
│   ├── ml_recommender.py    # ML-рекомендатель (TF-IDF + KNN)
│   └── service.py           # Главный сервис
├── examples/
│   └── usage_examples.py    # Примеры использования
├── data/                    # Директория для экспорта
├── tests/                   # Тесты
├── requirements.txt         # Зависимости
└── README.md               # Этот файл
```

## API

### Основные классы

#### `FeedbackCategorizationService`
Главный класс сервиса.

```python
service = FeedbackCategorizationService(
    openai_api_key=None,           # Или из env OPENAI_API_KEY
    llm_model="gpt-4o-mini",       # Модель LLM
    ml_enabled=True,               # Включить ML
    ml_confidence_threshold=0.75   # Порог уверенности ML
)
```

**Методы:**
- `categorize(text, company_context, ...)` - категоризация одного фидбека
- `categorize_batch(feedbacks, ...)` - пакетная обработка
- `analyze_hierarchy()` - анализ структуры категорий
- `get_statistics()` - общая статистика
- `export_results(filepath, format)` - экспорт в JSON/CSV
- `load_existing_categories(categories)` - загрузка существующей структуры

#### `CompanyContext`
Контекст компании для улучшения категоризации.

```python
company_context = CompanyContext(
    company_name="Название",
    industry="Отрасль",
    business_model="B2C/B2B",
    target_audience="Аудитория",
    key_products=["продукт1", "продукт2"],
    custom_domains=["Домен1", "Домен2"]
)
```

#### `CategorizationResult`
Результат категоризации.

```python
result.category.to_string()      # "Domain > Process > Outcome"
result.topic.to_string()         # "L1 > L2 > L3" или ""
result.primary_emotion           # "frustration", "satisfaction", ...
result.importance.value          # "critical", "important", "nice-to-have"
result.problem                   # Формулировка проблемы
result.confidence                # 0.0-1.0
```

## Правила категоризации

Сервис следует строгим правилам из вашего промпта:

### Иерархия категорий (3 уровня)
1. **Level 1 (Domain)**: Конкретный бизнес-домен (НЕ мета-категория)
   - ✅ Хорошо: "Доставка", "Страхование", "Контент", "Продукт"
   - ❌ Плохо: "Клиентский опыт", "Общие", "Обратная связь"

2. **Level 2 (Process)**: Процесс или функция внутри домена
   - Пример: "Оформление полиса", "Сюжет", "Персонажи"

3. **Level 3 (Outcome)**: Паттерн исхода или типа проблемы
   - Пример: "Задержка доставки", "Шаблонный сюжет", "Плоские персонажи"

### Критические правила
- Категория ВСЕГДА имеет ровно 3 уровня
- Названия должны быть АБСТРАКТНЫМИ и ОБОБЩЁННЫМИ
- НЕ копировать специфичные детали из фидбека
- Избегать "Прочее", "Другое", "General", "Other"
- Поддерживать разнообразие L1 доменов (5-15)

## Примеры использования

Запустите примеры:

```bash
export OPENAI_API_KEY="your-key"
python examples/usage_examples.py
```

Примеры включают:
1. Базовая категоризация одного фидбека
2. Пакетная обработка
3. Использование существующих категорий
4. Анализ иерархии
5. Статистика и экспорт

## Интеграция с вашими данными

Для работы с фидбеками о фильмах (как в ваших примерах):

```python
feedbacks = [
    "User оценивает фильм как недостаточно интересный...",
    "User на середине фильма хочет уйти в соцсети...",
    # ... ваши фидбеки
]

service = FeedbackCategorizationService()

company_context = CompanyContext(
    industry="кинопрокат",
    key_products=["фильмы", "сериалы"],
    custom_domains=["Контент", "Актёрская игра", "Платформа"]
)

for text in feedbacks:
    result = service.categorize(
        text=text,
        company_context=company_context,
        customer_language="ru"
    )
    print(f"{result.category.to_string()}: {result.problem}")
```

## ML-рекомендации

Сервис автоматически обучается на обработанных фидбеках:

```python
# После обработки нескольких фидбеков
# ML начинает предлагать рекомендации

result = service.categorize(
    text="Новый похожий фидбек",
    use_ml_recommendation=True  # По умолчанию True
)

# Если ML уверен (>0.75), он добавляет подсказку для LLM
```

## Анализ иерархии

```python
analysis = service.analyze_hierarchy()

print(f"L1 доменов: {analysis.total_l1_domains}")
print(f"Разнообразие: {analysis.diversity_score}")
print("Рекомендации:")
for rec in analysis.recommendations:
    print(f"  • {rec}")
```

## Лицензия

MIT
