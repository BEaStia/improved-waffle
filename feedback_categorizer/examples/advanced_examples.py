"""
Примеры использования Feedback Categorization Service.

Демонстрирует все основные возможности сервиса:
- Категоризация с LLM
- Расчет приоритетов
- Настройка весов категорий
- Детектирование паттернов
"""
import asyncio
import uuid
from src.models import (
    FeedbackRequest,
    CompanyContext,
    CategoryWeightConfig
)
from src.service import service


async def example_basic_categorization():
    """Базовый пример категоризации фидбека."""
    print("\n=== Пример 1: Базовая категоризация ===\n")
    
    request = FeedbackRequest(
        customer_id=str(uuid.uuid4()),
        dataset_id=1,
        feedback_text="Курьер опоздал на 2 часа, пицца приехала холодной",
        company_context=CompanyContext(
            company_name="FoodDelivery Co",
            industry="Food Delivery",
            product_type="Food delivery service"
        ),
        categories_hierarchy={
            "Доставка": {
                "Курьерская служба": ["Задержка доставки", "Грубость курьера"],
                "Операторы": ["Долгое ожидание ответа"]
            },
            "Продукт": {
                "Качество еды": ["Холодная еда", "Недоготовленное блюдо"]
            }
        },
        customer_language="ru"
    )
    
    result = await service.categorize(request)
    
    print(f"Категория: {result.result.category}")
    print(f"Эмоция: {result.result.primary_emotion}")
    print(f"Важность: {result.result.importance}")
    print(f"Приоритет (0-100): {result.result.business_priority_score}")
    print(f"Уровень приоритета: {result.result.priority_tier if hasattr(result.result, 'priority_tier') else 'N/A'}")
    print(f"Рекомендация: {result.result.suggested_action}")
    print(f"Новый паттерн: {result.result.is_new_pattern}")


async def example_priority_weights():
    """Пример настройки весов приоритетов для клиента."""
    print("\n=== Пример 2: Настройка весов приоритетов ===\n")
    
    customer_id = str(uuid.uuid4())
    
    # Конфигурация для финтех-компании (безопасность критична)
    fintech_config = CategoryWeightConfig(
        importance_weights={
            "critical": 4.0,      # Увеличенный вес для критических
            "important": 2.5,
            "nice-to-have": 1.0
        },
        emotion_criticality={
            "anger": 1.8,         # Гнев очень важен
            "frustration": 1.5,
            "dissatisfaction": 1.3,
            "disappointment": 1.2,
            "confusion": 1.0,
            "neutral": 0.8,
            "satisfaction": 0.5,
            "gratitude": 0.5,
            "joy": 0.5
        },
        category_weights={
            "Безопасность": 3.0,           # Любая категория с L1 "Безопасность"
            "Платежи": 2.5,                # Платежи важны
            "Мошенничество": 3.5          # Критично
        },
        critical_outcomes=[
            "утеря данных",
            "несанкционированный доступ",
            "мошенничество",
            "блокировка счета"
        ],
        base_priority_score=60.0,
        max_priority_score=100.0
    )
    
    # Применяем конфигурацию
    service.configure_customer_weights(customer_id, fintech_config)
    
    print("Конфигурация весов применена:")
    print(f"  - Вес critical: {fintech_config.importance_weights['critical']}")
    print(f"  - Вес эмоции 'anger': {fintech_config.emotion_criticality['anger']}")
    print(f"  - Вес категории 'Безопасность': {fintech_config.category_weights.get('Безопасность', 'N/A')}")
    print(f"  - Критические исходы: {len(fintech_config.critical_outcomes)} паттернов")
    
    # Теперь запрос с этой конфигурацией будет использовать кастомные веса
    request = FeedbackRequest(
        customer_id=customer_id,
        dataset_id=1,
        feedback_text="Обнаружил подозрительную транзакцию на карте, деньги списали без моего ведома!",
        company_context=CompanyContext(
            company_name="FinTech Bank",
            industry="Banking",
            product_type="Digital banking"
        ),
        customer_language="ru"
    )
    
    result = await service.categorize(request)
    
    print(f"\nРезультат категоризации:")
    print(f"  Категория: {result.result.category}")
    print(f"  Приоритет: {result.result.business_priority_score}")
    print(f"  Действие: {result.result.suggested_action}")


async def example_pattern_detection():
    """Пример детектирования новых паттернов."""
    print("\n=== Пример 3: Детектирование паттернов ===\n")
    
    customer_id = str(uuid.uuid4())
    
    # Симулируем несколько похожих фидбеков
    feedbacks = [
        "Приложение зависает при открытии раздела с балансом",
        "Не могу зайти в приложение, вылетает сразу после ввода пароля",
        "При попытке посмотреть баланс приложение закрывается",
        "Краш приложения при просмотре баланса карты"
    ]
    
    for i, text in enumerate(feedbacks):
        request = FeedbackRequest(
            customer_id=customer_id,
            dataset_id=1,
            feedback_text=text,
            company_context=CompanyContext(
                company_name="Mobile Bank",
                industry="Banking",
                product_type="Mobile app"
            ),
            customer_language="ru"
        )
        
        result = await service.categorize(request)
        
        print(f"Фидбек {i+1}: '{text[:50]}...'")
        print(f"  Новый паттерн: {result.result.is_new_pattern}")
        print(f"  Категория: {result.result.category}")
        print()
    
    # Получаем статистику паттернов
    stats = service.get_pattern_statistics()
    print("Статистика паттернов:")
    print(f"  Всего кластеров: {stats['total_clusters']}")
    print(f"  Необъединенных: {stats['unclustered_count']}")
    print(f"  Средний размер кластера: {stats['average_cluster_size']}")


async def example_priority_calculation():
    """Пример прямого расчета приоритета."""
    print("\n=== Пример 4: Прямой расчет приоритета ===\n")
    
    # Расчет для разных сценариев
    scenarios = [
        {
            "category": "Безопасность > Аутентификация > Уязвимость",
            "importance": "critical",
            "emotion": "anger",
            "description": "Критическая уязвимость + гнев"
        },
        {
            "category": "Продукт > Интерфейс > Запрос функции",
            "importance": "nice-to-have",
            "emotion": "neutral",
            "description": "Запрос функции + нейтрально"
        },
        {
            "category": "Доставка > Курьерская служба > Задержка доставки",
            "importance": "important",
            "emotion": "frustration",
            "description": "Задержка + фрустрация"
        }
    ]
    
    for scenario in scenarios:
        result = service.calculate_priority(
            category=scenario["category"],
            importance=scenario["importance"],
            primary_emotion=scenario["emotion"],
            problem_text="Описание проблемы"
        )
        
        print(f"Сценарий: {scenario['description']}")
        print(f"  Категория: {scenario['category']}")
        print(f"  Приоритет (0-100): {result.business_priority_score}")
        print(f"  Уровень: {result.priority_tier}")
        print(f"  SLA (часы): {result.recommended_sla_hours}")
        print()


async def main():
    """Запуск всех примеров."""
    print("=" * 60)
    print("FEEDBACK CATEGORIZATION SERVICE - ПРИМЕРЫ ИСПОЛЬЗОВАНИЯ")
    print("=" * 60)
    
    try:
        await example_basic_categorization()
        await example_priority_weights()
        await example_pattern_detection()
        await example_priority_calculation()
        
        print("\n" + "=" * 60)
        print("ВСЕ ПРИМЕРЫ ЗАВЕРШЕНЫ")
        print("=" * 60)
        
    except Exception as e:
        print(f"\nОшибка выполнения: {e}")
        print("Убедитесь, что:")
        print("  1. Установлены все зависимости (pip install -r requirements.txt)")
        print("  2. Настроен .env файл с API ключами LLM")
        print("  3. LLM провайдер доступен")


if __name__ == "__main__":
    asyncio.run(main())
