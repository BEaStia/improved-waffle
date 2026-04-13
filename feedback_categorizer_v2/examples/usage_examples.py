"""
Примеры использования сервиса категоризации фидбека.
Демонстрирует работу с вашими примерами фидбеков о фильмах.
"""
import json
from src.models import CompanyContext, FeedbackInput
from src.service import FeedbackCategorizationService


# Примеры фидбеков из вашего списка
FEEDBACK_EXAMPLES = [
    "User оценивает фильм как недостаточно интересный потому что персонажи плоские и сюжет заезженный, визуальная подача и атмосфера не оправдали ожиданий в контексте заявленной семейной комедии с элементами фэнтези.",
    "User на середине фильма хочет уйти в соцсети, потому что не хочет видеть деградацию персонажей и потому что фильм вызывает раздражение и желание избежать просмотра.",
    "User выражает резкое негативное восприятие фильма потому что сцены с ребёнком показывают бесконтрольное поведение без границ, родители выглядят беспомощно и не влияют на ситуацию, а сцены полиции кажутся нелепыми и нереалистичными, вызывая внутренний протест.",
    "Пользователь считает, что актёрский состав не раскрыл персонажей, потому что, несмотря на привлекательный состав, им не удалось придать объем персонажам.",
    "User смотрит данный фильм, потому что ожидал оригинальный сюжет и эмоциональную вовлеченность, но картина оказалась проходняком: сюжет шаблонный до нельзя — добрый врач, злодей, животные помогают; персонажи плоские, ни одного живого человека, поэтому он считает, что зря потратил время.",
    "User оценивает фильм плохо потому что сюжет банален и повторяет клишированную схему «спасти мир» с кучей животных ради галочки, актёры стараются, но материал плоский.",
    "User идет в кино на фильм вместе с женой, потому что хочет получить развлечение и эмоциональный отклик, но сюжет оказывается банальным и предсказуемым, персонажи плоские, ни один не вызывает эмоций, что приводит к разочарованию.",
    "Пользователь смотрит новый фильм 2026 года и испытывает полный провал, потому что сюжет банален до зубного скрежета, повороты угадываешь за 10 минут, что вызывает сильное разочарование и желание прекратить просмотр.",
    "User отмечает переборщение в образах отрицательных персонажей потому что в ситуационных эпизодах это демонстрируется - оно вполне оправдано, при этом подчеркивает высокое качество актерской игры и блестящую работу исполнителей.",
    "User считает что фильм мог бы быть доброй историей, но плохая реализация, медленный темп, плоские персонажи и отсутствие вовлечённости делают просмотр утомительным, поэтому стоит выбрать другое.",
]


def example_basic_usage():
    """Базовый пример использования сервиса."""
    print("=" * 60)
    print("ПРИМЕР 1: Базовая категоризация одного фидбека")
    print("=" * 60)
    
    # Инициализация сервиса
    service = FeedbackCategorizationService(
        openai_api_key=None,  # Берётся из OPENAI_API_KEY env
        llm_model="gpt-4o-mini",
        ml_enabled=True
    )
    
    # Контекст компании (киностудия/стриминг)
    company_context = CompanyContext(
        company_name="КиноСтрим",
        industry="кинопрокат и стриминг",
        business_model="B2C подписка",
        target_audience="семьи с детьми, молодёжь 16-35",
        key_products=["фильмы", "сериалы", "детский контент"],
        custom_domains=["Контент", "Платформа", "Подписка"]
    )
    
    # Категоризируем первый фидбек
    feedback_text = FEEDBACK_EXAMPLES[0]
    
    result = service.categorize(
        text=feedback_text,
        company_context=company_context,
        customer_language="ru"
    )
    
    print(f"\nФидбек: {feedback_text[:100]}...\n")
    print(f"Категория: {result.category.to_string()}")
    print(f"Эмоция: {result.primary_emotion}")
    print(f"Важность: {result.importance.value}")
    print(f"Проблема: {result.problem}")
    print(f"Уверенность: {result.confidence}")
    
    return result


def example_batch_processing():
    """Пример пакетной обработки нескольких фидбеков."""
    print("\n" + "=" * 60)
    print("ПРИМЕР 2: Пакетная обработка фидбеков")
    print("=" * 60)
    
    service = FeedbackCategorizationService(
        openai_api_key=None,
        ml_enabled=True
    )
    
    company_context = CompanyContext(
        industry="кинопрокат",
        business_model="B2C"
    )
    
    # Создаём список фидбеков
    feedbacks = [
        FeedbackInput(text=text, customer_language="ru")
        for text in FEEDBACK_EXAMPLES[:5]
    ]
    
    # Пакетная обработка
    response = service.categorize_batch(
        feedbacks=feedbacks,
        company_context=company_context,
        use_ml_recommendation=True
    )
    
    print(f"\nОбработано: {response.total_processed} фидбеков")
    print(f"Время обработки: {response.processing_time_ms:.2f} мс\n")
    
    # Показываем распределение по категориям
    category_counts = {}
    for result in response.results:
        cat_str = result.category.to_string()
        category_counts[cat_str] = category_counts.get(cat_str, 0) + 1
    
    print("Распределение по категориям:")
    for cat, count in sorted(category_counts.items(), key=lambda x: -x[1]):
        print(f"  {count}x: {cat}")
    
    return response


def example_with_existing_categories():
    """Пример с использованием существующей структуры категорий."""
    print("\n" + "=" * 60)
    print("ПРИМЕР 3: Использование существующих категорий")
    print("=" * 60)
    
    service = FeedbackCategorizationService(
        openai_api_key=None,
        ml_enabled=True
    )
    
    # Загружаем существующую структуру категорий
    existing_categories = {
        "Контент": {
            "Сюжет": ["Шаблонный сюжет", "Предсказуемый финал", "Отсутствие оригинальности"],
            "Персонажи": ["Плоские персонажи", "Непроработанные характеры"],
            "Визуал": ["Слабая визуальная подача", "Проблемы с графикой"]
        },
        "Актёрская игра": {
            "Основной состав": ["Неубедительная игра", "Хорошая игра"],
            "Второстепенные роли": ["Эпизодические проблемы"]
        }
    }
    
    service.load_existing_categories(existing_categories)
    
    # Категоризируем фидбек с учётом существующей структуры
    result = service.categorize(
        text=FEEDBACK_EXAMPLES[3],
        customer_language="ru",
        use_ml_recommendation=True
    )
    
    print(f"\nФидбек: {FEEDBACK_EXAMPLES[3][:100]}...\n")
    print(f"Категория: {result.category.to_string()}")
    print(f"Использована существующая структура: Да")
    
    # Показываем обновлённую структуру
    print("\nОбновлённая структура категорий:")
    for l1, l2_dict in service.current_categories.items():
        print(f"  {l1}:")
        for l2, l3_list in l2_dict.items():
            print(f"    {l2}: {l3_list}")
    
    return result


def example_hierarchy_analysis():
    """Пример анализа иерархии категорий."""
    print("\n" + "=" * 60)
    print("ПРИМЕР 4: Анализ иерархии категорий")
    print("=" * 60)
    
    service = FeedbackCategorizationService(
        openai_api_key=None,
        ml_enabled=True
    )
    
    # Обрабатываем несколько фидбеков
    for text in FEEDBACK_EXAMPLES[:8]:
        service.categorize(text=text, customer_language="ru")
    
    # Анализируем иерархию
    analysis = service.analyze_hierarchy()
    
    print(f"\nВсего L1 доменов: {analysis.total_l1_domains}")
    print(f"Всего L2 процессов: {analysis.total_l2_processes}")
    print(f"Всего L3 исходов: {analysis.total_l3_outcomes}")
    print(f"\nРаспределение по L1:")
    for l1, count in analysis.l1_distribution.items():
        print(f"  {l1}: {count}")
    print(f"\nОценка разнообразия: {analysis.diversity_score}")
    print(f"\nРекомендации:")
    for rec in analysis.recommendations:
        print(f"  • {rec}")
    
    return analysis


def example_statistics_and_export():
    """Пример получения статистики и экспорта результатов."""
    print("\n" + "=" * 60)
    print("ПРИМЕР 5: Статистика и экспорт")
    print("=" * 60)
    
    service = FeedbackCategorizationService(
        openai_api_key=None,
        ml_enabled=True
    )
    
    # Обрабатываем все примеры
    for text in FEEDBACK_EXAMPLES:
        service.categorize(text=text, customer_language="ru")
    
    # Получаем статистику
    stats = service.get_statistics()
    
    print("\nОбщая статистика:")
    print(f"  Всего обработано: {stats['total_processed']}")
    print(f"  Уникальных категорий: {stats['unique_categories']}")
    
    if 'ml_statistics' in stats:
        ml_stats = stats['ml_statistics']
        print(f"\nML статистика:")
        print(f"  Образцов для обучения: {ml_stats.get('total_samples', 0)}")
        print(f"  Уникальных L1 доменов: {ml_stats.get('unique_l1_domains', 0)}")
    
    # Экспортируем результаты
    service.export_results("data/exported_results.json", format="json")
    service.export_results("data/exported_results.csv", format="csv")
    
    print("\nРезультаты экспортированы в:")
    print("  • data/exported_results.json")
    print("  • data/exported_results.csv")
    
    return stats


def main():
    """Запускает все примеры."""
    print("\n" + "🎬" * 30)
    print("СЕРВИС КАТЕГОРИЗАЦИИ ФИДБЕКА - ПРИМЕРЫ ИСПОЛЬЗОВАНИЯ")
    print("🎬" * 30 + "\n")
    
    # Проверка наличия API ключа
    import os
    if not os.getenv("OPENAI_API_KEY"):
        print("⚠️  ВНИМАНИЕ: OPENAI_API_KEY не установлен!")
        print("   Установите переменную окружения перед запуском:")
        print("   export OPENAI_API_KEY='your-api-key'\n")
        print("   Примеры будут показаны, но реальные запросы к LLM не пройдут.\n")
    
    try:
        # Запускаем примеры
        example_basic_usage()
        example_batch_processing()
        example_with_existing_categories()
        example_hierarchy_analysis()
        example_statistics_and_export()
        
        print("\n" + "✅" * 30)
        print("ВСЕ ПРИМЕРЫ УСПЕШНО ВЫПОЛНЕНЫ!")
        print("✅" * 30 + "\n")
        
    except Exception as e:
        print(f"\n❌ Ошибка при выполнении примеров: {e}")
        print("\nУбедитесь, что OPENAI_API_KEY установлен корректно.")


if __name__ == "__main__":
    main()
