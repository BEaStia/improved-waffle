"""
Example usage of the feedback categorization service.
"""
import asyncio
import json
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models import FeedbackRequest, CompanyContext, BatchFeedbackRequest
from src.service import service


# Example company context for a movie streaming service
MOVIE_COMPANY_CONTEXT = CompanyContext(
    company_name="КиноПоиск",
    industry="Entertainment / Streaming",
    product_type="Movie Streaming Platform",
    target_audience="Russian-speaking audience, families, movie enthusiasts",
    business_model="B2C Subscription + Ads",
    additional_metadata={
        "content_types": ["movies", "series", "documentaries"],
        "regions": ["Russia", "CIS"]
    }
)


# Sample feedbacks from your examples
SAMPLE_FEEDBACKS = [
    "User оценивает фильм как недостаточно интересный потому что персонажи плоские и сюжет заезженный, визуальная подача и атмосфера не оправдали ожиданий в контексте заявленной семейной комедии с элементами фэнтези.",
    "User на середине фильма хочет уйти в соцсети, потому что не хочет видеть деградацию персонажей и потому что фильм вызывает раздражение и желание избежать просмотра.",
    "User выражает резкое негативное восприятие фильма потому что сцены с ребёнком показывают бесконтрольное поведение без границ, родители выглядят беспомощно и не влияют на ситуацию, а сцены полиции кажутся нелепыми и нереалистичными, вызывая внутренний протест.",
    "Пользователь считает, что актёрский состав не раскрыл персонажей, потому что, несмотря на привлекательный состав, им не удалось придать объем персонажам.",
    "User смотрит данный фильм, потому что ожидал оригинальный сюжет и эмоциональную вовлеченность, но картина оказалась проходняком: сюжет шаблонный до нельзя — добрый врач, злодей, животные помогают; персонажи плоские, ни одного живого человека, поэтому он считает, что зря потратил время."
]


# Example categories hierarchy for a movie streaming service
CATEGORIES_HIERARCHY = {
    "Контент": {
        "Качество фильмов": [
            "Плоский сюжет",
            "Слабые персонажи",
            "Предсказуемый сценарий",
            "Низкое качество съёмки"
        ],
        "Жанровое соответствие": [
            "Несоответствие жанру",
            "Неоправданные ожидания",
            "Разочарование в жанре"
        ],
        "Актёрская игра": [
            "Слабая игра актёров",
            "Неубедительные персонажи",
            "Плохой кастинг"
        ]
    },
    "Платформа": {
        "Воспроизведение": [
            "Проблемы с потоком",
            "Буферизация",
            "Ошибки плеера"
        ],
        "Интерфейс": [
            "Неудобная навигация",
            "Проблемы поиска",
            "Сложная категоризация"
        ]
    },
    "Подписка": {
        "Оплата": [
            "Проблемы с оплатой",
            "Неверные списания",
            "Возврат средств"
        ],
        "Тарифы": [
            "Высокая цена",
            "Недостаточно контента",
            "Ограничения тарифа"
        ]
    }
}


async def example_single_categorization():
    """Example: Categorize a single feedback."""
    print("=" * 60)
    print("EXAMPLE 1: Single Feedback Categorization")
    print("=" * 60)
    
    request = FeedbackRequest(
        customer_id="550e8400-e29b-41d4-a716-446655440000",
        dataset_id=1,
        feedback_text=SAMPLE_FEEDBACKS[0],
        company_context=MOVIE_COMPANY_CONTEXT,
        categories_hierarchy=CATEGORIES_HIERARCHY,
        customer_language="ru",
        use_ml_recommendation=True
    )
    
    print(f"\nFeedback: {request.feedback_text[:100]}...")
    print("\nCalling service...")
    
    # Note: This will fail without valid LLM credentials
    # For demo purposes, we'll show the structure
    try:
        result = await service.categorize(request)
        print("\nResult:")
        print(f"  Category: {result.result.category}")
        print(f"  Topic: {result.result.topic}")
        print(f"  Emotion: {result.result.primary_emotion}")
        print(f"  Importance: {result.result.importance}")
        print(f"  Problem: {result.result.problem}")
        print(f"  Confidence: {result.result.confidence}")
        print(f"  Processing time: {result.processing_time_ms:.2f}ms")
        
        if result.ml_recommendation:
            print(f"\nML Recommendation: {result.ml_recommendation.category}")
    except Exception as e:
        print(f"\nNote: LLM call failed (expected without credentials): {e}")
        print("The request structure is correct - add your API key to .env to run.")


async def example_batch_categorization():
    """Example: Batch categorize multiple feedbacks."""
    print("\n" + "=" * 60)
    print("EXAMPLE 2: Batch Categorization")
    print("=" * 60)
    
    request = BatchFeedbackRequest(
        customer_id="550e8400-e29b-41d4-a716-446655440000",
        dataset_id=1,
        feedbacks=SAMPLE_FEEDBACKS,
        company_context=MOVIE_COMPANY_CONTEXT,
        categories_hierarchy=CATEGORIES_HIERARCHY,
        customer_language="ru",
        use_ml_recommendation=True
    )
    
    print(f"\nProcessing {len(request.feedbacks)} feedbacks...")
    
    try:
        result = await service.categorize_batch(request)
        print(f"\nResults:")
        print(f"  Success: {result.success_count}")
        print(f"  Errors: {result.error_count}")
        print(f"  Total time: {result.total_processing_time_ms:.2f}ms")
        
        for i, res in enumerate(result.results[:3]):  # Show first 3
            print(f"\n  Feedback {i+1}:")
            print(f"    Category: {res.category}")
            print(f"    Emotion: {res.primary_emotion}")
            print(f"    Importance: {res.importance}")
    except Exception as e:
        print(f"\nNote: LLM call failed (expected without credentials): {e}")


def example_hierarchy_analysis():
    """Example: Analyze category hierarchy quality."""
    print("\n" + "=" * 60)
    print("EXAMPLE 3: Hierarchy Analysis")
    print("=" * 60)
    
    result = service.analyze_hierarchy(
        customer_id="550e8400-e29b-41d4-a716-446655440000",
        dataset_id=1,
        categories_hierarchy=CATEGORIES_HIERARCHY
    )
    
    print(f"\nHierarchy Statistics:")
    print(f"  L1 Categories: {result.total_l1_categories}")
    print(f"  L2 Processes: {result.total_l2_processes}")
    print(f"  L3 Patterns: {result.total_l3_patterns}")
    print(f"  Diversity Score: {result.l1_diversity_score:.2f}")
    
    if result.issues:
        print(f"\nIssues Found:")
        for issue in result.issues:
            print(f"  ⚠️  {issue}")
    
    if result.recommendations:
        print(f"\nRecommendations:")
        for rec in result.recommendations:
            print(f"  💡 {rec}")


def example_with_bad_hierarchy():
    """Example: Analyze a bad hierarchy with forbidden categories."""
    print("\n" + "=" * 60)
    print("EXAMPLE 4: Bad Hierarchy Detection")
    print("=" * 60)
    
    bad_hierarchy = {
        "Клиентский опыт": {  # Forbidden L1!
            "Общее": [  # Forbidden L2!
                "Прочее",  # Forbidden L3!
                "Другое"
            ]
        },
        "Общие вопросы": {  # Also forbidden
            "Разное": [
                "Неклассифицированное"
            ]
        }
    }
    
    result = service.analyze_hierarchy(
        customer_id="550e8400-e29b-41d4-a716-446655440000",
        dataset_id=1,
        categories_hierarchy=bad_hierarchy
    )
    
    print(f"\nIssues Found in Bad Hierarchy:")
    for issue in result.issues:
        print(f"  ❌ {issue}")
    
    print(f"\nRecommendations:")
    for rec in result.recommendations:
        print(f"  💡 {rec}")


async def main():
    """Run all examples."""
    print("\n🎬 Feedback Categorization Service - Examples\n")
    
    # Run synchronous examples
    example_hierarchy_analysis()
    example_with_bad_hierarchy()
    
    # Run async examples (will need API keys)
    await example_single_categorization()
    await example_batch_categorization()
    
    print("\n" + "=" * 60)
    print("Examples completed!")
    print("=" * 60)
    print("\nTo run with actual LLM calls:")
    print("1. Copy .env.example to .env")
    print("2. Add your API key (OPENAI_API_KEY, ANTHROPIC_API_KEY, or YC credentials)")
    print("3. Set LLM_PROVIDER=openai|anthropic|yandexgpt")
    print("4. Run: python examples/usage_examples.py")


if __name__ == "__main__":
    asyncio.run(main())
