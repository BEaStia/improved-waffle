"""
Модели данных для сервиса категоризации фидбека.
Использует Pydantic для валидации и сериализации.
"""
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from enum import Enum


class ImportanceLevel(str, Enum):
    """Уровень важности проблемы."""
    CRITICAL = "critical"
    IMPORTANT = "important"
    NICE_TO_HAVE = "nice-to-have"


class EmotionType(str, Enum):
    """Типы эмоций."""
    SATISFACTION = "satisfaction"
    FRUSTRATION = "frustration"
    DISSATISFACTION = "dissatisfaction"
    NEUTRAL = "neutral"
    DISAPPOINTMENT = "disappointment"
    ANGER = "anger"
    CONFUSION = "confusion"
    GRATITUDE = "gratitude"
    JOY = "joy"


class CategoryHierarchy(BaseModel):
    """Иерархия категории: Domain > Process > Outcome."""
    level1_domain: str = Field(..., description="Бизнес-домен (конкретный, не мета-категория)")
    level2_process: str = Field(..., description="Процесс или функция внутри домена")
    level3_outcome: str = Field(..., description="Паттерн исхода или типа проблемы")
    
    def to_string(self) -> str:
        """Преобразует в строковый формат 'L1 > L2 > L3'."""
        return f"{self.level1_domain} > {self.level2_process} > {self.level3_outcome}"
    
    @classmethod
    def from_string(cls, category_str: str) -> "CategoryHierarchy":
        """Создает из строки формата 'L1 > L2 > L3'."""
        parts = [p.strip() for p in category_str.split(" > ")]
        if len(parts) != 3:
            raise ValueError(f"Category must have exactly 3 levels, got: {category_str}")
        return cls(
            level1_domain=parts[0],
            level2_process=parts[1],
            level3_outcome=parts[2]
        )


class TopicHierarchy(BaseModel):
    """Иерархия темы: Domain > Aspect > Theme."""
    level1_domain: str = Field(..., description="Широкая тематическая область")
    level2_aspect: str = Field(..., description="Конкретный аспект внутри домена")
    level3_theme: str = Field(..., description="Конкретная тематическая тема")
    
    def to_string(self) -> str:
        """Преобразует в строковый формат 'L1 > L2 > L3'."""
        return f"{self.level1_domain} > {self.level2_aspect} > {self.level3_theme}"


class CompanyContext(BaseModel):
    """Контекст компании для улучшения категоризации."""
    company_name: Optional[str] = Field(None, description="Название компании")
    industry: Optional[str] = Field(None, description="Отрасль (например, 'кинопрокат', 'стриминг')")
    business_model: Optional[str] = Field(None, description="Бизнес-модель (B2C, B2B, подписка, разовые покупки)")
    target_audience: Optional[str] = Field(None, description="Целевая аудитория")
    key_products: Optional[List[str]] = Field(None, description="Ключевые продукты/услуги")
    custom_domains: Optional[List[str]] = Field(None, description="Специфичные домены компании")
    additional_info: Optional[Dict[str, Any]] = Field(None, description="Дополнительная информация")


class FeedbackInput(BaseModel):
    """Входные данные для категоризации."""
    text: str = Field(..., description="Текст фидбека в формате JTBD")
    company_context: Optional[CompanyContext] = Field(None, description="Контекст компании")
    metadata: Optional[Dict[str, Any]] = Field(None, description="Дополнительные метаданные")
    existing_categories: Optional[Dict[str, Dict[str, List[str]]]] = Field(
        None, 
        description="Текущая структура категорий в формате {L1: {L2: [L3, ...]}}"
    )
    existing_topics: Optional[Dict[str, Dict[str, List[str]]]] = Field(
        None,
        description="Текущая структура тем в формате {L1: {L2: [L3, ...]}}"
    )
    category_hint: Optional[str] = Field(None, description="Подсказка категории из внешних источников")
    customer_language: Optional[str] = Field("ru", description="Язык фидбека")


class CategorizationResult(BaseModel):
    """Результат категоризации."""
    category: CategoryHierarchy = Field(..., description="Категория с 3 уровнями")
    topic: Optional[TopicHierarchy] = Field(None, description="Тема с 3 уровнями (если предоставлена иерархия тем)")
    primary_emotion: str = Field(..., description="Основная эмоция пользователя")
    importance: ImportanceLevel = Field(..., description="Уровень важности")
    problem: str = Field(..., description="Краткая формулировка проблемы на языке клиента")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Уверенность модели (0.0-1.0)")
    
    def to_dict(self) -> Dict[str, Any]:
        """Преобразует в словарь для JSON."""
        return {
            "category": self.category.to_string(),
            "topic": self.topic.to_string() if self.topic else "",
            "primary_emotion": self.primary_emotion,
            "importance": self.importance.value,
            "problem": self.problem,
            "confidence": self.confidence
        }


class BatchCategorizationRequest(BaseModel):
    """Запрос на пакетную категоризацию."""
    feedbacks: List[FeedbackInput] = Field(..., description="Список фидбеков для обработки")
    include_ml_recommendations: bool = Field(False, description="Включить ML-рекомендации")


class BatchCategorizationResponse(BaseModel):
    """Ответ на пакетную категоризацию."""
    results: List[CategorizationResult] = Field(..., description="Результаты категоризации")
    total_processed: int = Field(..., description="Общее количество обработанных")
    processing_time_ms: Optional[float] = Field(None, description="Время обработки в мс")


class HierarchyAnalysis(BaseModel):
    """Анализ структуры иерархии категорий."""
    total_l1_domains: int = Field(..., description="Количество доменов уровня 1")
    total_l2_processes: int = Field(..., description="Количество процессов уровня 2")
    total_l3_outcomes: int = Field(..., description="Количество исходов уровня 3")
    l1_distribution: Dict[str, int] = Field(..., description="Распределение по L1 доменам")
    diversity_score: float = Field(..., ge=0.0, le=1.0, description="Оценка разнообразия иерархии")
    recommendations: List[str] = Field(..., description="Рекомендации по улучшению иерархии")
