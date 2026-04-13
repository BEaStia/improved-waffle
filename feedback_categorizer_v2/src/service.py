"""
Главный сервис категоризации фидбека.
Объединяет LLM-категоризатор и ML-рекомендатель в единый интерфейс.
"""
import time
from typing import List, Dict, Optional, Any
from collections import defaultdict

from .models import (
    FeedbackInput,
    CategorizationResult,
    CategoryHierarchy,
    CompanyContext,
    HierarchyAnalysis,
    BatchCategorizationRequest,
    BatchCategorizationResponse,
)
from .categorizer import LLMCategorizer
from .ml_recommender import MLRecommender


class FeedbackCategorizationService:
    """
    Основной сервис для категоризации пользовательского фидбека.
    
    Комбинирует LLM для точной категоризации и ML для рекомендаций
    на основе исторических данных. Поддерживает контекст компании,
    существующие категории и пакетную обработку.
    """
    
    def __init__(
        self,
        openai_api_key: Optional[str] = None,
        llm_model: str = "gpt-4o-mini",
        ml_enabled: bool = True,
        ml_confidence_threshold: float = 0.75
    ):
        """
        Инициализация сервиса.
        
        Args:
            openai_api_key: API ключ OpenAI (если None, берётся из env)
            llm_model: Модель LLM для использования
            ml_enabled: Включить ли ML-рекомендации
            ml_confidence_threshold: Порог уверенности для ML-рекомендаций
        """
        self.llm_categorizer = LLMCategorizer(api_key=openai_api_key, model=llm_model)
        self.ml_enabled = ml_enabled
        self.ml_confidence_threshold = ml_confidence_threshold
        
        if ml_enabled:
            self.ml_recommender = MLRecommender()
        else:
            self.ml_recommender = None
        
        # Хранилище обработанных фидбеков для обучения ML
        self.processed_feedbacks: List[str] = []
        self.processed_categories: List[CategoryHierarchy] = []
        
        # Текущая структура категорий (обновляется после каждой обработки)
        self.current_categories: Dict[str, Dict[str, List[str]]] = {}
    
    def _update_category_structure(self, category: CategoryHierarchy) -> None:
        """
        Обновляет структуру категорий после обработки нового фидбека.
        
        Args:
            category: Новая категория
        """
        l1 = category.level1_domain
        l2 = category.level2_process
        l3 = category.level3_outcome
        
        if l1 not in self.current_categories:
            self.current_categories[l1] = {}
        
        if l2 not in self.current_categories[l1]:
            self.current_categories[l1][l2] = []
        
        if l3 not in self.current_categories[l1][l2]:
            self.current_categories[l1][l2].append(l3)
    
    def _get_ml_suggestion(
        self,
        feedback: FeedbackInput
    ) -> Optional[CategoryHierarchy]:
        """
        Получает ML-рекомендацию для фидбека.
        
        Args:
            feedback: Входной фидбек
            
        Returns:
            Рекомендуемая категория или None
        """
        if not self.ml_enabled or self.ml_recommender is None:
            return None
        
        return self.ml_recommender.get_suggested_category(
            feedback,
            confidence_threshold=self.ml_confidence_threshold
        )
    
    def categorize(
        self,
        text: str,
        company_context: Optional[CompanyContext] = None,
        metadata: Optional[Dict[str, Any]] = None,
        category_hint: Optional[str] = None,
        customer_language: str = "ru",
        use_ml_recommendation: bool = True
    ) -> CategorizationResult:
        """
        Категоризирует один фидбек.
        
        Args:
            text: Текст фидбека в формате JTBD
            company_context: Контекст компании
            metadata: Дополнительные метаданные
            category_hint: Подсказка категории из внешних источников
            customer_language: Язык фидбека
            use_ml_recommendation: Использовать ли ML-рекомендации
            
        Returns:
            Результат категоризации
        """
        # Создаём входной объект
        feedback = FeedbackInput(
            text=text,
            company_context=company_context,
            metadata=metadata,
            existing_categories=self.current_categories.copy() if self.current_categories else None,
            category_hint=category_hint,
            customer_language=customer_language
        )
        
        # Пытаемся получить ML-рекомендацию
        ml_suggestion = None
        if use_ml_recommendation and self.ml_enabled:
            ml_suggestion = self._get_ml_suggestion(feedback)
            
            # Если ML уверен в рекомендации, добавляем её как подсказку
            if ml_suggestion and feedback.category_hint is None:
                feedback.category_hint = ml_suggestion.to_string()
        
        # Вызываем LLM для категоризации
        result = self.llm_categorizer.categorize(feedback, company_context)
        
        # Сохраняем результат для обучения ML
        self.processed_feedbacks.append(text)
        self.processed_categories.append(result.category)
        self._update_category_structure(result.category)
        
        # Обновляем ML-модель если включена
        if self.ml_enabled and self.ml_recommender:
            self.ml_recommender.add_feedback(text, result.category)
        
        return result
    
    def categorize_batch(
        self,
        feedbacks: List[FeedbackInput],
        company_context: Optional[CompanyContext] = None,
        use_ml_recommendation: bool = True
    ) -> BatchCategorizationResponse:
        """
        Категоризирует пакет фидбеков.
        
        Args:
            feedbacks: Список фидбеков для обработки
            company_context: Контекст компании (общий для всех)
            use_ml_recommendation: Использовать ли ML-рекомендации
            
        Returns:
            Ответ с результатами пакетной обработки
        """
        start_time = time.time()
        results = []
        
        for feedback in feedbacks:
            # Добавляем контекст компании если не указан
            if feedback.company_context is None and company_context:
                feedback.company_context = company_context
            
            # Добавляем текущую структуру категорий
            if self.current_categories:
                feedback.existing_categories = self.current_categories.copy()
            
            result = self.categorize(
                text=feedback.text,
                company_context=feedback.company_context,
                metadata=feedback.metadata,
                category_hint=feedback.category_hint,
                customer_language=feedback.customer_language,
                use_ml_recommendation=use_ml_recommendation
            )
            results.append(result)
        
        processing_time = (time.time() - start_time) * 1000  # в мс
        
        return BatchCategorizationResponse(
            results=results,
            total_processed=len(results),
            processing_time_ms=processing_time
        )
    
    def analyze_hierarchy(self) -> HierarchyAnalysis:
        """
        Анализирует текущую структуру категорий.
        
        Returns:
            Анализ иерархии
        """
        if not self.current_categories:
            return HierarchyAnalysis(
                total_l1_domains=0,
                total_l2_processes=0,
                total_l3_outcomes=0,
                l1_distribution={},
                diversity_score=0.0,
                recommendations=["Нет данных для анализа. Обработайте хотя бы несколько фидбеков."]
            )
        
        # Считаем количества
        l1_counts = {}
        total_l2 = 0
        total_l3 = 0
        
        for l1, l2_dict in self.current_categories.items():
            l1_count = sum(len(l3_list) for l3_list in l2_dict.values())
            l1_counts[l1] = l1_count
            total_l2 += len(l2_dict)
            total_l3 += l1_count
        
        # Вычисляем score разнообразия (на основе энтропии распределения L1)
        total_feedbacks = sum(l1_counts.values())
        if total_feedbacks > 0:
            entropy = 0.0
            for count in l1_counts.values():
                p = count / total_feedbacks
                if p > 0:
                    entropy -= p * (p if p == 1 else (p * (1.0 / (1.0 - p + 0.001)) if p < 1 else 0))
            
            # Нормализуем entropy к [0, 1]
            max_entropy = len(l1_counts) - 1 if len(l1_counts) > 1 else 1
            diversity_score = min(1.0, entropy / max_entropy) if max_entropy > 0 else 0.0
        else:
            diversity_score = 0.0
        
        # Генерируем рекомендации
        recommendations = []
        
        if len(l1_counts) < 3:
            recommendations.append(
                "Мало L1 доменов (< 3). Рассмотрите возможность создания более специфичных доменов."
            )
        
        if len(l1_counts) > 15:
            recommendations.append(
                "Много L1 доменов (> 15). Рассмотрите консолидацию похожих доменов."
            )
        
        # Проверяем доминирующие домены
        if l1_counts:
            max_count = max(l1_counts.values())
            dominant_l1 = [l1 for l1, count in l1_counts.items() if count == max_count]
            if max_count > total_feedbacks * 0.5:
                recommendations.append(
                    f"Домен '{dominant_l1[0]}' доминирует ({max_count}/{total_feedbacks}). "
                    "Рассмотрите разделение на более специфичные поддомены."
                )
        
        # Проверяем глубину иерархии
        for l1, l2_dict in self.current_categories.items():
            if len(l2_dict) == 1:
                recommendations.append(
                    f"Домен '{l1}' имеет только 1 процесс. Рассмотрите расширение или объединение."
                )
        
        if not recommendations:
            recommendations.append("Структура категорий выглядит сбалансированной.")
        
        return HierarchyAnalysis(
            total_l1_domains=len(l1_counts),
            total_l2_processes=total_l2,
            total_l3_outcomes=total_l3,
            l1_distribution=l1_counts,
            diversity_score=round(diversity_score, 3),
            recommendations=recommendations
        )
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Возвращает общую статистику сервиса.
        
        Returns:
            Словарь со статистикой
        """
        stats = {
            "total_processed": len(self.processed_feedbacks),
            "unique_categories": len(set(cat.to_string() for cat in self.processed_categories)),
            "hierarchy_analysis": self.analyze_hierarchy().model_dump()
        }
        
        if self.ml_enabled and self.ml_recommender:
            stats["ml_statistics"] = self.ml_recommender.get_category_statistics()
        
        return stats
    
    def export_results(self, filepath: str, format: str = "json") -> None:
        """
        Экспортирует результаты обработки в файл.
        
        Args:
            filepath: Путь к файлу
            format: Формат экспорта ('json', 'csv')
        """
        import json
        import csv
        
        if not self.processed_feedbacks:
            raise ValueError("Нет обработанных фидбеков для экспорта")
        
        if format == "json":
            data = {
                "feedbacks": self.processed_feedbacks,
                "categories": [cat.to_string() for cat in self.processed_categories]
            }
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        
        elif format == "csv":
            with open(filepath, 'w', encoding='utf-8', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(["feedback_text", "category"])
                for text, cat in zip(self.processed_feedbacks, self.processed_categories):
                    writer.writerow([text, cat.to_string()])
        
        else:
            raise ValueError(f"Unsupported format: {format}")
    
    def load_existing_categories(
        self,
        categories: Dict[str, Dict[str, List[str]]]
    ) -> None:
        """
        Загружает существующую структуру категорий.
        
        Args:
            categories: Структура категорий в формате {L1: {L2: [L3, ...]}}
        """
        self.current_categories = categories
        
        # Также создаём фиктивные записи для ML
        for l1, l2_dict in categories.items():
            for l2, l3_list in l2_dict.items():
                for l3 in l3_list:
                    # Создаём плейсхолдер для обучения
                    cat = CategoryHierarchy(
                        level1_domain=l1,
                        level2_process=l2,
                        level3_outcome=l3
                    )
                    # Не добавляем текст, просто структуру
                    if self.ml_enabled and self.ml_recommender:
                        self.ml_recommender.training_categories.append(cat)
