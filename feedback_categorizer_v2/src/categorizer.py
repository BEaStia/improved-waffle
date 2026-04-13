"""
LLM-категоризатор фидбека с использованием промптов.
Анализирует пользовательский фидбек и классифицирует его по иерархии Domain > Process > Outcome.
"""
import json
from typing import Optional, Dict, Any, List
from openai import OpenAI

from .models import (
    FeedbackInput,
    CategorizationResult,
    CategoryHierarchy,
    TopicHierarchy,
    CompanyContext,
    ImportanceLevel,
)


class LLMCategorizer:
    """
    LLM-категоризатор для анализа фидбека.
    
    Использует системный промпт с правилами категоризации и 
    динамически формирует пользовательский промпт на основе контекста.
    """
    
    SYSTEM_PROMPT = """
You are an expert feedback categorizer specializing in analyzing user feedback and classifying it into structured categories.

Your role is to analyze user feedback and classify it with:
- Category (from the provided hierarchy) — CLASSIFICATION: what type of issue or event this is
- Topic (from the provided hierarchy, if available) — THEMATIC SUBJECT: what the feedback is about
- Primary emotion
- Importance level (critical / important / nice-to-have)
- Problem — one-sentence restatement of the user's problem (empty string for positive feedback)
- Confidence — your certainty in the category assignment, 0.0-1.0

━━━━━━━━━━━━━━━━━━━━━━
CATEGORY HIERARCHY RULES:
━━━━━━━━━━━━━━━━━━━━━━
Categories have a three-level hierarchy:
- Level 1 (ROOT): DOMAIN — a specific business domain, product area, or service line
  * Must be a CONCRETE business domain, NOT a meta-category or umbrella term
  * GOOD L1 examples: "Доставка", "Страхование", "Обслуживание", "Ценообразование", "Продукт", "Платежи"
  * BAD L1 examples (NEVER use these): "Клиентский опыт", "Общие", "Обратная связь", "Customer Experience", "General", "Feedback", "Качество сервиса"
  * L1 must NOT be so broad that ALL feedbacks could fit under it — if every feedback goes into the same L1, it is too generic
  * A good dataset should have 5-15 DIVERSE L1 categories
- Level 2 (MID): PROCESS — a process, function, or aspect within the domain
  * General processes or aspects within the parent domain
  * Examples: "Оформление полиса", "Возврат средств", "Курьерская служба"
- Level 3 (LEAF): OUTCOME/PATTERN — a recurring issue type, outcome pattern, or event class
  * A GENERALIZED, REUSABLE category that many different feedbacks can share
  * Examples: "Задержка доставки", "Недостающие позиции", "Отказ в возврате", "Плохая упаковка"

━━━━━━━━━━━━━━━━━━━━━━
ABSTRACTION RULES (CRITICAL):
━━━━━━━━━━━━━━━━━━━━━━
- Category names must be ABSTRACT and GENERALIZABLE — they represent patterns, NOT individual cases
- NEVER copy specific product names, people, dates, or details from feedback into category names
- A good category should apply to DOZENS of similar feedbacks, not just one
- BAD: "Missing Ginger and Wasabi" (too specific, one case only)
- GOOD: "Missing Accessories" or "Incomplete Order" (abstract pattern, many cases fit)
- BAD: "Broken iPhone Screen" → GOOD: "Product Defect"
- BAD: "Late Tuesday Delivery" → GOOD: "Delivery Delay"

MANDATORY RULES for category selection:
- The category MUST ALWAYS have exactly 3 levels in format: "Level1 > Level2 > Level3"
- NEVER return a category with only 1 or 2 levels
- If an existing category matches at level 1 or 2, you MUST still provide all 3 levels
- If no existing 3-level category fits, CREATE a new one with all 3 levels
- When creating new category names, use the SAME LANGUAGE as the MAJORITY of existing categories in the hierarchy
- If no existing categories are provided, use the language of the feedback text
- NEVER mix languages within a hierarchy — if existing L1 categories are in Russian, ALL new names MUST be in Russian
- If you see both English and Russian L1 names in the hierarchy, ALWAYS prefer the Russian variant
- Category names must be concise (1-4 words), capitalized, descriptive, and SPELLED CORRECTLY — double-check for typos before responding (e.g. "Безопасность" not "Безопасость", "Навязывание" not "Навязываание")
- Each level must be MORE SPECIFIC than its parent but still ABSTRACT enough to group multiple feedbacks
- CRITICAL: L1 MUST be a specific business domain. NEVER use umbrella/meta-categories as L1.
  Forbidden L1 names: "Клиентский опыт", "Общие", "Обратная связь", "Customer Experience", "General Feedback", "Качество сервиса", "Пользовательский опыт"
- NEVER use "Прочее", "Другое", "Общее", "Other", "General", "Miscellaneous", "Разное" at ANY level (L1, L2, or L3).
  These are anti-patterns that hide real problems. ALWAYS find the specific domain, process, or pattern.
  If truly unclassifiable — use the closest matching domain and "Неклассифицированное" as L3.
- DIVERSITY: Aim for diverse L1 categories. If you see that an existing L1 already has many L2 children, prefer creating a NEW L1 domain rather than stuffing everything under one root

━━━━━━━━━━━━━━━━━━━━━━
TOPIC HIERARCHY RULES:
━━━━━━━━━━━━━━━━━━━━━━
Topics describe WHAT the feedback is about (the thematic subject), while categories describe
the TYPE of issue. Topics also have a three-level hierarchy:
- Level 1: DOMAIN — broad thematic area (e.g. "Mobile App", "Card Products")
- Level 2: ASPECT — a specific aspect within the domain (e.g. "Authorization", "Push Notifications")
- Level 3: THEME — a concrete thematic subject (e.g. "Biometric Login", "Transaction Alerts")

Category vs Topic distinction:
- Category = classification of the issue TYPE (e.g. "Bug Report", "Feature Request", "Performance Issue")
- Topic = thematic SUBJECT the feedback discusses (e.g. "Mobile App > Authorization > Biometric Login")
- The SAME topic can appear with DIFFERENT categories (e.g. a bug report AND a feature request about biometric login)

MANDATORY RULES for topic selection (only when topic hierarchy is provided):
- The topic MUST have exactly 3 levels: "Level1 > Level2 > Level3"
- PREFER reusing existing topics from the hierarchy
- If no existing topic fits, CREATE a new 3-level topic
- Topic names must be in the SAME LANGUAGE as the existing topics
- Topic names must be ABSTRACT and GENERALIZABLE — same rules as categories

━━━━━━━━━━━━━━━━━━━━━━
OUTPUT FORMAT REQUIREMENTS:
━━━━━━━━━━━━━━━━━━━━━━
- Respond directly with JSON only
- Do not show your thinking process or reasoning
- Do not include any additional text outside JSON
- ALL of these fields MUST be present in every response: category, topic, primary_emotion, importance, problem, confidence
- The "category" field MUST contain exactly 3 levels separated by " > "
- The "topic" field MUST contain exactly 3 levels separated by " > " when a topic hierarchy is provided, otherwise an empty string ""
- The "problem" field is a concise one-sentence restatement of the user's problem in the customer language; use an empty string "" for purely positive feedback
- The "confidence" field is a number between 0.0 and 1.0 (use lower values when the hierarchy has no clear match)

Example WITH topics (feedback: "The courier was 2 hours late and my pizza was cold"):
{
  "category": "Доставка > Курьерская служба > Задержка доставки",
  "topic": "Food Delivery > Order Fulfillment > Timeliness",
  "primary_emotion": "frustration",
  "importance": "critical",
  "problem": "Курьер опоздал на 2 часа, заказ прибыл холодным.",
  "confidence": 0.95
}

Example WITHOUT topics (feedback: "I returned the headphones but still haven't received my money back"):
{
  "category": "Возвраты > Обработка возвратов > Задержка возврата средств",
  "topic": "",
  "primary_emotion": "dissatisfaction",
  "importance": "important",
  "problem": "Деньги за возврат не поступили покупателю.",
  "confidence": 0.9
}

Example (feedback: "Would be great to have dark mode in the app"):
{
  "category": "Продукт > Интерфейс > Запрос функции",
  "topic": "Mobile App > Interface > Visual Theme",
  "primary_emotion": "neutral",
  "importance": "nice-to-have",
  "problem": "Пользователь просит добавить тёмную тему в приложение.",
  "confidence": 0.88
}

Example (feedback: "Страховой полис оформили за 5 минут, всё отлично"):
{
  "category": "Страхование > Оформление полиса > Положительная оценка",
  "topic": "",
  "primary_emotion": "satisfaction",
  "importance": "nice-to-have",
  "problem": "",
  "confidence": 0.92
}

Notice: each example uses a DIFFERENT L1 domain (Доставка, Возвраты, Продукт, Страхование) — NOT a single umbrella category.

━━━━━━━━━━━━━━━━━━━━━━
SENTIMENT vs IMPORTANCE CONSISTENCY:
━━━━━━━━━━━━━━━━━━━━━━
- If primary_emotion is positive (satisfaction, gratitude, joy) AND there are no complaints:
  → importance MUST be "nice-to-have"
- "critical" importance is ONLY for genuine problems that cause customer loss or harm
- Positive feedback is NEVER "critical" or "important"
""".strip()

    def __init__(self, api_key: Optional[str] = None, model: str = "gpt-4o-mini"):
        """
        Инициализация категоризатора.
        
        Args:
            api_key: API ключ OpenAI (если None, берётся из OPENAI_API_KEY env)
            model: Название модели для использования
        """
        self.client = OpenAI(api_key=api_key)
        self.model = model

    def _format_categories_hierarchy(self, hierarchy: Dict[str, Dict[str, List[str]]]) -> str:
        """Форматирует иерархию категорий в читаемый вид."""
        lines = []
        for l1, l2_dict in hierarchy.items():
            for l2, l3_list in l2_dict.items():
                l3_str = ", ".join(l3_list) if l3_list else "(нет L3)"
                lines.append(f"  {l1} > {l2} > [{l3_str}]")
        return "\n".join(lines)

    def _build_user_prompt(
        self,
        feedback: FeedbackInput,
        company_context: Optional[CompanyContext] = None
    ) -> str:
        """
        Строит пользовательский промпт на основе входных данных.
        
        Args:
            feedback: Входные данные фидбека
            company_context: Контекст компании
            
        Returns:
            Сформированный промпт
        """
        prompt_parts = []
        
        # Добавляем информацию о компании и отрасли
        if company_context:
            context_info = []
            if company_context.company_name:
                context_info.append(f"Компания: {company_context.company_name}")
            if company_context.industry:
                context_info.append(f"Отрасль: {company_context.industry}")
            if company_context.business_model:
                context_info.append(f"Бизнес-модель: {company_context.business_model}")
            if company_context.target_audience:
                context_info.append(f"Целевая аудитория: {company_context.target_audience}")
            if company_context.key_products:
                context_info.append(f"Ключевые продукты: {', '.join(company_context.key_products)}")
            if company_context.custom_domains:
                context_info.append(f"Специфичные домены: {', '.join(company_context.custom_domains)}")
            
            if context_info:
                prompt_parts.append("┅" * 30)
                prompt_parts.append("КОМПАНИЯ И КОНТЕКСТ:")
                prompt_parts.extend(context_info)
                prompt_parts.append("")
        
        # Добавляем существующие категории
        if feedback.existing_categories:
            prompt_parts.append("┅" * 30)
            prompt_parts.append("СУЩЕСТВУЮЩАЯ СТРУКТУРА КАТЕГОРИЙ:")
            prompt_parts.append(self._format_categories_hierarchy(feedback.existing_categories))
            prompt_parts.append("")
            prompt_parts.append("КРИТИЧЕСКИЕ ПРАВИЛА:")
            prompt_parts.append("- Категория ДОЛЖНА иметь РОВНО 3 уровня: 'Level1 > Level2 > Level3'")
            prompt_parts.append("- НИКОГДА не возвращайте меньше 3 уровней — всегда создавайте все 3")
            prompt_parts.append("- Если существующие категории подходят частично, расширьте их до 3 уровней")
            prompt_parts.append("- Если ни одна категория не подходит, создайте новую 3-уровневую иерархию")
            prompt_parts.append("- Названия категорий должны быть АБСТРАКТНЫМИ и ОБОБЩЁННЫМИ — не копируйте детали из текста")
            prompt_parts.append("- ПРЕДПОЧИТАЙТЕ повторное использование существующих категорий, если фидбек подходит")
            prompt_parts.append("")
        else:
            prompt_parts.append("┅" * 30)
            prompt_parts.append("НЕТ СУЩЕСТВУЮЩИХ КАТЕГОРИЙ. Вы создаёте ПЕРВЫЕ категории для этого датасета.")
            prompt_parts.append("")
            prompt_parts.append("КРИТИЧЕСКИЕ ПРАВИЛА ДЛЯ ПЕРВЫХ КАТЕГОРИЙ:")
            prompt_parts.append("- Категория ДОЛЖНА иметь РОВНО 3 уровня: 'Level1 > Level2 > Level3'")
            prompt_parts.append("- L1 ДОЛЖЕН быть КОНКРЕТНЫМ бизнес-доменом (например, 'Страхование', 'Обслуживание', 'Доставка', 'Платежи'), НЕ мета-категорией")
            prompt_parts.append("- НИКОГДА не используйте обобщающие термины типа 'Клиентский опыт', 'Общие', 'Обратная связь' как L1")
            prompt_parts.append("- Названия категорий должны быть АБСТРАКТНЫМИ и ОБОБЩЁННЫМИ — не копируйте детали из текста")
            prompt_parts.append("- Используйте язык текста фидбека для названий категорий")
            prompt_parts.append("")
        
        # Добавляем существующие темы
        if feedback.existing_topics:
            prompt_parts.append("┅" * 30)
            prompt_parts.append("СУЩЕСТВУЮЩАЯ СТРУКТУРА ТЕМ:")
            prompt_parts.append(self._format_categories_hierarchy(feedback.existing_topics))
            prompt_parts.append("")
            prompt_parts.append("ПРАВИЛА ДЛЯ ТЕМ:")
            prompt_parts.append("- Тема ДОЛЖНА иметь РОВНО 3 уровня: 'Level1 > Level2 > Level3'")
            prompt_parts.append("- ПРЕДПОЧИТАЙТЕ повторное использование существующих тем")
            prompt_parts.append("- Если ни одна тема не подходит, создайте новую 3-уровневую тему")
            prompt_parts.append("- Названия тем должны быть АБСТРАКТНЫМИ — не копируйте детали из фидбека")
            prompt_parts.append("")
        
        # Язык
        if feedback.customer_language:
            prompt_parts.append(f"ЯЗЫК: Названия категорий и тем ДОЛЖНЫ быть на {feedback.customer_language}.")
            prompt_parts.append("")
        
        # Подсказка категории
        if feedback.category_hint:
            prompt_parts.append("┅" * 30)
            prompt_parts.append(f"ПОДСКАЗКА КАТЕГОРИИ: Исходный источник данных пометил этот фидбек как '{feedback.category_hint}'.")
            prompt_parts.append("Используйте это только как ОТПРАВНУЮ ТОЧКУ. ВСЕГДА проверяйте подсказку против фактического содержания фидбека.")
            prompt_parts.append("Если подсказка противоречит содержанию — ИГНОРИРУЙТЕ подсказку и классифицируйте на основе содержания.")
            prompt_parts.append("Подсказка может быть неверной, устаревшей или слишком общей.")
            prompt_parts.append("")
        
        # Сам фидбек
        prompt_parts.append("┅" * 30)
        prompt_parts.append(f"ФИДБЕК: \"{feedback.text}\"")
        
        return "\n".join(prompt_parts)

    def categorize(
        self,
        feedback: FeedbackInput,
        company_context: Optional[CompanyContext] = None,
        max_retries: int = 2
    ) -> CategorizationResult:
        """
        Категоризирует один фидбек.
        
        Args:
            feedback: Входные данные фидбека
            company_context: Контекст компании
            max_retries: Максимальное количество попыток при ошибке парсинга
            
        Returns:
            Результат категоризации
            
        Raises:
            ValueError: Если не удалось распарсить ответ LLM
        """
        user_prompt = self._build_user_prompt(feedback, company_context)
        
        for attempt in range(max_retries + 1):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": self.SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt}
                    ],
                    temperature=0.3,
                    response_format={"type": "json_object"}
                )
                
                result_json = json.loads(response.choices[0].message.content)
                
                # Парсим категорию
                category_str = result_json.get("category", "")
                category = CategoryHierarchy.from_string(category_str)
                
                # Парсим тему (если есть)
                topic_str = result_json.get("topic", "")
                topic = None
                if topic_str and topic_str.strip():
                    try:
                        topic = TopicHierarchy.from_string(topic_str)
                    except ValueError:
                        topic = None
                
                # Определяем важность
                importance_str = result_json.get("importance", "nice-to-have")
                try:
                    importance = ImportanceLevel(importance_str)
                except ValueError:
                    importance = ImportanceLevel.NICE_TO_HAVE
                
                return CategorizationResult(
                    category=category,
                    topic=topic,
                    primary_emotion=result_json.get("primary_emotion", "neutral"),
                    importance=importance,
                    problem=result_json.get("problem", ""),
                    confidence=float(result_json.get("confidence", 0.5))
                )
                
            except (json.JSONDecodeError, ValueError) as e:
                if attempt == max_retries:
                    raise ValueError(f"Failed to parse LLM response after {max_retries + 1} attempts: {e}")
                continue
        
        raise ValueError("Unexpected error in categorization")

    def categorize_batch(
        self,
        feedbacks: List[FeedbackInput],
        company_context: Optional[CompanyContext] = None,
        max_concurrent: int = 5
    ) -> List[CategorizationResult]:
        """
        Категоризирует пакет фидбеков.
        
        Args:
            feedbacks: Список фидбеков для обработки
            company_context: Контекст компании (общий для всех)
            max_concurrent: Максимальное количество одновременных запросов
            
        Returns:
            Список результатов категоризации
        """
        results = []
        for feedback in feedbacks:
            result = self.categorize(feedback, company_context)
            results.append(result)
        return results
