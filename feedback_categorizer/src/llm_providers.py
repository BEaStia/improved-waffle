"""
LLM providers for feedback categorization.
Supports OpenAI, Anthropic, and YandexGPT.
"""
import json
import time
from abc import ABC, abstractmethod
from typing import Optional, Dict, Any
import httpx

from src.config import settings
from src.models import CategorizationResult


class LLMProvider(ABC):
    """Abstract base class for LLM providers."""
    
    @abstractmethod
    async def categorize_feedback(
        self,
        feedback_text: str,
        categories_hierarchy: Optional[Dict[str, Dict[str, list]]],
        topics_hierarchy: Optional[Dict[str, Dict[str, list]]],
        company_context: Optional[Dict[str, Any]],
        category_hint: Optional[str],
        customer_language: str
    ) -> CategorizationResult:
        """Categorize feedback using the LLM."""
        pass
    
    @abstractmethod
    def build_prompt(
        self,
        feedback_text: str,
        categories_hierarchy: Optional[Dict[str, Dict[str, list]]],
        topics_hierarchy: Optional[Dict[str, Dict[str, list]]],
        company_context: Optional[Dict[str, Any]],
        category_hint: Optional[str],
        customer_language: str
    ) -> tuple[str, str]:
        """Build system and user prompts."""
        pass


class OpenAIProvider(LLMProvider):
    """OpenAI GPT provider."""
    
    def __init__(self):
        self.api_key = settings.openai_api_key
        self.model = settings.openai_model
        self.base_url = "https://api.openai.com/v1/chat/completions"
    
    def build_prompt(
        self,
        feedback_text: str,
        categories_hierarchy: Optional[Dict[str, Dict[str, list]]],
        topics_hierarchy: Optional[Dict[str, Dict[str, list]]],
        company_context: Optional[Dict[str, Any]],
        category_hint: Optional[str],
        customer_language: str
    ) -> tuple[str, str]:
        system_prompt = self._build_system_prompt(company_context)
        user_prompt = self._build_user_prompt(
            feedback_text,
            categories_hierarchy,
            topics_hierarchy,
            category_hint,
            customer_language
        )
        return system_prompt, user_prompt
    
    def _build_system_prompt(self, company_context: Optional[Dict[str, Any]]) -> str:
        context_info = ""
        if company_context:
            context_parts = []
            if company_context.get("company_name"):
                context_parts.append(f"Company: {company_context['company_name']}")
            if company_context.get("industry"):
                context_parts.append(f"Industry: {company_context['industry']}")
            if company_context.get("product_type"):
                context_parts.append(f"Product Type: {company_context['product_type']}")
            if company_context.get("target_audience"):
                context_parts.append(f"Target Audience: {company_context['target_audience']}")
            if company_context.get("business_model"):
                context_parts.append(f"Business Model: {company_context['business_model']}")
            if context_parts:
                context_info = "\n\n".join(context_parts)
        
        return f"""You are an expert feedback categorizer specializing in analyzing user feedback and classifying it into structured categories.

Your role is to analyze user feedback and classify it with:
- Category (from the provided hierarchy) — CLASSIFICATION: what type of issue or event this is
- Topic (from the provided hierarchy, if available) — THEMATIC SUBJECT: what the feedback is about
- Primary emotion
- Importance level (critical / important / nice-to-have)
- Problem — one-sentence restatement of the user's problem (empty string for positive feedback)
- Confidence — your certainty in the category assignment, 0.0-1.0

{context_info if context_info else ''}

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
- Level 3 (LEAF): PATTERN — a recurring issue type, outcome pattern, or event class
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
{{
  "category": "Доставка > Курьерская служба > Задержка доставки",
  "topic": "Food Delivery > Order Fulfillment > Timeliness",
  "primary_emotion": "frustration",
  "importance": "critical",
  "problem": "Курьер опоздал на 2 часа, заказ прибыл холодным.",
  "confidence": 0.95
}}

Example WITHOUT topics (feedback: "I returned the headphones but still haven't received my money back"):
{{
  "category": "Возвраты > Обработка возвратов > Задержка возврата средств",
  "topic": "",
  "primary_emotion": "dissatisfaction",
  "importance": "important",
  "problem": "Деньги за возврат не поступили покупателю.",
  "confidence": 0.9
}}

Example (feedback: "Would be great to have dark mode in the app"):
{{
  "category": "Продукт > Интерфейс > Запрос функции",
  "topic": "Mobile App > Interface > Visual Theme",
  "primary_emotion": "neutral",
  "importance": "nice-to-have",
  "problem": "Пользователь просит добавить тёмную тему в приложение.",
  "confidence": 0.88
}}

Example (feedback: "Страховой полис оформили за 5 минут, всё отлично"):
{{
  "category": "Страхование > Оформление полиса > Положительная оценка",
  "topic": "",
  "primary_emotion": "satisfaction",
  "importance": "nice-to-have",
  "problem": "",
  "confidence": 0.92
}}

Notice: each example uses a DIFFERENT L1 domain (Доставка, Возвраты, Продукт, Страхование) — NOT a single umbrella category.

━━━━━━━━━━━━━━━━━━━━━━
SENTIMENT vs IMPORTANCE CONSISTENCY:
━━━━━━━━━━━━━━━━━━━━━━
- If primary_emotion is positive (satisfaction, gratitude, joy) AND there are no complaints:
  → importance MUST be "nice-to-have"
- "critical" importance is ONLY for genuine problems that cause customer loss or harm
- Positive feedback is NEVER "critical" or "important"
"""

    def _build_user_prompt(
        self,
        feedback_text: str,
        categories_hierarchy: Optional[Dict[str, Dict[str, list]]],
        topics_hierarchy: Optional[Dict[str, Dict[str, list]]],
        category_hint: Optional[str],
        customer_language: str
    ) -> str:
        prompt_parts = [
            "Analyze the following user feedback and classify it.",
            ""
        ]
        
        if categories_hierarchy:
            hierarchy_json = json.dumps(categories_hierarchy, ensure_ascii=False)
            prompt_parts.append(f"Available categories hierarchy (JSON tree: {{\"L1 Domain\": {{\"L2 Process\": [\"L3 Pattern\", ...]}}}}):\n\n{hierarchy_json}")
            prompt_parts.extend([
                "",
                "CRITICAL RULES:",
                "- The category MUST have EXACTLY 3 levels: \"Level1 > Level2 > Level3\"",
                "- NEVER return fewer than 3 levels — always create all 3",
                "- If existing categories match partially, extend them to 3 levels",
                "- If no existing categories match, create a new 3-level hierarchy",
                "- Category names must be ABSTRACT and GENERALIZABLE — never copy specific details from the feedback text",
                "- PREFER reusing existing categories when the feedback fits",
                "- If ALL existing categories share the SAME L1 root, consider whether a NEW L1 domain would be more appropriate for this feedback",
                ""
            ])
        else:
            prompt_parts.extend([
                "No existing categories yet. You are creating the FIRST categories for this dataset.",
                "",
                "CRITICAL RULES FOR FIRST CATEGORIES:",
                "- The category MUST have EXACTLY 3 levels: \"Level1 > Level2 > Level3\"",
                "- L1 MUST be a SPECIFIC business domain (e.g. \"Страхование\", \"Обслуживание\", \"Доставка\", \"Платежи\"), NOT a meta-category",
                "- NEVER use umbrella terms like \"Клиентский опыт\", \"Общие\", \"Обратная связь\" as L1",
                "- Category names must be ABSTRACT and GENERALIZABLE — never copy specific details from the feedback text",
                "- Use the language of the feedback text for category names",
                ""
            ])
        
        if topics_hierarchy:
            topics_json = json.dumps(topics_hierarchy, ensure_ascii=False)
            prompt_parts.append(f"Available topics hierarchy (JSON tree: {{\"L1 Domain\": {{\"L2 Aspect\": [\"L3 Theme\", ...]}}}}):\n\n{topics_json}")
            prompt_parts.extend([
                "",
                "TOPIC RULES:",
                "- The topic MUST have EXACTLY 3 levels in your response: \"Level1 > Level2 > Level3\"",
                "- PREFER reusing existing topics from the hierarchy above",
                "- If no existing topic matches, create a new 3-level topic",
                "- Topic names must be ABSTRACT — never copy specific details from the feedback",
                "- Include a \"topic\" field in your JSON response",
                ""
            ])
        
        prompt_parts.append(f"LANGUAGE: Category and topic names MUST be in {customer_language}.")
        prompt_parts.append("")
        
        if category_hint:
            prompt_parts.append(f"CATEGORY HINT: The original data source tagged this feedback as \"{category_hint}\". Use this as a STARTING POINT only. ALWAYS verify the hint against the actual feedback content. If the hint contradicts the feedback content — IGNORE the hint and classify based on content. The hint may be wrong, outdated, or too generic.")
            prompt_parts.append("")
        
        prompt_parts.append(f'Feedback: "{feedback_text}"')
        
        return "\n".join(prompt_parts)
    
    async def categorize_feedback(
        self,
        feedback_text: str,
        categories_hierarchy: Optional[Dict[str, Dict[str, list]]],
        topics_hierarchy: Optional[Dict[str, Dict[str, list]]],
        company_context: Optional[Dict[str, Any]],
        category_hint: Optional[str],
        customer_language: str
    ) -> CategorizationResult:
        system_prompt, user_prompt = self.build_prompt(
            feedback_text,
            categories_hierarchy,
            topics_hierarchy,
            company_context,
            category_hint,
            customer_language
        )
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            "response_format": {"type": "json_object"},
            "temperature": 0.1
        }
        
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(self.base_url, headers=headers, json=payload)
            response.raise_for_status()
            result = response.json()
            
        content = result["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        
        return CategorizationResult(**parsed)


class AnthropicProvider(LLMProvider):
    """Anthropic Claude provider."""
    
    def __init__(self):
        self.api_key = settings.anthropic_api_key
        self.model = settings.anthropic_model
        self.base_url = "https://api.anthropic.com/v1/messages"
    
    def build_prompt(
        self,
        feedback_text: str,
        categories_hierarchy: Optional[Dict[str, Dict[str, list]]],
        topics_hierarchy: Optional[Dict[str, Dict[str, list]]],
        company_context: Optional[Dict[str, Any]],
        category_hint: Optional[str],
        customer_language: str
    ) -> tuple[str, str]:
        # Reuse OpenAI's prompt building logic
        openai_provider = OpenAIProvider()
        return openai_provider.build_prompt(
            feedback_text,
            categories_hierarchy,
            topics_hierarchy,
            company_context,
            category_hint,
            customer_language
        )
    
    async def categorize_feedback(
        self,
        feedback_text: str,
        categories_hierarchy: Optional[Dict[str, Dict[str, list]]],
        topics_hierarchy: Optional[Dict[str, Dict[str, list]]],
        company_context: Optional[Dict[str, Any]],
        category_hint: Optional[str],
        customer_language: str
    ) -> CategorizationResult:
        system_prompt, user_prompt = self.build_prompt(
            feedback_text,
            categories_hierarchy,
            topics_hierarchy,
            company_context,
            category_hint,
            customer_language
        )
        
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json"
        }
        
        payload = {
            "model": self.model,
            "max_tokens": 1024,
            "system": system_prompt,
            "messages": [
                {"role": "user", "content": user_prompt}
            ]
        }
        
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(self.base_url, headers=headers, json=payload)
            response.raise_for_status()
            result = response.json()
            
        content = result["content"][0]["text"]
        
        # Extract JSON from response (Claude might add markdown)
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0].strip()
        elif "```" in content:
            content = content.split("```")[1].split("```")[0].strip()
        
        parsed = json.loads(content)
        
        return CategorizationResult(**parsed)


class YandexGPTProvider(LLMProvider):
    """YandexGPT provider."""
    
    def __init__(self):
        self.cloud_id = settings.yc_cloud_id
        self.folder_id = settings.yc_folder_id
        self.model = settings.yandexgpt_model
        self.token_url = "https://iam.api.cloud.yandex.net/iam/v1/tokens"
        self.completion_url = "https://llm.api.cloud.yandex.net/foundationModels/v1/completion"
        self._iam_token: Optional[str] = None
        self._token_expires: Optional[float] = None
    
    async def _get_iam_token(self) -> str:
        """Get IAM token for Yandex Cloud API access."""
        if self._iam_token and self._token_expires and time.time() < self._token_expires:
            return self._iam_token
        
        # Read service account key
        if settings.yc_service_account_json_path:
            with open(settings.yc_service_account_json_path, 'r') as f:
                sa_key = json.load(f)
            
            # Create JWT and exchange for IAM token (simplified - in production use yandex-cloud SDK)
            async with httpx.AsyncClient(timeout=30.0) as client:
                response = await client.post(
                    self.token_url,
                    json={"yandex_passport_oauth_token": sa_key.get("yandex_passport_oauth_token", "")}
                )
                response.raise_for_status()
                result = response.json()
                self._iam_token = result["iamToken"]
                # Token expires in ~1 hour
                self._token_expires = time.time() + 3600
                return self._iam_token
        
        raise ValueError("Yandex Cloud service account JSON not configured")
    
    def build_prompt(
        self,
        feedback_text: str,
        categories_hierarchy: Optional[Dict[str, Dict[str, list]]],
        topics_hierarchy: Optional[Dict[str, Dict[str, list]]],
        company_context: Optional[Dict[str, Any]],
        category_hint: Optional[str],
        customer_language: str
    ) -> tuple[str, str]:
        # Reuse OpenAI's prompt building logic
        openai_provider = OpenAIProvider()
        return openai_provider.build_prompt(
            feedback_text,
            categories_hierarchy,
            topics_hierarchy,
            company_context,
            category_hint,
            customer_language
        )
    
    async def categorize_feedback(
        self,
        feedback_text: str,
        categories_hierarchy: Optional[Dict[str, Dict[str, list]]],
        topics_hierarchy: Optional[Dict[str, Dict[str, list]]],
        company_context: Optional[Dict[str, Any]],
        category_hint: Optional[str],
        customer_language: str
    ) -> CategorizationResult:
        system_prompt, user_prompt = self.build_prompt(
            feedback_text,
            categories_hierarchy,
            topics_hierarchy,
            company_context,
            category_hint,
            customer_language
        )
        
        iam_token = await self._get_iam_token()
        
        headers = {
            "Authorization": f"Bearer {iam_token}",
            "Content-Type": "application/json",
            "x-folder-id": self.folder_id
        }
        
        payload = {
            "modelUri": f"gpt://{self.cloud_id}/{self.model}",
            "completionOptions": {
                "stream": False,
                "temperature": 0.1,
                "maxTokens": 1024
            },
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ]
        }
        
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(self.completion_url, headers=headers, json=payload)
            response.raise_for_status()
            result = response.json()
            
        content = result["result"]["alternatives"][0]["message"]["text"]
        
        # Extract JSON from response
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0].strip()
        elif "```" in content:
            content = content.split("```")[1].split("```")[0].strip()
        
        parsed = json.loads(content)
        
        return CategorizationResult(**parsed)


def get_llm_provider() -> LLMProvider:
    """Factory function to get the configured LLM provider."""
    if settings.llm_provider == "openai":
        return OpenAIProvider()
    elif settings.llm_provider == "anthropic":
        return AnthropicProvider()
    elif settings.llm_provider == "yandexgpt":
        return YandexGPTProvider()
    else:
        raise ValueError(f"Unknown LLM provider: {settings.llm_provider}")
