"""
Smart LLM Router with Cost/Quality/Latency Optimization.
Routes requests to optimal LLM based on complexity, budget, and SLA.
"""
import asyncio
from typing import Dict, Optional, Tuple
from enum import Enum
from src.config import settings
from src.llm_providers import OpenAIProvider, AnthropicProvider, YandexGPTProvider
from src.models import FeedbackRequest, CategorizationResult

class ModelTier(Enum):
    FAST = "fast"       # Low cost, low latency, lower quality (e.g., Haiku, YandexGPT Lite)
    BALANCED = "balanced" # Medium cost/quality (e.g., Sonnet, GPT-4o-mini)
    PREMIUM = "premium"  # High cost, high quality (e.g., Opus, GPT-4o, Claude-3.5)

class ComplexityLevel(Enum):
    SIMPLE = "simple"           # Clear feedback, obvious category
    MODERATE = "moderate"       # Some ambiguity, needs context
    COMPLEX = "complex"         # Ambiguous, multi-topic, requires reasoning
    CRITICAL = "critical"       # High-stakes, low-confidence history

class SmartRouter:
    def __init__(self):
        self.providers = {
            "openai": OpenAIProvider(),
            "anthropic": AnthropicProvider(),
            "yandex": YandexGPTProvider()
        }
        
        # Model mapping by tier
        self.model_map = {
            ModelTier.FAST: [
                ("yandex", "yandexgpt-lite"),  #假设的模型名
                ("anthropic", "claude-3-haiku"),
                ("openai", "gpt-4o-mini")
            ],
            ModelTier.BALANCED: [
                ("openai", "gpt-4o-mini"),
                ("anthropic", "claude-3-sonnet"),
                ("yandex", "yandexgpt-pro")
            ],
            ModelTier.PREMIUM: [
                ("anthropic", "claude-3-5-sonnet"),
                ("openai", "gpt-4o"),
                ("yandex", "yandexgpt-ultra")
            ]
        }
        
        # Fallback chain
        self.fallback_chain = [ModelTier.BALANCED, ModelTier.FAST, ModelTier.PREMIUM]

    async def estimate_complexity(
        self, 
        text: str, 
        similar_count: int,
        has_golden_match: bool
    ) -> ComplexityLevel:
        """Estimate feedback complexity without LLM (heuristic + ML)."""
        word_count = len(text.split())
        
        # Simple heuristics
        if word_count < 10:
            return ComplexityLevel.SIMPLE
        
        # If we have high-similarity golden match, it's simple
        if has_golden_match:
            return ComplexityLevel.SIMPLE
            
        # No similar history -> might be complex/novel
        if similar_count == 0:
            return ComplexityLevel.COMPLEX
            
        # Moderate length with some history
        if 10 <= word_count <= 50:
            return ComplexityLevel.MODERATE
            
        # Long, detailed feedback
        if word_count > 50:
            return ComplexityLevel.COMPLEX
            
        return ComplexityLevel.MODERATE

    def select_model(
        self, 
        complexity: ComplexityLevel,
        customer_tier: str = "standard",  # standard, premium, enterprise
        budget_constraint: float = 1.0    # 0.0-1.0, cost sensitivity
    ) -> Tuple[str, str]:
        """Select optimal model based on complexity and constraints."""
        
        # Determine target tier
        if complexity == ComplexityLevel.SIMPLE:
            target_tier = ModelTier.FAST
        elif complexity == ComplexityLevel.MODERATE:
            target_tier = ModelTier.BALANCED
        elif complexity == ComplexityLevel.COMPLEX:
            target_tier = ModelTier.PREMIUM if customer_tier != "standard" else ModelTier.BALANCED
        else:  # CRITICAL
            target_tier = ModelTier.PREMIUM
        
        # Adjust for budget
        if budget_constraint < 0.3 and target_tier == ModelTier.PREMIUM:
            target_tier = ModelTier.BALANCED
            
        # Get available models for tier
        candidates = self.model_map.get(target_tier, self.model_map[ModelTier.BALANCED])
        
        # Prefer provider based on availability/config
        # Simple round-robin or priority logic here
        provider_id, model_name = candidates[0]  # Simplified: take first available
        
        return provider_id, model_name

    async def route_and_categorize(
        self,
        request: FeedbackRequest,
        similar_results: list,
        golden_match: Optional[dict]
    ) -> CategorizationResult:
        """Main routing logic with fallback."""
        
        # Step 1: Estimate complexity
        has_golden = golden_match is not None
        complexity = await self.estimate_complexity(
            request.feedback_text,
            len(similar_results),
            has_golden
        )
        
        # Step 2: If golden match exists with high confidence, reuse directly (zero LLM cost)
        if has_golden and golden_match.get('confidence', 0) > 0.95:
            return CategorizationResult(
                category=golden_match['category'],
                topic=golden_match.get('topic', ''),
                primary_emotion="neutral",  # Could infer from text
                importance="nice-to-have",
                problem="" if "positive" in golden_match.get('category', '').lower() else request.feedback_text[:100],
                confidence=0.98,
                metadata={
                    "source": "golden_cache",
                    "complexity": complexity.value,
                    "model_used": "cache"
                }
            )
        
        # Step 3: Select model
        provider_id, model_name = self.select_model(
            complexity,
            getattr(request, 'customer_tier', 'standard'),
            getattr(request, 'budget_constraint', 1.0)
        )
        
        # Step 4: Attempt categorization with retry/fallback
        last_error = None
        for tier in [complexity.name, *self.fallback_chain]:
            try:
                tier_enum = ModelTier[tier] if isinstance(tier, str) else tier
                provider_id, model_name = self.select_model(
                    ComplexityLevel[complexity.name] if isinstance(complexity, str) else complexity,
                    getattr(request, 'customer_tier', 'standard'),
                    getattr(request, 'budget_constraint', 1.0)
                )
                
                provider = self.providers.get(provider_id)
                if not provider:
                    continue
                    
                result = await provider.categorize(
                    text=request.feedback_text,
                    categories_hierarchy=request.categories_hierarchy,
                    topics_hierarchy=request.topics_hierarchy,
                    company_context=request.company_context,
                    model_override=model_name
                )
                
                # Add routing metadata
                result.metadata = {
                    **result.metadata,
                    "router_complexity": complexity.value,
                    "model_tier": tier_enum.value,
                    "provider": provider_id,
                    "model": model_name,
                    "similar_count": len(similar_results),
                    "golden_hit": has_golden
                }
                
                return result
                
            except Exception as e:
                last_error = e
                continue  # Try next tier
        
        # All attempts failed
        raise RuntimeError(f"All LLM providers failed. Last error: {last_error}")

smart_router = SmartRouter()
