"""
Main Feedback Categorization Service.
Orchestrates LLM, ML recommendations, Smart Router, Vector Store, Active Learning, and Golden Dataset.
"""
import asyncio
import uuid
from typing import Dict, List, Optional
from datetime import datetime
from src.config import settings
from src.models import (
    FeedbackRequest, 
    FeedbackResponse, 
    CategorizationResult,
    CompanyContext,
    PriorityScore
)
from src.llm_providers import OpenAIProvider, AnthropicProvider, YandexGPTProvider
from src.ml_recommender import ml_recommender
from src.priority_calculator import priority_calculator
from src.vector_store import vector_store
from src.smart_router import smart_router
from src.active_learning import active_learning
from src.golden_dataset import golden_manager

# Langfuse initialization
try:
    from langfuse import Langfuse
    langfuse = Langfuse(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key,
        host=settings.langfuse_host
    )
except Exception:
    langfuse = None  # Optional


class FeedbackCategorizationService:
    def __init__(self):
        self.llm_providers = {
            "openai": OpenAIProvider(),
            "anthropic": AnthropicProvider(),
            "yandex": YandexGPTProvider()
        }

    async def categorize(self, request: FeedbackRequest) -> FeedbackResponse:
        """
        Main categorization endpoint with full ML + LLM pipeline.
        """
        # Start Langfuse trace
        trace = None
        span = None
        if langfuse:
            trace = langfuse.trace(
                name="feedback_categorization",
                id=str(uuid.uuid4()),
                user_id=str(request.customer_id),
                metadata={
                    "dataset_id": request.dataset_id,
                    "feedback_length": len(request.feedback_text)
                }
            )
            span = trace.span(name="categorization_pipeline")

        try:
            # Step 1: Check for duplicates via vector store
            duplicate = await vector_store.is_duplicate(
                str(request.customer_id),
                request.dataset_id,
                request.feedback_text,
                threshold=0.95
            )
            
            if duplicate:
                # Return cached result for duplicate
                result = CategorizationResult(
                    category=duplicate.category,
                    topic=duplicate.topic,
                    primary_emotion="neutral",
                    importance="nice-to-have",
                    problem="",
                    confidence=duplicate.confidence,
                    metadata={"source": "duplicate_cache", "similarity": duplicate.similarity}
                )
                
                if span:
                    span.update(metadata={"cache_hit": "duplicate"})
                
                return self._build_response(request, result)

            # Step 2: Find similar historical feedbacks
            similar_results = await vector_store.find_similar(
                str(request.customer_id),
                request.dataset_id,
                request.feedback_text,
                limit=5,
                threshold=0.75
            )

            # Step 3: Check for golden dataset match
            golden_samples = await golden_manager.load_golden_dataset(
                str(request.customer_id),
                request.dataset_id
            )
            golden_match = None
            for sample in golden_samples:
                # Simple text match for demo; use embeddings in production
                if sample['feedback_text'] == request.feedback_text:
                    golden_match = sample
                    break

            # Step 4: Use Smart Router for LLM selection and categorization
            result = await smart_router.route_and_categorize(
                request,
                similar_results,
                golden_match
            )

            # Step 5: Calculate business priority
            priority = priority_calculator.calculate(
                category=result.category,
                emotion=result.primary_emotion,
                importance=result.importance,
                text=request.feedback_text,
                company_context=request.company_context
            )

            # Step 6: Add to active learning queue if low confidence
            if active_learning.should_queue_for_labeling(result):
                await active_learning.add_to_queue(
                    feedback_id=str(uuid.uuid4()),
                    request=request,
                    result=result
                )

            # Step 7: Store in vector store for future retrieval
            await vector_store.store_feedback(
                customer_id=str(request.customer_id),
                dataset_id=request.dataset_id,
                text=request.feedback_text,
                category=result.category,
                topic=result.topic,
                confidence=result.confidence,
                is_golden=False
            )

            # Build response
            response = self._build_response(request, result, priority, similar_results)

            # Update Langfuse
            if span:
                span.update(
                    output={
                        "category": result.category,
                        "confidence": result.confidence,
                        "priority_score": priority.total_score
                    },
                    metadata={
                        "similar_count": len(similar_results),
                        "golden_hit": golden_match is not None,
                        "model_used": result.metadata.get("model", "unknown")
                    }
                )
            
            if trace:
                trace.update(metadata={"status": "success"})

            return response

        except Exception as e:
            if span:
                span.end(level="ERROR", status_message=str(e))
            if trace:
                trace.update(metadata={"status": "error", "error": str(e)})
            raise

    def _build_response(
        self,
        request: FeedbackRequest,
        result: CategorizationResult,
        priority: Optional[PriorityScore] = None,
        similar_results: Optional[List] = None
    ) -> FeedbackResponse:
        """Build standardized response."""
        return FeedbackResponse(
            customer_id=request.customer_id,
            dataset_id=request.dataset_id,
            feedback_text=request.feedback_text,
            category=result.category,
            topic=result.topic,
            primary_emotion=result.primary_emotion,
            importance=result.importance,
            problem=result.problem,
            confidence=result.confidence,
            priority_score=priority.total_score if priority else 0,
            priority_level=priority.level if priority else "P3",
            sla_hours=priority.sla_hours if priority else 168,
            metadata=result.metadata or {}
        )

    async def mark_as_golden(
        self,
        customer_id: str,
        dataset_id: int,
        feedback_text: str,
        correct_category: str,
        correct_topic: str = ""
    ):
        """Mark a sample as golden (ground truth)."""
        await golden_manager.mark_as_golden(
            customer_id, dataset_id, feedback_text, correct_category, correct_topic
        )

    async def evaluate_model(
        self,
        customer_id: str,
        dataset_id: int
    ) -> Dict:
        """Evaluate model against golden dataset."""
        async def categorize_func(text: str):
            req = FeedbackRequest(
                customer_id=customer_id,
                dataset_id=dataset_id,
                feedback_text=text
            )
            result = await smart_router.route_and_categorize(req, [], None)
            return result
        
        return await golden_manager.evaluate_model(customer_id, dataset_id, categorize_func)

    def get_active_learning_stats(self) -> Dict:
        """Get active learning queue statistics."""
        return active_learning.get_queue_stats()

    def get_evaluation_summary(self) -> Dict:
        """Get model evaluation summary."""
        return golden_manager.get_evaluation_summary()


# Singleton instance
categorization_service = FeedbackCategorizationService()
