"""
FastAPI Application with comprehensive endpoints for Feedback Categorization Service.
Includes Smart Router, Vector Store, Active Learning, and Golden Dataset management.
"""
from fastapi import FastAPI, HTTPException, BackgroundTasks, Query
from fastapi.middleware.cors import CORSMiddleware
from typing import List, Optional, Dict
import uuid
from datetime import datetime

from src.models import (
    FeedbackRequest,
    FeedbackResponse,
    CompanyContext,
    PriorityConfigRequest,
    LabelSubmissionRequest,
    HealthCheckResponse,
    VectorSearchResult
)
from src.service import categorization_service
from src.active_learning import active_learning
from src.golden_dataset import golden_manager
from src.vector_store import vector_store
from src.config import settings

app = FastAPI(
    title="Feedback Categorization Service",
    description="AI-powered feedback categorization with Smart Router, Active Learning, and Golden Dataset",
    version="2.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup_event():
    """Initialize services on startup."""
    await vector_store.initialize()


@app.get("/health", response_model=HealthCheckResponse)
async def health_check():
    """Health check endpoint."""
    return HealthCheckResponse(
        status="healthy",
        timestamp=datetime.utcnow(),
        version="2.0.0",
        components={
            "vector_store": "connected" if vector_store._initialized else "not_initialized",
            "langfuse": "configured" if settings.langfuse_public_key else "not_configured",
            "active_learning_queue_size": len(active_learning.queue)
        }
    )


@app.post("/categorize", response_model=FeedbackResponse)
async def categorize_feedback(request: FeedbackRequest):
    """
    Main categorization endpoint.
    
    - **customer_id**: UUID of the customer
    - **dataset_id**: Integer dataset identifier
    - **feedback_text**: The user feedback text (JTBD format supported)
    - **company_context**: Optional company context and metadata
    - **categories_hierarchy**: Optional existing category hierarchy
    - **topics_hierarchy**: Optional topic hierarchy
    
    Returns categorization with priority score and SLA recommendation.
    """
    try:
        result = await categorization_service.categorize(request)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/categorize/batch", response_model=List[FeedbackResponse])
async def categorize_batch(requests: List[FeedbackRequest]):
    """Batch categorization endpoint for multiple feedbacks."""
    results = []
    for req in requests:
        try:
            result = await categorization_service.categorize(req)
            results.append(result)
        except Exception as e:
            results.append(
                FeedbackResponse(
                    customer_id=req.customer_id,
                    dataset_id=req.dataset_id,
                    feedback_text=req.feedback_text,
                    category="Error > Error > Error",
                    topic="",
                    primary_emotion="neutral",
                    importance="nice-to-have",
                    problem=str(e),
                    confidence=0.0,
                    priority_score=0,
                    priority_level="P3",
                    sla_hours=168,
                    metadata={"error": str(e)}
                )
            )
    return results


@app.post("/golden/mark")
async def mark_golden_sample(
    customer_id: str,
    dataset_id: int,
    feedback_text: str,
    correct_category: str,
    correct_topic: str = ""
):
    """
    Mark a sample as golden (ground truth) for evaluation.
    
    Use this to build your evaluation dataset.
    """
    try:
        await categorization_service.mark_as_golden(
            customer_id, dataset_id, feedback_text, correct_category, correct_topic
        )
        return {"status": "success", "message": "Sample marked as golden"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/evaluate", response_model=Dict)
async def evaluate_model(customer_id: str, dataset_id: int):
    """
    Evaluate model performance against golden dataset.
    
    Returns accuracy metrics including:
    - Exact match accuracy
    - L1 (Domain) accuracy
    - L2 (Process) accuracy
    - Weighted F1 score
    - Confidence statistics
    """
    try:
        result = await categorization_service.evaluate_model(customer_id, dataset_id)
        return {
            "total_samples": result.total_samples,
            "exact_match_accuracy": round(result.exact_match_accuracy, 3),
            "l1_accuracy": round(result.l1_accuracy, 3),
            "l2_accuracy": round(result.l2_accuracy, 3),
            "weighted_f1": round(result.weighted_f1, 3),
            "avg_confidence": round(result.avg_confidence, 3),
            "low_confidence_count": result.low_confidence_count,
            "evaluated_at": result.evaluation_timestamp.isoformat()
        }
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/evaluation/summary", response_model=Dict)
async def get_evaluation_summary():
    """Get summary of all model evaluations with trend analysis."""
    return categorization_service.get_evaluation_summary()


@app.get("/active-learning/queue", response_model=List[Dict])
async def get_active_learning_queue(limit: int = Query(default=20, le=100)):
    """
    Get prioritized queue of samples needing human labeling.
    
    Samples are sorted by uncertainty score (highest first).
    """
    samples = active_learning.get_priority_queue(limit)
    return [
        {
            "feedback_id": s.feedback_id,
            "text": s.text[:200],  # Truncate for API response
            "predicted_category": s.predicted_category,
            "confidence": s.confidence,
            "uncertainty_score": s.uncertainty_score,
            "created_at": s.created_at.isoformat()
        }
        for s in samples
    ]


@app.post("/active-learning/label")
async def submit_human_label(request: LabelSubmissionRequest):
    """Submit human-labeled category for an active learning sample."""
    try:
        active_learning.submit_human_label(
            request.feedback_id,
            request.human_category
        )
        return {"status": "success", "message": "Label submitted"}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/active-learning/stats", response_model=Dict)
async def get_active_learning_stats():
    """Get statistics about the active learning queue."""
    return categorization_service.get_active_learning_stats()


@app.get("/active-learning/training-data", response_model=List[Dict])
async def get_training_data(
    since: Optional[str] = None,
    limit: int = Query(default=100, le=1000)
):
    """
    Get labeled samples ready for model retraining.
    
    Optional 'since' parameter in ISO format to filter recent labels.
    """
    since_dt = None
    if since:
        try:
            since_dt = datetime.fromisoformat(since)
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid date format. Use ISO 8601.")
    
    return active_learning.get_labeled_samples_for_training(since_dt, limit)


@app.post("/priority/configure/{customer_id}")
async def configure_priority_weights(customer_id: str, config: PriorityConfigRequest):
    """
    Configure custom priority weights for a customer.
    
    Allows customization of:
    - Importance multipliers (critical/important/nice-to-have)
    - Emotion weights
    - Category-specific boosts
    - Critical outcome patterns
    """
    from src.priority_calculator import priority_calculator
    priority_calculator.update_customer_config(customer_id, config)
    return {"status": "success", "message": "Priority configuration updated"}


@app.get("/vector/search")
async def vector_search(
    customer_id: str,
    dataset_id: int,
    query: str,
    limit: int = Query(default=5, le=20),
    threshold: float = Query(default=0.75, ge=0.0, le=1.0)
):
    """
    Search for similar feedbacks using semantic similarity.
    
    Uses PGVECTOR for efficient similarity search.
    """
    try:
        results = await vector_store.find_similar(
            customer_id, dataset_id, query, limit, threshold
        )
        return [
            {
                "id": r.id,
                "text": r.text[:200],
                "category": r.category,
                "topic": r.topic,
                "similarity": round(r.similarity, 3)
            }
            for r in results
        ]
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/vector/duplicate-check")
async def check_duplicate(
    customer_id: str,
    dataset_id: int,
    text: str,
    threshold: float = Query(default=0.95, ge=0.0, le=1.0)
):
    """
    Check if feedback is a duplicate of existing entries.
    
    Returns duplicate info if found, otherwise returns null.
    """
    try:
        duplicate = await vector_store.is_duplicate(
            customer_id, dataset_id, text, threshold
        )
        if duplicate:
            return {
                "is_duplicate": True,
                "duplicate": {
                    "id": duplicate.id,
                    "text": duplicate.text[:200],
                    "category": duplicate.category,
                    "similarity": round(duplicate.similarity, 3)
                }
            }
        return {"is_duplicate": False, "duplicate": None}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
