"""
Active Learning Loop Manager.
Identifies low-confidence samples, manages labeling queue, and triggers retraining.
"""
import asyncio
from typing import List, Dict, Optional
from datetime import datetime, timedelta
from src.models import FeedbackRequest, CategorizationResult
from src.vector_store import vector_store

class ActiveLearningSample:
    def __init__(
        self,
        feedback_id: str,
        text: str,
        predicted_category: str,
        confidence: float,
        uncertainty_score: float,
        created_at: datetime
    ):
        self.feedback_id = feedback_id
        self.text = text
        self.predicted_category = predicted_category
        self.confidence = confidence
        self.uncertainty_score = uncertainty_score  # 0-1, higher = more uncertain
        self.created_at = created_at
        self.label_status = "pending"  # pending, labeled, skipped
        self.human_label: Optional[str] = None
        self.labeled_at: Optional[datetime] = None

class ActiveLearningManager:
    def __init__(self):
        self.queue: Dict[str, ActiveLearningSample] = {}
        self.labeling_threshold = 0.75  # Confidence below this goes to queue
        self.uncertainty_threshold = 0.3  # Uncertainty above this is prioritized
        
    def should_queue_for_labeling(self, result: CategorizationResult) -> bool:
        """Determine if sample should be added to labeling queue."""
        return result.confidence < self.labeling_threshold
    
    def calculate_uncertainty(self, result: CategorizationResult) -> float:
        """Calculate uncertainty score (inverse of confidence + other signals)."""
        base_uncertainty = 1.0 - result.confidence
        
        # Boost uncertainty for borderline categories
        # (Could add more sophisticated signals here)
        
        return min(1.0, base_uncertainty * 1.2)  # Slight boost
    
    async def add_to_queue(
        self,
        feedback_id: str,
        request: FeedbackRequest,
        result: CategorizationResult
    ):
        """Add low-confidence sample to labeling queue."""
        if not self.should_queue_for_labeling(result):
            return
            
        uncertainty = self.calculate_uncertainty(result)
        
        sample = ActiveLearningSample(
            feedback_id=feedback_id,
            text=request.feedback_text,
            predicted_category=result.category,
            confidence=result.confidence,
            uncertainty_score=uncertainty,
            created_at=datetime.utcnow()
        )
        
        self.queue[feedback_id] = sample
        
        # Log to Langfuse (if configured)
        try:
            from langfuse import Langfuse
            langfuse = Langfuse(
                public_key=settings.langfuse_public_key,
                secret_key=settings.langfuse_secret_key,
                host=settings.langfuse_host
            )
            langfuse.trace(
                name="active_learning_sample_added",
                id=feedback_id,
                metadata={
                    "text": request.feedback_text[:200],
                    "predicted_category": result.category,
                    "confidence": result.confidence,
                    "uncertainty": uncertainty
                }
            )
        except Exception:
            pass  # Langfuse optional
    
    def get_priority_queue(self, limit: int = 20) -> List[ActiveLearningSample]:
        """Get top priority samples for labeling (sorted by uncertainty)."""
        pending = [s for s in self.queue.values() if s.label_status == "pending"]
        sorted_samples = sorted(pending, key=lambda x: x.uncertainty_score, reverse=True)
        return sorted_samples[:limit]
    
    def submit_human_label(self, feedback_id: str, human_category: str):
        """Submit human-labeled category for a sample."""
        if feedback_id not in self.queue:
            raise ValueError(f"Sample {feedback_id} not found in queue")
            
        sample = self.queue[feedback_id]
        sample.human_label = human_category
        sample.label_status = "labeled"
        sample.labeled_at = datetime.utcnow()
    
    def get_labeled_samples_for_training(
        self, 
        since: Optional[datetime] = None,
        limit: int = 100
    ) -> List[Dict]:
        """Get labeled samples ready for model retraining."""
        labeled = [s for s in self.queue.values() if s.label_status == "labeled"]
        
        if since:
            labeled = [s for s in labeled if s.labeled_at and s.labeled_at > since]
            
        # Sort by labeling time
        labeled = sorted(labeled, key=lambda x: x.labeled_at or datetime.min, reverse=True)
        
        return [
            {
                "text": s.text,
                "predicted_category": s.predicted_category,
                "human_label": s.human_label,
                "confidence": s.confidence,
                "uncertainty": s.uncertainty_score,
                "labeled_at": s.labeled_at.isoformat() if s.labeled_at else None
            }
            for s in labeled[:limit]
        ]
    
    def get_queue_stats(self) -> Dict:
        """Get statistics about the labeling queue."""
        total = len(self.queue)
        pending = len([s for s in self.queue.values() if s.label_status == "pending"])
        labeled = len([s for s in self.queue.values() if s.label_status == "labeled"])
        
        avg_uncertainty = 0.0
        if pending > 0:
            pending_samples = [s for s in self.queue.values() if s.label_status == "pending"]
            avg_uncertainty = sum(s.uncertainty_score for s in pending_samples) / pending
        
        return {
            "total_samples": total,
            "pending_count": pending,
            "labeled_count": labeled,
            "avg_uncertainty_pending": round(avg_uncertainty, 3),
            "oldest_pending": min(
                (s.created_at for s in self.queue.values() if s.label_status == "pending"),
                default=None
            )
        }

active_learning = ActiveLearningManager()
