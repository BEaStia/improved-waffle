"""
Golden Dataset Manager & Evaluation Metrics.
Manages golden samples, calculates accuracy/F1, and tracks model performance over time.
"""
import asyncio
from typing import List, Dict, Optional, Tuple
from datetime import datetime
from dataclasses import dataclass
from src.vector_store import vector_store

@dataclass
class EvaluationResult:
    total_samples: int
    exact_match_accuracy: float
    l1_accuracy: float  # Level 1 domain match
    l2_accuracy: float  # Level 2 process match
    weighted_f1: float
    avg_confidence: float
    low_confidence_count: int
    evaluation_timestamp: datetime

class GoldenDatasetManager:
    def __init__(self):
        self.evaluation_history: List[EvaluationResult] = []
        
    async def mark_as_golden(
        self,
        customer_id: str,
        dataset_id: int,
        feedback_text: str,
        correct_category: str,
        correct_topic: str = ""
    ):
        """Mark a sample as golden (ground truth)."""
        # Store in vector store with is_golden=True
        await vector_store.store_feedback(
            customer_id=customer_id,
            dataset_id=dataset_id,
            text=feedback_text,
            category=correct_category,
            topic=correct_topic,
            confidence=1.0,  # Golden samples have perfect confidence
            is_golden=True
        )
    
    async def load_golden_dataset(self, customer_id: str, dataset_id: int) -> List[Dict]:
        """Load all golden samples for a customer/dataset."""
        return await vector_store.get_golden_dataset(customer_id, dataset_id)
    
    def calculate_l1_match(self, predicted: str, actual: str) -> bool:
        """Check if Level 1 domain matches."""
        pred_l1 = predicted.split(" > ")[0] if " > " in predicted else predicted
        actual_l1 = actual.split(" > ")[0] if " > " in actual else actual
        return pred_l1.strip().lower() == actual_l1.strip().lower()
    
    def calculate_l2_match(self, predicted: str, actual: str) -> bool:
        """Check if Level 1 + Level 2 match."""
        pred_parts = predicted.split(" > ")
        actual_parts = actual.split(" > ")
        
        if len(pred_parts) < 2 or len(actual_parts) < 2:
            return self.calculate_l1_match(predicted, actual)
        
        pred_l1l2 = " > ".join(pred_parts[:2]).strip().lower()
        actual_l1l2 = " > ".join(actual_parts[:2]).strip().lower()
        return pred_l1l2 == actual_l1l2
    
    def calculate_exact_match(self, predicted: str, actual: str) -> bool:
        """Check if full category path matches exactly."""
        return predicted.strip().lower() == actual.strip().lower()
    
    async def evaluate_model(
        self,
        customer_id: str,
        dataset_id: int,
        categorization_func  # Async function to categorize text
    ) -> EvaluationResult:
        """Evaluate model performance against golden dataset."""
        golden_samples = await self.load_golden_dataset(customer_id, dataset_id)
        
        if not golden_samples:
            raise ValueError("No golden samples found for evaluation")
        
        exact_matches = 0
        l1_matches = 0
        l2_matches = 0
        confidences = []
        low_confidence_count = 0
        
        for sample in golden_samples:
            try:
                # Run categorization
                result = await categorization_func(sample['feedback_text'])
                
                predicted_cat = result.category
                actual_cat = sample['category_label']
                
                # Calculate metrics
                if self.calculate_exact_match(predicted_cat, actual_cat):
                    exact_matches += 1
                
                if self.calculate_l1_match(predicted_cat, actual_cat):
                    l1_matches += 1
                
                if self.calculate_l2_match(predicted_cat, actual_cat):
                    l2_matches += 1
                
                confidences.append(result.confidence)
                
                if result.confidence < 0.75:
                    low_confidence_count += 1
                    
            except Exception as e:
                # Count as mismatch on error
                continue
        
        total = len(golden_samples)
        
        # Calculate F1 (simplified: treat as multi-class classification)
        # In production, use proper per-class precision/recall
        precision = exact_matches / total if total > 0 else 0
        recall = exact_matches / total if total > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        eval_result = EvaluationResult(
            total_samples=total,
            exact_match_accuracy=exact_matches / total if total > 0 else 0,
            l1_accuracy=l1_matches / total if total > 0 else 0,
            l2_accuracy=l2_matches / total if total > 0 else 0,
            weighted_f1=f1,
            avg_confidence=sum(confidences) / len(confidences) if confidences else 0,
            low_confidence_count=low_confidence_count,
            evaluation_timestamp=datetime.utcnow()
        )
        
        self.evaluation_history.append(eval_result)
        
        # Log to Langfuse
        try:
            from langfuse import Langfuse
            langfuse = Langfuse()
            langfuse.trace(
                name="model_evaluation",
                metadata={
                    "accuracy": eval_result.exact_match_accuracy,
                    "l1_accuracy": eval_result.l1_accuracy,
                    "f1": eval_result.weighted_f1,
                    "total_samples": eval_result.total_samples
                }
            )
        except Exception:
            pass
        
        return eval_result
    
    def get_evaluation_summary(self) -> Dict:
        """Get summary of recent evaluations."""
        if not self.evaluation_history:
            return {"message": "No evaluations performed yet"}
        
        latest = self.evaluation_history[-1]
        trend = "stable"
        
        if len(self.evaluation_history) >= 2:
            prev = self.evaluation_history[-2]
            if latest.exact_match_accuracy > prev.exact_match_accuracy + 0.02:
                trend = "improving"
            elif latest.exact_match_accuracy < prev.exact_match_accuracy - 0.02:
                trend = "degrading"
        
        return {
            "latest_accuracy": round(latest.exact_match_accuracy, 3),
            "latest_l1_accuracy": round(latest.l1_accuracy, 3),
            "latest_f1": round(latest.weighted_f1, 3),
            "avg_confidence": round(latest.avg_confidence, 3),
            "low_confidence_samples": latest.low_confidence_count,
            "trend": trend,
            "evaluations_count": len(self.evaluation_history),
            "last_evaluated": latest.evaluation_timestamp.isoformat()
        }

golden_manager = GoldenDatasetManager()
