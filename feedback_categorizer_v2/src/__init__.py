"""
__init__.py для пакета feedback_categorizer_v2
"""
from .models import (
    FeedbackInput,
    CategorizationResult,
    CategoryHierarchy,
    TopicHierarchy,
    CompanyContext,
    ImportanceLevel,
    BatchCategorizationRequest,
    BatchCategorizationResponse,
    HierarchyAnalysis,
)
from .categorizer import LLMCategorizer
from .ml_recommender import MLRecommender
from .service import FeedbackCategorizationService

__version__ = "1.0.0"
__all__ = [
    "FeedbackInput",
    "CategorizationResult",
    "CategoryHierarchy",
    "TopicHierarchy",
    "CompanyContext",
    "ImportanceLevel",
    "BatchCategorizationRequest",
    "BatchCategorizationResponse",
    "HierarchyAnalysis",
    "LLMCategorizer",
    "MLRecommender",
    "FeedbackCategorizationService",
]
