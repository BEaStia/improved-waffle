"""
Pydantic models for feedback categorization service.
"""
from typing import Optional, Dict, Any, List
from pydantic import BaseModel, Field
from enum import Enum


class ImportanceLevel(str, Enum):
    CRITICAL = "critical"
    IMPORTANT = "important"
    NICE_TO_HAVE = "nice-to-have"


class EmotionType(str, Enum):
    SATISFACTION = "satisfaction"
    FRUSTRATION = "frustration"
    DISSATISFACTION = "dissatisfaction"
    NEUTRAL = "neutral"
    GRATITUDE = "gratitude"
    JOY = "joy"
    ANGER = "anger"
    CONFUSION = "confusion"
    DISAPPOINTMENT = "disappointment"


class CategorizationResult(BaseModel):
    """Result of feedback categorization."""
    category: str = Field(..., description="Category in format: Level1 > Level2 > Level3")
    topic: str = Field(default="", description="Topic in format: Level1 > Level2 > Level3 (empty if not provided)")
    primary_emotion: str = Field(..., description="Primary emotion detected")
    importance: ImportanceLevel = Field(..., description="Importance level")
    problem: str = Field(..., description="One-sentence restatement of the problem (empty for positive feedback)")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score 0.0-1.0")
    
    # Business Logic Extensions
    business_priority_score: float = Field(
        default=0.0, 
        ge=0.0, 
        le=100.0, 
        description="Calculated priority score (0-100) based on category weights + criticality"
    )
    is_new_pattern: bool = Field(
        default=False, 
        description="Flag indicating this looks like a new unseen issue pattern"
    )
    suggested_action: Optional[str] = Field(
        None, 
        description="Auto-generated recommendation for action"
    )
    category_weight: float = Field(
        default=1.0, 
        description="Weight of this category for the business (from config)"
    )
    criticality_factor: float = Field(
        default=1.0, 
        description="Criticality multiplier based on importance and emotion"
    )


class CompanyContext(BaseModel):
    """Company context and metadata."""
    company_name: Optional[str] = Field(None, description="Company name")
    industry: Optional[str] = Field(None, description="Industry vertical")
    product_type: Optional[str] = Field(None, description="Main product type")
    target_audience: Optional[str] = Field(None, description="Target audience description")
    business_model: Optional[str] = Field(None, description="Business model (B2B, B2C, etc.)")
    additional_metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")


class FeedbackRequest(BaseModel):
    """Request for feedback categorization."""
    customer_id: str = Field(..., description="UUID of the customer")
    dataset_id: int = Field(..., description="Dataset ID")
    feedback_text: str = Field(..., description="The feedback text (JTBD format)")
    company_context: Optional[CompanyContext] = Field(None, description="Company context")
    categories_hierarchy: Optional[Dict[str, Dict[str, List[str]]]] = Field(
        None, 
        description="Existing categories hierarchy: {L1: {L2: [L3, ...]}}"
    )
    topics_hierarchy: Optional[Dict[str, Dict[str, List[str]]]] = Field(
        None, 
        description="Existing topics hierarchy: {L1: {L2: [L3, ...]}}"
    )
    category_hint: Optional[str] = Field(None, description="Optional hint from original data source")
    customer_language: Optional[str] = Field("ru", description="Language for category/topic names")
    use_ml_recommendation: bool = Field(True, description="Whether to use ML-based recommendations")


class FeedbackResponse(BaseModel):
    """Response with categorization result."""
    customer_id: str
    dataset_id: int
    result: CategorizationResult
    ml_recommendation: Optional[CategorizationResult] = Field(
        None, 
        description="ML-based recommendation (if available)"
    )
    llm_provider_used: str = Field(..., description="Which LLM provider was used")
    processing_time_ms: float = Field(..., description="Processing time in milliseconds")


class BatchFeedbackRequest(BaseModel):
    """Batch request for multiple feedbacks."""
    customer_id: str
    dataset_id: int
    feedbacks: List[str] = Field(..., min_items=1, max_items=100)
    company_context: Optional[CompanyContext] = None
    categories_hierarchy: Optional[Dict[str, Dict[str, List[str]]]] = None
    topics_hierarchy: Optional[Dict[str, Dict[str, List[str]]]] = None
    customer_language: Optional[str] = "ru"
    use_ml_recommendation: bool = True


class BatchFeedbackResponse(BaseModel):
    """Batch response with multiple categorization results."""
    customer_id: str
    dataset_id: int
    results: List[CategorizationResult]
    llm_provider_used: str
    total_processing_time_ms: float
    success_count: int
    error_count: int
    errors: List[Dict[str, Any]] = Field(default_factory=list)


class HierarchyAnalysisRequest(BaseModel):
    """Request for hierarchy quality analysis."""
    customer_id: str
    dataset_id: int
    categories_hierarchy: Dict[str, Dict[str, List[str]]]


class HierarchyAnalysisResponse(BaseModel):
    """Response with hierarchy analysis."""
    total_l1_categories: int
    total_l2_processes: int
    total_l3_patterns: int
    l1_diversity_score: float = Field(ge=0.0, le=1.0)
    issues: List[str] = Field(default_factory=list)
    recommendations: List[str] = Field(default_factory=list)


class CategoryWeightConfig(BaseModel):
    """Configuration for category weights and criticality."""
    # Default weights for importance levels
    importance_weights: Dict[str, float] = Field(
        default_factory=lambda: {
            "critical": 3.0,
            "important": 2.0,
            "nice-to-have": 1.0
        },
        description="Weights for importance levels"
    )
    
    # Emotion criticality multipliers
    emotion_criticality: Dict[str, float] = Field(
        default_factory=lambda: {
            "anger": 1.5,
            "frustration": 1.3,
            "dissatisfaction": 1.2,
            "disappointment": 1.1,
            "confusion": 1.0,
            "neutral": 0.8,
            "satisfaction": 0.5,
            "gratitude": 0.5,
            "joy": 0.5
        },
        description="Criticality multipliers for emotions"
    )
    
    # Custom category-specific weights (L1 > L2 > L3 pattern or prefixes)
    category_weights: Dict[str, float] = Field(
        default_factory=dict,
        description="Custom weights for specific categories (e.g. 'Безопасность': 2.5)"
    )
    
    # Industry-specific critical outcomes
    critical_outcomes: List[str] = Field(
        default_factory=list,
        description="List of outcome patterns that are always critical for this business"
    )
    
    # Business rules for priority calculation
    base_priority_score: float = Field(
        default=50.0,
        description="Base priority score before multipliers"
    )
    max_priority_score: float = Field(
        default=100.0,
        description="Maximum possible priority score"
    )


class PriorityCalculationRequest(BaseModel):
    """Request for priority score calculation."""
    customer_id: str
    dataset_id: int
    category: str
    importance: ImportanceLevel
    primary_emotion: str
    custom_weights: Optional[CategoryWeightConfig] = None


class PriorityCalculationResponse(BaseModel):
    """Response with calculated priority."""
    category: str
    importance: ImportanceLevel
    primary_emotion: str
    category_weight: float
    criticality_factor: float
    business_priority_score: float
    priority_tier: str  # "P0", "P1", "P2", "P3"
    recommended_sla_hours: Optional[float] = None


class HealthCheckResponse(BaseModel):
    """Health check response."""
    status: str
    llm_provider: str
    llm_available: bool
    ml_model_loaded: bool
    version: str
