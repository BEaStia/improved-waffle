"""
Priority Calculator - calculates business priority scores based on category weights and criticality.

Features:
- Configurable importance level weights
- Emotion-based criticality multipliers
- Custom category-specific weights (with prefix matching)
- Industry-specific critical outcomes detection
- Priority tier assignment (P0-P3)
- SLA recommendations based on priority
"""
from typing import Dict, List, Optional, Tuple
from .models import (
    CategorizationResult, 
    ImportanceLevel, 
    CategoryWeightConfig, 
    PriorityCalculationResponse
)


class PriorityCalculator:
    """
    Calculates business priority scores for categorized feedback.
    
    Formula:
    priority_score = base_score * importance_weight * emotion_criticality * category_weight
    
    Priority Tiers:
    - P0 (Critical): score >= 85
    - P1 (High): 65 <= score < 85
    - P2 (Medium): 40 <= score < 65
    - P3 (Low): score < 40
    """
    
    DEFAULT_CONFIG = CategoryWeightConfig()
    
    def __init__(self, custom_config: Optional[CategoryWeightConfig] = None):
        self.config = custom_config or self.DEFAULT_CONFIG
        
    def calculate_priority(
        self,
        category: str,
        importance: ImportanceLevel,
        primary_emotion: str,
        problem_text: str = ""
    ) -> PriorityCalculationResponse:
        """
        Calculate priority score for a categorized feedback.
        
        Args:
            category: Category string in format "L1 > L2 > L3"
            importance: Importance level from categorization
            primary_emotion: Primary emotion detected
            problem_text: Problem description (for critical outcome detection)
            
        Returns:
            PriorityCalculationResponse with score, tier, and recommendations
        """
        # Step 1: Get importance weight
        importance_weight = self._get_importance_weight(importance)
        
        # Step 2: Get emotion criticality multiplier
        emotion_criticality = self._get_emotion_criticality(primary_emotion)
        
        # Step 3: Get category-specific weight (with prefix matching)
        category_weight = self._get_category_weight(category)
        
        # Step 4: Check for critical outcomes in problem text
        critical_outcome_multiplier = self._check_critical_outcomes(
            category, problem_text
        )
        
        # Step 5: Calculate final score
        base_score = self.config.base_priority_score
        
        raw_score = (
            base_score 
            * importance_weight 
            * emotion_criticality 
            * category_weight 
            * critical_outcome_multiplier
        )
        
        # Normalize to 0-100 range
        final_score = min(raw_score, self.config.max_priority_score)
        
        # Step 6: Determine priority tier
        priority_tier = self._get_priority_tier(final_score)
        
        # Step 7: Get SLA recommendation
        sla_hours = self._get_sla_recommendation(priority_tier, importance)
        
        return PriorityCalculationResponse(
            category=category,
            importance=importance,
            primary_emotion=primary_emotion,
            category_weight=category_weight,
            criticality_factor=emotion_criticality * critical_outcome_multiplier,
            business_priority_score=round(final_score, 2),
            priority_tier=priority_tier,
            recommended_sla_hours=sla_hours
        )
    
    def enrich_categorization_result(
        self, 
        result: CategorizationResult
    ) -> CategorizationResult:
        """
        Enrich an existing CategorizationResult with priority calculations.
        
        Args:
            result: Existing categorization result
            
        Returns:
            New CategorizationResult with priority fields populated
        """
        priority_response = self.calculate_priority(
            category=result.category,
            importance=result.importance,
            primary_emotion=result.primary_emotion,
            problem_text=result.problem
        )
        
        # Create enriched result
        return CategorizationResult(
            category=result.category,
            topic=result.topic,
            primary_emotion=result.primary_emotion,
            importance=result.importance,
            problem=result.problem,
            confidence=result.confidence,
            business_priority_score=priority_response.business_priority_score,
            is_new_pattern=result.is_new_pattern,
            suggested_action=self._generate_suggested_action(
                priority_response, result.problem
            ),
            category_weight=priority_response.category_weight,
            criticality_factor=priority_response.criticality_factor
        )
    
    def _get_importance_weight(self, importance: ImportanceLevel) -> float:
        """Get weight for importance level."""
        importance_str = importance.value if isinstance(importance, ImportanceLevel) else importance
        return self.config.importance_weights.get(importance_str, 1.0)
    
    def _get_emotion_criticality(self, emotion: str) -> float:
        """Get criticality multiplier for emotion."""
        emotion_lower = emotion.lower()
        return self.config.emotion_criticality.get(emotion_lower, 1.0)
    
    def _get_category_weight(self, category: str) -> float:
        """
        Get category-specific weight with prefix matching.
        
        Supports:
        - Exact match: "Безопасность > Аутентификация > Уязвимость"
        - L1 prefix: "Безопасность"
        - L1 > L2 prefix: "Безопасность > Аутентификация"
        """
        # Try exact match first
        if category in self.config.category_weights:
            return self.config.category_weights[category]
        
        # Try L1 > L2 prefix
        parts = category.split(" > ")
        if len(parts) >= 2:
            l1_l2 = f"{parts[0]} > {parts[1]}"
            if l1_l2 in self.config.category_weights:
                return self.config.category_weights[l1_l2]
        
        # Try L1 prefix
        if len(parts) >= 1:
            l1 = parts[0]
            if l1 in self.config.category_weights:
                return self.config.category_weights[l1]
        
        # Default weight
        return 1.0
    
    def _check_critical_outcomes(self, category: str, problem_text: str) -> float:
        """
        Check if the feedback matches any critical outcome patterns.
        
        Returns multiplier > 1.0 if critical outcome detected.
        """
        if not self.config.critical_outcomes:
            return 1.0
        
        text_lower = problem_text.lower()
        category_lower = category.lower()
        
        for pattern in self.config.critical_outcomes:
            pattern_lower = pattern.lower()
            
            # Check if pattern appears in category or problem text
            if pattern_lower in category_lower or pattern_lower in text_lower:
                return 2.0  # Critical outcome detected - double the priority
        
        return 1.0
    
    def _get_priority_tier(self, score: float) -> str:
        """Convert score to priority tier."""
        if score >= 85:
            return "P0"
        elif score >= 65:
            return "P1"
        elif score >= 40:
            return "P2"
        else:
            return "P3"
    
    def _get_sla_recommendation(
        self, 
        priority_tier: str, 
        importance: ImportanceLevel
    ) -> Optional[float]:
        """
        Get recommended SLA in hours based on priority tier.
        
        Returns:
            Hours to respond/resolve, or None if not applicable
        """
        sla_mapping = {
            "P0": 4,    # Critical: 4 hours
            "P1": 24,   # High: 1 day
            "P2": 72,   # Medium: 3 days
            "P3": 168   # Low: 1 week
        }
        
        # Adjust for positive feedback (no SLA needed)
        if importance == ImportanceLevel.NICE_TO_HAVE:
            emotion = getattr(self, '_last_emotion', '')
            if emotion in ['satisfaction', 'gratitude', 'joy']:
                return None
        
        return sla_mapping.get(priority_tier)
    
    def _generate_suggested_action(
        self, 
        priority: PriorityCalculationResponse,
        problem_text: str
    ) -> str:
        """Generate a suggested action based on priority."""
        tier = priority.priority_tier
        
        if tier == "P0":
            return f"Критическая проблема! Немедленно эскалировать в команду разработки. SLA: {priority.recommended_sla_hours}ч"
        elif tier == "P1":
            return f"Высокий приоритет. Добавить в спринт. SLA: {priority.recommended_sla_hours}ч"
        elif tier == "P2":
            return f"Средний приоритет. Включить в бэклог. SLA: {priority.recommended_sla_hours}ч"
        else:
            return f"Низкий приоритет. Рассмотреть при планировании. SLA: {priority.recommended_sla_hours}ч"
    
    def update_config(self, new_config: CategoryWeightConfig) -> None:
        """Update calculator configuration."""
        self.config = new_config
    
    def get_config_summary(self) -> Dict:
        """Get summary of current configuration."""
        return {
            "importance_weights": self.config.importance_weights,
            "emotion_criticality": self.config.emotion_criticality,
            "category_weights_count": len(self.config.category_weights),
            "critical_outcomes_count": len(self.config.critical_outcomes),
            "base_priority_score": self.config.base_priority_score,
            "max_priority_score": self.config.max_priority_score
        }
