"""
ML-based feedback recommender using TF-IDF and KNN.
Provides fast recommendations based on historical categorizations.
"""
import json
import os
import pickle
from pathlib import Path
from typing import Optional, Dict, List, Any
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import LabelEncoder
import numpy as np

from src.models import CategorizationResult


class MLRecommender:
    """ML-based feedback categorization recommender."""
    
    def __init__(self, model_path: str = "./ml_models"):
        self.model_path = Path(model_path)
        self.model_path.mkdir(parents=True, exist_ok=True)
        
        # TF-IDF vectorizer for text features
        self.vectorizer = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            stop_words=None,  # Keep Russian stopwords for now
            min_df=2,
            max_df=0.95
        )
        
        # KNN model for finding similar feedbacks
        self.knn_model = NearestNeighbors(
            n_neighbors=5,
            metric='cosine',
            algorithm='brute'
        )
        
        # Label encoders for categorical fields
        self.category_encoder = LabelEncoder()
        self.emotion_encoder = LabelEncoder()
        self.importance_encoder = LabelEncoder()
        
        # Storage for training data
        self.feedback_texts: List[str] = []
        self.categories: List[str] = []
        self.topics: List[str] = []
        self.emotions: List[str] = []
        self.importances: List[str] = []
        self.confidences: List[float] = []
        
        self._is_fitted = False
    
    def add_sample(
        self,
        feedback_text: str,
        result: CategorizationResult
    ) -> None:
        """Add a single categorized feedback sample to the training data."""
        self.feedback_texts.append(feedback_text)
        self.categories.append(result.category)
        self.topics.append(result.topic)
        self.emotions.append(result.primary_emotion)
        self.importances.append(result.importance.value)
        self.confidences.append(result.confidence)
        
        # Mark as needing refit
        self._is_fitted = False
    
    def add_samples(
        self,
        feedback_texts: List[str],
        results: List[CategorizationResult]
    ) -> None:
        """Add multiple categorized feedback samples."""
        for text, result in zip(feedback_texts, results):
            self.add_sample(text, result)
    
    def fit(self) -> bool:
        """Fit the ML models on the accumulated training data."""
        if len(self.feedback_texts) < 3:
            return False
        
        # Fit vectorizer on feedback texts
        tfidf_matrix = self.vectorizer.fit_transform(self.feedback_texts)
        
        # Fit KNN model
        self.knn_model.fit(tfidf_matrix)
        
        # Fit label encoders
        self.category_encoder.fit(self.categories)
        self.emotion_encoder.fit(self.emotions)
        self.importance_encoder.fit(self.importances)
        
        self._is_fitted = True
        return True
    
    def recommend(
        self,
        feedback_text: str,
        top_k: int = 3
    ) -> Optional[List[Dict[str, Any]]]:
        """
        Find similar historical feedbacks and return their categorizations.
        
        Returns a list of recommendations with similarity scores, or None if not fitted.
        """
        if not self._is_fitted or len(self.feedback_texts) < 3:
            return None
        
        try:
            # Transform input text
            input_vector = self.vectorizer.transform([feedback_text])
            
            # Find nearest neighbors
            distances, indices = self.knn_model.kneighbors(input_vector, n_neighbors=min(top_k, len(self.feedback_texts)))
            
            recommendations = []
            for i, (dist, idx) in enumerate(zip(distances[0], indices[0])):
                similarity = 1.0 - dist  # Convert distance to similarity
                
                recommendations.append({
                    "similarity": float(similarity),
                    "category": self.categories[idx],
                    "topic": self.topics[idx],
                    "primary_emotion": self.emotions[idx],
                    "importance": self.importances[idx],
                    "confidence": self.confidences[idx],
                    "original_feedback": self.feedback_texts[idx][:200] + "..." if len(self.feedback_texts[idx]) > 200 else self.feedback_texts[idx]
                })
            
            return recommendations
        except Exception:
            return None
    
    def predict_category(
        self,
        feedback_text: str,
        use_weighted_average: bool = True
    ) -> Optional[CategorizationResult]:
        """
        Predict category based on similar historical feedbacks.
        
        Uses weighted voting from k nearest neighbors.
        """
        recommendations = self.recommend(feedback_text, top_k=5)
        if not recommendations:
            return None
        
        if use_weighted_average and len(recommendations) > 1:
            # Weighted voting by similarity
            category_weights: Dict[str, float] = {}
            emotion_weights: Dict[str, float] = {}
            importance_weights: Dict[str, float] = {}
            total_confidence = 0.0
            total_similarity = 0.0
            
            for rec in recommendations:
                weight = rec["similarity"]
                
                # Category voting
                category = rec["category"]
                category_weights[category] = category_weights.get(category, 0.0) + weight
                
                # Emotion voting
                emotion = rec["primary_emotion"]
                emotion_weights[emotion] = emotion_weights.get(emotion, 0.0) + weight
                
                # Importance voting
                importance = rec["importance"]
                importance_weights[importance] = importance_weights.get(importance, 0.0) + weight
                
                total_confidence += rec["confidence"] * weight
                total_similarity += weight
            
            # Get winner for each field
            best_category = max(category_weights, key=category_weights.get)
            best_emotion = max(emotion_weights, key=emotion_weights.get)
            best_importance = max(importance_weights, key=importance_weights.get)
            avg_confidence = total_confidence / total_similarity if total_similarity > 0 else 0.5
            
            return CategorizationResult(
                category=best_category,
                topic="",  # Topic varies too much to predict reliably
                primary_emotion=best_emotion,
                importance=best_importance,
                problem="",  # Problem is specific to each feedback
                confidence=min(avg_confidence, 0.85)  # Cap ML confidence
            )
        else:
            # Use best match
            best = recommendations[0]
            return CategorizationResult(
                category=best["category"],
                topic=best["topic"],
                primary_emotion=best["primary_emotion"],
                importance=best["importance"],
                problem="",
                confidence=min(best["confidence"], 0.85)
            )
    
    def save(self, customer_id: str, dataset_id: int) -> str:
        """Save the model state to disk."""
        if not self._is_fitted:
            self.fit()
        
        filename = f"model_{customer_id}_{dataset_id}.pkl"
        filepath = self.model_path / filename
        
        model_data = {
            "vectorizer": self.vectorizer,
            "knn_model": self.knn_model,
            "category_encoder": self.category_encoder,
            "emotion_encoder": self.emotion_encoder,
            "importance_encoder": self.importance_encoder,
            "feedback_texts": self.feedback_texts,
            "categories": self.categories,
            "topics": self.topics,
            "emotions": self.emotions,
            "importances": self.importances,
            "confidences": self.confidences,
            "is_fitted": self._is_fitted
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        return str(filepath)
    
    def load(self, customer_id: str, dataset_id: int) -> bool:
        """Load the model state from disk."""
        filename = f"model_{customer_id}_{dataset_id}.pkl"
        filepath = self.model_path / filename
        
        if not filepath.exists():
            return False
        
        try:
            with open(filepath, 'rb') as f:
                model_data = pickle.load(f)
            
            self.vectorizer = model_data["vectorizer"]
            self.knn_model = model_data["knn_model"]
            self.category_encoder = model_data["category_encoder"]
            self.emotion_encoder = model_data["emotion_encoder"]
            self.importance_encoder = model_data["importance_encoder"]
            self.feedback_texts = model_data["feedback_texts"]
            self.categories = model_data["categories"]
            self.topics = model_data["topics"]
            self.emotions = model_data["emotions"]
            self.importances = model_data["importances"]
            self.confidences = model_data["confidences"]
            self._is_fitted = model_data["is_fitted"]
            
            return True
        except Exception:
            return False
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the trained model."""
        return {
            "total_samples": len(self.feedback_texts),
            "unique_categories": len(set(self.categories)),
            "unique_emotions": len(set(self.emotions)),
            "unique_importances": len(set(self.importances)),
            "is_fitted": self._is_fitted,
            "avg_confidence": np.mean(self.confidences) if self.confidences else 0.0
        }


# Global recommender instance (in production, use per-customer instances)
global_recommender = MLRecommender()
