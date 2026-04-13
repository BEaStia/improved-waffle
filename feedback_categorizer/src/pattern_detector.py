"""
Pattern Detector - detects new/unseen issue patterns using clustering and similarity.

Features:
- TF-IDF based similarity detection
- Clustering for pattern grouping
- New pattern detection with confidence scores
- Pattern evolution tracking over time
"""
import numpy as np
from typing import Dict, List, Optional, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import DBSCAN
from sklearn.metrics.pairwise import cosine_similarity
from datetime import datetime, timedelta
from collections import defaultdict
import hashlib


class PatternCluster:
    """Represents a cluster of similar feedback patterns."""
    
    def __init__(self, cluster_id: str, representative_text: str, size: int):
        self.cluster_id = cluster_id
        self.representative_text = representative_text
        self.size = size
        self.first_seen = datetime.now()
        self.last_seen = datetime.now()
        self.feedback_ids: List[str] = []
        self.categories: Dict[str, int] = defaultdict(int)
        self.emotions: Dict[str, int] = defaultdict(int)
    
    def add_feedback(self, feedback_id: str, text: str, category: str, emotion: str):
        """Add feedback to this cluster."""
        self.feedback_ids.append(feedback_id)
        self.categories[category] += 1
        self.emotions[emotion] += 1
        self.last_seen = datetime.now()
        self.size = len(self.feedback_ids)
    
    def get_dominant_category(self) -> str:
        """Get the most common category in this cluster."""
        if not self.categories:
            return ""
        return max(self.categories.items(), key=lambda x: x[1])[0]
    
    def get_dominant_emotion(self) -> str:
        """Get the most common emotion in this cluster."""
        if not self.emotions:
            return ""
        return max(self.emotions.items(), key=lambda x: x[1])[0]
    
    def to_dict(self) -> Dict:
        """Convert to dictionary representation."""
        return {
            "cluster_id": self.cluster_id,
            "representative_text": self.representative_text,
            "size": self.size,
            "first_seen": self.first_seen.isoformat(),
            "last_seen": self.last_seen.isoformat(),
            "dominant_category": self.get_dominant_category(),
            "dominant_emotion": self.get_dominant_emotion(),
            "category_distribution": dict(self.categories),
            "emotion_distribution": dict(self.emotions)
        }


class PatternDetector:
    """
    Detects new and emerging patterns in feedback data.
    
    Uses TF-IDF vectorization and cosine similarity to:
    - Group similar feedback into clusters
    - Identify new patterns that don't match existing clusters
    - Track pattern frequency and evolution
    """
    
    def __init__(
        self,
        similarity_threshold: float = 0.75,
        min_cluster_size: int = 3,
        max_clusters: int = 100
    ):
        self.similarity_threshold = similarity_threshold
        self.min_cluster_size = min_cluster_size
        self.max_clusters = max_clusters
        
        # Storage
        self.clusters: Dict[str, PatternCluster] = {}
        self.unclustered_feedback: List[Dict] = []
        
        # Vectorizer (fitted on existing data)
        self.vectorizer = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            stop_words=None,  # Custom stop words can be added
            lowercase=True
        )
        self.is_fitted = False
        self.corpus_texts: List[str] = []
    
    def fit(self, texts: List[str]) -> None:
        """Fit the vectorizer on existing corpus."""
        if not texts:
            return
        
        self.corpus_texts = texts
        self.vectorizer.fit(texts)
        self.is_fitted = True
    
    def detect_new_pattern(
        self,
        new_text: str,
        existing_categories: Optional[List[str]] = None
    ) -> Tuple[bool, float, Optional[str]]:
        """
        Check if a new feedback represents a new pattern.
        
        Args:
            new_text: The feedback text to analyze
            existing_categories: Optional list of existing category strings
            
        Returns:
            Tuple of (is_new_pattern, confidence_score, matched_cluster_id)
        """
        if not self.is_fitted or not self.corpus_texts:
            # No existing data - everything is new
            return True, 0.95, None
        
        # Vectorize new text
        try:
            new_vector = self.vectorizer.transform([new_text])
        except Exception:
            # Fallback if vocabulary mismatch
            return True, 0.8, None
        
        # Calculate similarity with existing corpus
        existing_vectors = self.vectorizer.transform(self.corpus_texts)
        similarities = cosine_similarity(new_vector, existing_vectors)[0]
        
        max_similarity = max(similarities) if len(similarities) > 0 else 0.0
        max_sim_index = np.argmax(similarities) if len(similarities) > 0 else -1
        
        # Determine if it's a new pattern
        is_new = max_similarity < self.similarity_threshold
        
        if is_new:
            confidence = 1.0 - max_similarity  # Higher confidence when less similar
            return True, round(confidence, 3), None
        else:
            # Find matching cluster if exists
            matched_cluster = self._find_matching_cluster(new_text)
            return False, round(max_similarity, 3), matched_cluster
    
    def _find_matching_cluster(self, text: str) -> Optional[str]:
        """Find the cluster that best matches this text."""
        if not self.clusters:
            return None
        
        best_match = None
        best_score = 0.0
        
        for cluster_id, cluster in self.clusters.items():
            # Compare with representative text
            try:
                vec1 = self.vectorizer.transform([text])
                vec2 = self.vectorizer.transform([cluster.representative_text])
                similarity = cosine_similarity(vec1, vec2)[0][0]
                
                if similarity > best_score:
                    best_score = similarity
                    best_match = cluster_id
            except Exception:
                continue
        
        return best_match if best_score >= self.similarity_threshold else None
    
    def add_feedback(
        self,
        feedback_id: str,
        text: str,
        category: str,
        emotion: str
    ) -> Dict:
        """
        Add feedback and update clustering.
        
        Returns:
            Dict with clustering result
        """
        # Check if new pattern
        is_new, confidence, matched_cluster = self.detect_new_pattern(text)
        
        if is_new:
            # Add to unclustered for now
            self.unclustered_feedback.append({
                "feedback_id": feedback_id,
                "text": text,
                "category": category,
                "emotion": emotion,
                "timestamp": datetime.now()
            })
            
            # Try to form new clusters periodically
            if len(self.unclustered_feedback) >= self.min_cluster_size:
                self._recluster_unclustered()
            
            return {
                "is_new_pattern": True,
                "confidence": confidence,
                "cluster_id": None,
                "action": "added_to_unclustered"
            }
        else:
            # Add to existing cluster
            if matched_cluster and matched_cluster in self.clusters:
                self.clusters[matched_cluster].add_feedback(
                    feedback_id, text, category, emotion
                )
                return {
                    "is_new_pattern": False,
                    "confidence": confidence,
                    "cluster_id": matched_cluster,
                    "action": "added_to_existing_cluster"
                }
            
            # Create new cluster if no match but similar enough
            return {
                "is_new_pattern": False,
                "confidence": confidence,
                "cluster_id": None,
                "action": "similar_to_existing_but_no_cluster"
            }
    
    def _recluster_unclustered(self) -> None:
        """Attempt to form new clusters from unclustered feedback."""
        if len(self.unclustered_feedback) < self.min_cluster_size:
            return
        
        # Extract texts
        texts = [fb["text"] for fb in self.unclustered_feedback]
        
        # Re-fit vectorizer if needed
        all_texts = self.corpus_texts + texts
        self.fit(all_texts)
        
        # Vectorize
        vectors = self.vectorizer.transform(texts)
        
        # Calculate similarity matrix
        similarity_matrix = cosine_similarity(vectors)
        
        # Use DBSCAN for clustering
        db = DBSCAN(
            eps=1.0 - self.similarity_threshold,
            min_samples=self.min_cluster_size,
            metric="precomputed"
        )
        
        # Convert similarity to distance
        distance_matrix = 1.0 - similarity_matrix
        labels = db.fit_predict(distance_matrix)
        
        # Form clusters
        cluster_groups = defaultdict(list)
        for idx, label in enumerate(labels):
            if label != -1:  # Not noise
                cluster_groups[label].append(self.unclustered_feedback[idx])
        
        # Create new PatternClusters
        for cluster_label, members in cluster_groups.items():
            if len(members) >= self.min_cluster_size and len(self.clusters) < self.max_clusters:
                cluster_id = f"cluster_{len(self.clusters) + 1}"
                representative = members[0]["text"]  # First member as representative
                
                new_cluster = PatternCluster(
                    cluster_id=cluster_id,
                    representative_text=representative,
                    size=len(members)
                )
                
                # Add all members
                for member in members:
                    new_cluster.add_feedback(
                        member["feedback_id"],
                        member["text"],
                        member["category"],
                        member["emotion"]
                    )
                
                self.clusters[cluster_id] = new_cluster
        
        # Remove clustered feedback from unclustered
        clustered_ids = set()
        for cluster in self.clusters.values():
            clustered_ids.update(cluster.feedback_ids)
        
        self.unclustered_feedback = [
            fb for fb in self.unclustered_feedback 
            if fb["feedback_id"] not in clustered_ids
        ]
    
    def get_emerging_patterns(
        self, 
        time_window_hours: int = 24,
        min_growth_rate: float = 0.2
    ) -> List[Dict]:
        """
        Identify patterns that are growing rapidly.
        
        Args:
            time_window_hours: Time window to analyze
            min_growth_rate: Minimum growth rate to consider "emerging"
            
        Returns:
            List of emerging pattern info
        """
        emerging = []
        now = datetime.now()
        cutoff = now - timedelta(hours=time_window_hours)
        
        for cluster in self.clusters.values():
            # Count recent additions
            recent_count = sum(
                1 for fb_id in cluster.feedback_ids
                # In real implementation, would track timestamps per feedback
            )
            
            # Simple heuristic: if cluster grew significantly, it's emerging
            if cluster.size >= self.min_cluster_size * 2:
                growth_rate = recent_count / cluster.size if cluster.size > 0 else 0
                
                if growth_rate >= min_growth_rate:
                    emerging.append({
                        "cluster_id": cluster.cluster_id,
                        "representative_text": cluster.representative_text,
                        "size": cluster.size,
                        "growth_rate": round(growth_rate, 2),
                        "dominant_category": cluster.get_dominant_category(),
                        "urgency": "high" if growth_rate > 0.5 else "medium"
                    })
        
        # Sort by growth rate
        emerging.sort(key=lambda x: x["growth_rate"], reverse=True)
        return emerging
    
    def get_pattern_statistics(self) -> Dict:
        """Get overall pattern statistics."""
        total_feedback = sum(c.size for c in self.clusters.values()) + len(self.unclustered_feedback)
        
        return {
            "total_clusters": len(self.clusters),
            "total_feedback_processed": total_feedback,
            "unclustered_count": len(self.unclustered_feedback),
            "average_cluster_size": round(total_feedback / len(self.clusters), 2) if self.clusters else 0,
            "largest_cluster_size": max((c.size for c in self.clusters.values()), default=0),
            "clusters_by_size": {
                "small": sum(1 for c in self.clusters.values() if c.size < 5),
                "medium": sum(1 for c in self.clusters.values() if 5 <= c.size < 20),
                "large": sum(1 for c in self.clusters.values() if c.size >= 20)
            }
        }
    
    def reset(self) -> None:
        """Reset all state."""
        self.clusters = {}
        self.unclustered_feedback = []
        self.corpus_texts = []
        self.is_fitted = False
