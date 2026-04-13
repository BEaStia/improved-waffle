"""
Vector Store Manager using PGVECTOR.
Handles semantic search, deduplication, and similarity checks against existing data.
"""
import asyncio
from typing import List, Optional, Tuple
from pgvector.asyncpg import register_vector
import asyncpg
from src.config import settings
from src.models import FeedbackRequest, VectorSearchResult
import numpy as np

class VectorStoreManager:
    def __init__(self):
        self.pool: Optional[asyncpg.Pool] = None
        self._initialized = False

    async def initialize(self):
        if self._initialized:
            return
        
        await register_vector()
        dsn = f"postgresql://{settings.db_user}:{settings.db_password}@{settings.db_host}:{settings.db_port}/{settings.db_name}"
        
        self.pool = await asyncpg.create_pool(
            dsn=dsn,
            min_size=2,
            max_size=10,
            command_timeout=60
        )
        
        # Ensure table exists (simplified schema for demo)
        async with self.pool.acquire() as conn:
            await conn.execute("""
                CREATE TABLE IF NOT EXISTS feedback_embeddings (
                    id SERIAL PRIMARY KEY,
                    customer_id UUID,
                    dataset_id INTEGER,
                    feedback_text TEXT,
                    embedding vector(768), -- Assuming 768 dim, adjust to your model
                    category_label TEXT,
                    topic_label TEXT,
                    confidence_score FLOAT,
                    is_golden_sample BOOLEAN DEFAULT FALSE,
                    created_at TIMESTAMPTZ DEFAULT NOW()
                );
                
                CREATE INDEX IF NOT EXISTS idx_feedback_embedding 
                ON feedback_embeddings USING ivfflat (embedding vector_cosine_ops)
                WITH (lists = 100);
                
                CREATE INDEX IF NOT EXISTS idx_feedback_customer 
                ON feedback_embeddings (customer_id, dataset_id);
            """)
        
        self._initialized = True

    async def get_embedding(self, text: str) -> List[float]:
        """
        Generate embedding using a lightweight local model or API.
        For production, use a dedicated embedding service (e.g., sentence-transformers).
        Here we mock it or call a small model for demonstration.
        In real scenario: use sentence-transformers/all-MiniLM-L6-v2
        """
        # MOCK IMPLEMENTATION: Replace with actual model inference
        # from sentence_transformers import SentenceTransformer
        # model = SentenceTransformer('all-MiniLM-L6-v2')
        # embedding = model.encode(text)
        
        # Deterministic mock for demo stability
        np.random.seed(hash(text) % (2**32))
        embedding = np.random.randn(768).astype(float)
        # Normalize
        embedding = embedding / np.linalg.norm(embedding)
        return embedding.tolist()

    async def find_similar(
        self, 
        customer_id: str, 
        dataset_id: int, 
        query_text: str, 
        limit: int = 5,
        threshold: float = 0.85
    ) -> List[VectorSearchResult]:
        """Find similar historical feedbacks."""
        await self.initialize()
        query_embedding = await self.get_embedding(query_text)
        
        async with self.pool.acquire() as conn:
            rows = await conn.fetch("""
                SELECT id, feedback_text, category_label, topic_label, confidence_score, 
                       1 - (embedding <=> $1::vector) as similarity
                FROM feedback_embeddings
                WHERE customer_id = $2 AND dataset_id = $3
                ORDER BY embedding <=> $1::vector
                LIMIT $4
            """, query_embedding, customer_id, dataset_id, limit)
            
            results = []
            for row in rows:
                sim = float(row['similarity'])
                if sim >= threshold:
                    results.append(VectorSearchResult(
                        id=row['id'],
                        text=row['feedback_text'],
                        category=row['category_label'],
                        topic=row['topic_label'] if row['topic_label'] else "",
                        confidence=row['confidence_score'],
                        similarity=sim
                    ))
            return results

    async def is_duplicate(
        self, 
        customer_id: str, 
        dataset_id: int, 
        text: str, 
        threshold: float = 0.95
    ) -> Optional[VectorSearchResult]:
        """Check if exact or near-duplicate exists."""
        similar = await self.find_similar(customer_id, dataset_id, text, limit=1, threshold=threshold)
        return similar[0] if similar else None

    async def store_feedback(
        self,
        customer_id: str,
        dataset_id: int,
        text: str,
        category: str,
        topic: str,
        confidence: float,
        is_golden: bool = False
    ):
        """Store feedback with embedding for future retrieval."""
        await self.initialize()
        embedding = await self.get_embedding(text)
        
        async with self.pool.acquire() as conn:
            await conn.execute("""
                INSERT INTO feedback_embeddings 
                (customer_id, dataset_id, feedback_text, embedding, category_label, topic_label, confidence_score, is_golden_sample)
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
            """, customer_id, dataset_id, text, embedding, category, topic, confidence, is_golden)

    async def get_golden_dataset(self, customer_id: str, dataset_id: int) -> List[dict]:
        """Retrieve golden samples for evaluation."""
        await self.initialize()
        async with self.pool.acquire() as conn:
            rows = await conn.fetch("""
                SELECT feedback_text, category_label, topic_label
                FROM feedback_embeddings
                WHERE customer_id = $1 AND dataset_id = $2 AND is_golden_sample = TRUE
            """, customer_id, dataset_id)
            return [dict(r) for r in rows]

vector_store = VectorStoreManager()
