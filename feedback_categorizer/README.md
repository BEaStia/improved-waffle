# Feedback Categorization Service v2.0

AI-powered feedback categorization with **Smart Router**, **Active Learning**, **Vector Store (PGVECTOR)**, and **Golden Dataset** evaluation.

## 🚀 Key Features

### Smart LLM Router
- Automatic model selection based on feedback complexity
- Cost optimization (uses cheaper models for simple tasks)
- Fallback chain for reliability
- Supports OpenAI, Anthropic, YandexGPT

### Vector Store & Deduplication
- PGVECTOR integration for semantic search
- Duplicate detection (95% similarity threshold)
- Historical feedback retrieval for context

### Active Learning Loop
- Automatically queues low-confidence predictions
- Prioritizes by uncertainty score
- Human-in-the-loop labeling interface
- Export labeled data for retraining

### Golden Dataset & Evaluation
- Mark samples as ground truth
- Track accuracy metrics (exact match, L1, L2, F1)
- Trend analysis over time
- Langfuse integration for observability

### Business Priority Scoring
- Customizable weights per customer
- Emotion-aware prioritization
- Critical outcome detection
- SLA recommendations (P0-P3)

## 📁 Project Structure

```
feedback_categorizer/
├── src/
│   ├── api.py              # FastAPI endpoints
│   ├── service.py          # Main orchestration
│   ├── smart_router.py     # LLM routing logic
│   ├── vector_store.py     # PGVECTOR integration
│   ├── active_learning.py  # Active learning queue
│   ├── golden_dataset.py   # Evaluation metrics
│   ├── llm_providers.py    # OpenAI/Anthropic/Yandex
│   ├── ml_recommender.py   # TF-IDF + KNN
│   ├── priority_calculator.py  # Priority scoring
│   ├── models.py           # Pydantic schemas
│   └── config.py           # Settings management
├── examples/
│   └── usage_examples.py   # Usage examples
├── requirements.txt
├── .env.example
└── README.md
```

## 🔧 Setup

### 1. Install Dependencies
```bash
cd feedback_categorizer
pip install -r requirements.txt
```

### 2. Configure Environment
```bash
cp .env.example .env
# Edit .env with your API keys and database credentials
```

### 3. Setup PostgreSQL with PGVECTOR
```sql
CREATE DATABASE feedback_db;
\c feedback_db;
CREATE EXTENSION IF NOT EXISTS vector;
```

### 4. Run the Service
```bash
python -m uvicorn src.api:app --reload --host 0.0.0.0 --port 8000
```

## 📡 API Endpoints

### Core
- `POST /categorize` - Categorize single feedback
- `POST /categorize/batch` - Batch categorization

### Golden Dataset
- `POST /golden/mark` - Mark sample as ground truth
- `POST /evaluate` - Evaluate model accuracy
- `GET /evaluation/summary` - Get evaluation trends

### Active Learning
- `GET /active-learning/queue` - Get samples needing labels
- `POST /active-learning/label` - Submit human label
- `GET /active-learning/stats` - Queue statistics
- `GET /active-learning/training-data` - Export for retraining

### Vector Store
- `GET /vector/search` - Semantic similarity search
- `GET /vector/duplicate-check` - Check for duplicates

### Configuration
- `POST /priority/configure/{customer_id}` - Custom priority weights

## 💡 Usage Example

```python
import httpx
import uuid

async def categorize_feedback():
    async with httpx.AsyncClient() as client:
        response = await client.post(
            "http://localhost:8000/categorize",
            json={
                "customer_id": str(uuid.uuid4()),
                "dataset_id": 1,
                "feedback_text": "Курьер опоздал на 2 часа, заказ холодный",
                "company_context": {
                    "industry": "food_delivery",
                    "critical_outcomes": ["customer_churn", "refund_request"]
                }
            }
        )
        result = response.json()
        print(f"Category: {result['category']}")
        print(f"Priority: {result['priority_level']} (SLA: {result['sla_hours']}h)")
```

## 🎯 Smart Router Logic

| Complexity | Model Tier | Example Models | Use Case |
|------------|-----------|----------------|----------|
| Simple | FAST | Haiku, GPT-4o-mini | Clear feedback, golden match |
| Moderate | BALANCED | Sonnet, GPT-4o-mini | Some ambiguity |
| Complex | PREMIUM | Claude-3.5, GPT-4o | Novel patterns, multi-topic |
| Critical | PREMIUM | Claude-3.5, GPT-4o | High-stakes, low confidence |

## 📊 Metrics Tracked in Langfuse

- Categorization latency
- Model selection decisions
- Confidence distributions
- Cache hit rates (duplicates/golden)
- Active learning queue growth
- Accuracy trends over time

## 🔄 Active Learning Workflow

1. Low-confidence prediction (< 0.75) → Added to queue
2. Human reviewer labels via `/active-learning/label`
3. Accumulate 100+ labeled samples
4. Export via `/active-learning/training-data`
5. Retrain ML recommender or fine-tune model
6. Re-evaluate against golden dataset

## 🎛️ Priority Configuration

```json
{
  "importance_multipliers": {"critical": 3.0, "important": 2.0, "nice-to-have": 1.0},
  "emotion_weights": {"anger": 1.5, "frustration": 1.3, "fear": 1.4},
  "category_boosts": {"Безопасность": 1.5, "Платежи": 1.3},
  "critical_outcome_patterns": ["вернусь к конкурентам", "отменю подписку"]
}
```

## 🚀 Production Checklist

- [ ] Configure production database connection pool
- [ ] Set up Langfuse cloud or self-hosted
- [ ] Configure rate limiting per customer
- [ ] Enable request/response logging
- [ ] Set up monitoring alerts (latency, error rates)
- [ ] Configure backup strategy for PGVECTOR
- [ ] Implement CI/CD pipeline
- [ ] Set up A/B testing for model comparisons

## 📈 Performance Targets

- **Latency**: < 500ms p95 (with caching), < 2s p95 (LLM call)
- **Accuracy**: > 85% exact match on golden dataset
- **Throughput**: 100+ requests/second (batch mode)
- **Cost**: 40-60% reduction via Smart Router vs static model

---

Built with ❤️ using FastAPI, PGVECTOR, Langfuse, and multiple LLM providers.
