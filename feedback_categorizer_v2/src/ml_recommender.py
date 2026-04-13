"""
ML-рекомендатель категорий на основе исторических данных.
Использует TF-IDF + KNN для поиска похожих фидбеков и предложения категорий.
"""
import numpy as np
from typing import List, Dict, Optional, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from collections import defaultdict

from .models import FeedbackInput, CategorizationResult, CategoryHierarchy


class MLRecommender:
    """
    ML-модель для рекомендации категорий на основе похожих фидбеков.
    
    Использует TF-IDF векторизацию текста и KNN для поиска ближайших соседей.
    Помогает ускорить категоризацию и повысить консистентность.
    """
    
    def __init__(self, n_neighbors: int = 5, vectorizer_params: Optional[Dict] = None):
        """
        Инициализация рекомендателя.
        
        Args:
            n_neighbors: Количество соседей для KNN
            vectorizer_params: Параметры для TfidfVectorizer
        """
        self.n_neighbors = n_neighbors
        self.vectorizer_params = vectorizer_params or {
            'max_features': 5000,
            'ngram_range': (1, 2),
            'min_df': 1,
            'max_df': 0.95,
            'stop_words': None  # Можно установить 'russian' для русского языка
        }
        
        self.vectorizer = TfidfVectorizer(**self.vectorizer_params)
        self.knn_model = NearestNeighbors(n_neighbors=n_neighbors, metric='cosine')
        
        # Хранилище обученных данных
        self.training_texts: List[str] = []
        self.training_categories: List[CategoryHierarchy] = []
        self.is_fitted = False
    
    def fit(
        self,
        texts: List[str],
        categories: List[CategoryHierarchy]
    ) -> "MLRecommender":
        """
        Обучает модель на исторических данных.
        
        Args:
            texts: Список текстов фидбеков
            categories: Список соответствующих категорий
            
        Returns:
            Self для цепочки вызовов
        """
        if len(texts) != len(categories):
            raise ValueError("Texts and categories must have the same length")
        
        if len(texts) < self.n_neighbors:
            # Недостаточно данных для обучения
            self.training_texts = texts
            self.training_categories = categories
            self.is_fitted = False
            return self
        
        self.training_texts = texts
        self.training_categories = categories
        
        # Векторизация текстов
        tfidf_matrix = self.vectorizer.fit_transform(texts)
        
        # Обучение KNN
        self.knn_model.fit(tfidf_matrix)
        self.is_fitted = True
        
        return self
    
    def add_feedback(
        self,
        text: str,
        category: CategoryHierarchy
    ) -> None:
        """
        Добавляет один фидбек в обучающую выборку (инкрементальное обновление).
        
        Args:
            text: Текст фидбека
            category: Категория фидбека
        """
        self.training_texts.append(text)
        self.training_categories.append(category)
        
        # Переобучаем модель если достаточно данных
        if len(self.training_texts) >= self.n_neighbors:
            self.fit(self.training_texts, self.training_categories)
    
    def recommend(
        self,
        feedback: FeedbackInput,
        top_k: int = 3
    ) -> List[Tuple[CategoryHierarchy, float]]:
        """
        Рекомендует категории для нового фидбека на основе похожих.
        
        Args:
            feedback: Входной фидбек
            top_k: Количество рекомендаций
            
        Returns:
            Список кортежей (категория, схожесть)
        """
        if not self.is_fitted or len(self.training_texts) < self.n_neighbors:
            # Если модель не обучена, используем простое голосование по всем данным
            return self._simple_recommend(feedback, top_k)
        
        # Векторизуем новый текст
        try:
            new_vector = self.vectorizer.transform([feedback.text])
        except ValueError:
            # Словарь векторизатора не содержит слов из нового текста
            return self._simple_recommend(feedback, top_k)
        
        # Находим ближайших соседей
        distances, indices = self.knn_model.kneighbors(new_vector, n_neighbors=top_k)
        
        recommendations = []
        for i, (dist, idx) in enumerate(zip(distances[0], indices[0])):
            similarity = 1.0 - dist  # Косинусная схожесть
            category = self.training_categories[idx]
            recommendations.append((category, similarity))
        
        return recommendations
    
    def _simple_recommend(
        self,
        feedback: FeedbackInput,
        top_k: int
    ) -> List[Tuple[CategoryHierarchy, float]]:
        """
        Простая рекомендация без обученной модели (по всем данным).
        
        Args:
            feedback: Входной фидбек
            top_k: Количество рекомендаций
            
        Returns:
            Список кортежей (категория, схожесть)
        """
        if not self.training_texts:
            return []
        
        # Используем простой TF-IDF без предварительного обучения
        all_texts = self.training_texts + [feedback.text]
        
        try:
            temp_vectorizer = TfidfVectorizer(**self.vectorizer_params)
            tfidf_matrix = temp_vectorizer.fit_transform(all_texts)
            
            # Последний вектор - это наш новый фидбек
            new_vector = tfidf_matrix[-1]
            training_vectors = tfidf_matrix[:-1]
            
            # Вычисляем схожесть со всеми
            similarities = []
            for i, train_vec in enumerate(training_vectors):
                sim = (new_vector @ train_vec.T).toarray()[0][0]
                similarities.append((self.training_categories[i], float(sim)))
            
            # Сортируем по схожести
            similarities.sort(key=lambda x: x[1], reverse=True)
            return similarities[:top_k]
            
        except Exception:
            return []
    
    def get_suggested_category(
        self,
        feedback: FeedbackInput,
        confidence_threshold: float = 0.7
    ) -> Optional[CategoryHierarchy]:
        """
        Возвращает рекомендуемую категорию если уверенность выше порога.
        
        Args:
            feedback: Входной фидбек
            confidence_threshold: Порог уверенности
            
        Returns:
            Рекомендуемая категория или None
        """
        recommendations = self.recommend(feedback, top_k=3)
        
        if not recommendations:
            return None
        
        best_category, best_similarity = recommendations[0]
        
        if best_similarity >= confidence_threshold:
            return best_category
        
        return None
    
    def get_category_statistics(self) -> Dict[str, any]:
        """
        Возвращает статистику по категориям в обучающей выборке.
        
        Returns:
            Словарь со статистикой
        """
        if not self.training_categories:
            return {}
        
        l1_counts = defaultdict(int)
        l2_counts = defaultdict(int)
        l3_counts = defaultdict(int)
        
        for cat in self.training_categories:
            l1_counts[cat.level1_domain] += 1
            l2_counts[f"{cat.level1_domain} > {cat.level2_process}"] += 1
            l3_counts[cat.to_string()] += 1
        
        return {
            "total_samples": len(self.training_categories),
            "unique_l1_domains": len(l1_counts),
            "unique_l2_processes": len(l2_counts),
            "unique_l3_outcomes": len(l3_counts),
            "l1_distribution": dict(l1_counts),
            "most_common_l1": max(l1_counts.items(), key=lambda x: x[1]) if l1_counts else None,
            "most_common_l3": max(l3_counts.items(), key=lambda x: x[1]) if l3_counts else None
        }
    
    def save_training_data(self, filepath: str) -> None:
        """
        Сохраняет обучающие данные в файл.
        
        Args:
            filepath: Путь к файлу
        """
        import json
        
        data = {
            "texts": self.training_texts,
            "categories": [cat.to_string() for cat in self.training_categories]
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    
    def load_training_data(self, filepath: str) -> "MLRecommender":
        """
        Загружает обучающие данные из файла и переобучает модель.
        
        Args:
            filepath: Путь к файлу
            
        Returns:
            Self для цепочки вызовов
        """
        import json
        
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        texts = data["texts"]
        categories = [CategoryHierarchy.from_string(cat_str) for cat_str in data["categories"]]
        
        return self.fit(texts, categories)
