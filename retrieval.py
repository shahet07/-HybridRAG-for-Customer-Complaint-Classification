import pandas as pd
import numpy as np
import faiss
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

class HybridRetriever:
    def __init__(self, data_path="data.csv"):
        self.df = pd.read_csv(data_path)
        
        # 1. Initialize TF-IDF
        self.tfidf_vectorizer = TfidfVectorizer(stop_words='english')
        self.tfidf_matrix = self.tfidf_vectorizer.fit_transform(self.df['complaint_text'])
        
        # 2. Initialize FAISS for Sentence Transformers
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        self.embedding_dim = 384
        self.index = faiss.IndexFlatL2(self.embedding_dim)
        
        self._build_faiss_index()

    def _get_embedding(self, text):
        return self.embedding_model.encode(text)

    def _build_faiss_index(self):
        embeddings = self.embedding_model.encode(self.df['complaint_text'].tolist())
        embeddings_np = np.array(embeddings).astype('float32')
        self.index.add(embeddings_np)
        
    def semantic_search(self, query, k=5):
        query_emb = np.array([self._get_embedding(query)]).astype('float32')
        distances, indices = self.index.search(query_emb, k)
        return [
            {"score": float(1.0 / (1.0 + distances[0][i])), "index": int(indices[0][i])}
            for i in range(k)
        ]

    def keyword_search(self, query, k=5):
        query_vec = self.tfidf_vectorizer.transform([query])
        similarities = cosine_similarity(query_vec, self.tfidf_matrix).flatten()
        top_k_indices = similarities.argsort()[-k:][::-1]
        
        return [
            {"score": float(similarities[idx]), "index": int(idx)}
            for idx in top_k_indices
        ]
        
    def hybrid_search(self, query, k=5, semantic_weight=0.7, keyword_weight=0.3):
        sem_results = self.semantic_search(query, k=k*2)
        key_results = self.keyword_search(query, k=k*2)
        
        combined_scores = {}
        
        for res in sem_results:
            idx = res["index"]
            combined_scores[idx] = combined_scores.get(idx, 0) + res["score"] * semantic_weight
            
        for res in key_results:
            idx = res["index"]
            combined_scores[idx] = combined_scores.get(idx, 0) + res["score"] * keyword_weight
            
        sorted_indices = sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)[:k]
        
        results = []
        for idx, score in sorted_indices:
            row = self.df.iloc[idx]
            results.append({
                "complaint_text": row["complaint_text"],
                "category": row["category"],
                "urgency": row["urgency"],
                "resolution": row["resolution"],
                "score": score
            })
            
        return results
