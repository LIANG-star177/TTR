import os
import json
import numpy as np
import torch
from typing import List, Dict, Any, Optional, Union
from sentence_transformers import SentenceTransformer
import faiss
import logging
from dataclasses import dataclass

from verl.utils.reward_score import RewardScore

logger = logging.getLogger(__name__)

@dataclass
class LegalRetrievalConfig:
    """Configuration for legal retrieval reward manager"""
    model_name: str = "BAAI/bge-m3"
    law_articles_path: str = ""
    hit_reward: float = 1.0
    miss_penalty: float = -0.5
    overlong_penalty: float = -1.0
    max_length: int = 512
    top_k: int = 5
    similarity_threshold: float = 0.7
    device: str = "cuda"
    batch_size: int = 32

class LegalRetrievalRewardManager:
    """
    Reward manager for legal document retrieval task.
    Uses BGE-M3 model for encoding and FAISS for similarity search.
    """
    
    def __init__(self, config: LegalRetrievalConfig):
        self.config = config
        
        # Initialize BGE-M3 model
        logger.info(f"Loading BGE-M3 model: {config.model_name}")
        self.encoder = SentenceTransformer(config.model_name, device=config.device)
        
        # Load law articles and build index
        self.law_articles = []
        self.law_embeddings = None
        self.faiss_index = None
        
        if config.law_articles_path and os.path.exists(config.law_articles_path):
            self._load_law_articles(config.law_articles_path)
            self._build_faiss_index()
        else:
            logger.warning(f"Law articles path not found: {config.law_articles_path}")
    
    def _load_law_articles(self, path: str):
        """Load law articles from file"""
        logger.info(f"Loading law articles from: {path}")
        
        if path.endswith('.json'):
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                if isinstance(data, list):
                    self.law_articles = data
                elif isinstance(data, dict) and 'law_articles' in data:
                    self.law_articles = data['law_articles']
                else:
                    raise ValueError("Invalid law articles format")
        
        elif path.endswith('.jsonl'):
            with open(path, 'r', encoding='utf-8') as f:
                for line in f:
                    item = json.loads(line.strip())
                    if 'law_articles' in item:
                        self.law_articles.extend(item['law_articles'])
                    elif isinstance(item, str):
                        self.law_articles.append(item)
        
        logger.info(f"Loaded {len(self.law_articles)} law articles")
    
    def _build_faiss_index(self):
        """Build FAISS index for law articles"""
        if not self.law_articles:
            logger.warning("No law articles to index")
            return
        
        logger.info("Encoding law articles with BGE-M3...")
        
        # Encode law articles in batches
        all_embeddings = []
        batch_size = self.config.batch_size
        
        for i in range(0, len(self.law_articles), batch_size):
            batch = self.law_articles[i:i+batch_size]
            embeddings = self.encoder.encode(batch, convert_to_tensor=True, normalize_embeddings=True)
            all_embeddings.append(embeddings.cpu().numpy())
        
        # Concatenate all embeddings
        self.law_embeddings = np.vstack(all_embeddings).astype(np.float32)
        
        # Build FAISS index
        dimension = self.law_embeddings.shape[1]
        logger.info(f"Building FAISS index with dimension: {dimension}")
        
        # Use GPU index if available
        if torch.cuda.is_available() and self.config.device == "cuda":
            # Create GPU index
            res = faiss.StandardGpuResources()
            index_flat = faiss.IndexFlatIP(dimension)  # Inner product for cosine similarity
            self.faiss_index = faiss.index_cpu_to_gpu(res, 0, index_flat)
        else:
            self.faiss_index = faiss.IndexFlatIP(dimension)
        
        # Add embeddings to index
        self.faiss_index.add(self.law_embeddings)
        logger.info(f"FAISS index built with {self.faiss_index.ntotal} vectors")
    
    def _retrieve_similar_articles(self, query: str, top_k: int = None) -> List[Dict]:
        """Retrieve similar law articles for a query"""
        if self.faiss_index is None:
            logger.warning("FAISS index not built")
            return []
        
        if top_k is None:
            top_k = self.config.top_k
        
        # Encode query
        query_embedding = self.encoder.encode([query], convert_to_tensor=True, normalize_embeddings=True)
        query_embedding = query_embedding.cpu().numpy().astype(np.float32)
        
        # Search in FAISS index
        scores, indices = self.faiss_index.search(query_embedding, top_k)
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(self.law_articles):
                results.append({
                    'article': self.law_articles[idx],
                    'similarity': float(score),
                    'index': int(idx)
                })
        
        return results
    
    def _calculate_reward(self, query: str, rewritten_query: str, ground_truth_articles: List[str]) -> float:
        """Calculate reward based on retrieval performance"""
        
        # Check for overlong responses
        if len(rewritten_query) > self.config.max_length:
            return self.config.overlong_penalty
        
        # Retrieve similar articles using rewritten query
        retrieved_results = self._retrieve_similar_articles(rewritten_query, self.config.top_k)
        
        if not retrieved_results:
            return self.config.miss_penalty
        
        # Check if any ground truth articles are retrieved
        retrieved_articles = [result['article'] for result in retrieved_results]
        
        # Simple exact match check (can be improved with semantic similarity)
        hit = False
        for gt_article in ground_truth_articles:
            for retrieved_article in retrieved_articles:
                # Simple substring matching (can be improved)
                if gt_article.strip() in retrieved_article or retrieved_article in gt_article.strip():
                    hit = True
                    break
            if hit:
                break
        
        # Alternative: use similarity threshold
        if not hit and retrieved_results:
            max_similarity = max(result['similarity'] for result in retrieved_results)
            if max_similarity >= self.config.similarity_threshold:
                hit = True
        
        return self.config.hit_reward if hit else self.config.miss_penalty
    
    def get_reward_score(
        self,
        prompts: List[str],
        responses: List[str],
        metadata: Optional[List[Dict[str, Any]]] = None
    ) -> List[RewardScore]:
        """
        Calculate reward scores for legal retrieval task
        
        Args:
            prompts: List of input prompts (original queries)
            responses: List of model responses (rewritten queries)
            metadata: List of metadata containing ground truth law articles
        
        Returns:
            List of RewardScore objects
        """
        if metadata is None:
            logger.warning("No metadata provided, using zero rewards")
            return [RewardScore(reward=0.0) for _ in responses]
        
        reward_scores = []
        
        for i, (prompt, response, meta) in enumerate(zip(prompts, responses, metadata)):
            try:
                # Extract original query and ground truth articles from metadata
                original_query = meta.get('query', prompt)
                ground_truth_articles = meta.get('law_articles', [])
                
                if not ground_truth_articles:
                    logger.warning(f"No ground truth articles for sample {i}")
                    reward = self.config.miss_penalty
                else:
                    reward = self._calculate_reward(original_query, response, ground_truth_articles)
                
                reward_scores.append(RewardScore(reward=reward))
                
            except Exception as e:
                logger.error(f"Error calculating reward for sample {i}: {e}")
                reward_scores.append(RewardScore(reward=self.config.miss_penalty))
        
        return reward_scores
    
    def get_reward_score_batch(
        self,
        prompts: List[str],
        responses: List[str],
        metadata: Optional[List[Dict[str, Any]]] = None
    ) -> List[RewardScore]:
        """Batch version of get_reward_score"""
        return self.get_reward_score(prompts, responses, metadata)

def create_legal_retrieval_reward_manager(config_dict: Dict[str, Any]) -> LegalRetrievalRewardManager:
    """Factory function to create legal retrieval reward manager"""
    config = LegalRetrievalConfig(**config_dict)
    return LegalRetrievalRewardManager(config) 