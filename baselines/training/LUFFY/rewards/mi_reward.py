import torch
import numpy as np
from typing import Dict, Any, List
from rank_bm25 import BM25Okapi
import jieba
import logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
import random
from typing import List, Union
import torch
import logging
from deepscaler.rewards import RewardConfig, RewardFn, RewardInput, RewardOutput, RewardType
from deepscaler.utils import  process_llm_output, format_reward, cooccurrence_reward
from deepscaler.rewards.topk_eva import init_knowledge_base, LocalDocQA

class MIRetrievalReward:
    """
    Mutual Information based Retrieval Reward with Hard Negative Sampling
    Based on existing LocalDocQA implementation
    """
    
    def __init__(self, 
                preloaded_components=None,
                 hard_negative_k: int = 8,
                 temperature: float = 0.1,
                 alpha: float = 0.7,  # dense vs sparse weight
                 ):
        self.hard_negative_k = hard_negative_k
        self.temperature = temperature
        self.alpha = alpha
        
        # 使用预加载的组件
        self.device = preloaded_components['device']
        self.local_doc_qa = preloaded_components['local_doc_qa']
        self.vector_store = preloaded_components['vector_store']
        self.documents = preloaded_components['documents']
        self.doc_ids = preloaded_components['doc_ids']
        self.doc_to_index = preloaded_components['doc_to_index']
        self.bm25 = preloaded_components['bm25']
        
        logging.info(f"MIRetrievalReward initialized with {len(self.documents)} pre-loaded documents")
    
    def _get_hard_negatives_hybrid(self, query: str, positive_doc_ids: List[str]) -> List[int]:
        """
        Sample hard negatives using hybrid strategy:
        - k/2 from BM25 hard negatives (challenging)
        - k/2 from random negatives (diversity)
        """
        # Calculate split
        bm25_count = self.hard_negative_k // 2
        random_count = self.hard_negative_k - bm25_count
        
        # Get positive document indices
        positive_indices = []
        for doc_id in positive_doc_ids:
            if doc_id in self.doc_to_index:
                positive_indices.append(self.doc_to_index[doc_id])
        
        positive_indices_set = set(positive_indices)
        
        # Part 1: BM25 hard negatives
        query_tokens = query.lower().split()
        bm25_scores = self.bm25.get_scores(query_tokens)
        
        # Mask out positive documents
        bm25_scores_masked = bm25_scores.copy()
        for pos_idx in positive_indices:
            bm25_scores_masked[pos_idx] = -np.inf
        
        # Get top BM25 hard negatives
        bm25_hard_negatives = np.argsort(bm25_scores_masked)[::-1][:bm25_count]
        bm25_hard_negatives = bm25_hard_negatives.tolist()
        
        # Part 2: Random negatives (excluding positives and BM25 selections)
        excluded_indices = positive_indices_set.union(set(bm25_hard_negatives))
        available_indices = [i for i in range(len(self.documents)) if i not in excluded_indices]
        
        # Sample random negatives
        if len(available_indices) >= random_count:
            random_negatives = random.sample(available_indices, random_count)
        else:
            # If not enough available indices, take all available
            random_negatives = available_indices
            # Pad with additional BM25 candidates if needed
            remaining_needed = random_count - len(random_negatives)
            if remaining_needed > 0:
                additional_bm25 = np.argsort(bm25_scores_masked)[::-1][bm25_count:bm25_count+remaining_needed]
                random_negatives.extend(additional_bm25.tolist())
        
        # Combine all hard negatives
        all_hard_negatives = bm25_hard_negatives + random_negatives
        
        # Shuffle to avoid any ordering bias
        random.shuffle(all_hard_negatives)
        
        return all_hard_negatives

    def _get_hard_negatives_adaptive(self, query: str, positive_doc_ids: List[str], 
                                    training_step: int = 0, total_steps: int = 10000) -> List[int]:
        """
        Adaptive hard negative sampling that changes strategy during training:
        - Early training: More random negatives for diversity
        - Later training: More BM25 hard negatives for challenge
        """
        # Calculate adaptive ratio based on training progress
        progress = min(training_step / total_steps, 1.0)
        
        # Early: 70% random, 30% BM25
        # Late: 30% random, 70% BM25
        bm25_ratio = 0.3 + 0.4 * progress  # 0.3 -> 0.7
        bm25_count = int(self.hard_negative_k * bm25_ratio)
        random_count = self.hard_negative_k - bm25_count
        
        # Get positive document indices
        positive_indices = []
        for doc_id in positive_doc_ids:
            if doc_id in self.doc_to_index:
                positive_indices.append(self.doc_to_index[doc_id])
        
        positive_indices_set = set(positive_indices)
        
        # BM25 hard negatives
        query_tokens = query.lower().split()
        bm25_scores = self.bm25.get_scores(query_tokens)
        
        bm25_scores_masked = bm25_scores.copy()
        for pos_idx in positive_indices:
            bm25_scores_masked[pos_idx] = -np.inf
        
        bm25_hard_negatives = np.argsort(bm25_scores_masked)[::-1][:bm25_count]
        bm25_hard_negatives = bm25_hard_negatives.tolist()
        
        # Random negatives
        excluded_indices = positive_indices_set.union(set(bm25_hard_negatives))
        available_indices = [i for i in range(len(self.documents)) if i not in excluded_indices]
        
        if len(available_indices) >= random_count:
            random_negatives = random.sample(available_indices, random_count)
        else:
            random_negatives = available_indices
            remaining_needed = random_count - len(random_negatives)
            if remaining_needed > 0:
                additional_bm25 = np.argsort(bm25_scores_masked)[::-1][bm25_count:bm25_count+remaining_needed]
                random_negatives.extend(additional_bm25.tolist())
        
        all_hard_negatives = bm25_hard_negatives + random_negatives
        random.shuffle(all_hard_negatives)
        
        return all_hard_negatives
    
    def _get_dense_scores_batch(self, query: str, doc_indices: List[int]) -> np.ndarray:
        """
        Get dense retrieval scores for specified documents using existing vector store
        """
        # Get query embedding
        query_embedding = self.local_doc_qa.embeddings.embed_query(query)
        
        # Get document embeddings from vector store
        # Since FAISS stores embeddings, we can retrieve them by index
        doc_texts = [self.documents[idx] for idx in doc_indices]
        doc_embeddings = self.local_doc_qa.embeddings.embed_documents(doc_texts)
        
        # Compute similarities
        query_embedding = np.array(query_embedding)
        doc_embeddings = np.array(doc_embeddings)
        
        # Normalize for cosine similarity
        query_norm = query_embedding / (np.linalg.norm(query_embedding) + 1e-8)
        doc_norms = doc_embeddings / (np.linalg.norm(doc_embeddings, axis=1, keepdims=True) + 1e-8)
        
        similarities = np.dot(doc_norms, query_norm)
        
        return similarities
    
    def _get_sparse_scores_batch(self, query: str, doc_indices: List[int]) -> np.ndarray:
        """
        Get BM25 scores for specified documents
        """
        query_tokens = [token.strip() for token in jieba.cut(query.lower()) if token.strip() and len(token.strip()) > 1]
        bm25_scores = self.bm25.get_scores(query_tokens)
        
        return bm25_scores[doc_indices]
    
    def _compute_retrieval_scores(self, query: str, doc_indices: List[int]) -> torch.Tensor:
        """
        Compute combined retrieval scores for given documents
        """
        # Dense scores (using existing embeddings)
        dense_scores = self._get_dense_scores_batch(query, doc_indices)
        
        # Sparse scores (BM25)
        sparse_scores = self._get_sparse_scores_batch(query, doc_indices)
        
        # Normalize scores to [0, 1]
        # if len(dense_scores) > 1:
        #     dense_scores = (dense_scores - dense_scores.min()) / (dense_scores.max() - dense_scores.min() + 1e-8)
        #     sparse_scores = (sparse_scores - sparse_scores.min()) / (sparse_scores.max() - sparse_scores.min() + 1e-8)
        # else:
        #     dense_scores = np.array([0.5])  # Single score case
        #     sparse_scores = np.array([0.5])
        
        # Combine scores
        combined_scores = self.alpha * dense_scores + (1 - self.alpha) * sparse_scores
        
        return torch.tensor(combined_scores, dtype=torch.float32, device=self.device)
    
    def compute_mi_reward(self, query: str, positive_doc_ids: List[str]) -> float:
        """
        Compute MI-based contrastive reward
        """
        # Get positive document indices
        positive_indices = []
        for doc_id in positive_doc_ids:
            if doc_id in self.doc_to_index:
                positive_indices.append(self.doc_to_index[doc_id])
        # print(positive_indices)
        if not positive_indices:
            return 0.0
        
        # Get hard negatives using BM25
        hard_negative_indices = self._get_hard_negatives_hybrid(query, positive_doc_ids)
        
        # Compute scores for all documents
        all_indices = positive_indices + hard_negative_indices
        all_scores = self._compute_retrieval_scores(query, all_indices)
        
        # Split scores
        positive_scores = all_scores[:len(positive_indices)]
        negative_scores = all_scores[len(positive_indices):]

        # print("Query:", query)
        # print("Positive Doc IDs:", positive_doc_ids)
        # print("Positive Scores:", positive_scores)
        # print("Hard Negative Doc IDs:", hard_negative_indices)
        # print("Negative Scores:", negative_scores)
        
        # Compute contrastive reward: log(mean(pos)) - log(mean(neg))
        if len(negative_scores) > 0:
            positive_score = torch.mean(positive_scores)
            negative_score = torch.logsumexp(negative_scores / self.temperature, dim=0) * self.temperature
            mi_reward = positive_score - negative_score
        else:
            mi_reward = torch.mean(positive_scores)
        
        return mi_reward.item()
    
    def compute_traditional_recall(self, query: str, positive_doc_ids: List[str], top_k: int = 10) -> float:
        """
        Compute traditional recall@k using existing retrieval system
        """
        try:
            # Use existing get_knowledge_based_answer method
            related_docs_with_score = self.local_doc_qa.get_knowledge_based_answer(
                query, self.vector_store, topk=top_k
            )
            
            # Extract retrieved document texts
            retrieved_texts = [doc_score[0].page_content for doc_score in related_docs_with_score]
            
            # Check if any positive document is retrieved
            # For string matching (simple approach)
            recall_hit = False
            for positive_id in positive_doc_ids:
                # Check if positive content appears in retrieved documents
                if positive_id in self.doc_to_index:
                    positive_text = self.documents[self.doc_to_index[positive_id]]
                    for retrieved_text in retrieved_texts:
                        if self._text_similarity(positive_text, retrieved_text) > 0.8:
                            recall_hit = True
                            break
                if recall_hit:
                    break
            
            return 1.0 if recall_hit else 0.0
            
        except Exception as e:
            logging.error(f"Error in traditional recall computation: {e}")
            return 0.0
    
    def _text_similarity(self, text1: str, text2: str) -> float:
        """Simple text similarity based on common words"""
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())
        
        if len(words1) == 0 or len(words2) == 0:
            return 0.0
        
        intersection = words1.intersection(words2)
        union = words1.union(words2)
        
        return len(intersection) / len(union)


class MIRewardRetrievalFn(RewardFn):
    """
    Enhanced Reward function with MI-based retrieval evaluation
    Compatible with existing FAISS_Retriever
    """
    
    def __init__(self, config: RewardConfig, 
                 components: Dict[str, Any] = None,
                 top_k: int = 10,
                 use_mi_reward: bool = True,
                 **kwargs):
        super().__init__(config)
        
        self.top_k = top_k
        self.use_mi_reward = use_mi_reward
        self.components = components
        
        # 保持向后兼容：如果传入的是老的retriever，也支持
        if 'retriever' in kwargs:
            self.traditional_retriever = kwargs['retriever']
        else:
            self.traditional_retriever = None
        
        # Initialize MI-based retrieval reward
        self.mi_retrieval_reward = MIRetrievalReward(
            preloaded_components= components,
            **{k: v for k, v in kwargs.items() if k in ['hard_negative_k', 'temperature', 'alpha']}
        )
    
    def __call__(self, input: RewardInput) -> RewardOutput:
        assert input.problem_type == RewardType.UNK, \
            f"Invalid problem type for retrieval: expected 'UNK', got {input.problem_type}"
        
        query_rewrite = input.model_response
        ground_truth = input.ground_truth.get("target", None)
        # print(ground_truth)
        
        if ground_truth is None:
            return RewardOutput(reward=self.config.unk_error_reward, is_correct=False)
        
        # Process LLM output (假设这个函数已经存在)
        refined_query, original_query, think_process = process_llm_output(query_rewrite)
        # print(f"Refined Query: {refined_query}, Original Query: {original_query}, Think Process: {think_process}")
        
        # Ensure ground_truth is a list of IDs
        if isinstance(ground_truth, list):
            ground_truth_ids = ["doc_"+str(self.components["documents"].index(el)) for el in ground_truth]
        else:
            ground_truth_ids = ["doc_"+str(self.components["documents"].index(el)) for el in [ground_truth]]
        # print(ground_truth_ids)

        if self.use_mi_reward:
            # Use our MI-based reward
            retrieval_score = self.mi_retrieval_reward.compute_mi_reward(
                refined_query, ground_truth_ids
            )
            # Normalize to [0, 1] range using sigmoid
            retrieval_score = torch.sigmoid(torch.tensor(retrieval_score)).item()
        # else:
            # compute recall
        if self.traditional_retriever:
            # Use old retriever for backward compatibility
            retrieved_docs = self.traditional_retriever.retrieve(refined_query, top_k=self.top_k)
            recall_hit = any(ground_truth in doc for doc in retrieved_docs)
            topk_retrieval_score = 1.0 if recall_hit else 0.0
            # else:
            #     # Use new retrieval system
            #     retrieval_score = self.mi_retrieval_reward.compute_traditional_recall(
            #         refined_query, ground_truth_ids, self.top_k
            #     )
        
        # Compute additional rewards (假设这些函数已经存在)
        completions = [[{"content": query_rewrite}]]
        solutions = [ground_truth]
        # print(solutions)
        
        format_score = format_reward(completions)[0] if 'format_reward' in globals() else 0.8
        try:
            cooccur_score = cooccurrence_reward(completions, solutions)[0] if 'cooccurrence_reward' in globals() else 0.7
        except:
            cooccur_score = 0.0
        
        # Weighted combination - 增加MI reward的权重
        total_reward = 0.4 * retrieval_score + 0.4 * topk_retrieval_score + 0.1 * format_score + 0.1 * cooccur_score
        # total_reward = 0.6 * retrieval_score + 0.2 * format_score + 0.2 * cooccur_score
        
        print(f"MI-Retrieval: {retrieval_score:.4f}, Traditional-Retrieval: {topk_retrieval_score:.4f}, Format: {format_score:.4f}, Cooccur: {cooccur_score:.4f}, Total: {total_reward:.4f}")
        
        is_correct = topk_retrieval_score > 0.6
        return RewardOutput(reward=total_reward, is_correct=is_correct)


# Usage example - 完全兼容你现有的使用方式
if __name__ == "__main__":
    class RewardManager():
        """The reward manager.
        """

        def __init__(self) -> None:
            self.local_doc_qa = None
            self.vector_store = None
            self.documents = []
            self.doc_ids = []
            self.doc_to_index = {}
            self.bm25 = None
            self.device = "cuda:0"
            self._initialize_retrieval_components(
                    embedding_model_path = "/home/liang/LUFFY-main/data/open-art/model_base/BGE-m3",
                    law_database_path = "/home/liang/LUFFY-main/data/open-art/model_base/article_base.json",
                    sentence_size = 1000
                )


        def _initialize_retrieval_components(self, 
                                        embedding_model_path: str,
                                        law_database_path: str,
                                        sentence_size: int):
            """初始化检索组件（原本在 MIRetrievalReward.__init__ 中的耗时操作）"""
            logging.info("Initializing retrieval components in RewardManager...")
            
            self.local_doc_qa = LocalDocQA()
            self.local_doc_qa.init_cfg(embedding_model_path)
            
            # Load documents and build vector store
            law_database = init_knowledge_base(filepath=law_database_path, sentence_size=sentence_size)
            self.vector_store = self.local_doc_qa.init_knowledge_vector_store(law_database)
            
            # Extract document texts and IDs for BM25 and mapping
            self._extract_documents_from_vector_store(law_database)
            
            # Build BM25 index for hard negative sampling
            self._build_bm25_index()
            
            logging.info(f"Initialized retrieval components with {len(self.documents)} documents")

        def _extract_documents_from_vector_store(self, law_database):
            """Extract document texts and IDs from the loaded documents"""
            for i, doc in enumerate(law_database):
                # doc is a Document object with page_content and metadata
                doc_text = doc.page_content
                doc_id = doc.metadata.get('id', f'doc_{i}')
                
                self.documents.append(doc_text)
                self.doc_ids.append(doc_id)
                self.doc_to_index[doc_id] = i
        
        def _build_bm25_index(self):
            """Build BM25 index for sparse retrieval and hard negative sampling"""
            print("Building BM25 index...")
            
            # Tokenize documents
            tokenized_docs = [doc.lower().split() for doc in self.documents]
            self.bm25 = BM25Okapi(tokenized_docs)
            
            print("BM25 index built")

        def get_retrieval_components(self):
            
            return {
                'local_doc_qa': self.local_doc_qa,
                'vector_store': self.vector_store,
                'documents': self.documents,
                'doc_ids': self.doc_ids,
                'doc_to_index': self.doc_to_index,
                'bm25': self.bm25,
                'device': self.device
            }

        def _extract_documents_from_vector_store(self, law_database):
            """Extract document texts and IDs from the loaded documents"""
            for i, doc in enumerate(law_database):
                # doc is a Document object with page_content and metadata
                doc_text = doc.page_content
                doc_id = doc.metadata.get('id', f'doc_{i}')
                
                self.documents.append(doc_text)
                self.doc_ids.append(doc_id)
                self.doc_to_index[doc_id] = i
        
        def _build_bm25_index(self):
            """Build BM25 index for sparse retrieval and hard negative sampling"""
            import jieba
            print("Using jieba for Chinese tokenization")
            
            # 对中文文档进行分词
            tokenized_docs = []
            for doc in self.documents:
                # 使用jieba进行中文分词，去除停用词和短词
                tokens = [token.strip() for token in jieba.cut(doc.lower()) 
                         if token.strip() and len(token.strip()) > 1]
                tokenized_docs.append(tokens)
            self.bm25 = BM25Okapi(tokenized_docs)
            print(f"BM25 index built with {len(tokenized_docs)} documents")

        def get_retrieval_components(self):
            
            return {
                'local_doc_qa': self.local_doc_qa,
                'vector_store': self.vector_store,
                'documents': self.documents,
                'doc_ids': self.doc_ids,
                'doc_to_index': self.doc_to_index,
                'bm25': self.bm25,
                'device': self.device
            }

    class FAISS_Retriever:
        def __init__(self, embedding_model_path, law_database_docs, device="cuda"):
            """
            初始化 LocalDocQA 检索器
            :param embedding_model_path: 向量模型路径
            :param law_database_docs: 法条文档列表（Document 对象）
            :param device: 设备
            :param share: 是否共享 query/doc embedding 模型
            """
            self.device = torch.device(device)
            self.embedding_model_path = embedding_model_path
            law_database = init_knowledge_base(filepath=law_database_docs, sentence_size=1000)

            self.local_doc_qa = LocalDocQA()
            self.local_doc_qa.init_cfg(self.embedding_model_path)
            self.vector_store = self.local_doc_qa.init_knowledge_vector_store(law_database)

        def retrieve(self, query, top_k=5):
            """
            检索最相关的 top_k 个法条
            :param query: 查询语句
            :param top_k: 返回的法条数目
            :return: List of dict with keys 'id' and 'text'
            """
            related_docs_with_score = self.local_doc_qa.get_knowledge_based_answer(query, self.vector_store, topk=top_k)
            retrieved_docs = [related_docs_with_score[i][0].page_content for i in range(top_k)]
            return retrieved_docs
    
    reward_fn = RewardManager()
    components = reward_fn.get_retrieval_components()
    model_path = "/home/liang/LUFFY-main/data/open-art/model_base/BGE-m3"
    law_database_path = "/home/liang/LUFFY-main/data/open-art/model_base/article_base.json"
    retriever = FAISS_Retriever(model_path, law_database_path)
    reward_fn = MIRewardRetrievalFn(
        config=RewardConfig(),
        components = components,
        retriever = retriever,
        use_mi_reward=True,
        hard_negative_k=8,
        temperature=0.1,
        alpha=0.7
    )
    
    # 或者保持向后兼容的使用方式
    # traditional_retriever = FAISS_Retriever(model_path, law_database_path)
    # reward_fn = RewardRetrievalFn(
    #     config=RewardConfig(),
    #     embedding_model_path=model_path,
    #     law_database_path=law_database_path,
    #     retriever=traditional_retriever,
    #     use_mi_reward=False
    # )
    
    # Test
    test_input = RewardInput(
        problem="Rewrite this query to retrieve the most relevant legal statute.",
        model_response="""<think>"用户的查询主要关注在债务人未能按时还款的情况下，债权人是否有权向保证人要求还款，以及保证人需要承担的责任是什么。根据提供的相关法条，《民法典》规定了连带责任保证的性质，即当债务人不履行到期债务时，债权人可以请求债务人履行，也可以直接请求保证人在其保证范围内承担责任。而第六百九十一条则进一步明确了保证责任的具体范围。因此，用户的查询可以优化为更加明确的问题，例如“在连带责任保证的情况下，债权人是否可以直接要求保证人偿还债务？”这样可以更精准地定位到相关的法律规定。"</think>\n
        <answer>"在连带责任保证的情况下，债权人是否可以直接要求保证人偿还债务？"</answer><|im_end|>""",
        ground_truth={"target": "《中华人民共和国民法典》第六百九十一条：保证的范围包括主债权及其利息、违约金、损害赔偿金和实现债权的费用。当事人另有约定的，按照其约定。"}  # 正确法条
    )
    
    result = reward_fn(test_input)
    print(f"Reward: {result.reward}, Correct: {result.is_correct}")
