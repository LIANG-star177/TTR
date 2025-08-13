import torch
import json
import faiss
import numpy as np
import os
from sentence_transformers import SentenceTransformer
from collections import defaultdict
from verl import DataProto
import re
from sklearn.metrics.pairwise import cosine_similarity


class ImprovedLegalRetrievalRewardManager:
    """改进版法律检索奖励管理器 - 多维度奖励机制"""
    
    def __init__(self,
                 tokenizer,
                 num_examine,
                 compute_score=None,
                 reward_fn_key='data_source',
                 max_resp_len=None,
                 overlong_buffer_cfg=None,
                 bge_model_path="BAAI/bge-m3",
                 law_db_path=None,
                 retrieval_top_k=5,
                 # 新增参数
                 semantic_consistency_weight=0.3,
                 retrieval_accuracy_weight=0.4,
                 length_penalty_weight=0.2,
                 complexity_penalty_weight=0.1) -> None:
        
        # 基础初始化（与原版相同）
        self.tokenizer = tokenizer
        self.num_examine = num_examine
        self.reward_fn_key = reward_fn_key
        self.overlong_buffer_cfg = overlong_buffer_cfg
        self.max_resp_len = max_resp_len
        self.retrieval_top_k = retrieval_top_k
        
        # 新增：多维度奖励权重
        self.semantic_consistency_weight = semantic_consistency_weight
        self.retrieval_accuracy_weight = retrieval_accuracy_weight
        self.length_penalty_weight = length_penalty_weight
        self.complexity_penalty_weight = complexity_penalty_weight
        
        # 初始化BGE-M3模型
        print(f"Loading BGE-M3 model from {bge_model_path}")
        local_model_path = "/mnt/data01/home/liang/models/BAAI/bge-m3"
        try:
            if bge_model_path == "BAAI/bge-m3":
                self.bge_model = SentenceTransformer(local_model_path)
                print(f"Successfully loaded BGE-M3 from local path: {local_model_path}")
            else:
                self.bge_model = SentenceTransformer(bge_model_path)
                print(f"Successfully loaded BGE-M3 from: {bge_model_path}")
        except Exception as e:
            if bge_model_path == "BAAI/bge-m3":
                print(f"Local model not found, trying remote download: {e}")
                self.bge_model = SentenceTransformer(bge_model_path)
            else:
                raise e
        
        # 将BGE模型移到GPU
        if torch.cuda.is_available():
            device = torch.device('cuda:0')
            self.bge_model = self.bge_model.to(device)
            print(f"BGE model moved to {device}")
        else:
            device = torch.device('cpu')
            self.bge_model = self.bge_model.to(device)
            print(f"BGE model moved to {device} (CUDA not available)")
        
        # 加载法条库
        self.law_database = None
        self.law_vectors = None
        self.law_index = None
        self.law_ids = None
        self.gpu_resources = None
        
        if law_db_path:
            self.load_law_database(law_db_path)

    def load_law_database(self, law_db_path):
        """加载法条库并构建FAISS索引"""
        print(f"Loading law database from {law_db_path}")
        with open(law_db_path, 'r', encoding='utf-8') as f:
            self.law_database = json.load(f)
        
        # 构建法条向量索引
        self.law_ids = list(self.law_database.keys())
        law_texts = [self.law_database[law_id] for law_id in self.law_ids]
        
        print("Encoding law articles with BGE-M3...")
        model_device = next(self.bge_model.parameters()).device
        
        # 批处理编码法条
        batch_size = 32
        all_vectors = []
        for i in range(0, len(law_texts), batch_size):
            batch_texts = law_texts[i:i + batch_size]
            print(f"Encoding batch {i//batch_size + 1}/{(len(law_texts) + batch_size - 1)//batch_size}...")
            if torch.cuda.is_available():
                batch_vectors = self.bge_model.encode(
                    batch_texts, 
                    normalize_embeddings=True, 
                    convert_to_numpy=True,
                    device=model_device,
                    show_progress_bar=False
                )
            else:
                batch_vectors = self.bge_model.encode(
                    batch_texts, 
                    normalize_embeddings=True, 
                    convert_to_numpy=True,
                    show_progress_bar=False
                )
            all_vectors.append(batch_vectors)
        self.law_vectors = np.concatenate(all_vectors, axis=0)
        
        # 构建FAISS索引
        print("Building FAISS index...")
        dimension = self.law_vectors.shape[1]
        self.law_index = faiss.IndexFlatIP(dimension)
        
        # GPU加速（如果可用）
        if torch.cuda.is_available() and hasattr(faiss, 'StandardGpuResources'):
            try:
                self.gpu_resources = faiss.StandardGpuResources()
                gpu_index = faiss.index_cpu_to_gpu(self.gpu_resources, 0, self.law_index)
                self.law_index = gpu_index
                print("FAISS index moved to GPU successfully")
            except Exception as e:
                print(f"Failed to move FAISS index to GPU, using CPU: {e}")
                if self.gpu_resources is not None:
                    del self.gpu_resources
                    self.gpu_resources = None
        
        self.law_index.add(self.law_vectors.astype(np.float32))
        print(f"Law database loaded: {len(self.law_database)} articles indexed")

    def compute_semantic_consistency(self, original_query, rewritten_query):
        """计算原始query和重写query的语义一致性"""
        try:
            # 对两个query进行向量化
            queries = [original_query, rewritten_query]
            query_vectors = self.bge_model.encode(queries, normalize_embeddings=True, convert_to_numpy=True)
            
            # 计算余弦相似度
            similarity = cosine_similarity([query_vectors[0]], [query_vectors[1]])[0][0]
            
            # 转换为奖励分数 (0-1范围)
            consistency_score = max(0.0, similarity)
            
            return consistency_score
        except Exception as e:
            print(f"Error computing semantic consistency: {e}")
            return 0.5  # 默认中等分数

    def compute_retrieval_accuracy(self, rewritten_query, target_law_articles):
        """计算检索准确性（改进版）"""
        if not self.law_index:
            return 0.0, []
        
        # 对重写的query进行向量化
        query_vector = self.bge_model.encode([rewritten_query], normalize_embeddings=True, convert_to_numpy=True)
        
        # 检索top-k相似法条
        scores, indices = self.law_index.search(query_vector.astype(np.float32), self.retrieval_top_k)
        retrieved_law_ids = [self.law_ids[idx] for idx in indices[0]]
        retrieved_scores = scores[0]
        
        # 计算加权命中率
        hit_score = 0.0
        hit_count = 0
        
        for i, retrieved_law_id in enumerate(retrieved_law_ids):
            if retrieved_law_id in target_law_articles:
                # 根据检索排名和相似度分数给予不同权重
                rank_weight = 1.0 / (i + 1)  # 排名越靠前权重越高
                similarity_weight = max(0.0, retrieved_scores[i])  # 相似度权重
                hit_score += rank_weight * similarity_weight
                hit_count += 1
        
        # 归一化处理
        if hit_count > 0:
            # 基础命中奖励 + 质量加权
            accuracy_score = 0.6 + 0.4 * min(1.0, hit_score)
        else:
            accuracy_score = 0.0
            
        return accuracy_score, retrieved_law_ids

    def compute_length_penalty(self, original_query, rewritten_query):
        """计算长度惩罚"""
        original_len = len(original_query)
        rewritten_len = len(rewritten_query)
        
        # 如果重写后长度适中增加（1.5-3倍），给予奖励
        length_ratio = rewritten_len / max(1, original_len)
        
        if 1.5 <= length_ratio <= 3.0:
            length_score = 1.0  # 理想长度
        elif 1.0 <= length_ratio < 1.5:
            length_score = 0.8  # 稍短，可接受
        elif 3.0 < length_ratio <= 5.0:
            length_score = 0.6  # 稍长，有惩罚
        else:
            length_score = 0.2  # 过长或过短，重惩罚
            
        return length_score

    def compute_complexity_penalty(self, rewritten_query):
        """计算复杂度惩罚"""
        # 检查是否包含过多的法律术语模板
        template_patterns = [
            r'第\{[^}]+\}条',  # {XX}条模板
            r'《[^》]*法规[^》]*》',  # 法规模板
            r'违反.*规定.*承担.*责任',  # 复杂法律句式
        ]
        
        penalty_count = 0
        for pattern in template_patterns:
            if re.search(pattern, rewritten_query):
                penalty_count += 1
        
        # 复杂度分数：模板越多分数越低
        complexity_score = max(0.0, 1.0 - penalty_count * 0.3)
        
        return complexity_score

    def compute_comprehensive_reward(self, original_query, rewritten_query, target_law_articles):
        """计算综合奖励"""
        # 1. 语义一致性
        consistency_score = self.compute_semantic_consistency(original_query, rewritten_query)
        
        # 2. 检索准确性
        accuracy_score, retrieved_laws = self.compute_retrieval_accuracy(rewritten_query, target_law_articles)
        
        # 3. 长度惩罚
        length_score = self.compute_length_penalty(original_query, rewritten_query)
        
        # 4. 复杂度惩罚
        complexity_score = self.compute_complexity_penalty(rewritten_query)
        
        # 综合计算
        total_reward = (
            self.semantic_consistency_weight * consistency_score +
            self.retrieval_accuracy_weight * accuracy_score +
            self.length_penalty_weight * length_score +
            self.complexity_penalty_weight * complexity_score
        )
        
        # 将奖励范围调整到 [-1, 1]
        final_reward = 2.0 * total_reward - 1.0
        
        reward_details = {
            'consistency_score': consistency_score,
            'accuracy_score': accuracy_score,
            'length_score': length_score,
            'complexity_score': complexity_score,
            'total_reward': final_reward,
            'retrieved_laws': retrieved_laws
        }
        
        return final_reward, reward_details

    def __call__(self, data: DataProto, return_dict: bool = False):
        """主要的奖励计算函数"""
        
        if 'rm_scores' in data.batch.keys():
            if return_dict:
                return {"reward": data.batch['rm_scores']}
            else:
                return data.batch['rm_scores']

        reward_tensor = torch.zeros_like(data.batch['responses'], dtype=torch.float32)
        reward_extra_info = defaultdict(list)
        already_print_data_sources = {}

        for i in range(len(data)):
            data_item = data[i]

            prompt_ids = data_item.batch['prompts']
            prompt_length = prompt_ids.shape[-1]
            valid_prompt_length = data_item.batch['attention_mask'][:prompt_length].sum()
            valid_prompt_ids = prompt_ids[-valid_prompt_length:]

            response_ids = data_item.batch['responses']
            valid_response_length = data_item.batch['attention_mask'][prompt_length:].sum()
            valid_response_ids = response_ids[:valid_response_length]

            # 解码
            prompt_str = self.tokenizer.decode(valid_prompt_ids, skip_special_tokens=True)
            response_str = self.tokenizer.decode(valid_response_ids, skip_special_tokens=True)
            eos_token = self.tokenizer.eos_token
            if response_str.endswith(eos_token):
                response_str = response_str[:-len(eos_token)]

            # 获取原始query和目标法条
            extra_info = data_item.non_tensor_batch.get('extra_info', {})
            original_query = extra_info.get('original_query', '')
            target_law_articles = extra_info.get('law_articles', [])
            data_source = data_item.non_tensor_batch[self.reward_fn_key]
            
            # 计算综合奖励
            reward, reward_details = self.compute_comprehensive_reward(
                original_query, response_str, target_law_articles
            )
            
            # 记录详细信息
            for key, value in reward_details.items():
                reward_extra_info[key].append(value)

            # Overlong penalty处理
            if self.overlong_buffer_cfg and self.overlong_buffer_cfg.enable:
                overlong_buffer_len = self.overlong_buffer_cfg.len
                expected_len = self.max_resp_len - overlong_buffer_len
                exceed_len = valid_response_length - expected_len
                overlong_penalty_factor = self.overlong_buffer_cfg.penalty_factor
                overlong_reward = min(-exceed_len / overlong_buffer_len * overlong_penalty_factor, 0)
                reward += overlong_reward
                if self.overlong_buffer_cfg.log:
                    reward_extra_info["overlong_reward"].append(overlong_reward)
                    reward_extra_info["overlong"].append(overlong_reward < 0)

            reward_tensor[i, valid_response_length - 1] = reward

            # 打印调试信息
            if data_source not in already_print_data_sources:
                already_print_data_sources[data_source] = 0

            if already_print_data_sources[data_source] < self.num_examine:
                already_print_data_sources[data_source] += 1
                print(f"[original_query] {original_query}")
                print(f"[rewritten_query] {response_str}")
                print(f"[target_laws] {target_law_articles}")
                print(f"[retrieved_laws] {reward_details['retrieved_laws']}")
                print(f"[consistency_score] {reward_details['consistency_score']:.3f}")
                print(f"[accuracy_score] {reward_details['accuracy_score']:.3f}")
                print(f"[length_score] {reward_details['length_score']:.3f}")
                print(f"[complexity_score] {reward_details['complexity_score']:.3f}")
                print(f"[final_reward] {reward:.3f}")
                print("-" * 50)

        if return_dict:
            return {
                "reward_tensor": reward_tensor,
                "reward_extra_info": reward_extra_info,
            }
        return reward_tensor