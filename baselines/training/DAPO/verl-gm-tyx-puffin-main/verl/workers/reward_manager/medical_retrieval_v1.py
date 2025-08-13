# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

import json
import logging
import numpy as np
from typing import List, Dict, Any, Optional
import faiss
from sentence_transformers import SentenceTransformer
from verl.workers.reward_manager.base import BaseRewardManager

# 设置日志级别确保debug信息显示
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

class MedicalRetrievalRewardManager(BaseRewardManager):
    def __init__(self, 
                 medical_db_path: str,
                 bge_model_path: str = "/mnt/data01/home/liang/models/BAAI/bge-m3",
                 retrieval_top_k: int = 20,
                 retrieval_accuracy_weight: float = 0.7,
                 length_penalty_weight: float = 0.15,
                 format_consistency_weight: float = 0.15,
                 tokenizer=None,
                 **kwargs):
        super().__init__()
        self.medical_db_path = medical_db_path
        self.bge_model_path = bge_model_path
        self.retrieval_top_k = retrieval_top_k
        self.retrieval_accuracy_weight = retrieval_accuracy_weight
        self.length_penalty_weight = length_penalty_weight
        self.format_consistency_weight = format_consistency_weight
        self.tokenizer = tokenizer
        
        # Initialize BGE model for semantic search
        self.bge_model = SentenceTransformer(bge_model_path)
        
        # Load medical knowledge database
        with open(medical_db_path, 'r', encoding='utf-8') as f:
            self.documents = json.load(f)
        
        # Build FAISS index
        self._build_faiss_index()
        
        logger.info(f"Initialized MedicalRetrievalRewardManager with {len(self.documents)} medical documents")

    def _build_faiss_index(self):
        """Build FAISS index from medical database"""
        # 医疗知识库是 {"问题": "答案"} 格式的字典
        import json
        
        # 重新读取数据并正确处理
        with open(self.medical_db_path, 'r', encoding='utf-8') as f:
            medical_dict = json.load(f)
        
        # 将字典转换为列表格式，保持问题和答案的对应关系
        self.documents = []
        for question, answer in medical_dict.items():
            self.documents.append({
                'question': question,
                'answer': answer
            })
        
        # 使用问题部分来构建索引（因为检索时用的是重写后的查询）
        texts = [item['question'] for item in self.documents]
        
        # Generate embeddings
        logger.info(f"Generating embeddings for {len(texts)} medical documents...")
        embeddings = self.bge_model.encode(texts, show_progress_bar=True)
        
        # Build FAISS index
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)  # Inner product for similarity
        
        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(embeddings)
        self.index.add(embeddings.astype(np.float32))
        
        logger.info(f"Built FAISS index with {self.index.ntotal} documents")

    def get_reward_score(self, prompts: List[str], responses: List[str], metadata=None):
        """Calculate reward scores for medical responses
        
        注意：这个方法主要用于兼容性，实际训练中使用__call__方法
        """
        from verl.utils.reward_score import RewardScore
        
        reward_scores = []
        
        for i, (prompt, response) in enumerate(zip(prompts, responses)):
            # 注意：这里没有ground_truth，所以检索评分会较低
            # 实际训练中应该使用__call__方法，那里有完整的ground_truth信息
            
            # 1. Medical Retrieval Accuracy (70%) - 使用response作为查询，prompt作为假设的ground_truth
            retrieval_score = self._calculate_retrieval_accuracy(prompt, response)
            
            # 2. Length Penalty (15%)
            length_score = self._calculate_length_score(prompt, response)
            
            # 3. Format Consistency (15%)
            format_score = self._calculate_format_consistency(response)
            
            # Weighted final score
            final_score = (
                self.retrieval_accuracy_weight * retrieval_score +
                self.length_penalty_weight * length_score +
                self.format_consistency_weight * format_score
            )
            
            # Create RewardScore object
            reward_scores.append(RewardScore(
                reward=final_score,
                metadata={
                    'retrieval_accuracy': retrieval_score,
                    'length_penalty': length_score, 
                    'format_consistency': format_score,
                    'prompt_length': len(prompt),
                    'response_length': len(response)
                }
            ))
            
        return reward_scores

    def _calculate_retrieval_accuracy(self, ground_truth: str, response: str) -> float:
        """基于ground truth的排序分段检索评分
        
        逻辑：
        1. 使用response（重写后的查询）在知识库中检索
        2. 检查检索结果中是否包含与ground_truth匹配的答案
        3. 根据匹配项的排名给分：Top3=1.0, 4-8=0.8, 9-15=0.6, 16-20=0.4
        """
        try:
            # 使用response作为重写后的查询进行检索
            query_embedding = self.bge_model.encode([response])
            if len(query_embedding.shape) == 1:
                query_embedding = query_embedding.reshape(1, -1)
            
            # 确保embedding是float32类型并且是连续的
            query_embedding = np.ascontiguousarray(query_embedding.astype(np.float32))
            
            # 标准化embedding
            import faiss
            faiss.normalize_L2(query_embedding)
            
            # 在知识库中检索 top-20
            top_k = min(20, self.index.ntotal)
            similarities, doc_indices = self.index.search(query_embedding, top_k)
            
            # 遍历检索结果，查找是否包含ground truth
            for rank, doc_idx in enumerate(doc_indices[0]):
                if doc_idx >= 0 and doc_idx < len(self.documents):
                    try:
                        # 获取知识库中的文档
                        doc_item = self.documents[doc_idx]
                        doc_answer = doc_item['answer']  # 获取答案部分
                        
                        # 检查是否与ground truth匹配
                        if self._is_ground_truth_match(ground_truth.strip(), doc_answer.strip()):
                            # 按排序分段给分
                            if rank < 3:  # Top 3: 1.0分
                                return 1.0
                            elif rank < 8:  # 4-8名: 0.8分  
                                return 0.8
                            elif rank < 15:  # 9-15名: 0.6分
                                return 0.6
                            else:  # 16-20名: 0.4分
                                return 0.4
                                
                    except Exception as inner_e:
                        logger.warning(f"Error processing document {doc_idx}: {inner_e}")
                        continue
            
            # 未找到匹配：0分
            return 0.0
            
        except Exception as e:
            logger.warning(f"Retrieval error: {type(e).__name__}: {e}")
            return 0.0
    
    def _is_ground_truth_match(self, ground_truth: str, doc_answer: str) -> bool:
        """判断检索到的答案是否与ground truth匹配
        
        匹配标准：
        1. 完全相同
        2. 一个包含另一个
        3. 高度相似（编辑距离或词汇重叠）
        """
        try:
            if not ground_truth or not doc_answer:
                return False
            
            # 标准化文本
            gt_clean = ground_truth.lower().strip()
            doc_clean = doc_answer.lower().strip()
            
            # 1. 完全匹配
            if gt_clean == doc_clean:
                return True
            
            # 2. 包含关系
            if gt_clean in doc_clean or doc_clean in gt_clean:
                return True
            
            # 3. 高相似度匹配（使用简单的词汇重叠）
            import re
            
            # 提取中文词汇和英文单词
            gt_tokens = set(re.findall(r'[\u4e00-\u9fff]+|\w+', gt_clean))
            doc_tokens = set(re.findall(r'[\u4e00-\u9fff]+|\w+', doc_clean))
            
            if len(gt_tokens) > 0:
                overlap = len(gt_tokens.intersection(doc_tokens))
                similarity = overlap / len(gt_tokens)
                # 如果70%以上的词汇匹配，认为是匹配的
                return similarity >= 0.7
            
            return False
            
        except Exception as e:
            logger.warning(f"Error in ground truth matching: {e}")
            return False

    def _calculate_length_score(self, prompt: str, response: str) -> float:
        """计算长度得分 - 改进中文支持"""
        # 对中文文本使用字符长度而不是单词长度
        import re
        
        # 计算有效字符长度（去除空格和标点）
        prompt_chars = len(re.sub(r'[^\u4e00-\u9fff\w]', '', prompt))
        response_chars = len(re.sub(r'[^\u4e00-\u9fff\w]', '', response))
        
        if prompt_chars == 0:
            return 0.5
        
        ratio = response_chars / prompt_chars
        
        # 优化区间：0.9-1.6倍
        if 0.9 <= ratio <= 1.6:
            # 在优化区间内给高分
            center = 1.25  # 中心点
            distance = abs(ratio - center)
            max_distance = max(center - 0.9, 1.6 - center)  # 0.35
            score = 1.0 - (distance / max_distance) * 0.3  # 最低0.7分
            return max(0.7, score)
        elif ratio < 0.9:
            # 太短：线性衰减
            return max(0.0, 0.7 * (ratio / 0.9))
        else:
            # 太长：指数衰减
            excess = ratio - 1.6
            penalty = min(0.7, excess * 0.2)
            return max(0.0, 0.7 - penalty)

    def _calculate_format_consistency(self, response: str) -> float:
        """Calculate format consistency score"""
        score = 0.0
        
        # Check basic formatting
        if response.strip():
            score += 0.3
        
        # Check for proper sentence structure
        sentences = response.split('.')
        if len(sentences) >= 2:
            score += 0.2
        
        # Check for medical terminology/professional language
        medical_keywords = [
            '症状', '诊断', '治疗', '药物', '病史', '检查', '疾病', '患者',
            '临床', '医学', '健康', '疗法', '病情', '处方', '医院', '医生'
        ]
        
        response_lower = response.lower()
        keyword_count = sum(1 for keyword in medical_keywords if keyword in response_lower)
        
        if keyword_count >= 3:
            score += 0.3
        elif keyword_count >= 1:
            score += 0.2
        
        # Check for appropriate length and structure
        if 50 <= len(response) <= 500:
            score += 0.2
        
        return min(1.0, score)

    def __call__(self, data, return_dict=False):
        """标准的reward manager调用接口"""
        import torch
        import time
        import re
        from collections import defaultdict
        from verl import DataProto
        
        start_time = time.time()
        logger.info(f"🚀 Medical Reward Manager: Starting processing {len(data)} samples...")
        print(f"🚀 Medical Reward Manager: Starting processing {len(data)} samples...")
        
        reward_tensor = torch.zeros_like(data.batch['responses'], dtype=torch.float32)
        reward_extra_info = defaultdict(list)
        
        # 批量处理以提高效率
        prompts_batch = []
        responses_batch = []
        ground_truths_batch = []
        
        decode_start = time.time()
        logger.info(f"📝 Step 1: Decoding {len(data)} prompts and responses...")
        print(f"📝 Step 1: Decoding {len(data)} prompts and responses...")
        
        for i in range(len(data)):
            data_item = data[i]  # DataProtoItem
            
            prompt_ids = data_item.batch['prompts']
            prompt_length = prompt_ids.shape[-1]
            valid_prompt_length = data_item.batch['attention_mask'][:prompt_length].sum()
            valid_prompt_ids = prompt_ids[-valid_prompt_length:]
            
            response_ids = data_item.batch['responses']
            valid_response_length = data_item.batch['attention_mask'][prompt_length:].sum()
            valid_response_ids = response_ids[:valid_response_length]
            
            # decode - 需要tokenizer
            if self.tokenizer:
                prompt_str = self.tokenizer.decode(valid_prompt_ids, skip_special_tokens=True)
                response_str = self.tokenizer.decode(valid_response_ids, skip_special_tokens=True)
            else:
                # 如果没有tokenizer，使用fallback逻辑
                prompt_str = str(data_item.non_tensor_batch.get('prompt', ''))
                response_str = str(data_item.non_tensor_batch.get('response', ''))
            
            # 获取原始查询用于长度评分
            original_query = ""
            if 'extra_info' in data_item.non_tensor_batch:
                extra_info = data_item.non_tensor_batch['extra_info']
                if isinstance(extra_info, dict) and 'original_query' in extra_info:
                    original_query = str(extra_info['original_query'])
            
            # 提取ground truth
            ground_truth = ""
            if 'reward_model' in data_item.non_tensor_batch:
                reward_model_info = data_item.non_tensor_batch['reward_model']
                if isinstance(reward_model_info, dict) and 'ground_truth' in reward_model_info:
                    gt_array = reward_model_info['ground_truth']
                    if hasattr(gt_array, '__iter__') and len(gt_array) > 0:
                        ground_truth = str(gt_array[0])
            
            prompts_batch.append(original_query if original_query else prompt_str)  # 使用原始查询
            responses_batch.append(response_str)  # 重写后的查询
            ground_truths_batch.append(ground_truth)
        
        decode_time = time.time() - decode_start
        logger.info(f"✅ Step 1 completed in {decode_time:.2f}s")
        print(f"✅ Step 1 completed in {decode_time:.2f}s")
        
        # 批量计算排序分段检索评分
        retrieval_start = time.time()
        logger.info(f"🔍 Step 2: Computing ranked retrieval scores for {len(prompts_batch)} samples...")
        print(f"🔍 Step 2: Computing ranked retrieval scores for {len(prompts_batch)} samples...")
        retrieval_scores = self._batch_calculate_ranked_retrieval(responses_batch, ground_truths_batch)
        retrieval_time = time.time() - retrieval_start
        logger.info(f"✅ Step 2 completed in {retrieval_time:.2f}s")
        print(f"✅ Step 2 completed in {retrieval_time:.2f}s")
        
        score_start = time.time()
        logger.info(f"📊 Step 3: Computing length and format scores...")
        
        for i in range(len(data)):
            try:
                prompt_str = prompts_batch[i]
                response_str = responses_batch[i]
                
                # 使用批量计算的retrieval score
                retrieval_accuracy = retrieval_scores[i]
                length_penalty = self._calculate_length_score(prompt_str, response_str)
                format_consistency = self._calculate_format_consistency(response_str)
                
                # 计算综合得分
                final_score = (
                    retrieval_accuracy * self.retrieval_accuracy_weight +
                    length_penalty * self.length_penalty_weight +
                    format_consistency * self.format_consistency_weight
                )
                
                # 存储额外信息
                reward_extra_info['retrieval_accuracy'].append(retrieval_accuracy)
                reward_extra_info['length_penalty'].append(length_penalty)
                reward_extra_info['format_consistency'].append(format_consistency)
                
                # 获取valid response length
                data_item = data[i]
                prompt_ids = data_item.batch['prompts']
                prompt_length = prompt_ids.shape[-1]
                valid_response_length = data_item.batch['attention_mask'][prompt_length:].sum()
                
                # 设置奖励到最后一个有效token
                reward_tensor[i, valid_response_length - 1] = final_score
                
                # 只在训练时打印详细信息，validation时简化
                if i < 1 and hasattr(data, 'meta_info') and not data.meta_info.get('validate', False):
                    logger.info(f"Medical Retrieval V1 - Sample {i+1}: retrieval={retrieval_accuracy:.3f}, length={length_penalty:.3f}, format={format_consistency:.3f}, final={final_score:.3f}")
                
                # 添加更详细的长度调试信息（前3个样本）
                if i < 3:
                    original_query = prompts_batch[i]
                    rewritten_query = responses_batch[i]
                    original_chars = len(re.sub(r'[^\u4e00-\u9fff\w]', '', original_query)) if original_query else 0
                    rewritten_chars = len(re.sub(r'[^\u4e00-\u9fff\w]', '', rewritten_query)) if rewritten_query else 0
                    ratio = rewritten_chars / original_chars if original_chars > 0 else 0
                    
                    logger.info(f"🔍 Length Debug Sample {i+1}:")
                    logger.info(f"   原始查询: '{original_query}' ({original_chars}字符)")
                    logger.info(f"   重写查询: '{rewritten_query}' ({rewritten_chars}字符)")
                    logger.info(f"   长度比例: {ratio:.3f}, 长度评分: {length_penalty:.3f}")
                    
                    print(f"🔍 Length Debug Sample {i+1}:")
                    print(f"   原始查询: '{original_query}' ({original_chars}字符)")
                    print(f"   重写查询: '{rewritten_query}' ({rewritten_chars}字符)")
                    print(f"   长度比例: {ratio:.3f}, 长度评分: {length_penalty:.3f}")
                
            except Exception as e:
                logger.error(f"Error computing score for item {i}: {e}")
                # 返回默认低分
                data_item = data[i]
                prompt_ids = data_item.batch['prompts']
                prompt_length = prompt_ids.shape[-1]
                valid_response_length = data_item.batch['attention_mask'][prompt_length:].sum()
                reward_tensor[i, valid_response_length - 1] = 0.1
                
                # 添加默认的额外信息
                for key in ['retrieval_accuracy', 'length_penalty', 'format_consistency']:
                    reward_extra_info[key].append(0.0)
        
        score_time = time.time() - score_start
        logger.info(f"✅ Step 3 completed in {score_time:.2f}s")
        
        total_time = time.time() - start_time
        avg_retrieval = sum(reward_extra_info['retrieval_accuracy']) / len(reward_extra_info['retrieval_accuracy'])
        avg_length = sum(reward_extra_info['length_penalty']) / len(reward_extra_info['length_penalty'])
        avg_format = sum(reward_extra_info['format_consistency']) / len(reward_extra_info['format_consistency'])
        
        logger.info(f"🏆 Medical Reward Manager completed:")
        logger.info(f"   📈 Processed {len(data)} samples in {total_time:.2f}s ({len(data)/total_time:.1f} samples/s)")
        logger.info(f"   📊 Average scores: retrieval={avg_retrieval:.3f}, length={avg_length:.3f}, format={avg_format:.3f}")
        
        print(f"🏆 Medical Reward Manager completed:")
        print(f"   📈 Processed {len(data)} samples in {total_time:.2f}s ({len(data)/total_time:.1f} samples/s)")
        print(f"   📊 Average scores: retrieval={avg_retrieval:.3f}, length={avg_length:.3f}, format={avg_format:.3f}")
        
        if return_dict:
            return {
                "reward_tensor": reward_tensor,
                "reward_extra_info": reward_extra_info,
            }
        else:
            return reward_tensor

    def _batch_calculate_ranked_retrieval(self, responses: List[str], ground_truths: List[str]) -> List[float]:
        """批量计算排序分段检索评分"""
        retrieval_scores = []
        
        for i, (response, ground_truth) in enumerate(zip(responses, ground_truths)):
            if ground_truth:
                retrieval_score = self._calculate_retrieval_accuracy(ground_truth, response)
            else:
                retrieval_score = 0.0
            
            retrieval_scores.append(retrieval_score)
        
        return retrieval_scores

    def _batch_calculate_retrieval_accuracy(self, prompts: List[str], responses: List[str]) -> List[float]:
        """批量计算retrieval accuracy以提高效率"""
        import time
        
        try:
            step_start = time.time()
            
            # 批量构建查询文本
            logger.info(f"   🔧 Step 2.1: Building {len(prompts)} query texts...")
            query_texts = [f"{prompt} {response}" for prompt, response in zip(prompts, responses)]
            build_time = time.time() - step_start
            logger.info(f"   ✅ Step 2.1 completed in {build_time:.3f}s")
            
            # 批量编码
            encode_start = time.time()
            logger.info(f"   🧠 Step 2.2: Encoding {len(query_texts)} texts with BGE model...")
            query_embeddings = self.bge_model.encode(query_texts, show_progress_bar=False)
            encode_time = time.time() - encode_start
            logger.info(f"   ✅ Step 2.2 completed in {encode_time:.3f}s ({len(query_texts)/encode_time:.1f} texts/s)")
            
            # 标准化
            norm_start = time.time()
            logger.info(f"   📐 Step 2.3: Normalizing embeddings...")
            faiss.normalize_L2(query_embeddings)
            norm_time = time.time() - norm_start
            logger.info(f"   ✅ Step 2.3 completed in {norm_time:.3f}s")
            
            # 批量搜索
            search_start = time.time()
            logger.info(f"   🔍 Step 2.4: FAISS search for top-{self.retrieval_top_k} matches...")
            scores, indices = self.index.search(
                query_embeddings.astype(np.float32), 
                self.retrieval_top_k
            )
            search_time = time.time() - search_start
            logger.info(f"   ✅ Step 2.4 completed in {search_time:.3f}s")
            
            # 计算每个查询的相关性分数
            calc_start = time.time()
            logger.info(f"   📊 Step 2.5: Computing relevance scores...")
            relevance_scores = []
            for i in range(len(query_texts)):
                if len(scores[i]) > 0:
                    top_scores = scores[i]
                    relevance_score = np.mean(top_scores[top_scores > 0])
                    relevance_scores.append(float(np.clip(relevance_score, 0, 1)))
                else:
                    relevance_scores.append(0.0)
            
            calc_time = time.time() - calc_start
            logger.info(f"   ✅ Step 2.5 completed in {calc_time:.3f}s")
            
            total_retrieval_time = time.time() - step_start
            avg_score = sum(relevance_scores) / len(relevance_scores)
            logger.info(f"   🎯 Batch retrieval summary: {total_retrieval_time:.3f}s total, avg_score={avg_score:.3f}")
            
            return relevance_scores
                
        except Exception as e:
            logger.error(f"❌ Error in batch retrieval accuracy calculation: {e}")
            logger.error(f"   Returning default scores for {len(prompts)} samples")
            return [0.0] * len(prompts) 