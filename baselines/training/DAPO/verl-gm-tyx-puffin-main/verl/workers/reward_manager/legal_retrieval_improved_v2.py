"""
Improved Legal Retrieval Reward Manager V2
增加格式一致性和简洁性控制
"""

import json
import re
import torch
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from sentence_transformers import SentenceTransformer
import faiss
# from verl.workers.reward_manager.base_reward_manager import BaseRewardManager


class ImprovedLegalRetrievalRewardManagerV2:
    """
    改进版法律检索奖励管理器V2
    增加格式一致性、简洁性和输出质量控制
    """
    
    def __init__(self, 
                 bge_model_path: str = "BAAI/bge-m3",
                 law_db_path: str = None,
                 retrieval_top_k: int = 20,
                 retrieval_accuracy_weight: float = 0.5,
                 length_penalty_weight: float = 0.3,
                 format_consistency_weight: float = 0.2,
                 **kwargs):
        """
        初始化改进版奖励管理器V2 - 简化版
        
        Args:
            bge_model_path: BGE模型路径
            law_db_path: 法律数据库路径
            retrieval_top_k: 检索返回的top-k数量 (默认20)
            retrieval_accuracy_weight: 检索准确性权重 (50%)
            length_penalty_weight: 长度惩罚权重 (30%)
            format_consistency_weight: 格式一致性权重 (20%)
        """
        # super().__init__(**kwargs)
        
        # 权重配置 - 简化为3个维度
        self.retrieval_accuracy_weight = retrieval_accuracy_weight
        self.length_penalty_weight = length_penalty_weight
        self.format_consistency_weight = format_consistency_weight
        
        # 验证权重总和
        total_weight = (retrieval_accuracy_weight + length_penalty_weight + format_consistency_weight)
        if abs(total_weight - 1.0) > 0.01:
            print(f"警告: 权重总和为 {total_weight:.3f}，不等于1.0")
        else:
            print(f"✅ 权重配置: 检索准确性{retrieval_accuracy_weight:.1f} + 长度惩罚{length_penalty_weight:.1f} + 格式一致性{format_consistency_weight:.1f} = {total_weight:.1f}")
        
        self.retrieval_top_k = retrieval_top_k
        
        # 加载BGE模型
        print(f"加载BGE模型: {bge_model_path}")
        import torch
        import os
        
        # 调试信息
        print(f"CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES', 'Not set')}")
        print(f"torch.cuda.is_available(): {torch.cuda.is_available()}")
        print(f"torch.cuda.device_count(): {torch.cuda.device_count()}")
        
        # 简单的设备选择逻辑
        if torch.cuda.is_available():
            device = "cuda"
            print(f"使用GPU设备: {device}")
        else:
            device = "cpu"
            print(f"使用CPU设备: {device}")
            
        # 直接初始化BGE模型
        self.bge_model = SentenceTransformer(bge_model_path, device=device)
        print(f"BGE模型成功加载到设备: {device}")
        
        # 验证模型实际运行的设备
        if hasattr(self.bge_model, 'device'):
            print(f"BGE模型实际运行设备: {self.bge_model.device}")
        else:
            # 获取模型第一个参数的设备
            first_param = next(self.bge_model.parameters())
            print(f"BGE模型实际运行设备: {first_param.device}")
        
        # 加载法律数据库
        self.law_articles = []
        if law_db_path:
            print(f"加载法律数据库: {law_db_path}")
            with open(law_db_path, 'r', encoding='utf-8') as f:
                self.law_articles = json.load(f)
            print(f"加载了 {len(self.law_articles)} 条法律条文")
            
            # 构建FAISS索引
            self._build_faiss_index()
        else:
            print("警告: 未提供法律数据库路径")
        
        # 设置调试属性
        self.num_examine = kwargs.get('num_examine', 5)  # 打印前5个样本的详细信息
        
        # 设置tokenizer（如果需要的话）
        self.tokenizer = kwargs.get('tokenizer', None)
    
    def _build_faiss_index(self):
        """构建FAISS索引用于快速检索"""
        print("构建FAISS索引...")
        
        # 提取法条内容
        if isinstance(self.law_articles, dict):
            article_texts = list(self.law_articles.values())
            self.article_ids = list(self.law_articles.keys())
        elif isinstance(self.law_articles, list):
            article_texts = [article.get('content', str(article)) for article in self.law_articles]
            self.article_ids = [article.get('id', f'article_{i}') for i, article in enumerate(self.law_articles)]
        else:
            raise ValueError("法律数据库格式不支持")
        
        # 编码所有法条
        print("编码法条文本...")
        # 使用较大的批量大小以充分利用GPU
        embeddings = self.bge_model.encode(article_texts, show_progress_bar=True, batch_size=32)
        embeddings = np.array(embeddings).astype('float32')
        
        # 构建FAISS索引
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)  # 使用内积相似度
        
        # 标准化向量以使用余弦相似度
        faiss.normalize_L2(embeddings)
        self.index.add(embeddings)
        
        print(f"FAISS索引构建完成，包含 {self.index.ntotal} 个向量")
    
    def __call__(self, data, return_dict=False):
        """标准的reward manager调用接口"""
        import torch
        from collections import defaultdict
        from verl import DataProto
        
        reward_tensor = torch.zeros_like(data.batch['responses'], dtype=torch.float32)
        reward_extra_info = defaultdict(list)
        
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
            
            try:
                # 从prompt中提取原始查询
                original_query = self._extract_original_query_from_prompt(prompt_str)
                
                # **最终修正: 从 extra_info 字段中获取目标法条**
                extra_info = data_item.non_tensor_batch.get('extra_info', {})
                target_articles = extra_info.get('law_articles', [])
                
                # **最终修正 Part 2: 增加更强大的解析逻辑来处理Numpy数组的字符串表示形式**
                if not isinstance(target_articles, list):
                    # 如果它不是一个列表，我们就需要解析它
                    if isinstance(target_articles, str):
                        # 场景1：它是一个字符串，例如 "['item1' 'item2']"
                        import re
                        # 使用正则表达式查找所有被单引号包围的内容
                        parsed_list = re.findall(r"'(.*?)'", target_articles)
                        if parsed_list:
                            target_articles = parsed_list
                        else:
                            print(f"警告: 无法将字符串 law_articles ('{target_articles}') 解析为列表。")
                            target_articles = []
                    elif hasattr(target_articles, 'tolist'):
                        # 场景2：它是一个Numpy数组或其他类似对象
                        target_articles = target_articles.tolist()
                    else:
                        # 场景3：未知的、无法处理的类型
                        print(f"警告: law_articles 类型不受支持 ({type(target_articles)})，无法解析。")
                        target_articles = []

                # 从响应中提取重写后的查询
                rewritten_query = self._extract_rewritten_query(response_str)
                
                # 计算3个核心维度的分数
                retrieval_accuracy = self._calculate_retrieval_accuracy(rewritten_query, target_articles)
                length_penalty = self._calculate_length_penalty(original_query, rewritten_query)
                format_consistency = self._calculate_format_consistency(response_str)
                
                # 计算综合得分
                final_score = (
                    retrieval_accuracy * self.retrieval_accuracy_weight +
                    length_penalty * self.length_penalty_weight +
                    format_consistency * self.format_consistency_weight
                )
                
                # 存储额外信息 - 只保留3个核心维度
                reward_extra_info['retrieval_accuracy'].append(retrieval_accuracy)
                reward_extra_info['length_penalty'].append(length_penalty)
                reward_extra_info['format_consistency'].append(format_consistency)
                reward_extra_info['original_query'].append(original_query)
                reward_extra_info['rewritten_query'].append(rewritten_query)
                
                # 设置奖励到最后一个有效token
                reward_tensor[i, valid_response_length - 1] = final_score
                
                # 打印详细调试信息
                if i < self.num_examine:
                    print(f"\n{'='*80}")
                    print(f"📋 Legal Retrieval V2 - 样本 {i+1} 详细分析")
                    print(f"{'='*80}")
                    
                    print(f"📝 原始 Prompt:")
                    print(f"   {prompt_str[:500]}{'...' if len(prompt_str) > 500 else ''}")
                    
                    print(f"\n🤖 模型 Response:")
                    print(f"   {response_str}")
                    
                    print(f"\n🔍 信息提取:")
                    print(f"   🎯 目标法条: {target_articles}")
                    print(f"   📌 原始查询: {original_query}")
                    print(f"   ✏️  重写查询: {rewritten_query}")
                    length_ratio = len(rewritten_query)/max(1,len(original_query))
                    length_status = "✅ 理想" if 1.2 <= length_ratio <= 2.0 else ("⚠️ 偏短" if length_ratio < 1.2 else "❌ 过长")
                    print(f"   📏 长度变化: {len(original_query)} → {len(rewritten_query)} (比例: {length_ratio:.2f} {length_status})")
                    
                    print(f"\n📊 三维度评分详情:")
                    print(f"   🔎 检索准确性: {retrieval_accuracy:.4f} × {self.retrieval_accuracy_weight:.1f} = {retrieval_accuracy * self.retrieval_accuracy_weight:.4f}")
                    print(f"   📏 长度惩罚:   {length_penalty:.4f} × {self.length_penalty_weight:.1f} = {length_penalty * self.length_penalty_weight:.4f}")
                    print(f"   📋 格式一致性: {format_consistency:.4f} × {self.format_consistency_weight:.1f} = {format_consistency * self.format_consistency_weight:.4f}")
                    
                    total_weighted = (retrieval_accuracy * self.retrieval_accuracy_weight +
                                    length_penalty * self.length_penalty_weight +
                                    format_consistency * self.format_consistency_weight)
                    
                    print(f"\n🏆 最终结果:")
                    print(f"   📊 加权总分: {total_weighted:.4f}")
                    print(f"   🎯 最终奖励: {final_score:.4f} (映射到[-1,1]范围)")
                    print(f"{'='*80}\n")
                
            except Exception as e:
                print(f"Error computing score for item {i}: {e}")
                # 返回默认低分
                reward_tensor[i, valid_response_length - 1] = 0.1
                
                # 添加默认的额外信息 - 只保留3个核心维度
                for key in ['retrieval_accuracy', 'length_penalty', 'format_consistency']:
                    reward_extra_info[key].append(0.0)
                reward_extra_info['original_query'].append('')
                reward_extra_info['rewritten_query'].append('')
        
        if return_dict:
            return {
                "reward_tensor": reward_tensor,
                "reward_extra_info": reward_extra_info,
            }
        else:
            return reward_tensor
    
    def _extract_rewritten_query(self, response: str) -> str:
        """
        从模型响应中提取重写后的查询
        简单的实现，直接返回整个响应
        """
        return response.strip()
    
    def _calculate_semantic_consistency(self, original_query: str, rewritten_query: str) -> float:
        """计算语义一致性分数"""
        try:
            # 编码查询 - 批量编码更高效
            embeddings = self.bge_model.encode([original_query, rewritten_query], batch_size=2)
            original_embedding = embeddings[0]
            rewritten_embedding = embeddings[1]
            
            # 计算余弦相似度
            similarity = np.dot(original_embedding, rewritten_embedding) / (
                np.linalg.norm(original_embedding) * np.linalg.norm(rewritten_embedding)
            )
            
            return max(0.0, float(similarity))
        except Exception as e:
            print(f"语义一致性计算错误: {e}")
            return 0.5
    
    def _calculate_retrieval_accuracy(self, query: str, target_articles: List[str]) -> float:
        """
        计算检索准确率 - 重写查询后检索到的法条与目标法条的重合度
        """
        if not query or not target_articles or not hasattr(self, 'index'):
            return 0.0
        
        try:
            # 编码查询
            query_embedding = self.bge_model.encode([query], convert_to_tensor=True, normalize_embeddings=True)
            query_embedding = query_embedding.cpu().numpy()
            
            # FAISS检索
            _, I = self.index.search(query_embedding, self.retrieval_top_k)
            retrieved_indices = I[0]
            
            # 获取检索到的法条ID
            retrieved_article_ids = {self.article_ids[idx] for idx in retrieved_indices}
            
            # 计算命中数量
            hit_count = len(retrieved_article_ids.intersection(set(target_articles)))
            
            # 返回准确率 (命中数 / 目标数)
            accuracy = hit_count / len(target_articles)
            
            return accuracy
            
        except Exception as e:
            print(f"计算检索准确率时出错: {e}")
            return 0.0
    
    def _calculate_length_penalty(self, original_query: str, rewritten_query: str) -> float:
        """计算长度惩罚分数"""
        original_len = len(original_query.strip()) if original_query else 0
        rewritten_len = len(rewritten_query.strip()) if rewritten_query else 0
        
        # 如果原始查询为空或太短，给一个基础分数
        if original_len <= 3:
            # 如果重写查询有内容，给予部分分数
            return 0.5 if rewritten_len > 0 else 0.0
        
        length_ratio = rewritten_len / original_len
        
        # 调整理想长度比例范围，放宽标准
        if 0.8 <= length_ratio <= 3.0:
            return 1.0
        elif length_ratio < 0.8:
            # 太短，线性惩罚，但不要过于严格
            return max(0.3, length_ratio / 0.8)
        else:
            # 太长，指数惩罚，但不要过于严格
            return max(0.2, np.exp(-(length_ratio - 3.0) * 0.5))
    
    def _calculate_complexity_penalty(self, rewritten_query: str) -> float:
        """计算复杂度惩罚分数"""
        # 检测过度使用法律条文模板
        legal_patterns = [
            r'第\d+条',
            r'《[^》]+》',
            r'根据.*规定',
            r'依据.*法律',
            r'按照.*条款'
        ]
        
        pattern_count = 0
        for pattern in legal_patterns:
            pattern_count += len(re.findall(pattern, rewritten_query))
        
        # 适度使用法律术语是好的，但过度使用会被惩罚
        if pattern_count <= 2:
            return 1.0
        else:
            return max(0.0, 1.0 - (pattern_count - 2) * 0.2)
    
    def _calculate_format_consistency(self, response: str) -> float:
        """计算格式一致性分数"""
        score = 0.0
        
        # 降低对特定格式的依赖，更关注内容质量
        # 检查是否有结构化的内容
        if any(marker in response for marker in ["问题：", "查询：", "改写", "优化"]):
            score += 0.5
        
        # 检查是否包含法律相关术语
        legal_terms = ["法律", "条文", "法规", "规定", "违约", "合同", "权益", "责任", "赔偿"]
        if any(term in response for term in legal_terms):
            score += 0.3
        
        # 检查响应长度是否合理
        if 10 <= len(response) <= 500:
            score += 0.2
        
        return min(1.0, score)
    
    def _calculate_conciseness(self, rewritten_query: str) -> float:
        """计算简洁性分数"""
        # 检查是否包含冗余表达
        redundant_patterns = [
            r'请问',
            r'您好',
            r'谢谢',
            r'麻烦',
            r'帮忙',
            r'我想问',
            r'我想了解',
            r'能否告诉我'
        ]
        
        redundancy_count = 0
        for pattern in redundant_patterns:
            redundancy_count += len(re.findall(pattern, rewritten_query))
        
        # 简洁的查询应该避免冗余表达
        if redundancy_count == 0:
            return 1.0
        else:
            return max(0.0, 1.0 - redundancy_count * 0.3)
    
    def compute_score(self, prompts: List[str], responses: List[str], **kwargs) -> List[Dict[str, Any]]:
        """
        计算多维度奖励分数
        
        Args:
            prompts: 输入提示列表
            responses: 模型响应列表
            
        Returns:
            包含各维度分数的字典列表
        """
        results = []
        
        for prompt, response in zip(prompts, responses):
            try:
                # 从prompt中提取原始查询和目标法条
                original_query = self._extract_original_query_from_prompt(prompt)
                target_articles = self._extract_target_articles_from_prompt(prompt)
                
                # 从响应中提取重写后的查询
                rewritten_query = self._extract_rewritten_query(response)
                
                # 计算各维度分数
                semantic_score = self._calculate_semantic_consistency(original_query, rewritten_query)
                retrieval_score = self._calculate_retrieval_accuracy(rewritten_query, target_articles)
                length_score = self._calculate_length_penalty(original_query, rewritten_query)
                complexity_score = self._calculate_complexity_penalty(rewritten_query)
                format_score = self._calculate_format_consistency(response)
                conciseness_score = self._calculate_conciseness(rewritten_query)
                
                # 计算加权总分
                total_reward = (
                    semantic_score * self.semantic_consistency_weight +
                    retrieval_score * self.retrieval_accuracy_weight +
                    length_score * self.length_penalty_weight +
                    complexity_score * self.complexity_penalty_weight +
                    format_score * self.format_consistency_weight +
                    conciseness_score * self.conciseness_weight
                )
                
                # 将分数映射到[-1, 1]范围
                final_reward = 2.0 * total_reward - 1.0
                
                result = {
                    'score': final_reward,
                    'semantic_consistency_score': semantic_score,
                    'retrieval_accuracy_score': retrieval_score,
                    'length_penalty_score': length_score,
                    'complexity_penalty_score': complexity_score,
                    'format_consistency_score': format_score,
                    'conciseness_score': conciseness_score,
                    'total_reward': total_reward,
                    'original_query': original_query,
                    'rewritten_query': rewritten_query,
                    'retrieved_articles': []  # 可以添加检索到的文章信息
                }
                
                results.append(result)
                
            except Exception as e:
                print(f"计算奖励分数时出错: {e}")
                # 返回默认的低分
                results.append({
                    'score': -0.5,
                    'semantic_consistency_score': 0.0,
                    'retrieval_accuracy_score': 0.0,
                    'length_penalty_score': 0.0,
                    'complexity_penalty_score': 0.0,
                    'format_consistency_score': 0.0,
                    'conciseness_score': 0.0,
                    'total_reward': 0.25,
                    'original_query': '',
                    'rewritten_query': '',
                    'retrieved_articles': []
                })
        
        return results
    
    def _extract_original_query_from_prompt(self, prompt: str) -> str:
        """从prompt中提取原始查询"""
        # 方法1: 查找"问题："后面的内容
        if "问题：" in prompt:
            # 找到最后一个"问题："
            parts = prompt.split("问题：")
            if len(parts) > 1:
                query = parts[-1].strip()
                # 去掉assistant部分
                if "assistant" in query:
                    query = query.split("assistant")[0].strip()
                if "user" in query:
                    query = query.split("user")[0].strip()
                return query
        
        # 方法2: 查找用户输入部分
        if "user\n" in prompt:
            user_parts = prompt.split("user\n")
            if len(user_parts) > 1:
                user_content = user_parts[-1]
                # 提取"问题："后的内容
                if "问题：" in user_content:
                    query = user_content.split("问题：")[-1].strip()
                    return query
        
        # 方法3: 简单文本匹配
        lines = prompt.split('\n')
        for line in lines:
            if line.strip().startswith('问题：'):
                return line.split('问题：')[1].strip()
        
        # 如果都找不到，返回一个默认查询以避免长度为0
        print(f"警告：无法从prompt中提取原始查询，使用默认值")
        return "法律查询"
    
    def _extract_target_articles_from_prompt(self, prompt: str) -> List[str]:
        """
        从prompt中提取目标法条ID
        一个简单的实现，假设法条ID在特定标签中
        """
        # **废弃**：此方法逻辑有误，不再使用。正确的目标法条直接从data_item中获取。
        return []