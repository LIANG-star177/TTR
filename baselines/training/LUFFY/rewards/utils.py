"""Utility functions for DeepScaler.

This module contains various utility functions for making API calls to LLMs,
implementing RAG functionality, and managing network ports.
"""
import time
from typing import List, Union

import torch
import vertexai
import openai
from google.cloud.aiplatform_v1beta1.types.content import SafetySetting
from vertexai.generative_models import (
    GenerationConfig,
    GenerativeModel,
    HarmBlockThreshold,
    HarmCategory
)
from sentence_transformers import SentenceTransformer, util

from deepscaler.globals import GCP_PROJECT_ID, GCP_LOCATION, GEMINI_MODEL, OAI_RM_MODEL

import re
import jieba

def extract_thinking(content: str) -> str:
    """
    从 completion 内容中提取 <thinking> 标签内的思考过程。
    
    参数:
        content (str): completion 的原始字符串内容。
        
    返回:
        str: 提取出的思考过程文本。如果未找到则返回原始 content。
    """
    thinking_match = re.search(r'<thinking>(.*?)</thinking>', content, re.DOTALL)
    if thinking_match:
        return thinking_match.group(1).strip()
    return content.strip()  # 如果没提取到，返回原始文本（

def tokenize(text):
    """
    对文本进行预处理和分词。
    
    参数:
        text (str): 输入文本。
        
    返回:
        list: 分词后的词列表。
    """
    # 去除标点符号
    text = re.sub(r'[^\w\s]', '', text)
    # 去除空白字符
    text = text.strip()
    # 使用 jieba 分词
    return list(jieba.cut(text))

def cooccurrence_reward(completions, solution, **kwargs):
    """
    奖励函数：计算模型生成内容与标准答案之间的共现词数，
    并归一化为 [0, 1] 范围的奖励值。
    
    参数:
        completions (list of list of dict): 模型生成的 completion 列表。
        solutions (list of str): 标准答案列表。
        
    返回:
        list of float: 每个 completion 对应的奖励值。
    """
    contents = [extract_thinking(completion[0]["content"]) for completion in completions]
    rewards = []

    for content, per_solution in zip(contents, solution):
        # 分词处理
        content_tokens = tokenize(content)
        solution_tokens = tokenize(per_solution)

        # 转换为集合
        content_set = set(content_tokens)
        solution_set = set(solution_tokens)

        # 计算交集
        common = len(content_set.intersection(solution_set))

        # print(content_set)
        # print(solution_set)

        # 归一化处理（召回率）
        if len(solution_set) == 0:
            reward = 0.0
        else:
            reward = common / len(content_set)

        rewards.append(float(reward))

    return rewards

def format_reward(completions, **kwargs):
    pattern = r"<think>\s*.*?\s*</think>\s*<answer>\s*.*?\s*</answer>\s*<\|im_end\|>\s*"
    completion_contents = [completion[0]["content"] for completion in completions]
    matches = [re.fullmatch(pattern, content, re.DOTALL) for content in completion_contents]
    # with open("/home/liang/LUFFY-main/saved_models/log.txt", "a") as f:
    #     for content, match in zip(completion_contents, matches):
    #         if not match:
    #             print("❌ No Match:", repr(content), file=f)
    #         else:
    #             print("✅ Match:", repr(content), file=f)
    return [1.0 if match else 0.0 for match in matches]

def process_llm_output(completion):
    """
    处理 LLM 输出，提取并返回改写后的 query 和原始 query。
    
    completion: str - LLM 输出的完整内容，包括可能的思考过程和答案。

    返回:
        - refined_query (str): 改写后的查询，准备送入检索系统。
        - original_query (str): 原始查询，供对比分析使用。
        - think_process (str): LLM 生成的思考过程，可能为空。
    """
    # 正则匹配 <think> 和 <answer> 部分
    think_pattern = r'<think>(.*?)</think>'
    answer_pattern = r'<answer>(.*?)</answer>'
    
    think_match = re.search(think_pattern, completion, re.DOTALL)
    answer_match = re.search(answer_pattern, completion, re.DOTALL)
    
    think_process = think_match.group(1).strip() if think_match else ''
    answer_text = answer_match.group(1).strip() if answer_match else ''
    
    # 尝试从 <answer> 中提取改写后的 Query 和原始 Query
    refined_query = ''
    original_query = ''
    
    query_pattern = r'优化后的 Query: (.*?) 原 Query: (.*)'
    query_match = re.search(query_pattern, answer_text, re.DOTALL)
    
    if query_match:
        refined_query = query_match.group(1).strip()
        original_query = query_match.group(2).strip()
    
    # 兜底策略（Fallback）
    if not refined_query:
        if answer_text:  
            # 如果 <answer> 存在但没有找到"优化后的 Query"，则用整个 <answer>
            refined_query = answer_text
        else:
            # 如果 <answer> 也为空，则直接使用整个 completion
            refined_query = completion.strip()
    refined_query = refined_query.replace("优化后的 Query:", "").replace("原 Query:", "")  # 去除空格
    original_query = original_query.replace("原 Query:", "")  # 去除空格
    return refined_query, original_query, think_process

def call_oai_rm_llm(
    prompt: str,
    system_prompt: str,
    n: int = 1,
    temperature: float = 1.0,
    model_id: str = OAI_RM_MODEL,
    retry_count: int = 1000000000
) -> Union[str, List[str]]:
    """Call OpenAI API with retry logic.

    Args:
        prompt: The text prompt to send to the model
        system_prompt: System instruction for the model
        n: Number of completions to generate
        temperature: Sampling temperature
        model_id: OpenAI model ID to use
        retry_count: Number of retries on rate limit errors

    Returns:
        Generated text(s) from the model
    """
    client = openai.OpenAI()
    backoff = 1
    retry_count = int(retry_count)

    for _ in range(retry_count):
        try:
            response = client.chat.completions.create(
                model=model_id,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt}
                ],
                temperature=temperature,
                n=n,
            )
            break
        except Exception as exc:
            if "429" in str(exc):
                print("Retry due to rate limit: ", exc)
                time.sleep(backoff)
                backoff = min(backoff * 2, 64)  # Exponential backoff up to 64s
                continue
            print("Exception: ", exc)
            return []

    if n == 1:
        return response.choices[0].message.content
    return [choice.message.content for choice in response.choices]


def call_gemini_llm(
    prompt: str,
    system_prompt: str,
    n: int = 1,
    temperature: float = 1.0,
    project_id: str = GCP_PROJECT_ID,
    location: str = GCP_LOCATION,
    model_id: str = GEMINI_MODEL,
    retry_count: int = 1000000000
) -> Union[str, List[str]]:
    """Call Gemini LLM on Vertex AI with retry logic.

    Args:
        prompt: Text prompt to send to the model
        system_prompt: System instruction for the model
        n: Number of responses to generate
        temperature: Sampling temperature
        project_id: GCP project ID
        location: GCP region
        model_id: Gemini model resource name
        retry_count: Number of retries on rate limit errors

    Returns:
        Generated text(s) from the model

    Raises:
        NotImplementedError: If API access is denied
    """
    vertexai.init(project=project_id, location=location)

    harm_categories = [
        HarmCategory.HARM_CATEGORY_UNSPECIFIED,
        HarmCategory.HARM_CATEGORY_HARASSMENT,
        HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
        HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
        HarmCategory.HARM_CATEGORY_HATE_SPEECH,
    ]

    model = GenerativeModel(
        model_name=model_id,
        system_instruction=[system_prompt],
    )

    backoff = 1
    retry_count = int(retry_count)
    generation_config = GenerationConfig(
        temperature=temperature,
        candidate_count=n,
    )

    for _ in range(retry_count):
        try:
            response = model.generate_content(
                [prompt],
                generation_config=generation_config,
                safety_settings=[
                    SafetySetting(category=h, threshold=HarmBlockThreshold.BLOCK_NONE)
                    for h in harm_categories
                ]
            )
            break
        except Exception as exc:
            if "429" in str(exc):
                print("Retry due to rate limit: ", exc)
                time.sleep(backoff)
                backoff = min(backoff * 2, 64)
                continue
            if "403" in str(exc):
                print("NO ACCESS TO ENDPOINT", exc)
                raise NotImplementedError("API access denied") from exc
            print("Exception: ", exc)
            return []

    try:
        # Keep this to check for errors in indexing.
        [candidate.text for candidate in response.candidates]
        if len(response.candidates) == 1:
            return response.candidates[0].text
        return [candidate.text for candidate in response.candidates]
    except Exception as exc:
        print("Error extracting text from response:", exc)
        return []


class RAG:
    """Retrieval Augmented Generation implementation using sentence transformers."""

    def __init__(self, docs: List[str], model: str = "sentence-transformers/all-MiniLM-L6-v2"):
        """Initialize RAG with documents and model.

        Args:
            docs: List of documents to encode
            model: SentenceTransformer model name
        """
        self.model = SentenceTransformer(model)
        self.docs = docs
        self.embeddings = self.model.encode(docs, convert_to_tensor=True)

    def top_k(self, query: str, k: int = 1) -> List[dict]:
        """Find top-k most similar documents to query.

        Args:
            query: Search query text
            k: Number of results to return

        Returns:
            List of dicts containing similarity scores and document texts
        """
        query_embedding = self.model.encode(query, convert_to_tensor=True)
        cos_scores = util.cos_sim(query_embedding, self.embeddings)[0]
        top_results = torch.topk(cos_scores, k=k)

        results = []
        for score, idx in zip(top_results.values, top_results.indices):
            results.append({
                'score': score,
                'text': self.docs[int(idx)]
            })
        return results
