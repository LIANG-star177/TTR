import re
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