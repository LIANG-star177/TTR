#!/usr/bin/env python3
"""
Convert medical JSON data to DAPO training format (parquet)
"""
import json
import pandas as pd
import numpy as np
from pathlib import Path

def convert_medical_data():
    """
    将医疗JSON数据转换为DAPO训练格式
    """
    
    # 医疗prompt
    medical_system_prompt = """你是一位医疗查询优化专家，专门负责将用户的医疗相关问题转换为更精确、更适合检索的查询。请遵循以下要求：

1. 陈述转问题：将描述性陈述转换为明确的问题形式
2. 意图推理：理解用户真正想要了解的医疗信息
3. 专业术语：使用准确的医学术语替换口语化表达
4. 简洁明确：保持查询简洁的同时确保关键信息完整

请直接输出改写后的医疗查询，使其更适合在医疗知识库中进行准确检索。"""
    
    # 读取医疗训练数据
    input_file = Path("/home/liang/baseline/verl-gm-tyx-puffin-main/data/med_diff_train.json")
    output_file = Path("/home/liang/baseline/verl-gm-tyx-puffin-main/data/dapo_medical_train_v1.parquet")
    
    print(f"Reading medical data from: {input_file}")
    
    # 构建训练数据
    training_data = []
    
    with open(input_file, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            try:
                data = json.loads(line.strip())
                query = data.get('query', '').strip()
                medical_answers = data.get('law_articles', [])  # 注意：这里用的是law_articles字段
                
                if not query or not medical_answers:
                    continue
                
                # 构建prompt对话格式
                prompt = np.array([
                    {'content': medical_system_prompt, 'role': 'system'},
                    {'content': f'问题：{query}', 'role': 'user'}
                ], dtype=object)
                
                # 构建ground truth - 提取相关医疗问题关键词
                medical_questions = []
                for answer in medical_answers:
                    # 从答案中提取可能的相关问题关键词
                    if '建议' in answer:
                        medical_questions.append('建议治疗方法')
                    if '检查' in answer:
                        medical_questions.append('相关检查项目')
                    if '药物' in answer or '吃药' in answer:
                        medical_questions.append('药物治疗')
                    if '症状' in answer:
                        medical_questions.append('症状表现')
                
                if not medical_questions:
                    medical_questions = ['医疗咨询']
                
                # 构建数据条目
                entry = {
                    'prompt': prompt,
                    'data_source': 'medical_retrieval',
                    'reward_model': {
                        'ground_truth': np.array(medical_answers, dtype=object)
                    },
                    'extra_info': {
                        'medical_questions': np.array(medical_questions, dtype=object),
                        'original_query': query
                    }
                }
                
                training_data.append(entry)
                
                if line_num % 1000 == 0:
                    print(f"Processed {line_num} samples...")
                    
            except Exception as e:
                print(f"Error processing line {line_num}: {e}")
                continue
    
    print(f"Total processed samples: {len(training_data)}")
    
    # 转换为DataFrame
    df = pd.DataFrame(training_data)
    
    # 保存为parquet
    print(f"Saving to: {output_file}")
    df.to_parquet(output_file, engine='pyarrow')
    
    print(f"Conversion completed! Saved {len(df)} samples to {output_file}")
    
    # 显示样本信息
    print(f"\nDataFrame info:")
    print(f"Shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    
    # 显示第一个样本
    if len(df) > 0:
        print(f"\nFirst sample:")
        first_sample = df.iloc[0]
        print(f"Prompt: {first_sample['prompt']}")
        print(f"Data source: {first_sample['data_source']}")
        print(f"Extra info: {first_sample['extra_info']}")

if __name__ == "__main__":
    convert_medical_data() 