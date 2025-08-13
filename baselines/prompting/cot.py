import json
import os
import asyncio
import time
import random
from typing import Dict, List, Any
import numpy as np
from tqdm import tqdm
from openai import AsyncOpenAI
import sys
import argparse

# --- Constants ---

# Use relative path from the script location
pipeline_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(pipeline_dir)
if project_root not in sys.path:
    sys.path.append(project_root)

# Input data file (both legal and medical)
LEGAL_TEST_DATA_PATH = os.path.join(project_root, "art_diff_test.json")
MEDICAL_TEST_DATA_PATH = os.path.join(project_root, "med_diff_test.json")

# API Constants
client = AsyncOpenAI(
    api_key="sk-",
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)

# Concurrency Control
SEMAPHORE_LIMIT = 5
REQUEST_DELAY = 1

# Configuration
RANDOM_SEED = 42

# --- CoT Reasoning Pipeline ---

class CoTReasoningPipeline:
    """
    Chain of Thought reasoning pipeline for both legal and medical queries.
    """

    def __init__(self, domain="legal", random_seed=RANDOM_SEED):
        """Initialize the CoT reasoning system."""
        self._set_seed(random_seed)
        
        self.domain = domain
        self.test_data_path = LEGAL_TEST_DATA_PATH if domain == "legal" else MEDICAL_TEST_DATA_PATH

        # Load test data
        self.test_data = []
        try:
            with open(self.test_data_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            self.test_data.append(json.loads(line))
                        except json.JSONDecodeError as e:
                            print(f"Skipping invalid JSON line: {line[:100]}... Error: {e}")
        except FileNotFoundError:
            print(f"FATAL: Test data file not found at {self.test_data_path}. Exiting.")
            sys.exit(1)
        except Exception as e:
            print(f"Error reading test data: {e}")
            sys.exit(1)

        # Concurrency semaphore
        self.semaphore = asyncio.Semaphore(SEMAPHORE_LIMIT)
        print(f"CoT Reasoning Pipeline initialized with {len(self.test_data)} test queries for {domain} domain.")

    def _set_seed(self, seed):
        """Set all relevant random seeds for reproducibility."""
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
            print(f"All random seeds have been set to: {seed}")

    async def _generate_cot_reasoning_async(self, query: str, retries=3) -> str:
        """
        Asynchronously generate CoT reasoning for a query.
        """
        try:
            async with self.semaphore:
                if self.domain == "legal":
                    system_content = """你是一名法律 AI 专家，专门处理法律条文检索任务。根据下面的法律查询，请一步步思考并生成更精准、正式的查询，以提高检索准确性。"""
                    
                    user_content = f"法律查询：{query}\n\n请一步步思考："
                else:
                    system_content = """你是一名医疗 AI 专家，专门处理医疗咨询检索任务。根据下面的医疗查询，请一步步思考并生成更精准、正式的查询，以提高检索准确性。"""
                    
                    user_content = f"医疗问题：{query}\n\n请一步步思考："

                for attempt in range(retries):
                    try:
                        response = await asyncio.wait_for(
                            client.chat.completions.create(
                                model="qwen-turbo",
                                messages=[{"role": "system", "content": system_content}, {"role": "user", "content": user_content}],
                                temperature=0.0,
                                max_tokens=1024
                            ),
                            timeout=15
                        )
                        cot_reasoning = response.choices[0].message.content.strip()
                        if cot_reasoning:
                            return cot_reasoning
                    except asyncio.TimeoutError:
                        print(f"API call timed out for query: {query[:50]}... (Attempt {attempt + 1}/{retries})")
                    except Exception as e:
                        print(f"API call failed for query: {query[:50]}..., Error: {e} (Attempt {attempt + 1}/{retries})")
                    await asyncio.sleep(REQUEST_DELAY)
            return f"针对问题：{query}，需要进行深入的专业分析和相关知识的研究。"
        except Exception as e:
            return f"针对问题：{query}，需要进行深入的专业分析和相关知识的研究。"

    def _generate_cot_reasoning(self, query: str) -> str:
        """Synchronous wrapper for the async CoT reasoning generation."""
        # Ensure an event loop is running
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:  # 'RuntimeError: There is no current event loop...'
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)

        reasoning = loop.run_until_complete(self._generate_cot_reasoning_async(query))
        return reasoning

    def process_and_save(self, output_file: str, sample_ratio: float = 1.0) -> None:
        """
        Processes queries from the test data to generate CoT reasoning and saves them
        to a new file in the original format.
        """
        sample_ratio = max(0.0, min(1.0, sample_ratio))
        num_to_process = int(len(self.test_data) * sample_ratio)

        if num_to_process == 0:
            print("Sample ratio is too low, no queries to process.")
            return

        sampled_data = random.sample(self.test_data, num_to_process) if sample_ratio < 1.0 else self.test_data
        
        print(f"Processing {len(sampled_data)} queries ({sample_ratio:.1%}) for CoT reasoning...")

        results_to_save = []
        for item in tqdm(sampled_data, desc="Generating CoT Reasoning"):
            original_query = item["query"]
            print(f"\nProcessing query: {original_query}")
            
            cot_reasoning = self._generate_cot_reasoning(original_query)
            print(f"Generated CoT Reasoning: {cot_reasoning[:100]}...")
            
            # Save the reasoning result as the new query
            results_to_save.append({
                "query": cot_reasoning,
                "law_articles": item["law_articles"]
            })

        # Save results to the specified output file
        with open(output_file, "w", encoding="utf-8") as f:
            for result in results_to_save:
                json.dump(result, f, ensure_ascii=False)
                f.write("\n")

        print(f"\nCoT reasoning generation complete. Saved {len(results_to_save)} results to {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CoT Reasoning Pipeline")
    parser.add_argument("--output", type=str, default="cot_reasoning_results.jsonl", help="Output file name for the reasoning results.")
    parser.add_argument("--sample_ratio", type=float, default=1.0, help="Fraction of test data to process (0.0 to 1.0).")
    parser.add_argument("--domain", type=str, default="legal", choices=["legal", "medical"], help="Domain for reasoning (legal or medical).")
    args = parser.parse_args()
    
    # Construct the full output path in the parent directory of the script
    output_path = os.path.join(project_root, args.output)

    print(f"Executing with arguments: --output {args.output} --sample_ratio {args.sample_ratio} --domain {args.domain}")
    print(f"Full output path will be: {output_path}")
            
    # Initialize and run the generator
    generator = CoTReasoningPipeline(domain=args.domain, random_seed=RANDOM_SEED)
    generator.process_and_save(output_file=output_path, sample_ratio=args.sample_ratio) 