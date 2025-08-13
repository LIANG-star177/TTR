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

# --- Query2Doc Reasoning Pipeline ---

class Query2DocReasoningPipeline:
    """
    Query2Doc reasoning pipeline for both legal and medical queries.
    """

    def __init__(self, domain="legal", random_seed=RANDOM_SEED):
        """Initialize the Query2Doc reasoning system."""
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
        print(f"Query2Doc Reasoning Pipeline initialized with {len(self.test_data)} test queries for {domain} domain.")

    def _set_seed(self, seed):
        """Set all relevant random seeds for reproducibility."""
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
            print(f"All random seeds have been set to: {seed}")

    async def _generate_pseudo_document_async(self, query: str, retries=3) -> str:
        """
        Asynchronously generate pseudo document for a query.
        """
        try:
            async with self.semaphore:
                if self.domain == "legal":
                    system_content = """你是一名法律 AI 专家，专门处理法律条文检索任务。根据下面的法律查询，请生成一个精准、正式、精炼的法律文档片段。"""
                    
                    user_content = f"法律查询：{query}\n\n请生成相关的法律文档片段："
                else:
                    system_content = """你是一名医疗 AI 专家，专门处理医疗咨询检索任务。根据下面的医疗查询，请生成一个精准、正式、精炼的医疗文档片段。"""
                    
                    user_content = f"医疗问题：{query}\n\n请生成相关的医学文档片段："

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
                        pseudo_document = response.choices[0].message.content.strip()
                        if pseudo_document:
                            return pseudo_document
                    except asyncio.TimeoutError:
                        print(f"API call timed out for query: {query[:50]}... (Attempt {attempt + 1}/{retries})")
                    except Exception as e:
                        print(f"API call failed for query: {query[:50]}..., Error: {e} (Attempt {attempt + 1}/{retries})")
                    await asyncio.sleep(REQUEST_DELAY)
            return f"根据问题：{query}，相关的专业知识和规定需要进行详细查找和分析。"
        except Exception as e:
            return f"根据问题：{query}，相关的专业知识和规定需要进行详细查找和分析。"

    def _generate_pseudo_document(self, query: str) -> str:
        """Synchronous wrapper for the async pseudo document generation."""
        # Ensure an event loop is running
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:  # 'RuntimeError: There is no current event loop...'
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)

        document = loop.run_until_complete(self._generate_pseudo_document_async(query))
        return document

    def process_and_save(self, output_file: str, sample_ratio: float = 1.0) -> None:
        """
        Processes queries from the test data to generate pseudo documents and saves them
        to a new file in the original format.
        """
        sample_ratio = max(0.0, min(1.0, sample_ratio))
        num_to_process = int(len(self.test_data) * sample_ratio)

        if num_to_process == 0:
            print("Sample ratio is too low, no queries to process.")
            return

        sampled_data = random.sample(self.test_data, num_to_process) if sample_ratio < 1.0 else self.test_data
        
        print(f"Processing {len(sampled_data)} queries ({sample_ratio:.1%}) for Query2Doc pseudo document generation...")

        results_to_save = []
        for item in tqdm(sampled_data, desc="Generating Query2Doc Pseudo Documents"):
            original_query = item["query"]
            print(f"\nProcessing query: {original_query}")
            
            pseudo_document = self._generate_pseudo_document(original_query)
            print(f"Generated Pseudo Document: {pseudo_document[:100]}...")
            
            # Combine query with pseudo document using [SEP] separator (Query2Doc approach)
            combined_query = f"{original_query} [SEP] {pseudo_document}"
            results_to_save.append({
                "query": combined_query,
                "law_articles": item["law_articles"]
            })

        # Save results to the specified output file
        with open(output_file, "w", encoding="utf-8") as f:
            for result in results_to_save:
                json.dump(result, f, ensure_ascii=False)
                f.write("\n")

        print(f"\nQuery2Doc pseudo document generation complete. Saved {len(results_to_save)} results to {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Query2Doc Reasoning Pipeline")
    parser.add_argument("--output", type=str, default="query2doc_reasoning_results.jsonl", help="Output file name for the reasoning results.")
    parser.add_argument("--sample_ratio", type=float, default=1.0, help="Fraction of test data to process (0.0 to 1.0).")
    parser.add_argument("--domain", type=str, default="legal", choices=["legal", "medical"], help="Domain for reasoning (legal or medical).")
    args = parser.parse_args()
    
    # Construct the full output path in the parent directory of the script
    output_path = os.path.join(project_root, args.output)

    print(f"Executing with arguments: --output {args.output} --sample_ratio {args.sample_ratio} --domain {args.domain}")
    print(f"Full output path will be: {output_path}")
            
    # Initialize and run the generator
    generator = Query2DocReasoningPipeline(domain=args.domain, random_seed=RANDOM_SEED)
    generator.process_and_save(output_file=output_path, sample_ratio=args.sample_ratio) 