# Copyright 2025 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
import os
import sys
from dataclasses import dataclass, field

import datasets
import torch
import transformers
from datasets import load_dataset
from transformers import set_seed
from transformers.trainer_utils import get_last_checkpoint
import json
from tqdm import tqdm
import sentence_transformers
from sentence_transformers.util import cos_sim
from topk_eva import init_knowledge_base, LocalDocQA, pred_law_metric

from open_r1.configs import GRPOConfig
from open_r1.rewards import (
    recall_reward,
    cooccurrence_reward,
    accuracy_reward,
    code_reward,
    format_reward,
    get_code_format_reward,
    get_cosine_scaled_reward,
    get_repetition_penalty_reward,
    len_reward,
    reasoning_steps_reward,
    tag_count_reward,
)
from open_r1.utils import get_tokenizer
from open_r1.utils.callbacks import get_callbacks
from open_r1.utils.wandb_logging import init_wandb_training
from trl import GRPOTrainer, ModelConfig, ScriptArguments, TrlParser, get_peft_config


logger = logging.getLogger(__name__)


@dataclass
class GRPOScriptArguments(ScriptArguments):
    """
    Script arguments for the GRPO training script.

    Args:
        reward_funcs (`list[str]`):
            List of reward functions. Possible values: 'accuracy', 'format', 'reasoning_steps', 'cosine', 'repetition_penalty', 'length', 'tag_count', 'code', 'code_format'.
        cosine_min_value_wrong (`float`):
            Minimum reward for cosine scaling for wrong answers.
        cosine_max_value_wrong (`float`):
            Maximum reward for cosine scaling for wrong answers.
        cosine_min_value_correct (`float`):
            Minimum reward for cosine scaling for correct answers.
        cosine_max_value_correct (`float`):
            Maximum reward for cosine scaling for correct answers.
        cosine_max_len (`int`):
            Maximum length for cosine scaling.
        code_language (`str`):
            Language for code format reward.
    """

    reward_funcs: list[str] = field(
        default_factory=lambda: ["accuracy", "format", "tag_count"],
        metadata={
            "help": "List of reward functions. Possible values: 'accuracy', 'format', 'reasoning_steps', 'cosine', 'repetition_penalty', 'length', tag_count', 'code', 'code_format'"
        },
    )
    cosine_min_value_wrong: float = field(
        default=0.0,
        metadata={"help": "Minimum reward for wrong answers"},
    )
    cosine_max_value_wrong: float = field(
        default=-0.5,
        metadata={"help": "Maximum reward for wrong answers"},
    )
    cosine_min_value_correct: float = field(
        default=0.5,
        metadata={"help": "Minimum reward for correct answers"},
    )
    cosine_max_value_correct: float = field(
        default=1.0,
        metadata={"help": "Maximum reward for correct answers"},
    )
    cosine_max_len: int = field(
        default=1000,
        metadata={"help": "Maximum length for scaling"},
    )
    repetition_n_grams: int = field(
        default=3,
        metadata={"help": "Number of n-grams for repetition penalty reward"},
    )
    repetition_max_penalty: float = field(
        default=-1.0,
        metadata={"help": "Maximum (negative) penalty for for repetition penalty reward"},
    )
    code_language: str = field(
        default="python",
        metadata={
            "help": "Language for code format reward. Based on E2B supported languages https://e2b.dev/docs/code-interpreting/supported-languages",
            "choices": ["python", "javascript", "r", "java", "bash"],
        },
    )

class Retriever:
    def __init__(self, model_path, law_database_path, device="cuda"):
        """初始化检索器"""
        self.device = torch.device(device)
        self.model = sentence_transformers.SentenceTransformer(model_path).to(self.device)
        self.model.max_seq_length = 4096  # 设置最大长度
        self.law_database = self.load_law_database(law_database_path)  # 载入法条库
        self.encoded_laws = self.encode_law_database()  # 预计算法条嵌入

    def load_law_database(self, law_database_path):
        """加载法条库"""
        with open(law_database_path, "r") as f:
            laws = json.load(f)  # 假设法条库是一个 JSON 文件
            # keys = list(laws.keys())[:1000]
            # laws = {key: laws[key] for key in keys}
        return laws  # laws 是一个字典，键为法条编号，值为法条内容

    def encode_law_database(self):
        """对法条库进行编码"""
        print("Encoding law database...")
        laws_texts = [law for law in self.law_database.values()]
        # encoded_laws = [self.model.encode(text) for text in laws_texts]
        encoded_laws = self.model.encode(laws_texts, batch_size=64, show_progress_bar=True)
        return encoded_laws

    def retrieve(self, query_rewrite, top_k=5):
        """检索最相关的 top_k 个法条"""
        query_embedding = self.model.encode(query_rewrite, show_progress_bar=False)
        similarities = [cos_sim(query_embedding, law_emb).item() for law_emb in self.encoded_laws]
        
        # 获取 top_k 个最相关的法条索引
        top_indices = sorted(range(len(similarities)), key=lambda i: similarities[i], reverse=True)[:top_k]
        
        # 返回 top_k 个法条
        retrieved_docs = [{"id": list(self.law_database.keys())[i], "text": list(self.law_database.values())[i]} for i in top_indices]
        return retrieved_docs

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


def smart_load_dataset(dataset_name, name=None):
    if os.path.isdir(dataset_name):
        # 说明是本地路径，走 parquet 加载
        return load_dataset("parquet", data_files={
            "train": os.path.join(dataset_name, "train-00000-of-00001.parquet"),
            "test": os.path.join(dataset_name, "test-00000-of-00001.parquet")
        })
    else:
        # 否则默认按 Hugging Face 的格式加载
        return load_dataset(dataset_name, name=name)
    
def main(script_args, training_args, model_args):
    # Set seed for reproducibility
    set_seed(training_args.seed)

    ###############
    # Setup logging
    ###############
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    log_level = training_args.get_process_log_level()
    logger.setLevel(log_level)
    datasets.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.enable_default_handler()
    transformers.utils.logging.enable_explicit_format()

    # Log on each process a small summary
    logger.warning(
        f"Process rank: {training_args.local_rank}, device: {training_args.device}, n_gpu: {training_args.n_gpu}"
        + f" distributed training: {bool(training_args.local_rank != -1)}, 16-bits training: {training_args.fp16}"
    )
    logger.info(f"Model parameters {model_args}")
    logger.info(f"Script parameters {script_args}")
    logger.info(f"Training parameters {training_args}")

    # Check for last checkpoint
    last_checkpoint = None
    if os.path.isdir(training_args.output_dir):
        last_checkpoint = get_last_checkpoint(training_args.output_dir)
    if last_checkpoint is not None and training_args.resume_from_checkpoint is None:
        logger.info(f"Checkpoint detected, resuming training at {last_checkpoint=}.")

    if "wandb" in training_args.report_to:
        init_wandb_training(training_args)

    # Load the dataset
    dataset = smart_load_dataset(script_args.dataset_name, name=script_args.dataset_config)

    ################
    # Load tokenizer
    ################
    tokenizer = get_tokenizer(model_args, training_args)

    # 在这里提前加载retriever
    model_path = "/home/u12321044/share/liang_52/art-rag/pretrained_model/BGE-m3"
    law_database_path = "/home/u12321044/share/liang_52/openr1/open-r1/datas/dataset/data_handler/medical_base.json"
    # retriever = Retriever(model_path, law_database_path)
    retriever = FAISS_Retriever(model_path, law_database_path)
    def recall_reward_func(completions, solution, **reward_kwargs):
        return recall_reward(completions, solution, **reward_kwargs, retriever=retriever)
    # recall_reward_func = lambda completions, solution: recall_reward(completions, solution, retriever)
    # Get reward functions
    REWARD_FUNCS_REGISTRY = {
        "recall_art": recall_reward_func,
        "cooccurrence": cooccurrence_reward,
        "accuracy": accuracy_reward,
        "format": format_reward,
        "reasoning_steps": reasoning_steps_reward,
        "cosine": get_cosine_scaled_reward(
            min_value_wrong=script_args.cosine_min_value_wrong,
            max_value_wrong=script_args.cosine_max_value_wrong,
            min_value_correct=script_args.cosine_min_value_correct,
            max_value_correct=script_args.cosine_max_value_correct,
            max_len=script_args.cosine_max_len,
        ),
        "repetition_penalty": get_repetition_penalty_reward(
            ngram_size=script_args.repetition_n_grams,
            max_penalty=script_args.repetition_max_penalty,
        ),
        "length": len_reward,
        "code": code_reward,
        "code_format": get_code_format_reward(language=script_args.code_language),
        "tag_count": tag_count_reward,
    }
    reward_funcs = [REWARD_FUNCS_REGISTRY[func] for func in script_args.reward_funcs]

    # Format into conversation
    def make_conversation(example):
        prompt = []

        if training_args.system_prompt is not None:
            prompt.append({"role": "system", "content": training_args.system_prompt})

        prompt.append({"role": "user", "content": example["problem"]})
        return {"prompt": prompt}

    dataset = dataset.map(make_conversation)

    for split in dataset:
        if "messages" in dataset[split].column_names:
            dataset[split] = dataset[split].remove_columns("messages")

    logger.info("*** Initializing model kwargs ***")
    torch_dtype = (
        model_args.torch_dtype if model_args.torch_dtype in ["auto", None] else getattr(torch, model_args.torch_dtype)
    )
    model_kwargs = dict(
        revision=model_args.model_revision,
        trust_remote_code=model_args.trust_remote_code,
        attn_implementation=model_args.attn_implementation,
        torch_dtype=torch_dtype,
        use_cache=False if training_args.gradient_checkpointing else True,
    )
    training_args.model_init_kwargs = model_kwargs

    #############################
    # Initialize the GRPO trainer
    #############################
    trainer = GRPOTrainer(
        model=model_args.model_name_or_path,
        reward_funcs=reward_funcs,
        args=training_args,
        train_dataset=dataset[script_args.dataset_train_split],
        eval_dataset=dataset[script_args.dataset_test_split] if training_args.eval_strategy != "no" else None,
        peft_config=get_peft_config(model_args),
        callbacks=get_callbacks(training_args, model_args),
        processing_class=tokenizer,
    )

    ###############
    # Training loop
    ###############
    logger.info("*** Train ***")
    checkpoint = None
    if training_args.resume_from_checkpoint is not None:
        checkpoint = training_args.resume_from_checkpoint
    elif last_checkpoint is not None:
        checkpoint = last_checkpoint
    train_result = trainer.train(resume_from_checkpoint=checkpoint)
    metrics = train_result.metrics
    metrics["train_samples"] = len(dataset[script_args.dataset_train_split])
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)
    trainer.save_state()

    ##################################
    # Save model and create model card
    ##################################
    logger.info("*** Save model ***")
    trainer.save_model(training_args.output_dir)
    logger.info(f"Model saved to {training_args.output_dir}")

    # Save everything else on main process
    kwargs = {
        "dataset_name": script_args.dataset_name,
        "tags": ["open-r1"],
    }
    if trainer.accelerator.is_main_process:
        trainer.create_model_card(**kwargs)
        # Restore k,v cache for fast inference
        trainer.model.config.use_cache = True
        trainer.model.config.save_pretrained(training_args.output_dir)

    ##########
    # Evaluate
    ##########
    if training_args.do_eval:
        logger.info("*** Evaluate ***")
        metrics = trainer.evaluate()
        metrics["eval_samples"] = len(dataset[script_args.dataset_test_split])
        trainer.log_metrics("eval", metrics)
        trainer.save_metrics("eval", metrics)

    #############
    # push to hub
    #############
    if training_args.push_to_hub:
        logger.info("Pushing to hub...")
        trainer.push_to_hub(**kwargs)


if __name__ == "__main__":
    parser = TrlParser((GRPOScriptArguments, GRPOConfig, ModelConfig))
    script_args, training_args, model_args = parser.parse_args_and_config()
    main(script_args, training_args, model_args)
