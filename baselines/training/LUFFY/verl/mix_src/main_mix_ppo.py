# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
"""
Note that we don't combine the main with ray_trainer as ray_trainer is used by other main.
"""

from verl import DataProto
import torch
from verl.utils.reward_score import gsm8k, math
from verl.trainer.ppo.ray_trainer import RayPPOTrainer
import logging
from deepscaler.rewards.math_reward import deepscaler_reward_fn, THOUGHT_DELIMITER_END, THOUGHT_DELIMITER_START
from typing import List, Union
from rank_bm25 import BM25Okapi
from verl.mix_src.reward_with_format import deepscaler_reward_fn_impl1
from verl.mix_src.math_verify_reward import reward_fn_math_verify, reward_fn_math_verify_no_think
from deepscaler.rewards.topk_eva import init_knowledge_base, LocalDocQA

def deepscaler_reward_fn_nothink(solution_str: str, ground_truth: Union[str, List[str]], enable_llm = False):
    solution_str = f"{THOUGHT_DELIMITER_START}\n{THOUGHT_DELIMITER_END}\n{solution_str}"
    return deepscaler_reward_fn(solution_str, ground_truth, enable_llm)

def _select_rm_score_fn(data_source, reward_impl_version):
    if data_source == 'openai/gsm8k':
        return gsm8k.compute_score
    elif data_source == 'lighteval/MATH':
        return math.compute_score
    else:
        if reward_impl_version == 0:
            return deepscaler_reward_fn
        elif reward_impl_version == 1:
            return deepscaler_reward_fn_impl1
        elif reward_impl_version == 2:
            return deepscaler_reward_fn_nothink
        elif reward_impl_version == 3:
            return reward_fn_math_verify
        elif reward_impl_version == 4:
            return reward_fn_math_verify_no_think
        else:
            raise NotImplementedError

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
    
class RewardManager():
    """The reward manager.
    """

    def __init__(self, tokenizer, num_examine, reward_impl_version, retriever=None) -> None:
        self.tokenizer = tokenizer
        self.num_examine = num_examine  # the number of batches of decoded responses to print to the console
        self.reward_impl_version = reward_impl_version
        self.retriever = retriever
        self.local_doc_qa = None
        self.vector_store = None
        self.documents = []
        self.doc_ids = []
        self.doc_to_index = {}
        self.bm25 = None
        self.device = "cuda:0"
        self.retriever = retriever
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
    
    def __call__(self, data: DataProto):
        """We will expand this function gradually based on the available datasets"""
        # If there is rm score, we directly return rm score. Otherwise, we compute via rm_score_fn
        if 'rm_scores' in data.batch.keys():
            return data.batch['rm_scores']

        reward_tensor = torch.zeros_like(data.batch['responses'], dtype=torch.float32)
        integer_reward_tensor = torch.zeros_like(data.batch['responses'], dtype=torch.float32)

        already_print_data_sources = {}

        from concurrent.futures import ThreadPoolExecutor
        from typing import Dict, Any
        #import threading
        # Thread-safe dict for tracking printed data sources
        # print_lock = threading.Lock()
        
        def process_item(args):
            i, data_item, already_print_data_sources = args
            prompt_ids = data_item.batch['prompts']
            prompt_length = prompt_ids.shape[-1]
            
            valid_prompt_length = data_item.batch['attention_mask'][:prompt_length].sum()
            valid_prompt_ids = prompt_ids[-valid_prompt_length:]

            response_ids = data_item.batch['responses'] 
            valid_response_length = data_item.batch['attention_mask'][prompt_length:].sum()
            valid_response_ids = response_ids[:valid_response_length]

            # decode
            # sequences = torch.cat((valid_prompt_ids, valid_response_ids))
            sequences = valid_response_ids
            sequences_str = self.tokenizer.decode(sequences)
            # # if not "no_think" in self.reward_impl_version:
            # from deepscaler.globals import THOUGHT_DELIMITER_START
            # # sequences_str = [THOUGHT_DELIMITER_START + seq.strip() for seq in sequences_str]
            # if self.reward_impl_version != 4:
            #     sequences_str = THOUGHT_DELIMITER_START + '\n' + sequences_str
            # # else:
            # #     breakpoint()
            # print(sequences_str)

            ground_truth = data_item.non_tensor_batch['reward_model']['ground_truth']

            # select rm_score
            data_source = data_item.non_tensor_batch['data_source']
            compute_score_fn = _select_rm_score_fn(data_source, reward_impl_version=self.reward_impl_version)
            # 传统只传一个retriever
            score, int_score = compute_score_fn(solution_str=sequences_str, ground_truth=ground_truth, components = self.get_retrieval_components(), retriever=self.retriever)

            # print(score)
            
            # with print_lock:
            #     if data_source not in already_print_data_sources:
            #         already_print_data_sources[data_source] = 0

            #     if already_print_data_sources[data_source] < self.num_examine:
            #         already_print_data_sources[data_source] += 1
            #         print(sequences_str)      
            return i, score, int_score, valid_response_length

        if self.reward_impl_version in {3, 4}:
            args = [(i, data[i], already_print_data_sources) for i in range(len(data))]
            results = list(process_item(args[i]) for i in range(len(args)))
        else:
            # Process items in parallel using ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=96) as executor:
                args = [(i, data[i], already_print_data_sources) for i in range(len(data))]
                results = list(executor.map(process_item, args))

        # Fill reward tensor with results
        for i, score, int_score, valid_response_length in results:
            reward_tensor[i, valid_response_length - 1] = score
            integer_reward_tensor[i, valid_response_length - 1] = int_score

        return reward_tensor, integer_reward_tensor


import ray
import hydra


@hydra.main(config_path='config', config_name='mix_ppo_trainer', version_base=None)
def main(config):
    if not ray.is_initialized():
        # this is for local ray cluster
        ray.init(num_gpus=2, runtime_env={'env_vars': {'TOKENIZERS_PARALLELISM': 'true', 'NCCL_DEBUG': 'WARN', "CUDA_VISIBLE_DEVICES": "0,1"}})
        print(ray.available_resources())
    ray.get(main_task.remote(config))


@ray.remote(num_gpus=1)
def main_task(config):
    from verl.utils.fs import copy_local_path_from_hdfs
    from transformers import AutoTokenizer

    # print initial config
    from pprint import pprint
    from omegaconf import OmegaConf
    import torch
    print("CUDA available?", torch.cuda.is_available())  # ✅ 确保这里是 True
    model_path = "/home/liang/LUFFY-main/data/open-art/model_base/BGE-m3"
    law_database_path = "/home/liang/LUFFY-main/data/open-art/model_base/article_base.json"
    retriever = FAISS_Retriever(model_path, law_database_path)
    pprint(OmegaConf.to_container(config, resolve=True))  # resolve=True will eval symbol values
    OmegaConf.resolve(config)

    # download the checkpoint from hdfs
    local_path = copy_local_path_from_hdfs(config.actor_rollout_ref.model.path)

    # instantiate tokenizer
    from verl.utils import hf_tokenizer
    tokenizer = hf_tokenizer(local_path)

    # define worker classes
    if config.actor_rollout_ref.actor.strategy == 'fsdp':
        assert config.actor_rollout_ref.actor.strategy == config.critic.strategy
        from verl.workers.fsdp_workers import ActorRolloutRefWorker, CriticWorker
        from verl.single_controller.ray import RayWorkerGroup
        ray_worker_group_cls = RayWorkerGroup

    elif config.actor_rollout_ref.actor.strategy == 'megatron':
        raise NotImplementedError('megatron is not supported')
        assert config.actor_rollout_ref.actor.strategy == config.critic.strategy
        from verl.workers.megatron_workers import ActorRolloutRefWorker, CriticWorker
        from verl.single_controller.ray.megatron import NVMegatronRayWorkerGroup
        ray_worker_group_cls = NVMegatronRayWorkerGroup

    else:
        raise NotImplementedError

    from verl.trainer.ppo.ray_trainer import ResourcePoolManager, Role
    from .mix_fsdp_worker import MIXActorRolloutRefWorker

    global_pool_id = 'global_pool'
    resource_pool_spec = {
        global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes,
    }

    if config.actor_rollout_ref.ref.use_ref:
        role_worker_mapping = {
            Role.ActorRollout: ray.remote(MIXActorRolloutRefWorker),
            Role.Critic: ray.remote(CriticWorker),
            Role.RefPolicy: ray.remote(MIXActorRolloutRefWorker)
        }
        mapping = {
            Role.ActorRollout: global_pool_id,
            Role.Critic: global_pool_id,
            Role.RefPolicy: global_pool_id,
        }
    else:
        role_worker_mapping = {
            Role.ActorRollout: ray.remote(MIXActorRolloutRefWorker),
            Role.Critic: ray.remote(CriticWorker),
        }
        mapping = {
            Role.ActorRollout: global_pool_id,
            Role.Critic: global_pool_id,
        }

    # we should adopt a multi-source reward function here
    # - for rule-based rm, we directly call a reward score
    # - for model-based rm, we call a model
    # - for code related prompt, we send to a sandbox if there are test cases
    # - finally, we combine all the rewards together
    # - The reward type depends on the tag of the data
    if config.reward_model.enable:
        if config.reward_model.strategy == 'fsdp':
            from verl.workers.fsdp_workers import RewardModelWorker
        elif config.reward_model.strategy == 'megatron':
            from verl.workers.megatron_workers import RewardModelWorker
        else:
            raise NotImplementedError
        role_worker_mapping[Role.RewardModel] = ray.remote(RewardModelWorker)
        mapping[Role.RewardModel] = global_pool_id

    reward_fn = RewardManager(tokenizer=tokenizer, num_examine=0, reward_impl_version=config.data.reward_impl_version, retriever=retriever)

    # Note that we always use function-based RM for validation
    val_reward_fn = RewardManager(tokenizer=tokenizer, num_examine=1, reward_impl_version=config.data.reward_impl_version, retriever=retriever)

    resource_pool_manager = ResourcePoolManager(resource_pool_spec=resource_pool_spec, mapping=mapping)

    from .mix_trainer import MIXRayPPOTrainer
    if not config.trainer.acc_rebatch:
        trainer = MIXRayPPOTrainer(config=config,
                                tokenizer=tokenizer,
                                role_worker_mapping=role_worker_mapping,
                                resource_pool_manager=resource_pool_manager,
                                ray_worker_group_cls=ray_worker_group_cls,
                                reward_fn=reward_fn,
                                val_reward_fn=val_reward_fn)
    else:
        from .mix_trainer_acc_rebatch import MIXRayPPOTrainerAccRebatch
        trainer = MIXRayPPOTrainerAccRebatch(config=config,
                                tokenizer=tokenizer,
                                role_worker_mapping=role_worker_mapping,
                                resource_pool_manager=resource_pool_manager,
                                ray_worker_group_cls=ray_worker_group_cls,
                                reward_fn=reward_fn,
                                val_reward_fn=val_reward_fn)
    print("init training complete!")
    print("CUDA available?", torch.cuda.is_available()) 
    print(ray.available_resources())
    trainer.init_workers()
    trainer.fit()


if __name__ == '__main__':
    main()
