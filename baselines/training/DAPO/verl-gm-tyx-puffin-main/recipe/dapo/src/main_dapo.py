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
from .dapo_ray_trainer import RayDAPOTrainer

import os
import ray
import hydra


def get_custom_reward_fn(config):
    import importlib.util, os

    reward_fn_config = config.get("custom_reward_function") or {}
    file_path = reward_fn_config.get("path")
    if not file_path:
        return None

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Reward function file '{file_path}' not found.")

    spec = importlib.util.spec_from_file_location("custom_module", file_path)
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception as e:
        raise RuntimeError(f"Error loading module from '{file_path}': {e}")

    function_name = reward_fn_config.get("name")

    if not hasattr(module, function_name):
        raise AttributeError(f"Reward function '{function_name}' not found in '{file_path}'.")

    print(f"using customized reward function '{function_name}' from '{file_path}'")

    return getattr(module, function_name)


@hydra.main(config_path='config', config_name='dapo_trainer', version_base=None)
def main(config):
    run_ppo(config)


def run_ppo(config) -> None:
    import os
    # TODO(linjunrong.ocss884): this ENV is left for resolving SGLang conflict with ray devices
    # isolation, will solve in the future
    os.environ["ENSURE_CUDA_VISIBLE_DEVICES"] = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if not ray.is_initialized():
        # this is for local ray cluster
        # 强制设置CUDA环境变量到当前进程
        os.environ['CUDA_VISIBLE_DEVICES'] = '0,1'
        os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID' 
        os.environ['CUDA_LAUNCH_BLOCKING'] = '0'
        
        print(f"Ray初始化前检查CUDA: {os.environ.get('CUDA_VISIBLE_DEVICES')}")
        
        # 简化Ray初始化，让它自动检测GPU
        ray.init(
            runtime_env={
                'env_vars': {
                    'TOKENIZERS_PARALLELISM': 'true',
                    'NCCL_DEBUG': 'WARN',
                    'VLLM_LOGGING_LEVEL': 'WARN',
                    'CUDA_VISIBLE_DEVICES': '0,1',
                    'CUDA_DEVICE_ORDER': 'PCI_BUS_ID',
                    'CUDA_LAUNCH_BLOCKING': '0'
                }
            }
        )

    runner = TaskRunner.remote()
    ray.get(runner.run.remote(config))


@ray.remote(num_cpus=1, num_gpus=1)  # TaskRunner使用1个GPU
class TaskRunner:

    def run(self, config):
        from verl.utils.fs import copy_to_local
        # print initial config
        from pprint import pprint
        from omegaconf import OmegaConf
        pprint(OmegaConf.to_container(config, resolve=True))  # resolve=True will eval symbol values
        OmegaConf.resolve(config)

        # download the checkpoint from hdfs
        local_path = copy_to_local(config.actor_rollout_ref.model.path)

        # instantiate tokenizer
        from verl.utils import hf_tokenizer, hf_processor
        tokenizer = hf_tokenizer(local_path)
        processor = hf_processor(local_path, use_fast=True)  # used for multimodal LLM, could be none

        # define worker classes
        if config.actor_rollout_ref.actor.strategy == 'fsdp':
            assert config.actor_rollout_ref.actor.strategy == config.critic.strategy
            from verl.workers.fsdp_workers import ActorRolloutRefWorker, CriticWorker
            from verl.single_controller.ray import RayWorkerGroup
            ray_worker_group_cls = RayWorkerGroup

        elif config.actor_rollout_ref.actor.strategy == 'megatron':
            assert config.actor_rollout_ref.actor.strategy == config.critic.strategy
            from verl.workers.megatron_workers import ActorRolloutRefWorker, CriticWorker
            from verl.single_controller.ray.megatron import NVMegatronRayWorkerGroup
            ray_worker_group_cls = NVMegatronRayWorkerGroup

        else:
            raise NotImplementedError

        from verl.trainer.ppo.ray_trainer import ResourcePoolManager, Role

        role_worker_mapping = {
            Role.ActorRollout: ray.remote(ActorRolloutRefWorker),
            Role.Critic: ray.remote(CriticWorker),
            Role.RefPolicy: ray.remote(ActorRolloutRefWorker)
        }

        global_pool_id = 'global_pool'
        resource_pool_spec = {
            global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes,
        }
        mapping = {
            Role.ActorRollout: global_pool_id,
            Role.Critic: global_pool_id,
            Role.RefPolicy: global_pool_id,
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

        # reference model
        if config.algorithm.use_kl_in_reward or config.actor_rollout_ref.actor.use_kl_loss:
            role_worker_mapping[Role.RefPolicy] = ray.remote(ActorRolloutRefWorker)
            mapping[Role.RefPolicy] = global_pool_id

        reward_manager_name = config.reward_model.get("reward_manager", "naive")
        if reward_manager_name == 'naive':
            from verl.workers.reward_manager import NaiveRewardManager
            reward_manager_cls = NaiveRewardManager
        elif reward_manager_name == 'prime':
            from verl.workers.reward_manager import PrimeRewardManager
            reward_manager_cls = PrimeRewardManager
        elif reward_manager_name == 'dapo':
            from verl.workers.reward_manager import DAPORewardManager
            reward_manager_cls = DAPORewardManager
        elif reward_manager_name == 'legal_retrieval':
            from verl.workers.reward_manager import LegalRetrievalRewardManager
            reward_manager_cls = LegalRetrievalRewardManager
        elif reward_manager_name == 'legal_retrieval_improved':
            from verl.workers.reward_manager import ImprovedLegalRetrievalRewardManager
            reward_manager_cls = ImprovedLegalRetrievalRewardManager
        elif reward_manager_name == 'legal_retrieval_improved_v2':
            from verl.workers.reward_manager import ImprovedLegalRetrievalRewardManagerV2
            reward_manager_cls = ImprovedLegalRetrievalRewardManagerV2
        elif reward_manager_name == 'medical_retrieval_v1':
            from verl.workers.reward_manager.medical_retrieval_v1 import MedicalRetrievalRewardManager
            reward_manager_cls = MedicalRetrievalRewardManager
        else:
            raise NotImplementedError

        compute_score = get_custom_reward_fn(config)
        
        # 为legal_retrieval reward manager准备额外参数
        reward_manager_kwargs = {
            'tokenizer': tokenizer,  
            'num_examine': 0,
            'compute_score': compute_score,
            'reward_fn_key': config.data.reward_fn_key,
            'max_resp_len': config.data.max_response_length,
            'overlong_buffer_cfg': config.reward_model.overlong_buffer
        }
        
        val_reward_manager_kwargs = {
            'tokenizer': tokenizer,
            'num_examine': 1, 
            'compute_score': compute_score,
            'reward_fn_key': config.data.reward_fn_key,
            'max_resp_len': config.data.max_response_length,
            'overlong_buffer_cfg': config.reward_model.overlong_buffer
        }
        
        # 为legal_retrieval类型添加特殊参数
        if reward_manager_name in ['legal_retrieval', 'legal_retrieval_improved', 'legal_retrieval_improved_v2']:
            # 从config中获取法律检索相关参数
            bge_model_path = config.reward_model.get('bge_model_path', 'BAAI/bge-m3')
            law_db_path = config.reward_model.get('law_db_path', None)
            retrieval_top_k = config.reward_model.get('retrieval_top_k', 20)
            
            # 添加法律检索特有参数
            legal_params = {
                'bge_model_path': bge_model_path,
                'law_db_path': law_db_path, 
                'retrieval_top_k': retrieval_top_k
            }
            
            # 为improved_v2版本添加权重参数
            if reward_manager_name == 'legal_retrieval_improved_v2':
                weight_params = {
                    'retrieval_accuracy_weight': config.reward_model.get('retrieval_accuracy_weight', 0.5),
                    'length_penalty_weight': config.reward_model.get('length_penalty_weight', 0.3),
                    'format_consistency_weight': config.reward_model.get('format_consistency_weight', 0.2)
                }
                legal_params.update(weight_params)
            
            # 更新参数字典
            reward_manager_kwargs.update(legal_params)
            val_reward_manager_kwargs.update(legal_params)
        
        # 为medical_retrieval_v1类型添加特殊参数
        elif reward_manager_name == 'medical_retrieval_v1':
            # 从config中获取医疗检索相关参数
            bge_model_path = config.reward_model.get('bge_model_path', 'BAAI/bge-m3')
            medical_db_path = config.reward_model.get('medical_db_path', None)
            retrieval_top_k = config.reward_model.get('retrieval_top_k', 20)
            
            # 添加医疗检索特有参数
            medical_params = {
                'bge_model_path': bge_model_path,
                'medical_db_path': medical_db_path,
                'retrieval_top_k': retrieval_top_k,
                'retrieval_accuracy_weight': config.reward_model.get('retrieval_accuracy_weight', 0.7),
                'length_penalty_weight': config.reward_model.get('length_penalty_weight', 0.15),
                'format_consistency_weight': config.reward_model.get('format_consistency_weight', 0.15)
            }
            
            # 更新参数字典
            reward_manager_kwargs.update(medical_params)
            val_reward_manager_kwargs.update(medical_params)
        
        reward_fn = reward_manager_cls(**reward_manager_kwargs)
        val_reward_fn = reward_manager_cls(**val_reward_manager_kwargs)
        resource_pool_manager = ResourcePoolManager(resource_pool_spec=resource_pool_spec, mapping=mapping)

        trainer = RayDAPOTrainer(config=config,
                                 tokenizer=tokenizer,
                                 processor=processor,
                                 role_worker_mapping=role_worker_mapping,
                                 resource_pool_manager=resource_pool_manager,
                                 ray_worker_group_cls=ray_worker_group_cls,
                                 reward_fn=reward_fn,
                                 val_reward_fn=val_reward_fn)
        trainer.init_workers()
        trainer.fit()


if __name__ == '__main__':
    main() 
