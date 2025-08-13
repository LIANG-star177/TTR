 #!/bin/bash

# DAPO Medical Retrieval V1 Training Script
# Using medical_retrieval_v1 reward manager with medical query rewriting task

set -e

# Environment setup - Use both GPUs
export CUDA_VISIBLE_DEVICES=0,1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8

# Conda environment
eval "$(conda shell.bash hook)"
conda activate dapo

# Set PYTHONPATH to include the project root.
# This assumes the script is run from a directory two levels deep (e.g., project_root/experiments/script_dir/)
export PYTHONPATH="$(cd ../.. && pwd):${PYTHONPATH}"

echo "Starting DAPO Medical Retrieval V1 Training..."

# Create output directory
mkdir -p ./dapo_medical_model_v1

# Clear previous checkpoints to start fresh
echo "Clearing previous checkpoints to start fresh training..."
rm -rf ./checkpoints/dapo_medical_v1/medical_retrieval_v1/

# Check if required files exist.
# These paths assume 'data' and 'models' directories are at the project root.
if [ ! -f "../../data/data_handler/medical_base.json" ]; then
    echo "Error: Medical knowledge base not found"
    exit 1
fi

if [ ! -f "../../data/dapo_medical_train_v1.parquet" ]; then
    echo "Error: Medical training data not found"
    exit 1
fi

if [ ! -d "../../models/BAAI/bge-m3" ]; then
    echo "Error: BGE model not found"
    exit 1
fi

# Start Ray cluster (local) - using 2 GPUs
echo "Starting local Ray cluster with 2 GPUs..."
ray start --head --port=6380 --num-cpus=16 --num-gpus=2 --object-store-memory=4000000000

# Wait for Ray to start and verify GPU detection
sleep 10
echo "Verifying Ray cluster status..."
ray status

# Check if Ray detects GPU and debug environment
echo "Checking GPU availability and environment..."
python -c "
import ray
import torch
import os
print('=== Environment Check ===')
print('CUDA_VISIBLE_DEVICES:', os.environ.get('CUDA_VISIBLE_DEVICES', 'Not set'))
print('PyTorch CUDA available:', torch.cuda.is_available())
print('PyTorch GPU count:', torch.cuda.device_count())

ray.init()
resources = ray.available_resources()
gpus = resources.get('GPU', 0)
print('=== Ray Resources ===')
print('Available GPUs in Ray:', gpus)
print('All resources:', resources)

if gpus < 2:
    print('ERROR: Ray cluster does not detect 2 GPUs!')
    ray.shutdown()
    exit(1)
else:
    print('SUCCESS: Ray cluster detected', gpus, 'GPU(s)')
ray.shutdown()
"

# Run DAPO training with legal_retrieval_v1
echo "Starting training with Ray resource debugging..."
export RAY_IGNORE_UNHANDLED_ERRORS=1
export RAY_DISABLE_IMPORT_WARNING=1
# For anonymity, the API key has been replaced with a placeholder.
export WANDB_API_KEY="YOUR_WANDB_API_KEY_HERE"
export WANDB_MODE=offline

python -m src.main_dapo \
    actor_rollout_ref.model.path=../../models/Qwen2.5-1.5B-Instruct \
    critic.model.path=../../models/Qwen2.5-1.5B-Instruct \
    data.train_files=../../data/dapo_legal_train_v1.parquet \
    data.val_files=../../data/dapo_legal_train_v1.parquet \
    data.train_batch_size=128 \
    data.gen_batch_size=128 \
    data.max_prompt_length=512 \
    data.max_response_length=512 \
    actor_rollout_ref.actor.ppo_mini_batch_size=128 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.optim.weight_decay=0.01 \
    actor_rollout_ref.actor.grad_clip=1.0 \
    actor_rollout_ref.actor.entropy_coeff=0.01 \
    actor_rollout_ref.rollout.temperature=0.7 \
    actor_rollout_ref.rollout.top_k=-1 \
    actor_rollout_ref.rollout.top_p=0.9 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.4 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8 \
    critic.optim.lr=1e-5 \
    critic.optim.weight_decay=0.01 \
    critic.ppo_mini_batch_size=128 \
    critic.ppo_micro_batch_size_per_gpu=8 \
    reward_model.reward_manager=legal_retrieval_improved_v2 \
    reward_model.bge_model_path=../../models/BAAI/bge-m3 \
    +reward_model.legal_db_path=../../data/data_handler/law_articles.json \
    reward_model.retrieval_top_k=20 \
    reward_model.retrieval_accuracy_weight=0.7 \
    reward_model.length_penalty_weight=0.15 \
    reward_model.format_consistency_weight=0.15 \
    reward_model.overlong_buffer.enable=True \
    reward_model.overlong_buffer.len=512 \
    reward_model.overlong_buffer.penalty_factor=2.0 \
    trainer.n_gpus_per_node=1 \
    trainer.nnodes=1 \
    trainer.project_name=dapo_legal_v1 \
    trainer.experiment_name=legal_retrieval_v1 \
    trainer.total_epochs=3 \
    trainer.save_freq=50 \
    trainer.test_freq=50 \
    trainer.resume_mode=disable

# Stop Ray cluster
echo "Stopping Ray cluster..."
ray stop

echo "DAPO legal Retrieval V1 training completed!"
echo "Model saved to: ./dapo_legal_model_v1"