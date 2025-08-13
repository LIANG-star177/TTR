# export TORCH_USE_CUDA_DSA=1
export WANDB_DISABLED=true
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5
ACCELERATE_LOG_LEVEL=info accelerate launch --config_file recipes/accelerate_configs/zero2.yaml \
    --main_process_port 29509 \
    --num_processes=5 src/open_r1/grpo.py \
    --config /home/u12321044/share/openr1/open-r1/recipes/Qwen2.5-Instruct/grpo/config_demo.yaml