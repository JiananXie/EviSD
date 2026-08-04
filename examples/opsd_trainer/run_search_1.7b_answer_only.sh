#!/bin/bash

ENGINE=vllm
if [[ $# -gt 0 && "$1" != *=* ]]; then
    ENGINE=$1
    shift
fi
export HIGHLIGHT_CONFIGS='<search>:0,0,255;</search>:0,0,255;<documents>:255,0,0;</documents>:255,0,0'
export BASE_MODEL="models/Qwen/Qwen3-1.7B"

# OPSD with golden-answer privileged info (faithful reproduction of OPSD paper)
# - Teacher sees golden answers for ALL turns
# - Pure distillation: pg_loss_coef=0 (no GRPO policy gradient)
# - Ungated KL loss (gate_beta=0 makes gate=0.5 uniform, no confidence gating)
# Qwen3-1.7B variant: non-thinking mode (enable_thinking=False).
sdar_coef=1.0
gate_beta=0.0

experiment_name='evisd_opsd_answer_only_qwen3_1.7b'

train_data_size=128
val_data_size=512
group_size=8

TRAIN_DATA="data/searchR1_processed_direct/train.parquet"
VAL_DATA="data/searchR1_processed_direct/test.parquet"
OUTPUT_ROOT="outputs"
CHECKPOINT_DIR="$OUTPUT_ROOT/checkpoints/$experiment_name"
LOG_FILE="logs/$experiment_name.log"

mkdir -p "$CHECKPOINT_DIR" "$(dirname "$LOG_FILE")"

PYTHONUNBUFFERED=1 python3 -m verl.trainer.main_sdar \
    algorithm.adv_estimator=grpo \
    data.train_files=$TRAIN_DATA \
    data.val_files=$VAL_DATA \
    data.train_batch_size=$train_data_size \
    data.val_batch_size=$val_data_size \
    data.max_prompt_length=4096 \
    data.max_response_length=512 \
    data.filter_overlong_prompts=True \
    data.truncation='left' \
    data.return_raw_chat=True \
    +data.apply_chat_template_kwargs.enable_thinking=False \
    actor_rollout_ref.model.path=$BASE_MODEL \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.1 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=256 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=16 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=32 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=$ENGINE \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.7 \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    actor_rollout_ref.rollout.max_num_batched_tokens=32768 \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=32 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.use_invalid_action_penalty=True \
    actor_rollout_ref.actor.invalid_action_penalty_coef=0.01 \
    algorithm.use_kl_in_reward=False \
    +actor_rollout_ref.actor.pg_loss_coef=0 \
    algorithm.evisd.teacher_context=answer_only \
    +algorithm.sdar.sdar_coef=$sdar_coef \
    +algorithm.sdar.gate_beta=$gate_beta \
    +algorithm.sdar.skills_dir=skills/search \
    +algorithm.sdar.skill_all=false \
    env.env_name=search \
    env.seed=0 \
    env.max_steps=4 \
    env.rollout.n=$group_size \
    env.history_length=4 \
    env.search.search_url='http://0.0.0.0:8000/retrieve' \
    trainer.critic_warmup=0 \
    trainer.logger=['tensorboard'] \
    trainer.project_name='verl_agent_search' \
    trainer.experiment_name=$experiment_name \
    trainer.n_gpus_per_node=8 \
    trainer.ray_wait_register_center_timeout=600 \
    trainer.nnodes=1 \
    trainer.default_local_dir=$CHECKPOINT_DIR \
    trainer.default_hdfs_dir=null \
    trainer.save_freq=300 \
    trainer.max_actor_ckpt_to_keep=1 \
    trainer.resume_mode=auto \
    trainer.test_freq=300 \
    trainer.total_training_steps=300 \
    trainer.val_before_train=False \
    +trainer.ray_init.address=auto "$@" \
    2>&1 | tee "$LOG_FILE"
