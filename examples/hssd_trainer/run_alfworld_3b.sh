set -x
ENGINE=${1:-vllm}
if [ "$#" -gt 0 ]; then
    shift
fi
PYTHON_BIN=${PYTHON_BIN:-/root/miniconda3/envs/sdar/bin/python3}
if [ ! -x "$PYTHON_BIN" ]; then
    PYTHON_BIN=python3
fi

num_cpus_per_env_worker=0.1

# HSSD: Hindsight Self-Skill Distillation
hssd_coef=0.003
min_episode_reward=1.0
reflection_max_prompt_length=16384
reflection_max_tokens=4096
reflection_temperature=0.2
reflection_batch_size=128
rollout_max_model_len=32768
rollout_max_num_batched_tokens=32768

train_data_size=16
val_data_size=128
group_size=8
experiment_name="hssd_qwen2.5_3b_coef${hssd_coef}_rew${min_episode_reward}_rprompt${reflection_max_prompt_length}_rtok${reflection_max_tokens}_rtemp${reflection_temperature}"
# export ALFWORLD_DATA=/root/.cache/alfworld

# export WANDB_API_KEY=your_key_here
export WANDB_MODE=offline

export CUDA_VISIBLE_DEVICES=4,5,6,7

$PYTHON_BIN -m examples.data_preprocess.prepare \
    --mode 'text' \
    --train_data_size $train_data_size \
    --val_data_size $val_data_size

$PYTHON_BIN -m verl.trainer.main_hssd \
    algorithm.adv_estimator=grpo \
    data.train_files=$HOME/data/verl-agent/text/train.parquet \
    data.val_files=$HOME/data/verl-agent/text/test.parquet \
    data.train_batch_size=$train_data_size \
    data.val_batch_size=$val_data_size \
    data.max_prompt_length=2048 \
    data.max_response_length=512 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.return_raw_chat=True \
    actor_rollout_ref.model.path=/data/models/Qwen/Qwen2.5-3B-Instruct \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=256 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=32 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.01 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=32 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=$ENGINE \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.max_model_len=$rollout_max_model_len \
    actor_rollout_ref.rollout.max_num_batched_tokens=$rollout_max_num_batched_tokens \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.4 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=32 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.use_invalid_action_penalty=True \
    actor_rollout_ref.actor.invalid_action_penalty_coef=0.1 \
    algorithm.use_kl_in_reward=False \
    +algorithm.hssd.hssd_coef=$hssd_coef \
    +algorithm.hssd.min_episode_reward=$min_episode_reward \
    +algorithm.hssd.reflection_max_tokens=$reflection_max_tokens \
    +algorithm.hssd.reflection_temperature=$reflection_temperature \
    +algorithm.hssd.reflection_top_p=0.9 \
    +algorithm.hssd.reflection_top_k=-1 \
    +algorithm.hssd.reflection_batch_size=$reflection_batch_size \
    +algorithm.hssd.reflection_max_prompt_length=$reflection_max_prompt_length \
    +algorithm.hssd.reflection_truncation=left \
    +algorithm.hssd.max_skill_chars=900 \
    env.env_name=alfworld/AlfredTWEnv \
    env.seed=0 \
    env.max_steps=50 \
    env.rollout.n=$group_size \
    env.resources_per_worker.num_cpus=$num_cpus_per_env_worker \
    trainer.critic_warmup=0 \
    trainer.logger=['console','wandb'] \
    trainer.project_name='hssd_alfworld' \
    trainer.experiment_name=$experiment_name \
    trainer.rollout_data_dir=outputs/rollouts/$experiment_name \
    trainer.episode_rollout_data_dir=outputs/episode_rollouts/$experiment_name \
    trainer.n_gpus_per_node=4 \
    trainer.ray_wait_register_center_timeout=600 \
    trainer.nnodes=1 \
    trainer.save_freq=-1 \
    trainer.test_freq=5 \
    trainer.total_epochs=150 \
    trainer.val_before_train=True $@
