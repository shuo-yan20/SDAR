set -x
ENGINE=${1:-vllm}

num_cpus_per_env_worker=0.1

# BCG-OPD hyperparameters
lambda_opd=0.0
token_gate_beta=5.0
credit_eta=0.2
step_clip_eps=0.2
opd_step_top_ratio=0.5
opd_reward_gate_max=2.0
bcg_eps=1e-6
skill_all=false

train_data_size=16
val_data_size=128
group_size=8
experiment_name="bcg_opd_qwen2.5_3b_lam${lambda_opd}_beta${token_gate_beta}_eta${credit_eta}_top${opd_step_top_ratio}_skillall${skill_all}"
# export ALFWORLD_DATA=/root/.cache/alfworld

# export WANDB_API_KEY=your_key_here
export WANDB_MODE=offline

export CUDA_VISIBLE_DEVICES=4,5,6,7

python3 -m examples.data_preprocess.prepare \
    --mode 'text' \
    --train_data_size $train_data_size \
    --val_data_size $val_data_size

python3 -m verl.trainer.main_bcg_opd \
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
    +algorithm.bcg_opd.lambda_opd=$lambda_opd \
    +algorithm.bcg_opd.token_gate_beta=$token_gate_beta \
    +algorithm.bcg_opd.credit_eta=$credit_eta \
    +algorithm.bcg_opd.step_clip_eps=$step_clip_eps \
    +algorithm.bcg_opd.opd_step_top_ratio=$opd_step_top_ratio \
    +algorithm.bcg_opd.opd_reward_gate_max=$opd_reward_gate_max \
    +algorithm.bcg_opd.eps=$bcg_eps \
    +algorithm.bcg_opd.skills_dir=skills/alfworld \
    +algorithm.bcg_opd.skill_all=$skill_all \
    env.env_name=alfworld/AlfredTWEnv \
    env.seed=0 \
    env.max_steps=50 \
    env.rollout.n=$group_size \
    env.resources_per_worker.num_cpus=$num_cpus_per_env_worker \
    trainer.critic_warmup=0 \
    trainer.logger=['console','wandb'] \
    trainer.project_name='sdar_alfworld' \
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
