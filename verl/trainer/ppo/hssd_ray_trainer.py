"""
HSSD trainer.

HSSD (Hindsight Self-Skill Distillation) uses the current policy twice:
1. rollout policy completes an episode;
2. the same policy reflects on successful episodes to produce a reusable skill;
3. the same policy conditioned on that skill acts as the detached teacher.
"""

from __future__ import annotations

import numpy as np
import torch

from verl import DataProto
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from verl.trainer.ppo.hssd_utils import (
    attach_episode_skills_to_batch,
    build_episode_reflection_records,
    build_hssd_teacher_batch,
    build_reflection_prompt_batch,
    parse_reflection_outputs,
)
from verl.trainer.ppo.skillsd_ray_trainer import SkillSDRayTrainer
from verl.utils.torch_functional import masked_mean


class HSSDRayTrainer(SkillSDRayTrainer):
    """SkillSD-style trainer with policy-generated hindsight episode skills."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        hssd_cfg = self.config.algorithm.get("hssd", {})
        self.hssd_cfg = hssd_cfg
        self.min_episode_reward = hssd_cfg.get("min_episode_reward", 1.0)
        self.reflection_batch_size = hssd_cfg.get("reflection_batch_size", 16)
        self.reflection_max_prompt_length = hssd_cfg.get(
            "reflection_max_prompt_length",
            self.config.data.max_prompt_length,
        )
        self.reflection_truncation = hssd_cfg.get("reflection_truncation", "left")
        self.reflection_max_tokens = hssd_cfg.get("reflection_max_tokens", 160)
        self.reflection_temperature = hssd_cfg.get("reflection_temperature", 0.2)
        self.reflection_top_p = hssd_cfg.get("reflection_top_p", 0.9)
        self.reflection_top_k = hssd_cfg.get("reflection_top_k", -1)
        self.max_turn_chars = hssd_cfg.get("max_turn_chars", None)
        self.max_episode_chars = hssd_cfg.get("max_episode_chars", None)
        self.max_skill_chars = hssd_cfg.get("max_skill_chars", 900)
        self._last_hssd_metrics: dict[str, float] = {}

    def _reflection_sampling_params(self) -> dict:
        return {
            "n": 1,
            "max_tokens": self.reflection_max_tokens,
            "temperature": self.reflection_temperature,
            "top_p": self.reflection_top_p,
            "top_k": self.reflection_top_k,
        }

    def _generate_reflection_outputs(self, prompt_batch: DataProto) -> DataProto:
        outputs = []
        world_size = getattr(self.actor_rollout_wg, "world_size", 1)
        for start in range(0, len(prompt_batch), self.reflection_batch_size):
            end = min(start + self.reflection_batch_size, len(prompt_batch))
            chunk = prompt_batch.select_idxs(list(range(start, end)))
            padded_chunk, pad_size = pad_dataproto_to_divisor(chunk, world_size)
            padded_output = self.actor_rollout_wg.generate_sequences(padded_chunk)
            output = unpad_dataproto(padded_output, pad_size=pad_size)
            output.non_tensor_batch["traj_uid"] = chunk.non_tensor_batch["traj_uid"]
            outputs.append(output)
        return DataProto.concat(outputs)

    def _generate_episode_skills(self, batch: DataProto) -> dict[str, str]:
        episodes = build_episode_reflection_records(
            batch=batch,
            tokenizer=self.tokenizer,
            min_episode_reward=self.min_episode_reward,
            max_turn_chars=self.max_turn_chars,
            max_episode_chars=self.max_episode_chars,
        )

        self._last_hssd_metrics = {
            "hssd/eligible_episodes": float(len(episodes)),
            "hssd/reflection_min_episode_reward": float(self.min_episode_reward),
        }

        if not episodes:
            self._last_hssd_metrics.update(
                {
                    "hssd/generated_skill_episodes": 0.0,
                    "hssd/skill_char_mean": 0.0,
                }
            )
            return {}

        prompt_batch = build_reflection_prompt_batch(
            episodes=episodes,
            tokenizer=self.tokenizer,
            max_prompt_length=self.reflection_max_prompt_length,
            truncation=self.reflection_truncation,
            sampling_params=self._reflection_sampling_params(),
        )
        output_batch = self._generate_reflection_outputs(prompt_batch)
        skills = parse_reflection_outputs(
            output_batch=output_batch,
            tokenizer=self.tokenizer,
            max_skill_chars=self.max_skill_chars,
        )

        non_empty = [skill for skill in skills.values() if skill]
        self._last_hssd_metrics.update(
            {
                "hssd/generated_skill_episodes": float(len(non_empty)),
                "hssd/skill_char_mean": float(np.mean([len(skill) for skill in non_empty])) if non_empty else 0.0,
            }
        )
        return skills

    def _compute_teacher_log_probs(self, batch: DataProto) -> torch.Tensor:
        skills_by_traj_uid = self._generate_episode_skills(batch)
        distill_rows, distill_episodes = attach_episode_skills_to_batch(batch, skills_by_traj_uid)
        self._last_hssd_metrics.update(
            {
                "hssd/distill_rows": float(distill_rows),
                "hssd/distill_episodes": float(distill_episodes),
            }
        )

        if distill_rows == 0:
            return batch.batch["old_log_probs"].detach().clone()

        teacher_batch = build_hssd_teacher_batch(
            batch=batch,
            tokenizer=self.tokenizer,
            max_prompt_length=self.config.data.max_prompt_length,
            truncation=self.config.data.get("truncation", "left"),
        )
        teacher_output = self.actor_rollout_wg.compute_log_prob(teacher_batch)
        return teacher_output.batch["old_log_probs"]

    def _after_compute_advantage(self, batch: DataProto, metrics: dict) -> None:
        response_mask = batch.batch["response_mask"]
        hssd_mask = batch.batch.get("hssd_loss_mask", torch.zeros_like(response_mask))
        student_log_probs = batch.batch["old_log_probs"]
        teacher_log_probs = batch.batch["teacher_log_probs"]
        delta = (teacher_log_probs - student_log_probs) * hssd_mask

        metrics.update(self._last_hssd_metrics)
        metrics["hssd/teacher_student_gap_mean"] = masked_mean(delta, hssd_mask).item()
        metrics["hssd/teacher_student_gap_std"] = masked_mean(delta ** 2, hssd_mask).sqrt().item()
        metrics["hssd/loss_token_ratio"] = (hssd_mask.sum() / (response_mask.sum() + 1e-8)).item()
