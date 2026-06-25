"""
BCG-OPD trainer.

BCG-OPD stands for Bidirectional Cross-Gated OPD:
- OPD teacher-student gaps redistribute GRPO step credit.
- GRPO advantages gate OPD supervision strength.
"""

from verl import DataProto
from verl.trainer.ppo.bcg_opd_utils import apply_bcg_opd_to_batch
from verl.trainer.ppo.rlsd_utils import SkillProvider
from verl.trainer.ppo.skillsd_ray_trainer import SkillSDRayTrainer


class BCGOPDRayTrainer(SkillSDRayTrainer):
    def __init__(self, *args, skill_provider: SkillProvider = None, **kwargs):
        super().__init__(*args, skill_provider=skill_provider, **kwargs)
        bcg_cfg = self.config.algorithm.bcg_opd
        self.credit_eta = bcg_cfg.credit_eta
        self.step_clip_eps = bcg_cfg.step_clip_eps
        self.opd_step_top_ratio = bcg_cfg.opd_step_top_ratio
        self.opd_reward_gate_max = bcg_cfg.opd_reward_gate_max
        self.token_gate_beta = bcg_cfg.token_gate_beta
        self.bcg_eps = bcg_cfg.eps

    def _after_compute_advantage(self, batch: DataProto, metrics: dict) -> None:
        bcg_metrics = apply_bcg_opd_to_batch(
            batch=batch,
            credit_eta=self.credit_eta,
            step_clip_eps=self.step_clip_eps,
            opd_step_top_ratio=self.opd_step_top_ratio,
            opd_reward_gate_max=self.opd_reward_gate_max,
            token_gate_beta=self.token_gate_beta,
            eps=self.bcg_eps,
        )
        metrics.update(bcg_metrics)
