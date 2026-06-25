"""
Bidirectional Cross-Gated OPD utilities.

BCG-OPD uses detached teacher-student gaps to redistribute GRPO credit across
trajectory steps, and uses detached GRPO advantages to gate OPD supervision.
"""

from __future__ import annotations

from collections import defaultdict
import math

import torch

from verl import DataProto


def _check_hyperparameters(
    credit_eta: float,
    step_clip_eps: float,
    opd_step_top_ratio: float,
    opd_reward_gate_max: float,
    token_gate_beta: float,
    eps: float,
) -> None:
    if credit_eta < 0:
        raise ValueError(f"credit_eta must be non-negative, got {credit_eta}")
    if token_gate_beta < 0:
        raise ValueError(f"token_gate_beta must be non-negative, got {token_gate_beta}")
    if not 0 <= step_clip_eps < 1:
        raise ValueError(f"step_clip_eps must be in [0, 1), got {step_clip_eps}")
    if not 0 < opd_step_top_ratio <= 1:
        raise ValueError(f"opd_step_top_ratio must be in (0, 1], got {opd_step_top_ratio}")
    if opd_reward_gate_max <= 0:
        raise ValueError(f"opd_reward_gate_max must be positive, got {opd_reward_gate_max}")
    if eps <= 0:
        raise ValueError(f"eps must be positive, got {eps}")


def _require_batch_tensors(batch: DataProto, keys: tuple[str, ...]) -> None:
    missing = [key for key in keys if key not in batch.batch.keys()]
    if missing:
        raise KeyError(f"BCG-OPD requires batch tensors {missing}")


def _require_non_tensors(batch: DataProto, keys: tuple[str, ...]) -> None:
    missing = [key for key in keys if key not in batch.non_tensor_batch]
    if missing:
        raise KeyError(f"BCG-OPD requires non-tensor batch fields {missing}")


def _to_turn_number(value) -> float:
    if hasattr(value, "item"):
        value = value.item()
    return float(value)


def apply_bcg_opd_to_batch(
    batch: DataProto,
    credit_eta: float,
    step_clip_eps: float,
    opd_step_top_ratio: float,
    opd_reward_gate_max: float,
    token_gate_beta: float,
    eps: float,
) -> dict[str, float]:
    """
    Mutate ``batch`` with BCG-OPD advantages and OPD weights.

    Added tensors:
    - ``advantages``: replaced by OPD-redistributed GRPO advantages.
    - ``bcg_opd_weights``: r_OPD * q_step * u_token * response_mask.
    - ``bcg_opd_norm_mask``: r_OPD * q_step * response_mask.
    """
    _check_hyperparameters(
        credit_eta=credit_eta,
        step_clip_eps=step_clip_eps,
        opd_step_top_ratio=opd_step_top_ratio,
        opd_reward_gate_max=opd_reward_gate_max,
        token_gate_beta=token_gate_beta,
        eps=eps,
    )
    _require_batch_tensors(
        batch,
        (
            "advantages",
            "old_log_probs",
            "teacher_log_probs",
            "response_mask",
        ),
    )
    _require_non_tensors(batch, ("uid", "traj_uid", "turn_step"))

    if len(batch) == 0:
        raise ValueError("BCG-OPD received an empty batch")

    advantages = batch.batch["advantages"].detach()
    old_log_probs = batch.batch["old_log_probs"].detach()
    teacher_log_probs = batch.batch["teacher_log_probs"].detach()
    response_mask = batch.batch["response_mask"].detach().to(dtype=advantages.dtype)

    expected_shape = advantages.shape
    for name, tensor in (
        ("old_log_probs", old_log_probs),
        ("teacher_log_probs", teacher_log_probs),
        ("response_mask", response_mask),
    ):
        if tensor.shape != expected_shape:
            raise ValueError(f"{name} shape {tuple(tensor.shape)} != advantages shape {tuple(expected_shape)}")

    token_counts = response_mask.sum(dim=-1)
    if torch.any(token_counts <= 0):
        bad_rows = torch.nonzero(token_counts <= 0, as_tuple=False).flatten().detach().cpu().tolist()
        raise ValueError(f"BCG-OPD requires every step to have valid response tokens; bad rows: {bad_rows}")

    delta = teacher_log_probs - old_log_probs
    row_advantages = (advantages * response_mask).sum(dim=-1) / token_counts
    step_scores = (delta * response_mask).sum(dim=-1) / token_counts

    traj_uids = batch.non_tensor_batch["traj_uid"]
    group_uids = batch.non_tensor_batch["uid"]
    turn_steps = batch.non_tensor_batch["turn_step"]

    traj_to_indices: dict[str, list[int]] = defaultdict(list)
    for i, traj_uid in enumerate(traj_uids):
        traj_to_indices[str(traj_uid)].append(i)

    for traj_uid, indices in traj_to_indices.items():
        indices.sort(key=lambda idx: _to_turn_number(turn_steps[idx]))
        uids = {str(group_uids[idx]) for idx in indices}
        if len(uids) != 1:
            raise ValueError(f"Trajectory {traj_uid} spans multiple GRPO groups: {sorted(uids)}")

    device = advantages.device
    dtype = advantages.dtype
    traj_advantages = torch.zeros_like(row_advantages)
    step_credit = torch.ones_like(row_advantages)
    step_select = torch.zeros_like(row_advantages)
    opd_reward_gate = torch.zeros_like(row_advantages)
    traj_scalar_advantages: dict[str, torch.Tensor] = {}
    group_to_trajs: dict[str, list[str]] = defaultdict(list)

    with torch.no_grad():
        for traj_uid, indices in traj_to_indices.items():
            idx = torch.tensor(indices, device=device, dtype=torch.long)
            weights = token_counts[idx]
            traj_adv = (row_advantages[idx] * weights).sum() / weights.sum()
            traj_advantages[idx] = traj_adv
            traj_scalar_advantages[traj_uid] = traj_adv

            group_uid = str(group_uids[indices[0]])
            group_to_trajs[group_uid].append(traj_uid)

            scores = step_scores[idx]
            z_scores = (scores - scores.mean()) / (scores.std(unbiased=False) + eps)
            raw_credit = torch.exp(credit_eta * torch.sign(traj_adv) * z_scores)
            clipped_credit = torch.clamp(raw_credit, min=1.0 - step_clip_eps, max=1.0 + step_clip_eps)
            credit_normalizer = (weights * clipped_credit).sum() / weights.sum()
            normalized_credit = clipped_credit / credit_normalizer
            step_credit[idx] = normalized_credit

            top_k = max(1, math.ceil(opd_step_top_ratio * len(indices)))
            top_indices = torch.topk(scores, k=top_k).indices
            step_select[idx[top_indices]] = 1.0

        for group_uid, trajs in group_to_trajs.items():
            positive_advantages = torch.stack([
                torch.clamp(traj_scalar_advantages[traj_uid], min=0.0)
                for traj_uid in trajs
            ])
            positive_mean = positive_advantages.mean()
            for traj_uid in trajs:
                indices = traj_to_indices[traj_uid]
                idx = torch.tensor(indices, device=device, dtype=torch.long)
                positive_advantage = torch.clamp(traj_scalar_advantages[traj_uid], min=0.0)
                reward_gate = torch.clamp(
                    positive_advantage / (positive_mean + eps),
                    min=0.0,
                    max=opd_reward_gate_max,
                )
                opd_reward_gate[idx] = reward_gate

        token_gate = torch.sigmoid(token_gate_beta * delta).detach()
        new_step_advantages = traj_advantages * step_credit
        new_advantages = new_step_advantages.unsqueeze(-1) * response_mask
        opd_norm_mask = opd_reward_gate.unsqueeze(-1) * step_select.unsqueeze(-1) * response_mask
        opd_weights = opd_norm_mask * token_gate

        batch.batch["advantages"] = new_advantages.detach()
        batch.batch["bcg_opd_weights"] = opd_weights.detach()
        batch.batch["bcg_opd_norm_mask"] = opd_norm_mask.detach()

        token_total = token_counts.sum()
        step_total = torch.tensor(float(len(batch)), device=device, dtype=dtype)
        sign_nonzero = traj_advantages != 0
        sign_flip_ratio = (
            ((torch.sign(new_step_advantages) != torch.sign(traj_advantages)) & sign_nonzero).to(dtype).sum()
            / sign_nonzero.to(dtype).sum()
            if torch.any(sign_nonzero)
            else torch.tensor(0.0, device=device, dtype=dtype)
        )

        metrics = {
            "bcg_opd/teacher_student_gap_mean": ((delta * response_mask).sum() / token_total).item(),
            "bcg_opd/step_score_mean": step_scores.mean().item(),
            "bcg_opd/step_score_std": step_scores.std(unbiased=False).item(),
            "bcg_opd/step_credit_mean": ((step_credit * token_counts).sum() / token_total).item(),
            "bcg_opd/step_credit_min": step_credit.min().item(),
            "bcg_opd/step_credit_max": step_credit.max().item(),
            "bcg_opd/step_select_ratio": (step_select.sum() / step_total).item(),
            "bcg_opd/reward_gate_mean": opd_reward_gate.mean().item(),
            "bcg_opd/reward_gate_positive_ratio": ((opd_reward_gate > 0).to(dtype).sum() / step_total).item(),
            "bcg_opd/opd_weight_mean": (opd_weights.sum() / token_total).item(),
            "bcg_opd/opd_norm_tokens": opd_norm_mask.sum().item(),
            "bcg_opd/adv_abs_mean_before": ((traj_advantages.abs() * token_counts).sum() / token_total).item(),
            "bcg_opd/adv_abs_mean_after": ((new_step_advantages.abs() * token_counts).sum() / token_total).item(),
            "bcg_opd/adv_sign_flip_ratio": sign_flip_ratio.item(),
            "bcg_opd/num_trajectories": float(len(traj_to_indices)),
            "bcg_opd/num_groups": float(len(group_to_trajs)),
        }

    return metrics


def compute_bcg_opd_loss(
    student_log_probs: torch.Tensor,
    teacher_log_probs: torch.Tensor,
    opd_weights: torch.Tensor,
    opd_norm_mask: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    """
    Compute the cross-gated OPD loss.

    The denominator follows the BCG-OPD plan: r_OPD * q_step * response_mask,
    excluding the token gate so that top-step selection does not shrink lambda.
    """
    if eps <= 0:
        raise ValueError(f"eps must be positive, got {eps}")

    expected_shape = student_log_probs.shape
    for name, tensor in (
        ("teacher_log_probs", teacher_log_probs),
        ("opd_weights", opd_weights),
        ("opd_norm_mask", opd_norm_mask),
    ):
        if tensor.shape != expected_shape:
            raise ValueError(f"{name} shape {tuple(tensor.shape)} != student_log_probs shape {tuple(expected_shape)}")

    teacher_log_probs = teacher_log_probs.detach()
    opd_weights = opd_weights.detach()
    opd_norm_mask = opd_norm_mask.detach()

    loss_mat = opd_weights * (teacher_log_probs - student_log_probs)
    denominator = opd_norm_mask.sum() + eps
    loss = loss_mat.sum() / denominator

    metrics = {
        "bcg_opd/loss": loss.detach().item(),
        "bcg_opd/loss_denominator": denominator.detach().item(),
    }
    return loss, metrics
