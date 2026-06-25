"""
HSSD (Hindsight Self-Skill Distillation) utilities.

HSSD asks the current policy to reflect on completed episodes and distills the
same policy conditioned on the resulting episode skill.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
import torch

import verl.utils.torch_functional as verl_F
from verl import DataProto
from verl.utils.model import compute_position_id_with_mask


NO_SKILL = "NO_SKILL"


def _json_safe_value(value: Any):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu()
        if value.numel() == 1:
            return value.item()
        return value.tolist()
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            return _json_safe_value(value.item())
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _float_non_tensor(batch: DataProto, key: str, idx: int, default: float = 0.0) -> float:
    values = batch.non_tensor_batch.get(key)
    if values is None:
        return default
    try:
        return float(_json_safe_value(values[idx]))
    except (TypeError, ValueError):
        return default


def _format_turn(text: str, max_chars: int | None) -> str:
    text = (text or "").strip()
    if max_chars is None or max_chars <= 0:
        return text
    if len(text) <= max_chars:
        return text
    return text[-max_chars:]


def build_episode_reflection_records(
    batch: DataProto,
    tokenizer,
    min_episode_reward: float,
    max_turn_chars: int | None,
    max_episode_chars: int | None,
) -> list[dict[str, Any]]:
    """Build one reflection record per eligible trajectory."""
    if "traj_uid" not in batch.non_tensor_batch:
        return []

    prompts = tokenizer.batch_decode(batch.batch["prompts"], skip_special_tokens=True)
    outputs = tokenizer.batch_decode(batch.batch["responses"], skip_special_tokens=True)
    scores = None
    if "token_level_scores" in batch.batch:
        scores = batch.batch["token_level_scores"].sum(-1).detach().cpu().tolist()

    traj_uids = batch.non_tensor_batch["traj_uid"]
    turn_steps = batch.non_tensor_batch.get("turn_step", np.arange(len(batch), dtype=object))

    episodes: dict[str, dict[str, Any]] = {}
    seen_turns: dict[str, set[Any]] = defaultdict(set)
    for i in range(len(batch)):
        traj_uid = str(_json_safe_value(traj_uids[i]))
        turn_step = _json_safe_value(turn_steps[i])
        turn_key = turn_step if turn_step is not None else i
        if turn_key in seen_turns[traj_uid]:
            continue
        seen_turns[traj_uid].add(turn_key)

        if traj_uid not in episodes:
            reward = _float_non_tensor(batch, "episode_rewards", i)
            episodes[traj_uid] = {
                "traj_uid": traj_uid,
                "episode_reward": reward,
                "episode_length": _float_non_tensor(batch, "episode_lengths", i),
                "turns": [],
            }

        turn = {
            "turn_step": turn_step,
            "input": _format_turn(prompts[i], max_turn_chars),
            "output": _format_turn(outputs[i], max_turn_chars),
            "reward": _float_non_tensor(batch, "rewards", i),
            "is_action_valid": bool(_json_safe_value(batch.non_tensor_batch.get("is_action_valid", [True] * len(batch))[i])),
        }
        if scores is not None:
            turn["score"] = float(scores[i])
        episodes[traj_uid]["turns"].append(turn)

    records = []
    for episode in episodes.values():
        if episode["episode_reward"] < min_episode_reward:
            continue
        episode["turns"].sort(key=lambda turn: turn["turn_step"] if isinstance(turn["turn_step"], (int, float)) else 0)
        records.append(episode)

    records.sort(key=lambda episode: episode["traj_uid"])
    if max_episode_chars is not None and max_episode_chars > 0:
        for episode in records:
            while _episode_body_length(episode) > max_episode_chars and len(episode["turns"]) > 1:
                episode["turns"].pop(0)
    return records


def _episode_body_length(episode: dict[str, Any]) -> int:
    total = 0
    for turn in episode["turns"]:
        total += len(str(turn.get("input", ""))) + len(str(turn.get("output", ""))) + 64
    return total


def build_reflection_prompt(episode: dict[str, Any]) -> str:
    lines = [
        "You are the same policy model that just completed the episode below.",
        "Extract one reusable episode skill that could help future similar tasks.",
        "",
        "Rules:",
        "- Output at most 3 short bullet points.",
        "- Describe general strategy, checks, and preconditions.",
        "- Do not copy the exact action sequence, route, object location, or final answer.",
        f"- If there is no reusable successful skill, output exactly {NO_SKILL}.",
        "",
        f"Episode reward: {episode['episode_reward']}",
        f"Episode length: {episode['episode_length']}",
        "",
        "Episode turns:",
    ]
    for turn in episode["turns"]:
        lines.extend(
            [
                f"[Turn {turn['turn_step']}] reward={turn['reward']} valid_action={turn['is_action_valid']}",
                "Observation:",
                str(turn["input"]),
                "Action:",
                str(turn["output"]),
                "",
            ]
        )
    lines.extend(["Reusable episode skill:"])
    return "\n".join(lines)


def build_reflection_prompt_batch(
    episodes: list[dict[str, Any]],
    tokenizer,
    max_prompt_length: int,
    truncation: str,
    sampling_params: dict[str, Any],
) -> DataProto:
    input_ids_list = []
    attention_mask_list = []
    position_ids_list = []
    traj_uids = []

    for episode in episodes:
        prompt = build_reflection_prompt(episode)
        chat = [{"role": "user", "content": prompt}]
        prompt_text = tokenizer.apply_chat_template(chat, add_generation_prompt=True, tokenize=False)
        input_ids, attention_mask = verl_F.tokenize_and_postprocess_data(
            prompt=prompt_text,
            tokenizer=tokenizer,
            max_length=max_prompt_length,
            pad_token_id=tokenizer.pad_token_id,
            left_pad=True,
            truncation=truncation,
        )
        position_ids = compute_position_id_with_mask(attention_mask)
        input_ids_list.append(input_ids[0])
        attention_mask_list.append(attention_mask[0])
        position_ids_list.append(position_ids[0])
        traj_uids.append(episode["traj_uid"])

    return DataProto.from_dict(
        tensors={
            "input_ids": torch.stack(input_ids_list),
            "attention_mask": torch.stack(attention_mask_list),
            "position_ids": torch.stack(position_ids_list),
        },
        non_tensors={"traj_uid": np.array(traj_uids, dtype=object)},
        meta_info={"sampling_params": sampling_params},
    )


def clean_reflection_skill(text: str, max_skill_chars: int) -> str:
    text = (text or "").strip()
    if text.upper().startswith(NO_SKILL):
        return ""
    if not text:
        return ""
    lines = [line.rstrip() for line in text.splitlines()]
    cleaned = "\n".join(line for line in lines if line.strip()).strip()
    if len(cleaned) > max_skill_chars:
        cleaned = cleaned[:max_skill_chars].rsplit("\n", 1)[0].strip()
    return cleaned


def parse_reflection_outputs(
    output_batch: DataProto,
    tokenizer,
    max_skill_chars: int,
) -> dict[str, str]:
    texts = tokenizer.batch_decode(output_batch.batch["responses"], skip_special_tokens=True)
    traj_uids = output_batch.non_tensor_batch["traj_uid"]
    skills = {}
    for traj_uid, text in zip(traj_uids, texts):
        skills[str(traj_uid)] = clean_reflection_skill(text, max_skill_chars=max_skill_chars)
    return skills


def attach_episode_skills_to_batch(
    batch: DataProto,
    skills_by_traj_uid: dict[str, str],
) -> tuple[int, int]:
    traj_uids = batch.non_tensor_batch.get("traj_uid")
    if traj_uids is None:
        skills = np.array([""] * len(batch), dtype=object)
    else:
        skills = np.array([skills_by_traj_uid.get(str(_json_safe_value(traj_uid)), "") for traj_uid in traj_uids], dtype=object)

    batch.non_tensor_batch["episode_skill"] = skills

    if "response_mask" in batch.batch:
        row_mask = torch.tensor([1.0 if skill else 0.0 for skill in skills], device=batch.batch["response_mask"].device)
        batch.batch["hssd_loss_mask"] = row_mask.unsqueeze(-1) * batch.batch["response_mask"].to(row_mask.dtype)

    num_rows = int(sum(1 for skill in skills if skill))
    num_episodes = int(sum(1 for skill in skills_by_traj_uid.values() if skill))
    return num_rows, num_episodes


def build_hssd_teacher_batch(
    batch: DataProto,
    tokenizer,
    max_prompt_length: int,
    truncation: str = "left",
) -> DataProto:
    """Build teacher inputs by prepending per-episode reflected skill text."""
    bs = batch.batch["input_ids"].size(0)
    response_length = batch.batch["responses"].size(1)
    episode_skills = batch.non_tensor_batch.get("episode_skill", np.array([""] * bs, dtype=object))

    teacher_input_ids_list = []
    teacher_attention_mask_list = []
    teacher_position_ids_list = []

    for i in range(bs):
        original_input_ids = batch.batch["input_ids"][i]
        original_attention_mask = batch.batch["attention_mask"][i]
        prompt_length = original_input_ids.size(0) - response_length

        prompt_ids = original_input_ids[:prompt_length]
        prompt_mask = original_attention_mask[:prompt_length]

        valid_start = prompt_mask.nonzero(as_tuple=True)[0]
        valid_start = valid_start[0].item() if len(valid_start) > 0 else 0

        valid_prompt_ids = prompt_ids[valid_start:]
        prompt_text = tokenizer.decode(valid_prompt_ids, skip_special_tokens=False)

        skill_text = str(_json_safe_value(episode_skills[i]) or "").strip()
        if skill_text:
            teacher_prompt_text = f"[Episode Skill Reflection]\n{skill_text}\n\n{prompt_text}"
        else:
            teacher_prompt_text = prompt_text

        teacher_prompt_ids = tokenizer.encode(teacher_prompt_text, add_special_tokens=False)
        if len(teacher_prompt_ids) > max_prompt_length:
            if truncation == "right":
                teacher_prompt_ids = teacher_prompt_ids[:max_prompt_length]
            elif truncation == "middle":
                left_half = max_prompt_length // 2
                right_half = max_prompt_length - left_half
                teacher_prompt_ids = teacher_prompt_ids[:left_half] + teacher_prompt_ids[-right_half:]
            else:
                teacher_prompt_ids = teacher_prompt_ids[-max_prompt_length:]

        teacher_prompt_ids = torch.tensor(teacher_prompt_ids, dtype=torch.long)
        actual_prompt_len = len(teacher_prompt_ids)
        pad_length = max_prompt_length - actual_prompt_len
        if pad_length > 0:
            pad_ids = torch.full((pad_length,), tokenizer.pad_token_id, dtype=torch.long)
            teacher_prompt_ids = torch.cat([pad_ids, teacher_prompt_ids])
            teacher_prompt_mask = torch.cat(
                [
                    torch.zeros(pad_length, dtype=torch.long),
                    torch.ones(actual_prompt_len, dtype=torch.long),
                ]
            )
        else:
            teacher_prompt_mask = torch.ones(actual_prompt_len, dtype=torch.long)

        response_ids = batch.batch["responses"][i]
        response_mask = original_attention_mask[-response_length:]
        teacher_full_ids = torch.cat([teacher_prompt_ids, response_ids])
        teacher_full_mask = torch.cat([teacher_prompt_mask, response_mask])
        teacher_position_ids = compute_position_id_with_mask(teacher_full_mask.unsqueeze(0))[0]

        teacher_input_ids_list.append(teacher_full_ids)
        teacher_attention_mask_list.append(teacher_full_mask)
        teacher_position_ids_list.append(teacher_position_ids)

    return DataProto.from_dict(
        tensors={
            "input_ids": torch.stack(teacher_input_ids_list),
            "attention_mask": torch.stack(teacher_attention_mask_list),
            "position_ids": torch.stack(teacher_position_ids_list),
            "responses": batch.batch["responses"],
        },
    )
