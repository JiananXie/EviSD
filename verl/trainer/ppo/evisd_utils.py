"""Outcome-anchored credit modulation for EviSD."""

import torch


def apply_evisd_advantage_modulation(
    advantages: torch.Tensor,
    student_log_probs: torch.Tensor,
    teacher_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    modulation_mask: torch.Tensor | None = None,
    beta: float = 1.5,
    evisd_lambda: float = 0.2,
    return_intermediates: bool = False,
) -> tuple[torch.Tensor, dict] | tuple[torch.Tensor, dict, dict]:
    """
    Apply EviSD's bounded correction to outcome-derived GRPO credit.

    delta_t = stop_grad(log p_teacher - log p_student)
    A_hat_t = A_t + lambda * |A_t| * tanh(beta * delta_t) * action_mask_t

    When return_intermediates=True, returns a third dict with per-token
    tensors (delta, evisd_score, evisd_bonus, advantages_before) for diagnostics.
    """
    student_log_probs = student_log_probs.detach()
    teacher_log_probs = teacher_log_probs.detach()

    delta = teacher_log_probs - student_log_probs
    delta = torch.nan_to_num(delta, nan=0.0, posinf=0.0, neginf=0.0)
    advantages_before = advantages.clone()
    advantages = torch.nan_to_num(advantages, nan=0.0, posinf=0.0, neginf=0.0)
    effective_mask = response_mask
    if modulation_mask is not None:
        effective_mask = response_mask * modulation_mask.to(device=response_mask.device, dtype=response_mask.dtype)

    evisd_score = torch.tanh(beta * delta)
    evisd_bonus = evisd_lambda * advantages.abs() * evisd_score * effective_mask
    new_advantages = torch.nan_to_num(
        (advantages + evisd_bonus) * response_mask,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    with torch.no_grad():
        mask_sum = response_mask.sum().clamp(min=1)
        effective_mask_sum = effective_mask.sum().clamp(min=1)
        metrics = {
            "evisd/delta_mean": ((delta * response_mask).sum() / mask_sum).item(),
            "evisd/score_mean": ((evisd_score * effective_mask).sum() / effective_mask_sum).item(),
            "evisd/bonus_abs_mean": (
                (evisd_bonus.abs() * effective_mask).sum() / effective_mask_sum
            ).item(),
            "evisd/modulation_token_ratio": (effective_mask.sum() / mask_sum).item(),
            "evisd/lambda": evisd_lambda,
            "evisd/beta": beta,
        }

    if return_intermediates:
        intermediates = {
            "delta": delta.detach(),
            "evisd_score": evisd_score.detach(),
            "evisd_bonus": evisd_bonus.detach(),
            "advantages_before": advantages_before.detach(),
        }
        return new_advantages, metrics, intermediates

    return new_advantages, metrics
