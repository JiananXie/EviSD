"""
RLSD (Reinforcement Learning with Self-Distillation) Trainer.

Extends the standard RayPPOTrainer with a teacher forward pass that uses
privileged information (skills) to construct token-level advantages.
"""

from pprint import pprint

import numpy as np
import ray
import torch
from tqdm import tqdm

from verl import DataProto
from verl.trainer.ppo.core_algos import agg_loss
from verl.trainer.ppo.ray_trainer import (
    RayPPOTrainer,
    _timer,
    apply_invalid_action_penalty,
    apply_kl_penalty,
    compute_advantage,
    compute_response_mask,
)
from verl.trainer.ppo.reward import compute_reward, compute_reward_async
from verl.trainer.ppo.rlsd_utils import SkillProvider, compute_rlsd_token_advantage
from verl.utils.metric import reduce_metrics
from verl.utils.torch_functional import masked_mean
from verl.trainer.ppo.metric_utils import (
    compute_data_metrics,
    compute_group_reward_separability_metrics,
    compute_throughout_metrics,
    compute_timing_metrics,
    compute_traj_credit_metrics,
)
from verl.utils.model import compute_position_id_with_mask

from agent_system.multi_turn_rollout import adjust_batch


def build_teacher_batch(
    batch: DataProto,
    skill_provider: SkillProvider,
    tokenizer,
    max_prompt_length: int,
    truncation: str = "error",
):
    """Build the standard RLSD teacher batch with privileged skill text."""
    del truncation  # RLSD keeps the rightmost prompt tokens when truncating.

    batch_size = batch.batch["input_ids"].size(0)
    response_length = batch.batch["responses"].size(1)
    input_ids_list = []
    attention_mask_list = []
    position_ids_list = []

    for index in range(batch_size):
        original_input_ids = batch.batch["input_ids"][index]
        original_attention_mask = batch.batch["attention_mask"][index]
        prompt_length = original_input_ids.size(0) - response_length
        prompt_ids = original_input_ids[:prompt_length]
        prompt_mask = original_attention_mask[:prompt_length]

        valid_indices = prompt_mask.nonzero(as_tuple=True)[0]
        valid_start = valid_indices[0].item() if len(valid_indices) > 0 else 0
        prompt_text = tokenizer.decode(
            prompt_ids[valid_start:],
            skip_special_tokens=False,
        )

        gamefile = batch.non_tensor_batch.get("gamefile")
        data_source = batch.non_tensor_batch.get("data_source")
        if gamefile is not None:
            gamefile_value = (
                gamefile[index]
                if isinstance(gamefile[index], str)
                else str(gamefile[index])
            )
            skill_text = skill_provider.get_privileged_info(gamefile_value)
        elif data_source is not None:
            source_value = (
                data_source[index]
                if isinstance(data_source[index], str)
                else str(data_source[index])
            )
            skill_text = skill_provider.get_privileged_info_from_data_source(
                source_value,
                prompt_text,
            )
        else:
            skill_text = skill_provider.get_privileged_info_from_prompt(prompt_text)

        teacher_prompt = (
            f"[Privileged Skill Information]\n{skill_text}\n\n{prompt_text}"
        )
        teacher_prompt_ids = tokenizer.encode(
            teacher_prompt,
            add_special_tokens=False,
        )
        if len(teacher_prompt_ids) > max_prompt_length:
            teacher_prompt_ids = teacher_prompt_ids[-max_prompt_length:]

        teacher_prompt_ids = torch.tensor(teacher_prompt_ids, dtype=torch.long)
        actual_prompt_length = len(teacher_prompt_ids)
        pad_length = max_prompt_length - actual_prompt_length
        if pad_length > 0:
            pad_ids = torch.full(
                (pad_length,),
                tokenizer.pad_token_id,
                dtype=torch.long,
            )
            teacher_prompt_ids = torch.cat([pad_ids, teacher_prompt_ids])
            teacher_prompt_mask = torch.cat(
                [
                    torch.zeros(pad_length, dtype=torch.long),
                    torch.ones(actual_prompt_length, dtype=torch.long),
                ]
            )
        else:
            teacher_prompt_mask = torch.ones(
                actual_prompt_length,
                dtype=torch.long,
            )

        response_ids = batch.batch["responses"][index]
        response_mask = original_attention_mask[-response_length:]
        teacher_input_ids = torch.cat([teacher_prompt_ids, response_ids])
        teacher_attention_mask = torch.cat([teacher_prompt_mask, response_mask])
        teacher_position_ids = compute_position_id_with_mask(
            teacher_attention_mask.unsqueeze(0)
        )[0]

        input_ids_list.append(teacher_input_ids)
        attention_mask_list.append(teacher_attention_mask)
        position_ids_list.append(teacher_position_ids)

    return DataProto.from_dict(
        tensors={
            "input_ids": torch.stack(input_ids_list),
            "attention_mask": torch.stack(attention_mask_list),
            "position_ids": torch.stack(position_ids_list),
            "responses": batch.batch["responses"],
        }
    )


class RLSDRayTrainer(RayPPOTrainer):
    """
    RLSD trainer that extends RayPPOTrainer with self-distillation
    using privileged skill information as teacher signal.
    """

    def __init__(self, *args, skill_provider: SkillProvider = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.skill_provider = skill_provider
        # RLSD hyperparams from config
        rlsd_cfg = self.config.algorithm.get("rlsd", {})
        self.rlsd_lambda_init = rlsd_cfg.get("rlsd_lambda", 0.5)
        self.rlsd_lambda_warmdown_steps = rlsd_cfg.get("warmdown_steps", 50)
        self.rlsd_clip_eps = rlsd_cfg.get("clip_eps", 0.2)

    def _get_rlsd_lambda(self, step: int) -> float:
        """Linearly decay λ from rlsd_lambda_init to 0 over warmdown_steps."""
        if step >= self.rlsd_lambda_warmdown_steps:
            return 0.0
        return self.rlsd_lambda_init * (1.0 - step / self.rlsd_lambda_warmdown_steps)

    def fit(self):
        """
        The training loop of RLSD, extending the standard PPO/GRPO loop
        with teacher forward pass and token-level advantage computation.
        """
        from omegaconf import OmegaConf
        from verl.utils.tracking import Tracking

        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        self.global_steps = 0
        self._load_checkpoint()

        if self.val_reward_fn is not None and self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            assert val_metrics, f"{val_metrics=}"
            pprint(f"Initial validation metrics: {val_metrics}")
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return

        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="RLSD Training")
        self.global_steps += 1
        last_val_metrics = None

        for epoch in range(self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                metrics = {}
                timing_raw = {}
                batch: DataProto = DataProto.from_single_dict(batch_dict)

                batch_keys_to_pop = ["input_ids", "attention_mask", "position_ids"]
                non_tensor_batch_keys_to_pop = ["raw_prompt_ids", "data_source"]
                if "multi_modal_data" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("multi_modal_data")
                if "raw_prompt" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("raw_prompt")
                for key in ("reward_model", "metadata", "extra_info"):
                    if key in batch.non_tensor_batch:
                        non_tensor_batch_keys_to_pop.append(key)
                if "tools_kwargs" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("tools_kwargs")
                if "env_kwargs" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("env_kwargs")
                gen_batch = batch.pop(
                    batch_keys=batch_keys_to_pop,
                    non_tensor_batch_keys=non_tensor_batch_keys_to_pop,
                )

                is_last_step = self.global_steps >= self.total_training_steps

                with _timer("step", timing_raw):
                    with _timer("gen", timing_raw):
                        gen_batch_output = self.traj_collector.multi_turn_loop(
                            gen_batch=gen_batch,
                            actor_rollout_wg=self.actor_rollout_wg,
                            envs=self.envs,
                            is_train=True,
                        )

                    del batch
                    batch = gen_batch_output

                    batch = adjust_batch(self.config, batch)
                    batch.batch["response_mask"] = compute_response_mask(batch)

                    if self.config.trainer.balance_batch:
                        self._balance_batch(batch, metrics=metrics)

                    batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()

                    with _timer("reward", timing_raw):
                        if self.use_rm:
                            reward_tensor = self.rm_wg.compute_rm_score(batch)
                            batch = batch.union(reward_tensor)

                        if self.config.reward_model.launch_reward_fn_async:
                            future_reward = compute_reward_async.remote(batch, self.config, self.tokenizer)
                        else:
                            reward_tensor, reward_extra_infos_dict = compute_reward(batch, self.reward_fn)

                    # Compute student log probs (old_log_probs)
                    with _timer("old_log_prob", timing_raw):
                        old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
                        entropys = old_log_prob.batch["entropys"]
                        response_masks = batch.batch["response_mask"]
                        loss_agg_mode = self.config.actor_rollout_ref.actor.loss_agg_mode
                        entropy_loss = agg_loss(loss_mat=entropys, loss_mask=response_masks, loss_agg_mode=loss_agg_mode)
                        old_log_prob_metrics = {"actor/entropy_loss": entropy_loss.detach().item()}
                        metrics.update(old_log_prob_metrics)
                        old_log_prob.batch.pop("entropys")
                        batch = batch.union(old_log_prob)

                    # ---- RLSD: Teacher forward pass ----
                    with _timer("teacher_forward", timing_raw):
                        teacher_log_probs = self._compute_teacher_log_probs(batch)
                        batch.batch["teacher_log_probs"] = teacher_log_probs

                    if self.use_reference_policy:
                        with _timer("ref", timing_raw):
                            if not self.ref_in_actor:
                                ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)
                            else:
                                ref_log_prob = self.actor_rollout_wg.compute_ref_log_prob(batch)
                            batch = batch.union(ref_log_prob)

                    if self.use_critic:
                        with _timer("values", timing_raw):
                            values = self.critic_wg.compute_values(batch)
                            batch = batch.union(values)

                    with _timer("adv", timing_raw):
                        reward_extra_infos_dict: dict[str, list]
                        if self.config.reward_model.launch_reward_fn_async:
                            reward_tensor, reward_extra_infos_dict = ray.get(future_reward)
                        batch.batch["token_level_scores"] = reward_tensor

                        print(f"{list(reward_extra_infos_dict.keys())=}")
                        if reward_extra_infos_dict:
                            batch.non_tensor_batch.update({k: np.array(v) for k, v in reward_extra_infos_dict.items()})

                        if self.config.actor_rollout_ref.actor.get('use_invalid_action_penalty', True):
                            batch, invalid_metrics = apply_invalid_action_penalty(
                                batch,
                                invalid_action_penalty_coef=self.config.actor_rollout_ref.actor.invalid_action_penalty_coef,
                            )
                            metrics.update(invalid_metrics)

                        if self.config.algorithm.use_kl_in_reward:
                            batch, kl_metrics = apply_kl_penalty(batch, kl_ctrl=self.kl_ctrl_in_reward, kl_penalty=self.config.algorithm.kl_penalty)
                            metrics.update(kl_metrics)
                        else:
                            batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]

                        # Compute standard GRPO sequence-level advantages
                        norm_adv_by_std_in_grpo = self.config.algorithm.get("norm_adv_by_std_in_grpo", True)
                        batch = compute_advantage(
                            batch,
                            adv_estimator=self.config.algorithm.adv_estimator,
                            gamma=self.config.algorithm.gamma,
                            lam=self.config.algorithm.lam,
                            num_repeat=self.config.actor_rollout_ref.rollout.n,
                            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                            multi_turn=self.config.actor_rollout_ref.rollout.multi_turn.enable,
                            use_pf_ppo=self.config.algorithm.use_pf_ppo,
                            pf_ppo_reweight_method=self.config.algorithm.pf_ppo.reweight_method,
                            pf_ppo_weight_pow=self.config.algorithm.pf_ppo.weight_pow,
                            step_advantage_w=self.config.algorithm.gigpo.step_advantage_w,
                            gigpo_mode=self.config.algorithm.gigpo.mode,
                            gigpo_enable_similarity=self.config.algorithm.gigpo.enable_similarity,
                            gigpo_similarity_thresh=self.config.algorithm.gigpo.similarity_thresh,
                        )

                        # ---- RLSD: Replace sequence-level advantage with token-level advantage ----
                        seq_advantages = batch.batch["advantages"]
                        student_log_probs = batch.batch["old_log_probs"]
                        teacher_log_probs = batch.batch["teacher_log_probs"]
                        response_mask = batch.batch["response_mask"]

                        current_lambda = self._get_rlsd_lambda(self.global_steps)
                        token_advantages = compute_rlsd_token_advantage(
                            seq_advantages=seq_advantages,
                            student_log_probs=student_log_probs,
                            teacher_log_probs=teacher_log_probs,
                            response_mask=response_mask,
                            rlsd_lambda=current_lambda,
                            rlsd_clip_eps=self.rlsd_clip_eps,
                        )

                        batch.batch["advantages"] = token_advantages

                        # Log RLSD-specific metrics
                        delta_t = (teacher_log_probs - student_log_probs) * response_mask
                        metrics["rlsd/teacher_student_gap_mean"] = masked_mean(delta_t, response_mask).item()
                        metrics["rlsd/teacher_student_gap_std"] = masked_mean(delta_t ** 2, response_mask).sqrt().item()
                        metrics["rlsd/lambda"] = current_lambda
                        metrics["rlsd/clip_eps"] = self.rlsd_clip_eps
                        metrics.update(compute_group_reward_separability_metrics(batch=batch))
                        metrics.update(
                            compute_traj_credit_metrics(
                                batch=batch,
                                tokenizer=self.tokenizer,
                                credit=batch.batch["advantages"],
                                prefix="action_credit/effective_adv",
                            )
                        )

                    if self.use_critic:
                        with _timer("update_critic", timing_raw):
                            critic_output = self.critic_wg.update_critic(batch)
                        critic_output_metrics = reduce_metrics(critic_output.meta_info["metrics"])
                        metrics.update(critic_output_metrics)

                    if self.config.trainer.critic_warmup <= self.global_steps:
                        with _timer("update_actor", timing_raw):
                            batch.meta_info["multi_turn"] = self.config.actor_rollout_ref.rollout.multi_turn.enable
                            actor_output = self.actor_rollout_wg.update_actor(batch)
                        actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                        metrics.update(actor_output_metrics)

                    rollout_data_dir = self.config.trainer.get("rollout_data_dir", None)
                    if rollout_data_dir:
                        with _timer("dump_rollout_generations", timing_raw):
                            inputs = self.tokenizer.batch_decode(batch.batch["prompts"], skip_special_tokens=True)
                            outputs = self.tokenizer.batch_decode(batch.batch["responses"], skip_special_tokens=True)
                            scores = batch.batch["token_level_scores"].sum(-1).cpu().tolist()
                            self._dump_generations(
                                inputs=inputs,
                                outputs=outputs,
                                scores=scores,
                                reward_extra_infos_dict=reward_extra_infos_dict,
                                dump_path=rollout_data_dir,
                            )

                    test_start_step = self.config.trainer.get("test_start_step", 0)
                    if self.val_reward_fn is not None and self.config.trainer.test_freq > 0 and (is_last_step or (self.global_steps >= test_start_step and self.global_steps % self.config.trainer.test_freq == 0)):
                        with _timer("testing", timing_raw):
                            val_metrics: dict = self._validate()
                            if is_last_step:
                                last_val_metrics = val_metrics
                        metrics.update(val_metrics)

                    if self.config.trainer.save_freq > 0 and (is_last_step or self.global_steps % self.config.trainer.save_freq == 0):
                        with _timer("save_checkpoint", timing_raw):
                            self._save_checkpoint()

                metrics.update({
                    "training/global_step": self.global_steps,
                    "training/epoch": epoch,
                })
                metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                n_gpus = self.resource_pool_manager.get_n_gpus()
                metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))

                logger.log(data=metrics, step=self.global_steps)

                progress_bar.update(1)
                self.global_steps += 1
                if is_last_step:
                    pprint(f"Final validation metrics: {last_val_metrics}")
                    progress_bar.close()
                    return

    def _compute_teacher_log_probs(self, batch: DataProto, teacher_info_out: list | None = None) -> torch.Tensor:
        """
        Compute teacher log probs by running forward pass with privileged skill info
        prepended to the prompt. Uses the same model π_θ but conditioned on (x, r).
        """
        evisd_cfg = self.config.algorithm.get("evisd", {})
        teacher_context = evisd_cfg.get("teacher_context", "skill")

        if teacher_context == "answer_only":
            from transformers import AutoConfig

            from verl.trainer.ppo.evisd_teacher import build_evisd_teacher_batch

            if not hasattr(self, "_model_vocab_size"):
                hf_config = AutoConfig.from_pretrained(
                    self.config.actor_rollout_ref.model.path,
                    trust_remote_code=self.config.actor_rollout_ref.model.get(
                        "trust_remote_code",
                        False,
                    ),
                )
                self._model_vocab_size = int(hf_config.vocab_size)

            teacher_batch = build_evisd_teacher_batch(
                batch=batch,
                tokenizer=self.tokenizer,
                max_prompt_length=self.config.data.max_prompt_length,
                truncation=self.config.data.get("truncation", "left"),
                teacher_context="answer_only",
                model_vocab_size=self._model_vocab_size,
                teacher_info_out=teacher_info_out,
            )
        else:
            teacher_batch = build_teacher_batch(
                batch=batch,
                skill_provider=self.skill_provider,
                tokenizer=self.tokenizer,
                max_prompt_length=self.config.data.max_prompt_length,
                truncation=self.config.data.get("truncation", "left"),
            )

        teacher_output = self.actor_rollout_wg.compute_log_prob(teacher_batch)
        return teacher_output.batch["old_log_probs"]
