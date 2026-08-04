"""EviSD training with action-aligned, outcome-anchored credit modulation."""

from pprint import pprint

import json
import os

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
from verl.trainer.ppo.evisd_teacher import (
    build_evisd_action_mask,
    build_evisd_teacher_batch,
    load_e5_evidence_map,
)
from verl.trainer.ppo.evisd_utils import apply_evisd_advantage_modulation
from verl.utils.metric import reduce_metrics
from verl.utils.torch_functional import masked_mean
from verl.trainer.ppo.metric_utils import (
    compute_data_metrics,
    compute_group_reward_separability_metrics,
    compute_throughout_metrics,
    compute_timing_metrics,
    compute_traj_credit_metrics,
)

from agent_system.multi_turn_rollout import adjust_batch


class EviSDRayTrainer(RayPPOTrainer):
    """GRPO trainer that replaces broadcast credit with EviSD-modulated credit."""

    def _compute_teacher_log_probs(
        self,
        batch: DataProto,
        teacher_info_out: list | None = None,
    ) -> torch.Tensor:
        """Re-score the sampled response under its action-aligned privileged context."""
        evisd_cfg = self.config.algorithm.get("evisd", {})
        teacher_context = evisd_cfg.get("teacher_context", "evisd")

        if not hasattr(self, "_model_vocab_size"):
            from transformers import AutoConfig

            hf_config = AutoConfig.from_pretrained(
                self.config.actor_rollout_ref.model.path,
                trust_remote_code=self.config.actor_rollout_ref.model.get(
                    "trust_remote_code",
                    False,
                ),
            )
            self._model_vocab_size = int(hf_config.vocab_size)

        e5_evidence_map = None
        if teacher_context == "evisd_noisy_e5":
            if not hasattr(self, "_e5_evidence_map_loaded"):
                self._e5_evidence_map = load_e5_evidence_map(
                    evisd_cfg.get("e5_evidence_path"),
                )
                self._e5_evidence_map_loaded = True
            e5_evidence_map = self._e5_evidence_map

        teacher_batch = build_evisd_teacher_batch(
            batch=batch,
            tokenizer=self.tokenizer,
            max_prompt_length=self.config.data.max_prompt_length,
            truncation=self.config.data.get("truncation", "left"),
            teacher_context=teacher_context,
            model_vocab_size=self._model_vocab_size,
            teacher_info_out=teacher_info_out,
            e5_evidence_map=e5_evidence_map,
        )
        teacher_output = self.actor_rollout_wg.compute_log_prob(teacher_batch)
        return teacher_output.batch["old_log_probs"]

    def fit(self):
        """
        Train with the original GRPO advantages modulated by EviSD.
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

        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="EviSD Training")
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

                    # Re-score each sampled action with its privileged teacher view.
                    with _timer("teacher_forward", timing_raw):
                        evisd_cfg = self.config.algorithm.get("evisd", {})
                        _save_case_study = (
                            evisd_cfg.get("save_case_study", False)
                            and evisd_cfg.get("enable", False)
                            and self.config.trainer.test_freq > 0
                            and self.global_steps % self.config.trainer.test_freq == 0
                        )
                        _teacher_info = [] if _save_case_study else None
                        teacher_log_probs = self._compute_teacher_log_probs(batch, teacher_info_out=_teacher_info)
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

                        # Keep outcome-derived GRPO credit as the modulation anchor.
                        response_mask = batch.batch["response_mask"]
                        student_log_probs = batch.batch["old_log_probs"]
                        teacher_lp = batch.batch["teacher_log_probs"]

                        evisd_cfg = self.config.algorithm.get("evisd", {})
                        _evisd_intermediates = None
                        modulation_mask = None
                        if evisd_cfg.get("enable", False):
                            if evisd_cfg.get("action_only", False):
                                # Localize privileged guidance to generated action spans.
                                modulation_mask = build_evisd_action_mask(
                                    batch=batch,
                                    tokenizer=self.tokenizer,
                                    response_mask=response_mask,
                                    include_search=evisd_cfg.get("include_search", True),
                                    include_answer=evisd_cfg.get("include_answer", True),
                                )

                            # Apply the bounded beta-scaled teacher-student correction.
                            modulation_result = apply_evisd_advantage_modulation(
                                advantages=batch.batch["advantages"],
                                student_log_probs=student_log_probs,
                                teacher_log_probs=teacher_lp,
                                response_mask=response_mask,
                                modulation_mask=modulation_mask,
                                beta=evisd_cfg.get("beta", 1.5),
                                evisd_lambda=evisd_cfg.get("lambda", 0.2),
                                return_intermediates=_save_case_study,
                            )
                            if _save_case_study:
                                (
                                    batch.batch["advantages"],
                                    evisd_metrics,
                                    _evisd_intermediates,
                                ) = modulation_result
                            else:
                                batch.batch["advantages"], evisd_metrics = modulation_result
                            metrics.update(evisd_metrics)

                        delta_t = (teacher_lp - student_log_probs) * response_mask
                        metrics["evisd/teacher_student_gap_mean"] = masked_mean(delta_t, response_mask).item()
                        metrics["evisd/teacher_student_gap_std"] = masked_mean(
                            delta_t ** 2,
                            response_mask,
                        ).sqrt().item()
                        metrics.update(compute_group_reward_separability_metrics(batch=batch))
                        metrics.update(
                            compute_traj_credit_metrics(
                                batch=batch,
                                tokenizer=self.tokenizer,
                                credit=batch.batch["advantages"],
                                prefix="action_credit/effective_adv",
                            )
                        )

                        if _save_case_study and _evisd_intermediates is not None:
                            save_dir = evisd_cfg.get("case_study_dir", "case_study")
                            n_groups = evisd_cfg.get("case_study_n", 16)
                            os.makedirs(save_dir, exist_ok=True)
                            save_path = os.path.join(save_dir, f"step_{self.global_steps}.jsonl")

                            bs = response_mask.shape[0]
                            turn_steps = batch.non_tensor_batch.get("turn_step", np.zeros(bs, dtype=object))
                            traj_uids = batch.non_tensor_batch.get("traj_uid", np.array([""] * bs, dtype=object))
                            episode_rewards_arr = batch.non_tensor_batch.get("episode_rewards", np.zeros(bs, dtype=object))
                            episode_lengths_arr = batch.non_tensor_batch.get("episode_lengths", np.zeros(bs, dtype=object))
                            data_sources = batch.non_tensor_batch.get("data_source", np.array(["unknown"] * bs, dtype=object))
                            uids = batch.non_tensor_batch.get("uid", np.array([""] * bs, dtype=object))
                            response_ids = batch.batch["responses"]
                            prompt_ids = batch.batch["prompts"] if "prompts" in batch.batch else batch.batch["input_ids"]
                            advantages_after = batch.batch["advantages"]

                            act_mask = modulation_mask if modulation_mask is not None else torch.zeros_like(response_mask)

                            # Group samples by (uid, turn_step) so that the same question
                            # at the same step appears together.  Within each group we
                            # further split by episode_reward > 0 (correct) vs <= 0 (wrong)
                            # to enable paired comparison of optimal vs sub-optimal
                            # actions on the same privileged context.
                            import random as _rng
                            from collections import defaultdict

                            group_map = defaultdict(list)  # key=(uid, turn_step) -> [sample_idx]
                            for i in range(bs):
                                mask_i = response_mask[i].bool()
                                if mask_i.sum().item() == 0:
                                    continue
                                key = (str(uids[i]), int(turn_steps[i]))
                                group_map[key].append(i)

                            # Select groups that have both correct and wrong trajectories
                            # (most informative for visualising EviSD signal), then fill
                            # remaining slots with any groups.
                            paired_groups = []
                            unpaired_groups = []
                            for key, idxs in group_map.items():
                                n_correct = sum(1 for i in idxs if float(episode_rewards_arr[i]) > 0)
                                n_wrong = len(idxs) - n_correct
                                if n_correct > 0 and n_wrong > 0:
                                    paired_groups.append(key)
                                else:
                                    unpaired_groups.append(key)

                            _rng.seed(self.global_steps)
                            _rng.shuffle(paired_groups)
                            _rng.shuffle(unpaired_groups)
                            selected_groups = (paired_groups + unpaired_groups)[:n_groups]

                            total_saved = 0
                            with open(save_path, "w") as f:
                                for group_key in selected_groups:
                                    idxs = group_map[group_key]
                                    # Sort: correct (reward > 0) first, then wrong
                                    idxs_sorted = sorted(idxs, key=lambda i: -float(episode_rewards_arr[i]))

                                    for i in idxs_sorted:
                                        mask_i = response_mask[i].bool()

                                        token_ids_i = response_ids[i][mask_i].cpu().tolist()
                                        tokens_i = [self.tokenizer.decode([tid]) for tid in token_ids_i]

                                        resp_text = self.tokenizer.decode(response_ids[i], skip_special_tokens=True)
                                        prompt_text = self.tokenizer.decode(prompt_ids[i], skip_special_tokens=True)

                                        ti = _teacher_info[i] if _teacher_info and i < len(_teacher_info) else {}

                                        is_correct = float(episode_rewards_arr[i]) > 0

                                        record = {
                                            "global_step": self.global_steps,
                                            "sample_idx": i,
                                            "data_source": str(data_sources[i]),
                                            "uid": str(uids[i]),
                                            "traj_uid": str(traj_uids[i]),
                                            "turn_step": int(turn_steps[i]),
                                            "episode_reward": float(episode_rewards_arr[i]),
                                            "episode_length": float(episode_lengths_arr[i]),
                                            "is_correct": is_correct,
                                            "action_type": ti.get("action_type", "unknown"),
                                            "privileged_prefix": ti.get("privileged_prefix", ""),
                                            "prompt_text": prompt_text[-800:],
                                            "response_text": resp_text,
                                            "per_token": {
                                                "tokens": tokens_i,
                                                "token_ids": token_ids_i,
                                                "student_log_prob": student_log_probs[i][mask_i].cpu().tolist(),
                                                "teacher_log_prob": teacher_lp[i][mask_i].cpu().tolist(),
                                                "delta": _evisd_intermediates["delta"][i][mask_i].cpu().tolist(),
                                                "evisd_score": _evisd_intermediates["evisd_score"][i][mask_i].cpu().tolist(),
                                                "evisd_bonus": _evisd_intermediates["evisd_bonus"][i][mask_i].cpu().tolist(),
                                                "advantage_before": _evisd_intermediates["advantages_before"][i][mask_i].cpu().tolist(),
                                                "advantage_after": advantages_after[i][mask_i].cpu().tolist(),
                                                "action_mask": act_mask[i][mask_i].cpu().tolist(),
                                            },
                                        }
                                        f.write(json.dumps(record, ensure_ascii=False) + "\n")
                                        total_saved += 1
                            print(f"[EviSD Case Study] Saved {total_saved} samples "
                                  f"({len(selected_groups)} groups, {len(paired_groups[:n_groups])} paired) to {save_path}")

                    if self.use_critic:
                        with _timer("update_critic", timing_raw):
                            critic_output = self.critic_wg.update_critic(batch)
                        critic_output_metrics = reduce_metrics(critic_output.meta_info["metrics"])
                        metrics.update(critic_output_metrics)

                    if self.config.trainer.critic_warmup <= self.global_steps:
                        with _timer("update_actor", timing_raw):
                            # Standard GRPO update using the EviSD-modulated advantages.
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
