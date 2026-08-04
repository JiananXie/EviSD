# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Metrics related to the PPO trainer.
"""

from collections import defaultdict
from functools import partial
import re
from typing import Any, Callable, Dict, List

import numpy as np
import torch

from verl import DataProto
from verl.utils.import_utils import deprecated


def _to_plain_list(value) -> list:
    if value is None:
        return []
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).lower()).strip()


# Match verl/utils/reward_score/search_r1_like_qa_em.normalize_answer so that the
# NQ "answer alias appears in retrieved doc" judgement uses exactly the same
# normalization/substring semantics as the EM reward that defines correctness.
_EXCLUDE_PUNCT = set("!\"#$%&'()*+,./:;<=>?@[\\]^_`{|}~")


def _normalize_answer(s: str) -> str:
    s = "".join(ch for ch in str(s).lower() if ch not in _EXCLUDE_PUNCT)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _extract_supporting_evidence_items(metadata_item: Any) -> list[tuple[str, str]]:
    """Return [(title, evidence_sentence), ...] from a hotpotqa row's metadata.

    Each entry is a golden supporting fact: the actual sentence text (looked up
    by title + sent_id in the row's oracle context), not just the title. We
    judge a search hit at the *sentence* level, so the sentence text is what we
    match against the retrieved documents' bodies.
    """
    if not isinstance(metadata_item, dict):
        return []

    supporting_facts = metadata_item.get("supporting_facts")
    context = metadata_item.get("context")
    if not isinstance(supporting_facts, dict) or not isinstance(context, dict):
        return []

    sf_titles = [str(x) for x in _to_plain_list(supporting_facts.get("title"))]
    sf_sent_ids = _to_plain_list(supporting_facts.get("sent_id"))
    ctx_titles = [str(x) for x in _to_plain_list(context.get("title"))]
    ctx_sentences = _to_plain_list(context.get("sentences"))

    items = []
    for title, sent_id in zip(sf_titles, sf_sent_ids):
        evidence_text = ""
        try:
            ctx_idx = ctx_titles.index(title)
            sentences = _to_plain_list(ctx_sentences[ctx_idx])
            evidence_text = str(sentences[int(sent_id)])
        except Exception:
            evidence_text = ""
        items.append((title, evidence_text))
    return items


def _extract_answer_aliases(non_tensor_row: dict, i: int) -> list[str]:
    """Best-effort extraction of the answer-alias list for row i.

    Used for the NQ data source (which has no metadata/supporting_facts): a
    search is golden if any answer alias appears (normalized substring) in any
    retrieved document body. Mirrors the EM/SUBEM reward notion that "the
    retrievable answer must be extractable from the retrieved text".
    """
    candidates = []
    reward_model = non_tensor_row.get("reward_model")
    if isinstance(reward_model, np.ndarray):
        reward_model = reward_model[i] if i < len(reward_model) else None
    else:
        reward_model = reward_model[i] if (reward_model is not None and i < len(reward_model)) else None
    if isinstance(reward_model, dict):
        gt = reward_model.get("ground_truth")
        if isinstance(gt, dict) and gt.get("target") is not None:
            candidates = _to_plain_list(gt["target"])

    if not candidates:
        env_kwargs = non_tensor_row.get("env_kwargs")
        if isinstance(env_kwargs, np.ndarray):
            env_kwargs = env_kwargs[i] if i < len(env_kwargs) else None
        else:
            env_kwargs = env_kwargs[i] if (env_kwargs is not None and i < len(env_kwargs)) else None
        if isinstance(env_kwargs, dict):
            gt = env_kwargs.get("ground_truth")
            if isinstance(gt, dict) and gt.get("target") is not None:
                candidates = _to_plain_list(gt["target"])
    return [str(a) for a in candidates if str(a).strip()]


def _evidence_sentence_hit(observed_text: str, evidence_items: list[tuple[str, str]]) -> bool:
    """hotpotqa: golden if any golden evidence *sentence* appears in the retrieved doc bodies.

    We match at sentence granularity (not document-title) so that retrieving the
    right article but the wrong passage does not masquerade as a hit. The
    retrieved text is the skyrl_gym `Doc N: <title>\n<body>` formatting; we
    search the whole normalized feedback text.
    """
    if not evidence_items:
        return False
    norm_observed = _normalize_answer(observed_text)
    if not norm_observed:
        return False
    for _title, sentence in evidence_items:
        gold = _normalize_answer(sentence)
        if gold and gold in norm_observed:
            return True
    return False


def _answer_alias_hit(observed_text: str, answer_aliases: list[str]) -> bool:
    """nq: golden if any (normalized) answer alias appears in the retrieved doc bodies."""
    if not answer_aliases:
        return False
    norm_observed = _normalize_answer(observed_text)
    if not norm_observed:
        return False
    for alias in answer_aliases:
        a = _normalize_answer(alias)
        if a and a in norm_observed:
            return True
    return False


def _trim_span_whitespace(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _tag_content_spans(response_text: str, tag: str) -> list[tuple[int, int]]:
    spans = []
    pattern = rf"<{re.escape(tag)}>(.*?)</{re.escape(tag)}>"
    for match in re.finditer(pattern, response_text, re.IGNORECASE | re.DOTALL):
        span = _trim_span_whitespace(response_text, match.start(1), match.end(1))
        if span[0] < span[1]:
            spans.append(span)
    return spans


def _span_mask_from_response_text(tokenizer, response_text: str, response_length: int, tag: str = "search") -> torch.Tensor:
    mask = torch.zeros(response_length, dtype=torch.float32)
    spans = _tag_content_spans(response_text, tag)
    if not spans:
        return mask

    try:
        encoded = tokenizer(
            response_text,
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
        offsets = encoded["offset_mapping"]
        for token_idx, (start, end) in enumerate(offsets[:response_length]):
            if end <= start:
                continue
            for span_start, span_end in spans:
                if start < span_end and end > span_start:
                    mask[token_idx] = 1.0
                    break
    except Exception:
        for span_start, span_end in spans:
            prefix_len = len(tokenizer.encode(response_text[:span_start], add_special_tokens=False))
            span_len = len(tokenizer.encode(response_text[span_start:span_end], add_special_tokens=False))
            if prefix_len >= response_length:
                continue
            mask[prefix_len:min(prefix_len + span_len, response_length)] = 1.0

    return mask


def _decode_valid_tokens(tokenizer, token_ids: torch.Tensor, mask: torch.Tensor | None = None) -> str:
    ids = token_ids.detach().cpu()
    if mask is not None:
        valid = mask.detach().cpu().bool()
        ids = ids[valid]
    return tokenizer.decode(ids.tolist(), skip_special_tokens=True)

@deprecated("verl.utils.metric.reduce_metrics")
def reduce_metrics(metrics: Dict[str, List[Any]]) -> Dict[str, Any]:
    """
    Reduces a dictionary of metric lists by computing the mean of each list.

    Args:
        metrics: A dictionary mapping metric names to lists of metric values.

    Returns:
        A dictionary with the same keys but with each list replaced by its mean value.

    Example:
        >>> metrics = {"loss": [1.0, 2.0, 3.0], "accuracy": [0.8, 0.9, 0.7]}
        >>> reduce_metrics(metrics)
        {"loss": 2.0, "accuracy": 0.8}
    """
    from verl.utils.metric import reduce_metrics

    return reduce_metrics(metrics)


def _compute_response_info(batch: DataProto) -> Dict[str, Any]:
    """
    Computes information about prompts and responses from a batch.
    
    This is an internal helper function that extracts masks and lengths for prompts and responses.
    
    Args:
        batch: A DataProto object containing batch data with responses and attention masks.
        
    Returns:
        A dictionary containing:
            - response_mask: Attention mask for the response tokens
            - prompt_length: Tensor of prompt lengths for each item in the batch
            - response_length: Tensor of response lengths for each item in the batch
    """
    response_length = batch.batch["responses"].shape[-1]

    prompt_mask = batch.batch["attention_mask"][:, :-response_length]
    response_mask = batch.batch["attention_mask"][:, -response_length:]

    prompt_length = prompt_mask.sum(-1).float()
    response_length = response_mask.sum(-1).float()  # (batch_size,)

    return dict(
        response_mask=response_mask,
        prompt_length=prompt_length,
        response_length=response_length,
    )


def compute_data_metrics(batch: DataProto, use_critic: bool = True) -> Dict[str, Any]:
    """
    Computes various metrics from a batch of data for PPO training.

    This function calculates metrics related to scores, rewards, advantages, returns, values,
    and sequence lengths from a batch of data. It provides statistical information (mean, max, min)
    for each metric category.

    Args:
        batch: A DataProto object containing batch data with token-level scores, rewards, advantages, etc.
        use_critic: Whether to include critic-specific metrics. Defaults to True.

    Returns:
        A dictionary of metrics including:
            - critic/score/mean, max, min: Statistics about sequence scores
            - critic/rewards/mean, max, min: Statistics about sequence rewards
            - critic/advantages/mean, max, min: Statistics about advantages
            - critic/returns/mean, max, min: Statistics about returns
            - critic/values/mean, max, min: Statistics about critic values (if use_critic=True)
            - critic/vf_explained_var: Explained variance of the value function (if use_critic=True)
            - response_length/mean, max, min, clip_ratio: Statistics about response lengths
            - prompt_length/mean, max, min, clip_ratio: Statistics about prompt lengths
    """
    sequence_score = batch.batch["token_level_scores"].sum(-1)
    sequence_reward = batch.batch["token_level_rewards"].sum(-1)

    advantages = batch.batch["advantages"]
    returns = batch.batch["returns"]

    max_response_length = batch.batch["responses"].shape[-1]

    prompt_mask = batch.batch["attention_mask"][:, :-max_response_length].bool()
    response_mask = batch.batch["attention_mask"][:, -max_response_length:].bool()

    max_prompt_length = prompt_mask.size(-1)

    response_info = _compute_response_info(batch)
    prompt_length = response_info["prompt_length"]
    response_length = response_info["response_length"]

    valid_adv = torch.masked_select(advantages, response_mask)
    valid_returns = torch.masked_select(returns, response_mask)
    unique_traj_uid, unique_idx = np.unique(batch.non_tensor_batch['traj_uid'], return_index=True)

    if use_critic:
        values = batch.batch["values"]
        valid_values = torch.masked_select(values, response_mask)
        return_diff_var = torch.var(valid_returns - valid_values)
        return_var = torch.var(valid_returns)

    metrics = {
        # score
        "critic/score/mean": torch.mean(sequence_score).detach().item(),
        "critic/score/max": torch.max(sequence_score).detach().item(),
        "critic/score/min": torch.min(sequence_score).detach().item(),
        # reward
        "critic/rewards/mean": torch.mean(sequence_reward).detach().item(),
        "critic/rewards/max": torch.max(sequence_reward).detach().item(),
        "critic/rewards/min": torch.min(sequence_reward).detach().item(),
        # adv
        "critic/advantages/mean": torch.mean(valid_adv).detach().item(),
        "critic/advantages/max": torch.max(valid_adv).detach().item(),
        "critic/advantages/min": torch.min(valid_adv).detach().item(),
        # returns
        "critic/returns/mean": torch.mean(valid_returns).detach().item(),
        "critic/returns/max": torch.max(valid_returns).detach().item(),
        "critic/returns/min": torch.min(valid_returns).detach().item(),
        **(
            {
                # values
                "critic/values/mean": torch.mean(valid_values).detach().item(),
                "critic/values/max": torch.max(valid_values).detach().item(),
                "critic/values/min": torch.min(valid_values).detach().item(),
                # vf explained var
                "critic/vf_explained_var": (1.0 - return_diff_var / (return_var + 1e-5)).detach().item(),
            }
            if use_critic
            else {}
        ),
        # response length
        "response_length/mean": torch.mean(response_length).detach().item(),
        "response_length/max": torch.max(response_length).detach().item(),
        "response_length/min": torch.min(response_length).detach().item(),
        "response_length/clip_ratio": torch.mean(torch.eq(response_length, max_response_length).float()).detach().item(),
        # prompt length
        "prompt_length/mean": torch.mean(prompt_length).detach().item(),
        "prompt_length/max": torch.max(prompt_length).detach().item(),
        "prompt_length/min": torch.min(prompt_length).detach().item(),
        "prompt_length/clip_ratio": torch.mean(torch.eq(prompt_length, max_prompt_length).float()).detach().item(),
        # episode
        "episode/reward/mean": 
            batch.non_tensor_batch["episode_rewards"][unique_idx].mean().item(),
        "episode/reward/max": 
            batch.non_tensor_batch["episode_rewards"][unique_idx].max().item(),
        "episode/reward/min": 
            batch.non_tensor_batch["episode_rewards"][unique_idx].min().item(),
        "episode/length/mean": 
            batch.non_tensor_batch["episode_lengths"][unique_idx].mean().item(),
        "episode/length/max":
            batch.non_tensor_batch["episode_lengths"][unique_idx].max().item(),
        "episode/length/min": 
            batch.non_tensor_batch["episode_lengths"][unique_idx].min().item(),
        "episode/tool_call_count/mean": 
            batch.non_tensor_batch["tool_callings"][unique_idx].mean().item(),
        # "episode/tool_call_count/max":
        #     batch.non_tensor_batch["tool_callings"][unique_idx].max().item(),
        # "episode/tool_call_count/min":
        #     batch.non_tensor_batch["tool_callings"][unique_idx].min().item(),
        **({f"episode/{k}": v[0].item() for k, v in batch.non_tensor_batch.items() if "success_rate" in k}),
    }
    return metrics


def compute_group_reward_separability_metrics(batch: DataProto, prefix: str = "group_reward") -> Dict[str, Any]:
    """Measure whether each GRPO rollout group has non-identical final rewards."""
    if "uid" not in batch.non_tensor_batch or "traj_uid" not in batch.non_tensor_batch or "episode_rewards" not in batch.non_tensor_batch:
        return {}

    groups = defaultdict(dict)
    uids = batch.non_tensor_batch["uid"]
    traj_uids = batch.non_tensor_batch["traj_uid"]
    rewards = batch.non_tensor_batch["episode_rewards"]
    for uid, traj_uid, reward in zip(uids, traj_uids, rewards):
        groups[str(uid)][str(traj_uid)] = float(reward)

    if not groups:
        return {}

    separable = []
    for traj_rewards in groups.values():
        vals = list(traj_rewards.values())
        separable.append(float(max(vals) > min(vals)))

    return {
        f"{prefix}/separable_group_rate": float(np.mean(separable)),
        f"{prefix}/num_groups": float(len(groups)),
    }


def compute_traj_credit_metrics(
    batch: DataProto,
    tokenizer,
    credit: torch.Tensor | None = None,
    prefix: str = "action_credit/effective_adv",
) -> Dict[str, Any]:
    """Measure whether golden search actions receive higher credit within trajectories.

    A single search action is judged golden *at the retrieved-document level*:
      - hotpotqa: golden if any golden supporting-fact *sentence* appears
        (normalized substring) in the retrieved doc bodies.
      - nq:       golden if any answer *alias* appears (normalized substring)
        in the retrieved doc bodies. NQ rows carry no supporting_facts, so the
        answer alias (the SUBEM-reward notion of extractability) is the only
        available gold signal.
    No document-title matching is used.

    Metrics are reported both overall and split by data source (hotpotqa / nq),
    since the two sources use different (and differently noisy) gold
    definitions. Diagnostic counters (num_actions / num_feedback_nonempty /
    num_hit_actions) are emitted so a silent zero can never again be mistaken
    for a real signal.
    """
    required = ("traj_uid",)
    if "responses" not in batch.batch or "response_mask" not in batch.batch:
        return {}
    if any(key not in batch.non_tensor_batch for key in required):
        return {}

    credit = batch.batch["advantages"] if credit is None else credit
    response_mask = batch.batch["response_mask"]
    responses = batch.batch["responses"]
    response_length = responses.size(1)
    n_rows = responses.size(0)
    traj_uids = batch.non_tensor_batch["traj_uid"]
    turn_steps = batch.non_tensor_batch.get("turn_step", np.arange(n_rows, dtype=object))
    metadata = batch.non_tensor_batch.get("metadata", None)
    search_feedback = batch.non_tensor_batch.get("search_feedback", None)
    data_sources = batch.non_tensor_batch.get("data_source", np.array(["unknown"] * n_rows, dtype=object))

    def _row(field, i):
        arr = batch.non_tensor_batch.get(field, None)
        if arr is None:
            return None
        try:
            return arr[i]
        except Exception:
            return None

    # traj_key -> {"positive": [credits], "negative": [credits], "source": str}
    values_by_traj = defaultdict(lambda: {"positive": [], "negative": [], "source": "unknown"})
    num_actions = 0
    num_feedback_nonempty = 0
    num_hit_actions = 0
    seen_steps = set()
    for i in range(n_rows):
        step_key = (str(traj_uids[i]), int(turn_steps[i]))
        if step_key in seen_steps:
            continue
        seen_steps.add(step_key)

        valid_response_len = int(response_mask[i].sum().item())
        if valid_response_len <= 0:
            continue

        response_text = _decode_valid_tokens(tokenizer, responses[i, :valid_response_len])
        traj_key = str(traj_uids[i])
        source = str(data_sources[i]) if i < len(data_sources) else "unknown"

        search_mask = _span_mask_from_response_text(tokenizer, response_text, response_length, tag="search").to(
            device=credit.device,
            dtype=credit.dtype,
        )
        search_mask = search_mask * response_mask[i].to(dtype=credit.dtype)
        if search_mask.sum().item() <= 0:
            continue
        if search_feedback is None:
            continue

        feedback_text = str(search_feedback[i]) if i < len(search_feedback) else ""
        if not feedback_text.strip():
            continue

        num_actions += 1
        num_feedback_nonempty += 1

        # Determine gold for this row by data source.
        is_hit = False
        if "hotpot" in source:
            md_row = _row("metadata", i) if metadata is not None else None
            evidence_items = _extract_supporting_evidence_items(md_row)
            if evidence_items:
                is_hit = _evidence_sentence_hit(feedback_text, evidence_items)
        else:
            # NQ (and any source without supporting_facts): answer-alias hit.
            aliases = _extract_answer_aliases(batch.non_tensor_batch, i)
            if aliases:
                is_hit = _answer_alias_hit(feedback_text, aliases)

        if is_hit:
            num_hit_actions += 1
        action_credit = torch.masked_select(credit[i], search_mask.bool()).detach().float().mean().item()
        bucket = "positive" if is_hit else "negative"
        values_by_traj[traj_key][bucket].append(float(action_credit))
        values_by_traj[traj_key]["source"] = source

    def _block(values_subset) -> Dict[str, float]:
        hit_traj_means = []
        miss_traj_means = []
        within_traj_gaps = []
        eligible = 0
        for values in values_subset:
            if values["positive"] or values["negative"]:
                eligible += 1
            if values["positive"]:
                hit_traj_means.append(float(np.mean(values["positive"])))
            if values["negative"]:
                miss_traj_means.append(float(np.mean(values["negative"])))
            if values["positive"] and values["negative"]:
                within_traj_gaps.append(float(np.mean(values["positive"]) - float(np.mean(values["negative"]))))
        coverage = float(len(within_traj_gaps) / eligible) if eligible > 0 else 0.0
        within_gap = float(np.mean(within_traj_gaps)) if within_traj_gaps else 0.0
        if hit_traj_means and miss_traj_means:
            across_gap = float(np.mean(hit_traj_means) - np.mean(miss_traj_means))
        else:
            across_gap = 0.0
        return {
            "search_token_alignment_gap": across_gap,
            "num_trajectories": float(len(values_subset)),
            "within_traj_search_token_alignment_gap": within_gap,
            "within_traj_hit_miss_coverage": coverage,
            "within_traj_num_trajectories": float(len(within_traj_gaps)),
        }

    all_values = list(values_by_traj.values())
    hp_values = [v for v in all_values if "hotpot" in v["source"]]
    nq_values = [v for v in all_values if v["source"] == "nq" or v["source"].startswith("nq")]

    metrics: Dict[str, Any] = {}
    for tag, subset in (("overall", all_values), ("hotpotqa", hp_values), ("nq", nq_values)):
        blk = _block(subset)
        for name, val in blk.items():
            metrics[f"{prefix}/{tag}/{name}"] = val
    metrics[f"{prefix}/overall/num_search_actions"] = float(num_actions)
    metrics[f"{prefix}/overall/num_feedback_nonempty"] = float(num_feedback_nonempty)
    metrics[f"{prefix}/overall/num_hit_actions"] = float(num_hit_actions)
    return metrics


def compute_timing_metrics(batch: DataProto, timing_raw: Dict[str, float]) -> Dict[str, Any]:
    """
    Computes timing metrics for different processing stages in PPO training.
    
    This function calculates both raw timing metrics (in seconds) and per-token timing metrics 
    (in milliseconds) for various processing stages like generation, reference computation, 
    value computation, advantage computation, and model updates.

    Args:
        batch: A DataProto object containing batch data with responses and attention masks.
        timing_raw: A dictionary mapping stage names to their execution times in seconds.

    Returns:
        A dictionary containing:
            - timing_s/{name}: Raw timing in seconds for each stage
            - timing_per_token_ms/{name}: Per-token timing in milliseconds for each stage

    Note:
        Different stages use different token counts for normalization:
        - "gen" uses only response tokens
        - Other stages ("ref", "values", "adv", "update_critic", "update_actor") use all tokens
          (prompt + response)
    """
    response_info = _compute_response_info(batch)
    num_prompt_tokens = torch.sum(response_info["prompt_length"]).item()
    num_response_tokens = torch.sum(response_info["response_length"]).item()
    num_overall_tokens = num_prompt_tokens + num_response_tokens

    num_tokens_of_section = {
        "gen": num_response_tokens,
        **{name: num_overall_tokens for name in ["ref", "values", "adv", "update_critic", "update_actor"]},
    }

    return {
        **{f"timing_s/{name}": value for name, value in timing_raw.items()},
        **{f"timing_per_token_ms/{name}": timing_raw[name] * 1000 / num_tokens_of_section[name] for name in set(num_tokens_of_section.keys()) & set(timing_raw.keys())},
    }


def compute_throughout_metrics(batch: DataProto, timing_raw: Dict[str, float], n_gpus: int) -> Dict[str, Any]:
    """
    Computes throughput metrics for PPO training.
    
    This function calculates performance metrics related to token processing speed,
    including the total number of tokens processed, time per step, and throughput
    (tokens per second per GPU).
    
    Args:
        batch: A DataProto object containing batch data with meta information about token counts.
        timing_raw: A dictionary mapping stage names to their execution times in seconds.
                   Must contain a "step" key with the total step time.
        n_gpus: Number of GPUs used for training.
        
    Returns:
        A dictionary containing:
            - perf/total_num_tokens: Total number of tokens processed in the batch
            - perf/time_per_step: Time taken for the step in seconds
            - perf/throughput: Tokens processed per second per GPU
            
    Note:
        The throughput is calculated as total_tokens / (time * n_gpus) to normalize
        across different GPU counts.
    """
    total_num_tokens = sum(batch.meta_info["global_token_num"])
    time = timing_raw["step"]
    # estimated_flops, promised_flops = flops_function.estimate_flops(num_tokens, time)
    # f'Actual TFLOPs/s/GPU​': estimated_flops/(n_gpus),
    # f'Theoretical TFLOPs/s/GPU​': promised_flops,
    return {
        "perf/total_num_tokens": total_num_tokens,
        "perf/time_per_step": time,
        "perf/throughput": total_num_tokens / (time * n_gpus),
    }


def bootstrap_metric(
    data: list[Any],
    subset_size: int,
    reduce_fns: list[Callable[[np.ndarray], float]],
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> list[tuple[float, float]]:
    """
    Performs bootstrap resampling to estimate statistics of metrics.

    This function uses bootstrap resampling to estimate the mean and standard deviation
    of metrics computed by the provided reduction functions on random subsets of the data.

    Args:
        data: List of data points to bootstrap from.
        subset_size: Size of each bootstrap sample.
        reduce_fns: List of functions that compute a metric from a subset of data.
        n_bootstrap: Number of bootstrap iterations. Defaults to 1000.
        seed: Random seed for reproducibility. Defaults to 42.

    Returns:
        A list of tuples, where each tuple contains (mean, std) for a metric
        corresponding to each reduction function in reduce_fns.

    Example:
        >>> data = [1, 2, 3, 4, 5]
        >>> reduce_fns = [np.mean, np.max]
        >>> bootstrap_metric(data, 3, reduce_fns)
        [(3.0, 0.5), (4.5, 0.3)]  # Example values
    """
    np.random.seed(seed)

    bootstrap_metric_lsts = [[] for _ in range(len(reduce_fns))]
    for _ in range(n_bootstrap):
        bootstrap_idxs = np.random.choice(len(data), size=subset_size, replace=True)
        bootstrap_data = [data[i] for i in bootstrap_idxs]
        for i, reduce_fn in enumerate(reduce_fns):
            bootstrap_metric_lsts[i].append(reduce_fn(bootstrap_data))
    return [(np.mean(lst), np.std(lst)) for lst in bootstrap_metric_lsts]


def calc_maj_val(data: list[dict[str, Any]], vote_key: str, val_key: str) -> float:
    """
    Calculate a value based on majority voting.

    This function identifies the most common value for a specified vote key
    in the data, then returns the corresponding value for that majority vote.

    Args:
        data: List of dictionaries, where each dictionary contains both vote_key and val_key.
        vote_key: The key in each dictionary used for voting/counting.
        val_key: The key in each dictionary whose value will be returned for the majority vote.

    Returns:
        The value associated with the most common vote.

    Example:
        >>> data = [
        ...     {"pred": "A", "val": 0.9},
        ...     {"pred": "B", "val": 0.8},
        ...     {"pred": "A", "val": 0.7}
        ... ]
        >>> calc_maj_val(data, vote_key="pred", val_key="val")
        0.9  # Returns the first "val" for the majority vote "A"
    """
    vote2vals = defaultdict(list)
    for d in data:
        vote2vals[d[vote_key]].append(d[val_key])

    vote2cnt = {k: len(v) for k, v in vote2vals.items()}
    maj_vote = max(vote2cnt, key=vote2cnt.get)

    maj_val = vote2vals[maj_vote][0]

    return maj_val


def process_validation_metrics(data_sources: list[str], sample_inputs: list[str], infos_dict: dict[str, list[Any]], seed: int = 42) -> dict[str, dict[str, dict[str, float]]]:
    """
    Process validation metrics into a structured format with statistical analysis.
    
    This function organizes validation metrics by data source and prompt, then computes
    various statistical measures including means, standard deviations, best/worst values,
    and majority voting results. It also performs bootstrap sampling to estimate statistics
    for different sample sizes.
    
    Args:
        data_sources: List of data source identifiers for each sample.
        sample_inputs: List of input prompts corresponding to each sample.
        infos_dict: Dictionary mapping variable names to lists of values for each sample.
        seed: Random seed for bootstrap sampling. Defaults to 42.

    Returns:
        A nested dictionary with the structure:
        {
            data_source: {
                variable_name: {
                    metric_name: value
                }
            }
        }
        
        Where metric_name includes:
        - "mean@N": Mean value across N samples
        - "std@N": Standard deviation across N samples
        - "best@N/mean": Mean of the best values in bootstrap samples of size N
        - "best@N/std": Standard deviation of the best values in bootstrap samples
        - "worst@N/mean": Mean of the worst values in bootstrap samples
        - "worst@N/std": Standard deviation of the worst values in bootstrap samples
        - "maj@N/mean": Mean of majority voting results in bootstrap samples (if "pred" exists)
        - "maj@N/std": Standard deviation of majority voting results (if "pred" exists)
        
    Example:
        >>> data_sources = ["source1", "source1", "source2"]
        >>> sample_inputs = ["prompt1", "prompt1", "prompt2"]
        >>> infos_dict = {"score": [0.8, 0.9, 0.7], "pred": ["A", "A", "B"]}
        >>> result = process_validation_metrics(data_sources, sample_inputs, infos_dict)
        >>> # result will contain statistics for each data source and variable
    """
    # Group metrics by data source, prompt and variable
    data_src2prompt2var2vals = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for sample_idx, data_source in enumerate(data_sources):
        prompt = sample_inputs[sample_idx]
        var2vals = data_src2prompt2var2vals[data_source][prompt]
        for var_name, var_vals in infos_dict.items():
            var2vals[var_name].append(var_vals[sample_idx])

    # Calculate metrics for each group
    data_src2prompt2var2metric = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    for data_source, prompt2var2vals in data_src2prompt2var2vals.items():
        for prompt, var2vals in prompt2var2vals.items():
            for var_name, var_vals in var2vals.items():
                if isinstance(var_vals[0], str):
                    continue

                metric = {}
                n_resps = len(var_vals)
                metric[f"mean@{n_resps}"] = np.mean(var_vals)

                if n_resps > 1:
                    metric[f"std@{n_resps}"] = np.std(var_vals)

                    ns = []
                    n = 2
                    while n < n_resps:
                        ns.append(n)
                        n *= 2
                    ns.append(n_resps)

                    for n in ns:
                        [(bon_mean, bon_std), (won_mean, won_std)] = bootstrap_metric(data=var_vals, subset_size=n, reduce_fns=[np.max, np.min], seed=seed)
                        metric[f"best@{n}/mean"], metric[f"best@{n}/std"] = bon_mean, bon_std
                        metric[f"worst@{n}/mean"], metric[f"worst@{n}/std"] = won_mean, won_std
                        if var2vals.get("pred", None) is not None:
                            vote_data = [{"val": val, "pred": pred} for val, pred in zip(var_vals, var2vals["pred"])]
                            [(maj_n_mean, maj_n_std)] = bootstrap_metric(
                                data=vote_data,
                                subset_size=n,
                                reduce_fns=[partial(calc_maj_val, vote_key="pred", val_key="val")],
                                seed=seed,
                            )
                            metric[f"maj@{n}/mean"], metric[f"maj@{n}/std"] = maj_n_mean, maj_n_std

                data_src2prompt2var2metric[data_source][prompt][var_name] = metric

    # Aggregate metrics across prompts
    data_src2var2metric2prompt_vals = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for data_source, prompt2var2metric in data_src2prompt2var2metric.items():
        for prompt, var2metric in prompt2var2metric.items():
            for var_name, metric in var2metric.items():
                for metric_name, metric_val in metric.items():
                    data_src2var2metric2prompt_vals[data_source][var_name][metric_name].append(metric_val)

    data_src2var2metric2val = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
    for data_source, var2metric2prompt_vals in data_src2var2metric2prompt_vals.items():
        for var_name, metric2prompt_vals in var2metric2prompt_vals.items():
            for metric_name, prompt_vals in metric2prompt_vals.items():
                data_src2var2metric2val[data_source][var_name][metric_name] = np.mean(prompt_vals)

    return data_src2var2metric2val
