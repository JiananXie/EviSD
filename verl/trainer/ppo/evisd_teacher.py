"""Action-aligned privileged contexts and action masks for EviSD."""

import random
import re
from typing import Any

import numpy as np
import torch

from verl import DataProto
from verl.utils.model import compute_position_id_with_mask


def _to_text_list(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, np.ndarray):
        return [str(v) for v in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value]
    return [str(value)]


def _extract_answer_aliases(batch: DataProto, index: int) -> str:
    """Extract the golden-answer privilege for an answer action."""
    env_kwargs = batch.non_tensor_batch.get("env_kwargs", None)
    if env_kwargs is not None:
        ground_truth = env_kwargs[index].get("ground_truth", {}) if isinstance(env_kwargs[index], dict) else {}
        target = ground_truth.get("target", ground_truth) if isinstance(ground_truth, dict) else ground_truth
        aliases = _to_text_list(target)
        if aliases:
            return "\n".join(f"- {alias}" for alias in aliases)

    reward_model = batch.non_tensor_batch.get("reward_model", None)
    if reward_model is not None and isinstance(reward_model[index], dict):
        ground_truth = reward_model[index].get("ground_truth", {})
        target = ground_truth.get("target", ground_truth) if isinstance(ground_truth, dict) else ground_truth
        aliases = _to_text_list(target)
        if aliases:
            return "\n".join(f"- {alias}" for alias in aliases)

    return "- None provided"


def _truncate_text(text: str, max_chars: int) -> str:
    text = " ".join(str(text).split())
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rsplit(" ", 1)[0].rstrip() + "..."


def _extract_supporting_evidence(
    batch: DataProto,
    index: int,
    max_docs: int = 2,
    max_sentences_per_doc: int = 2,
    max_chars_per_doc: int = 400,
    max_total_chars: int = 1000,
) -> str:
    """Extract up to two gold documents and two supporting sentences per document."""
    metadata = batch.non_tensor_batch.get("metadata", None)
    if metadata is None or not isinstance(metadata[index], dict):
        return "None provided"

    meta = metadata[index]
    supporting_facts = meta.get("supporting_facts")
    context = meta.get("context")
    if supporting_facts is None or context is None:
        return "None provided"

    sf_titles = _to_text_list(supporting_facts.get("title") if isinstance(supporting_facts, dict) else None)
    sf_sent_ids = supporting_facts.get("sent_id") if isinstance(supporting_facts, dict) else None
    if isinstance(sf_sent_ids, np.ndarray):
        sf_sent_ids = sf_sent_ids.tolist()
    elif sf_sent_ids is None:
        sf_sent_ids = []

    ctx_titles = _to_text_list(context.get("title") if isinstance(context, dict) else None)
    ctx_sentences = context.get("sentences") if isinstance(context, dict) else None
    title_to_sent_ids = {}
    for title, sent_id in zip(sf_titles, sf_sent_ids):
        if title not in title_to_sent_ids:
            if len(title_to_sent_ids) >= max_docs:
                continue
            title_to_sent_ids[title] = []
        if len(title_to_sent_ids[title]) < max_sentences_per_doc:
            title_to_sent_ids[title].append(sent_id)

    evidence = []
    total_chars = 0
    for title, sent_ids in title_to_sent_ids.items():
        try:
            ctx_idx = ctx_titles.index(title)
            sentences = ctx_sentences[ctx_idx]
            if isinstance(sentences, np.ndarray):
                sentences = sentences.tolist()
            doc_sentences = []
            for sent_id in sent_ids:
                doc_sentences.append(str(sentences[int(sent_id)]).strip())
            doc_text = _truncate_text(" ".join(doc_sentences), max_chars_per_doc)
            item = f"- {title}: {doc_text}"
        except Exception:
            item = f"- {title}"

        remaining = max_total_chars - total_chars
        if remaining <= 0:
            break
        item = _truncate_text(item, remaining)
        evidence.append(item)
        total_chars += len(item)

    return "\n".join(evidence) if evidence else "None provided"


def _get_context_paragraphs(metadata_item: Any) -> tuple[list[str], list[list[str]]]:
    """Read aligned paragraph titles and sentence lists from HotpotQA metadata."""
    if not isinstance(metadata_item, dict):
        return [], []
    context = metadata_item.get("context")
    if not isinstance(context, dict):
        return [], []
    ctx_titles = _to_text_list(context.get("title") if isinstance(context, dict) else None)
    raw = context.get("sentences")
    if isinstance(raw, np.ndarray):
        raw = raw.tolist()
    if not isinstance(raw, list):
        return ctx_titles, [[] for _ in ctx_titles]
    ctx_sentences = []
    for s in raw:
        if isinstance(s, np.ndarray):
            s = s.tolist()
        ctx_sentences.append(list(s) if isinstance(s, list) else [s])
    # Keep paragraph titles and sentence lists aligned.
    while len(ctx_sentences) < len(ctx_titles):
        ctx_sentences.append([])
    return ctx_titles, ctx_sentences


def _first_n_sentences_from_list(sentences: list, n: int = 2,
                                 max_chars: int = 400) -> str:
    """Join the first n sentences under the shared evidence budget."""
    sents = []
    for s in sentences[:n]:
        if s is None:
            continue
        s = str(s).strip()
        if s:
            sents.append(s)
    text = " ".join(sents)
    return _truncate_text(text, max_chars) if text else ""


def _build_distractor_evidence(
    metadata_item: Any,
    max_docs: int = 2,
    max_sentences_per_doc: int = 2,
    max_chars_per_doc: int = 400,
    max_total_chars: int = 1000,
    rng=None,
) -> str:
    """Sample non-supporting paragraphs for the distractor-only ablation."""
    if rng is None:
        rng = random.Random()
    ctx_titles, ctx_sentences = _get_context_paragraphs(metadata_item)
    if not ctx_titles:
        return "None provided"
    sf_titles = []
    sf = metadata_item.get("supporting_facts")
    if isinstance(sf, dict):
        sf_titles = _to_text_list(sf.get("title"))
    gold_set = set(sf_titles)
    non_gold_idx = [i for i, t in enumerate(ctx_titles) if t not in gold_set]
    if not non_gold_idx:
        return "None provided"
    # Sample distractors without replacement.
    k = min(max_docs, len(non_gold_idx))
    picked = rng.sample(non_gold_idx, k)
    evidence = []
    total_chars = 0
    for idx in picked:
        body = _first_n_sentences_from_list(ctx_sentences[idx],
                                             max_sentences_per_doc,
                                             max_chars_per_doc)
        if not body:
            continue
        remaining = max_total_chars - total_chars
        if remaining <= 0:
            break
        item = _truncate_text(f"- {ctx_titles[idx]}: {body}", remaining)
        evidence.append(item)
        total_chars += len(item)
    return "\n".join(evidence) if evidence else "None provided"


def _build_1g1d_evidence(
    batch: DataProto,
    index: int,
    max_sentences_per_doc: int = 2,
    max_chars_per_doc: int = 400,
    max_total_chars: int = 1000,
    rng=None,
) -> str:
    """Build the one-gold-plus-one-distractor evidence ablation."""
    if rng is None:
        rng = random.Random()
    metadata = batch.non_tensor_batch.get("metadata", None)
    if metadata is None or not isinstance(metadata[index], dict):
        return "None provided"
    meta = metadata[index]
    ctx_titles, ctx_sentences = _get_context_paragraphs(meta)
    if not ctx_titles:
        return "None provided"
    sf = meta.get("supporting_facts")
    if not isinstance(sf, dict):
        return "None provided"
    sf_titles = _to_text_list(sf.get("title"))
    raw_ids = sf.get("sent_id")
    if isinstance(raw_ids, np.ndarray):
        raw_ids = raw_ids.tolist()
    sf_sent_ids = raw_ids if isinstance(raw_ids, list) else []

    evidence = []
    total_chars = 0
    # Use annotated sentences from the first gold document.
    gold_title = sf_titles[0] if sf_titles else None
    gold_sent_ids = [sid for t, sid in zip(sf_titles, sf_sent_ids) if t == gold_title]
    if gold_title and gold_title in ctx_titles:
        gi = ctx_titles.index(gold_title)
        sent_ids_for_title = gold_sent_ids[:max_sentences_per_doc]
        body = " ".join(str(ctx_sentences[gi][int(sid)]).strip()
                      for sid in sent_ids_for_title
                      if sid is not None and int(sid) < len(ctx_sentences[gi]))
        body = _truncate_text(body, max_chars_per_doc) if body else ""
        if body:
            item = _truncate_text(f"- {gold_title}: {body}", max_total_chars - total_chars)
            evidence.append(item); total_chars += len(item)

    # Add one randomly sampled non-gold document.
    gold_set = set(sf_titles)
    non_gold_idx = [i for i, t in enumerate(ctx_titles) if t not in gold_set]
    if non_gold_idx:
        di = rng.choice(non_gold_idx)
        body = _first_n_sentences_from_list(ctx_sentences[di], max_sentences_per_doc, max_chars_per_doc)
        if body:
            remaining = max_total_chars - total_chars
            if remaining > 0:
                item = _truncate_text(f"- {ctx_titles[di]}: {body}", remaining)
                evidence.append(item); total_chars += len(item)
    return "\n".join(evidence) if evidence else "None provided"


def _build_e5_evidence(
    question: str | None,
    e5_evidence_map: dict | None,
) -> str:
    """Read the top-2 E5 passages from the offline question-keyed cache."""
    if not e5_evidence_map or not question:
        return None
    rec = e5_evidence_map.get(question)
    if not rec:
        return None
    ev1 = (rec.get("p1_evidence") or "").strip()
    ev2 = (rec.get("p2_evidence") or "").strip()
    t1 = (rec.get("p1_title") or "").strip()
    t2 = (rec.get("p2_title") or "").strip()
    out = []
    if ev1:
        out.append(f"- {t1}: {ev1}" if t1 else f"- {ev1}")
    if ev2:
        out.append(f"- {t2}: {ev2}" if t2 else f"- {ev2}")
    return "\n".join(out) if out else None


def _get_question(batch: DataProto, index: int) -> str | None:
    """Read the question from extra_info, falling back to env_kwargs."""
    for col in ("extra_info", "env_kwargs"):
        val = batch.non_tensor_batch.get(col, None)
        if val is None:
            continue
        row = val[index]
        if isinstance(row, str):
            try:
                import json as _json
                row = _json.loads(row)
            except Exception:
                continue
        if isinstance(row, dict):
            q = row.get("question")
            if q:
                return str(q).strip()
    return None


def _extract_action_type(response_text: str) -> str:
    """Parse the generated action as search, answer, or other."""
    if "<search>" in response_text and "</search>" in response_text:
        return "search"
    if "<answer>" in response_text and "</answer>" in response_text:
        return "answer"
    return "other"


def _trim_span_whitespace(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _find_action_spans(response_text: str, include_search: bool = True, include_answer: bool = True) -> list[tuple[int, int]]:
    """Locate content spans inside generated search and answer actions."""
    spans = []
    flags = re.IGNORECASE | re.DOTALL
    if include_search:
        for match in re.finditer(r"<search>(.*?)</search>", response_text, flags):
            span = _trim_span_whitespace(response_text, match.start(1), match.end(1))
            if span[0] < span[1]:
                spans.append(span)
    if include_answer:
        for match in re.finditer(r"<answer>(.*?)</answer>", response_text, flags):
            span = _trim_span_whitespace(response_text, match.start(1), match.end(1))
            if span[0] < span[1]:
                spans.append(span)
    return sorted(spans)


def _span_mask_from_token_offsets(
    offsets: list[tuple[int, int]],
    spans: list[tuple[int, int]],
    max_len: int,
) -> torch.Tensor:
    mask = torch.zeros(max_len, dtype=torch.float32)
    for token_idx, (start, end) in enumerate(offsets[:max_len]):
        if end <= start:
            continue
        for span_start, span_end in spans:
            if start < span_end and end > span_start:
                mask[token_idx] = 1.0
                break
    return mask


def _span_mask_by_retokenize(
    tokenizer,
    response_text: str,
    spans: list[tuple[int, int]],
    max_len: int,
) -> torch.Tensor:
    mask = torch.zeros(max_len, dtype=torch.float32)
    for span_start, span_end in spans:
        prefix_len = len(tokenizer.encode(response_text[:span_start], add_special_tokens=False))
        span_len = len(tokenizer.encode(response_text[span_start:span_end], add_special_tokens=False))
        if prefix_len >= max_len:
            continue
        end = min(prefix_len + span_len, max_len)
        mask[prefix_len:end] = 1.0
    return mask


def build_evisd_action_mask(
    batch: DataProto,
    tokenizer,
    response_mask: torch.Tensor,
    include_search: bool = True,
    include_answer: bool = True,
) -> torch.Tensor:
    """Build the paper's action mask over search/answer content tokens only."""
    responses = batch.batch["responses"]
    bs, response_length = responses.shape
    masks = []

    for i in range(bs):
        valid_len = int(response_mask[i].sum().item())
        response_ids = responses[i, :valid_len].detach().cpu().tolist()
        response_text = tokenizer.decode(response_ids, skip_special_tokens=True)
        spans = _find_action_spans(
            response_text,
            include_search=include_search,
            include_answer=include_answer,
        )
        if not spans:
            masks.append(torch.zeros(response_length, dtype=torch.float32))
            continue

        try:
            encoded = tokenizer(
                response_text,
                add_special_tokens=False,
                return_offsets_mapping=True,
            )
            offsets = encoded["offset_mapping"]
            mask = _span_mask_from_token_offsets(offsets, spans, response_length)
        except Exception:
            mask = _span_mask_by_retokenize(tokenizer, response_text, spans, response_length)

        mask = mask * response_mask[i].detach().cpu().float()
        masks.append(mask)

    return torch.stack(masks).to(device=response_mask.device, dtype=response_mask.dtype)


_EVISD_PRINTED_KEYS: set = set()


def _maybe_log_teacher_prompt(key: str, action_type: str, data_source: str,
                              privileged_prefix: str, prompt_text: str,
                              response_text: str) -> None:
    """Print one teacher prompt example per (action_type, data_source) combo."""
    if key in _EVISD_PRINTED_KEYS:
        return
    _EVISD_PRINTED_KEYS.add(key)
    print(
        f"[evisd][teacher_prompt_example] action={action_type} "
        f"data_source={data_source}\n"
        f"--- privileged_prefix ---\n{privileged_prefix}"
        f"--- (head of) student prompt_text ---\n{prompt_text[:400]}\n"
        f"--- response_text ---\n{response_text[:400]}\n"
        f"--- end example ---"
    )


def build_evisd_teacher_batch(
    batch: DataProto,
    tokenizer,
    max_prompt_length: int,
    truncation: str = "error",
    teacher_context: str = "evisd",
    model_vocab_size: int = None,
    teacher_info_out: list | None = None,
    e5_evidence_map: dict | None = None,
):
    """
    Build action-aligned privileged contexts for teacher re-scoring.

    Evidence conditions search actions, golden answers condition answer actions,
    and the sampled response remains unchanged.

    Args:
        batch: The original student batch with prompts and responses.
        tokenizer: The tokenizer.
        max_prompt_length: Maximum prompt length.
        truncation: Truncation mode.

    Returns:
        teacher_batch: A DataProto with modified input_ids/attention_mask/position_ids
            but the same responses, suitable for computing teacher log probs.

    `teacher_context` selects the default action-aligned method or an evidence
    ablation; noisy variants change only the search-action evidence source.
    """
    bs = batch.batch["input_ids"].size(0)
    response_length = batch.batch["responses"].size(1)

    teacher_input_ids_list = []
    teacher_attention_mask_list = []
    teacher_position_ids_list = []

    for i in range(bs):
        # Recover the original student context.
        original_input_ids = batch.batch["input_ids"][i]
        original_attention_mask = batch.batch["attention_mask"][i]
        prompt_length = original_input_ids.size(0) - response_length

        prompt_ids = original_input_ids[:prompt_length]
        prompt_mask = original_attention_mask[:prompt_length]

        # Find the first non-padding token in prompt
        valid_start = prompt_mask.nonzero(as_tuple=True)[0]
        if len(valid_start) > 0:
            valid_start = valid_start[0].item()
        else:
            valid_start = 0

        valid_prompt_ids = prompt_ids[valid_start:]
        prompt_text = tokenizer.decode(valid_prompt_ids, skip_special_tokens=False)

        if teacher_context == "answer_only":
            answer_aliases = _extract_answer_aliases(batch, i)
            privileged_prefix = (
                f"[Privileged Hint]\nGolden Answers:\n{answer_aliases}\n\n"
            )
        elif teacher_context in (
            "evisd",
            "evisd_noisy_2d",
            "evisd_noisy_1g1d",
            "evisd_noisy_e5",
        ):
            # Route evidence to search actions and golden answers to answer actions.
            response_ids_for_decode = batch.batch["responses"][i]
            response_text = tokenizer.decode(response_ids_for_decode, skip_special_tokens=True)
            action_type = _extract_action_type(response_text)

            answer_aliases = _extract_answer_aliases(batch, i)

            # Select the evidence source for the requested ablation.
            if teacher_context == "evisd":
                supporting_evidence = _extract_supporting_evidence(batch, i)
            elif teacher_context == "evisd_noisy_2d":
                metadata_item = batch.non_tensor_batch.get("metadata", [None])[i] \
                    if "metadata" in batch.non_tensor_batch else None
                supporting_evidence = _build_distractor_evidence(metadata_item)
            elif teacher_context == "evisd_noisy_1g1d":
                supporting_evidence = _build_1g1d_evidence(batch, i)
            else:  # evisd_noisy_e5
                q = _get_question(batch, i)
                supporting_evidence = _build_e5_evidence(q, e5_evidence_map)

            has_evidence = bool(supporting_evidence) and supporting_evidence != "None provided"

            if action_type == "search" and has_evidence:
                # Evidence-conditioned teacher view for a search action.
                privileged_prefix = (
                    f"[Privileged Hint]\nGolden Evidence:\n{supporting_evidence}\n\n"
                )
            elif action_type == "answer":
                # Golden-answer-conditioned teacher view for an answer action.
                privileged_prefix = (
                    f"[Privileged Hint]\nGolden Answers:\n{answer_aliases}\n\n"
                )
            else:
                # No privilege: teacher and student contexts are identical.
                privileged_prefix = ""

            data_source = batch.non_tensor_batch.get("data_source", None)
            ds_name = (
                data_source[i] if (data_source is not None and isinstance(data_source[i], str))
                else (str(data_source[i]) if data_source is not None else "unknown")
            )
            _maybe_log_teacher_prompt(
                key=f"{action_type}|{ds_name}|{'ev' if has_evidence else 'noev'}|{teacher_context}",
                action_type=action_type,
                data_source=ds_name,
                privileged_prefix=privileged_prefix,
                prompt_text=prompt_text,
                response_text=response_text,
            )
        elif teacher_context == "evisd_mixed":
            # Ablation: use the same mixed evidence-and-answer context for every action.
            response_ids_for_decode = batch.batch["responses"][i]
            response_text = tokenizer.decode(response_ids_for_decode, skip_special_tokens=True)
            action_type = _extract_action_type(response_text)

            answer_aliases = _extract_answer_aliases(batch, i)
            supporting_evidence = _extract_supporting_evidence(batch, i)
            has_evidence = bool(supporting_evidence) and supporting_evidence != "None provided"
            if not has_evidence:
                # Preserve the mixed-prefix structure when evidence is unavailable.
                supporting_evidence = "NONE INFO PROVIDED"

            privileged_prefix = (
                f"[Privileged Hint]\nGolden Evidence:\n{supporting_evidence}\n\n"
                f"Golden Answers:\n{answer_aliases}\n\n"
            )

            data_source = batch.non_tensor_batch.get("data_source", None)
            ds_name = (
                data_source[i] if (data_source is not None and isinstance(data_source[i], str))
                else (str(data_source[i]) if data_source is not None else "unknown")
            )
            _maybe_log_teacher_prompt(
                key=f"{action_type}|{ds_name}|{'ev' if has_evidence else 'noev'}|mixed",
                action_type=action_type,
                data_source=ds_name,
                privileged_prefix=privileged_prefix,
                prompt_text=prompt_text,
                response_text=response_text,
            )
        else:
            raise ValueError(f"Unsupported EviSD teacher_context: {teacher_context}")

        if teacher_info_out is not None:
            if teacher_context in (
                "evisd", "evisd_mixed",
                "evisd_noisy_2d", "evisd_noisy_1g1d", "evisd_noisy_e5",
            ):
                teacher_info_out.append({
                    "action_type": action_type,
                    "privileged_prefix": privileged_prefix,
                })
            elif teacher_context == "answer_only":
                teacher_info_out.append({
                    "action_type": "answer_only",
                    "privileged_prefix": privileged_prefix,
                })

        # Privileged teacher context: action-specific prefix followed by student context.
        teacher_prompt_text = privileged_prefix + prompt_text

        # Tokenize the teacher prompt
        teacher_prompt_ids = tokenizer.encode(teacher_prompt_text, add_special_tokens=False)

        # Truncate if needed (left truncation to keep the end of prompt)
        if len(teacher_prompt_ids) > max_prompt_length:
            teacher_prompt_ids = teacher_prompt_ids[-max_prompt_length:]

        teacher_prompt_ids = torch.tensor(teacher_prompt_ids, dtype=torch.long)
        actual_prompt_len = len(teacher_prompt_ids)

        # Pad to max_prompt_length (left padding)
        pad_length = max_prompt_length - actual_prompt_len
        if pad_length > 0:
            pad_ids = torch.full((pad_length,), tokenizer.pad_token_id, dtype=torch.long)
            teacher_prompt_ids = torch.cat([pad_ids, teacher_prompt_ids])
            t_prompt_mask = torch.cat([
                torch.zeros(pad_length, dtype=torch.long),
                torch.ones(actual_prompt_len, dtype=torch.long),
            ])
        else:
            t_prompt_mask = torch.ones(actual_prompt_len, dtype=torch.long)

        # Re-score the unchanged student response under the privileged context.
        response_ids = batch.batch["responses"][i]
        response_mask = original_attention_mask[-response_length:]

        teacher_full_ids = torch.cat([teacher_prompt_ids, response_ids])
        teacher_full_mask = torch.cat([t_prompt_mask, response_mask])
        teacher_position_ids = compute_position_id_with_mask(teacher_full_mask.unsqueeze(0))[0]

        teacher_input_ids_list.append(teacher_full_ids)
        teacher_attention_mask_list.append(teacher_full_mask)
        teacher_position_ids_list.append(teacher_position_ids)

    teacher_input_ids = torch.stack(teacher_input_ids_list)
    teacher_attention_mask = torch.stack(teacher_attention_mask_list)
    teacher_position_ids = torch.stack(teacher_position_ids_list)

    vocab_size = model_vocab_size if model_vocab_size is not None else len(tokenizer)
    expected_seq_len = max_prompt_length + response_length
    assert teacher_input_ids.shape == (bs, expected_seq_len), (
        f"teacher_input_ids shape {tuple(teacher_input_ids.shape)} != ({bs}, {expected_seq_len})"
    )
    assert teacher_attention_mask.shape == teacher_input_ids.shape, (
        f"teacher_attention_mask shape {tuple(teacher_attention_mask.shape)} != "
        f"{tuple(teacher_input_ids.shape)}"
    )
    assert teacher_position_ids.shape == teacher_input_ids.shape, (
        f"teacher_position_ids shape {tuple(teacher_position_ids.shape)} != "
        f"{tuple(teacher_input_ids.shape)}"
    )
    row_valid_counts = teacher_attention_mask.sum(dim=-1)
    bad_empty = (row_valid_counts == 0).nonzero(as_tuple=True)[0].tolist()
    assert not bad_empty, (
        f"teacher batch has rows with all-zero attention_mask at indices {bad_empty[:8]} "
        f"(total {len(bad_empty)}); will produce empty packed sequence and crash varlen flash"
    )
    if vocab_size is not None:
        max_id = teacher_input_ids.max().item()
        min_id = teacher_input_ids.min().item()
        # Use the model's embedding vocab_size (e.g. Qwen2.5-7B: 152064),
        # which is len(tokenizer) (151665) padded up to a multiple of 128 for
        # GPU efficiency. The model can legitimately sample any id in
        # [0, config.vocab_size), including reserved ids without string
        # mappings — these are valid model inputs even though the tokenizer
        # cannot decode them.
        assert 0 <= min_id and max_id < vocab_size, (
            f"teacher_input_ids out of vocab range: min={min_id}, max={max_id}, "
            f"vocab_size={vocab_size}"
        )
    max_pos = teacher_position_ids.max().item()
    assert max_pos < expected_seq_len, (
        f"teacher_position_ids max={max_pos} >= seq_len={expected_seq_len}"
    )

    teacher_batch = DataProto.from_dict(
        tensors={
            "input_ids": teacher_input_ids,
            "attention_mask": teacher_attention_mask,
            "position_ids": teacher_position_ids,
            "responses": batch.batch["responses"],
        },
    )

    return teacher_batch


def load_e5_evidence_map(e5_path: str | None) -> dict:
    """Load the offline E5 evidence cache into a question-keyed mapping."""
    import pandas as pd

    if not e5_path:
        print(
            "[evisd][e5] teacher_context=evisd_noisy_e5 but no "
            "e5_evidence_path is configured; all cache lookups will miss."
        )
        return {}
    try:
        dataframe = pd.read_parquet(e5_path)
    except Exception as error:
        print(
            f"[evisd][e5] failed to read {e5_path}: "
            f"{type(error).__name__}: {error}; all cache lookups will miss."
        )
        return {}

    evidence_map = {
        row["question"]: row
        for row in dataframe.to_dict("records")
    }
    print(f"[evisd][e5] loaded {len(evidence_map)} cached evidences from {e5_path}")
    return evidence_map
