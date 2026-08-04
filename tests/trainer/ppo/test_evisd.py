from types import SimpleNamespace

import numpy as np
import pytest
import torch

from verl.trainer.ppo.evisd_teacher import (
    _build_e5_evidence,
    _extract_action_type,
    _extract_supporting_evidence,
    _find_action_spans,
)
from verl.trainer.ppo.evisd_utils import apply_evisd_advantage_modulation


def test_evisd_advantage_modulation_matches_formula():
    advantages = torch.tensor([[2.0, -2.0, 1.0]])
    student_log_probs = torch.zeros_like(advantages)
    teacher_log_probs = torch.tensor([[1.0, 1.0, -1.0]])
    response_mask = torch.tensor([[1.0, 1.0, 0.0]])
    action_mask = torch.tensor([[1.0, 0.0, 1.0]])

    result, metrics, intermediates = apply_evisd_advantage_modulation(
        advantages=advantages,
        student_log_probs=student_log_probs,
        teacher_log_probs=teacher_log_probs,
        response_mask=response_mask,
        modulation_mask=action_mask,
        beta=1.0,
        evisd_lambda=0.5,
        return_intermediates=True,
    )

    expected = torch.tensor(
        [[2.0 + torch.tanh(torch.tensor(1.0)).item(), -2.0, 0.0]]
    )
    assert torch.allclose(result, expected)
    assert metrics["evisd/lambda"] == 0.5
    assert metrics["evisd/beta"] == 1.0
    assert set(intermediates) == {
        "delta",
        "evisd_score",
        "evisd_bonus",
        "advantages_before",
    }


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("<search>query</search>", "search"),
        ("<answer>result</answer>", "answer"),
        ("plain text", "other"),
    ],
)
def test_extract_action_type(response, expected):
    assert _extract_action_type(response) == expected


def test_find_action_spans_respects_inclusion_flags():
    response = "<search> query </search> then <answer> result </answer>"

    both = _find_action_spans(response)
    search_only = _find_action_spans(response, include_answer=False)
    answer_only = _find_action_spans(response, include_search=False)

    assert [response[start:end] for start, end in both] == ["query", "result"]
    assert [response[start:end] for start, end in search_only] == ["query"]
    assert [response[start:end] for start, end in answer_only] == ["result"]


def test_extract_supporting_evidence_uses_annotated_sentences():
    batch = SimpleNamespace(
        non_tensor_batch={
            "metadata": np.array(
                [
                    {
                        "supporting_facts": {
                            "title": ["Gold", "Gold"],
                            "sent_id": [0, 2],
                        },
                        "context": {
                            "title": ["Gold", "Distractor"],
                            "sentences": [
                                ["first.", "unused.", "third."],
                                ["noise."],
                            ],
                        },
                    }
                ],
                dtype=object,
            )
        }
    )

    evidence = _extract_supporting_evidence(batch, 0)

    assert evidence == "- Gold: first. third."
    assert "unused" not in evidence
    assert "noise" not in evidence


def test_build_e5_evidence_handles_hits_and_misses():
    evidence_map = {
        "question": {
            "p1_title": "One",
            "p1_evidence": "first passage",
            "p2_title": "Two",
            "p2_evidence": "second passage",
        }
    }

    assert _build_e5_evidence("missing", evidence_map) is None
    assert _build_e5_evidence("question", evidence_map) == (
        "- One: first passage\n- Two: second passage"
    )
