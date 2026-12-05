"""Tests verifying submission.json, prompts.jsonl schema, and required artifact paths."""

from __future__ import annotations

import json
from pathlib import Path


def test_submission_manifest_and_referenced_paths_exist():
    sub = json.loads(Path("submission.json").read_text(encoding="utf-8"))
    required_keys = {
        "challenge_path",
        "roll_no",
        "repo_url",
        "plan_path",
        "compose_path",
        "test_command",
        "train_command",
        "evidence_path",
        "prompt_log_path",
        "model_manifest_path",
        "ci_workflow_path",
    }
    assert required_keys <= set(sub.keys())
    assert sub["roll_no"] == "22I-1298"

    for key in (
        "challenge_path",
        "plan_path",
        "compose_path",
        "evidence_path",
        "prompt_log_path",
        "model_manifest_path",
        "ci_workflow_path",
    ):
        assert Path(sub[key]).exists(), f"Missing path for {key}: {sub[key]}"


def test_prompts_jsonl_matches_required_schema():
    required_fields = {
        "id",
        "timestamp_utc",
        "tool",
        "task",
        "prompt",
        "response",
        "parent_id",
        "decision",
        "verification",
        "evidence_ref",
    }
    lines = Path("prompts.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) >= 6
    for idx, line in enumerate(lines, start=1):
        obj = json.loads(line)
        assert required_fields <= set(obj.keys()), f"Line {idx} missing required keys"
