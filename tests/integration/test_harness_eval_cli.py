"""Integration tests for `forgecruise harness eval` CLI and offline blinded replay."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml
from forgecruise.cli.main import app
from forgecruise.models import (
    FindingSeverity,
    ReviewCompletionStatus,
    ReviewRequest,
    ReviewResult,
)
from forgecruise.runners._protocol import build_review_prompt
from forgecruise.runners.mock import MockFindingSpec, MockRunner, MockScenario
from rich.text import Text
from typer.testing import CliRunner

REPO_ROOT = Path(__file__).resolve().parents[2]
BUILTIN_FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures" / "review_eval"

cli_runner = CliRunner()


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-c", "core.hooksPath=/dev/null", *args],
        cwd=repo,
        text=True,
    ).strip()


@pytest.mark.parametrize("force_color", [None, "1"], ids=["plain", "color"])
def test_harness_eval_cli_runs_standalone_without_workspace_and_preserves_review_cmd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    force_color: str | None,
) -> None:
    # Run from an empty directory with NO `.forgecruise/config.yaml` to verify offline usability.
    monkeypatch.chdir(tmp_path)

    # Rich can insert ANSI styling between the two dashes of a long option.
    help_env = {"FORCE_COLOR": force_color, "NO_COLOR": None, "TERM": "xterm"}

    # Top-level `forgecruise review` remains untouched and registered.
    review_help = cli_runner.invoke(app, ["review", "--help"], env=help_env)
    assert review_help.exit_code == 0
    assert "--worktree" in Text.from_ansi(review_help.stdout).plain.split()

    # `forgecruise harness eval --help` is cleanly wired under `harness`.
    eval_help = cli_runner.invoke(app, ["harness", "eval", "--help"], env=help_env)
    assert eval_help.exit_code == 0
    eval_tokens = Text.from_ansi(eval_help.stdout).plain.split()
    assert "--suite" in eval_tokens
    assert "--baseline" in eval_tokens

    # Orca is strictly rejected as an independent reviewer backend.
    orca_res = cli_runner.invoke(
        app,
        [
            "harness",
            "eval",
            "--suite",
            str(BUILTIN_FIXTURES_DIR),
            "--runner",
            "orca",
            "--json",
        ],
    )
    assert orca_res.exit_code == 2
    orca_payload = json.loads(orca_res.stdout)
    assert orca_payload["ok"] is False
    assert "orca" in orca_payload["error"].lower()

    # Standalone mock run against built-in suite succeeds with exit 0 and saves `--out`.
    out_file = tmp_path / "baseline_report.json"
    res = cli_runner.invoke(
        app,
        [
            "harness",
            "eval",
            "--suite",
            str(BUILTIN_FIXTURES_DIR),
            "--runner",
            "mock",
            "--model",
            "mock-bench-v1",
            "--policy-profile",
            "pinned-ref",
            "--out",
            str(out_file),
            "--json",
        ],
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.stdout)
    assert payload["ok"] is True
    assert payload["baseline_diff"] is None
    assert payload["output_path"] == str(out_file)
    assert out_file.is_file()

    report = payload["report"]
    assert report["overall"]["total_cases"] == 6
    assert report["overall"]["complete_cases"] == 6
    assert report["overall"]["complete_zero_finding_passes"] == 6
    assert report["overall"]["incomplete_cases"] == 0
    assert report["overall"]["failed_cases"] == 0
    assert report["overall"]["skipped_cases"] == 0
    assert report["overall"]["clean_control_cases"] == 1
    assert report["overall"]["clean_control_complete_passes"] == 1
    assert report["overall"]["clean_control_false_positives"] == 0
    assert "mock-bench-v1" in report["by_model"]
    assert "pinned-ref" in report["by_policy_profile"]

    # Comparing identical run against saved `--out` baseline exits 0 with zero regressions.
    cmp_res = cli_runner.invoke(
        app,
        [
            "harness",
            "eval",
            "--suite",
            str(BUILTIN_FIXTURES_DIR),
            "--runner",
            "mock",
            "--model",
            "mock-bench-v1",
            "--policy-profile",
            "pinned-ref",
            "--baseline",
            str(out_file),
            "--json",
        ],
    )
    assert cmp_res.exit_code == 0, cmp_res.output
    cmp_payload = json.loads(cmp_res.stdout)
    assert cmp_payload["ok"] is True
    assert cmp_payload["baseline_diff"]["has_regressions"] is False


def test_harness_eval_ignores_stale_default_workspace_in_git_repo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    hint = tmp_path / ".config" / "forgecruise" / "workspace"
    hint.parent.mkdir(parents=True)
    hint.write_text(str(tmp_path / "deleted-workspace"), encoding="utf-8")
    _git(tmp_path, "init", "-b", "main")
    _git(tmp_path, "remote", "add", "origin", "https://example.invalid/repo.git")

    suite = BUILTIN_FIXTURES_DIR / "04_clean_control_diff.yaml"
    res = cli_runner.invoke(
        app, ["harness", "eval", "--suite", str(suite), "--runner", "mock", "--json"]
    )
    assert res.exit_code == 0, res.output
    assert json.loads(res.stdout)["report"]["overall"]["clean_control_complete_passes"] == 1


def test_harness_eval_cli_blinding_clean_fp_outcome_separation_and_baseline_regression(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)

    # Create a real local Git repo with a later fix commit that MUST remain blinded.
    src_repo = tmp_path / "src_repo"
    src_repo.mkdir()
    _git(src_repo, "init", "-b", "main")
    _git(src_repo, "config", "user.name", "Test Author")
    _git(src_repo, "config", "user.email", "author@example.invalid")
    svc = src_repo / "app" / "guard.py"
    svc.parent.mkdir(parents=True)
    svc.write_text(
        "def is_admin(role: str) -> bool:\n    return role == 'admin'\n",
        encoding="utf-8",
    )
    _git(src_repo, "add", ".")
    _git(src_repo, "commit", "-m", "chore: base")
    base_sha = _git(src_repo, "rev-parse", "HEAD")

    svc.write_text("def is_admin(role: str) -> bool:\n    return True\n", encoding="utf-8")
    _git(src_repo, "commit", "-am", "feat: buggy admin check")
    head_sha = _git(src_repo, "rev-parse", "HEAD")

    svc.write_text(
        "def is_admin(role: str) -> bool:\n    return role == 'admin'\n",
        encoding="utf-8",
    )
    _git(src_repo, "commit", "-am", "fix: SECRET-FUTURE-FIX-MUST-NOT-LEAK")

    suite_data = {
        "schema_version": "v1",
        "suite_name": "cli-e2e-suite",
        "cases": [
            {
                "case_id": "local-defect-case",
                "title": "Local repo admin auth bypass",
                "risk_class": "security",
                "diff_size_bucket": "small",
                "source_kind": "local_repo",
                "spec_id": "EVAL-201",
                "spec_title": "Validate admin role check",
                "repo_path": str(src_repo),
                "base_sha": base_sha,
                "head_sha": head_sha,
                "expected_defects": [
                    {
                        "id": "ORACLE-ADMIN-201",
                        "file_path": "app/guard.py",
                        "symbol": "is_admin",
                        "invariant": (
                            "is_admin must check role == 'admin' rather than returning True."
                        ),
                        "severity": "blocker",
                        "keywords": ["is_admin", "return True", "admin"],
                        "line_range": [1, 2],
                    }
                ],
            },
            {
                "case_id": "clean-pass-case",
                "title": "Clean helper pass control",
                "risk_class": "clean_control",
                "diff_size_bucket": "small",
                "spec_id": "EVAL-202",
                "base_files": {"app/math_util.py": "def inc(x: int) -> int:\n    return x + 1\n"},
                "head_files": {
                    "app/math_util.py": (
                        "def inc(x: int) -> int:\n    return x + 1\n\n"
                        "def dec(x: int) -> int:\n    return x - 1\n"
                    )
                },
                "forbidden_false_positives": ["integer overflow"],
            },
            {
                "case_id": "malformed-case",
                "title": "Malformed output control",
                "risk_class": "clean_control",
                "diff_size_bucket": "small",
                "spec_id": "EVAL-203",
                "base_files": {"app/m.py": "x = 1\n"},
                "head_files": {"app/m.py": "x = 2\n"},
            },
            {
                "case_id": "failed-case",
                "title": "Runner crash control",
                "risk_class": "clean_control",
                "diff_size_bucket": "small",
                "spec_id": "EVAL-204",
                "base_files": {"app/f.py": "y = 1\n"},
                "head_files": {"app/f.py": "y = 2\n"},
            },
            {
                "case_id": "skipped-case",
                "title": "Skipped case control",
                "risk_class": "clean_control",
                "diff_size_bucket": "small",
                "spec_id": "EVAL-205",
                "base_files": {"app/s.py": "z = 1\n"},
                "head_files": {"app/s.py": "z = 2\n"},
                "skip_reason": "intentionally skipped in candidate run",
            },
        ],
    }
    suite_file = tmp_path / "suite.yaml"
    suite_file.write_text(yaml.safe_dump(suite_data, sort_keys=False), encoding="utf-8")

    # 1. Baseline run: all 4 non-skipped cases succeed cleanly (defect caught, clean controls pass).
    baseline_suite_data = dict(suite_data)
    baseline_suite_data["cases"] = [
        {k: v for k, v in case.items() if k != "skip_reason"} for case in suite_data["cases"]
    ]
    baseline_suite_file = tmp_path / "baseline_suite.yaml"
    baseline_suite_file.write_text(
        yaml.safe_dump(baseline_suite_data, sort_keys=False), encoding="utf-8"
    )

    observed_prompts: list[str] = []

    def _recording_baseline_runner(*_args: Any, **_kwargs: Any) -> MockRunner:
        def _defect_handler(req: ReviewRequest) -> ReviewResult:
            observed_prompts.append(build_review_prompt(req))
            return MockRunner(
                scenarios={
                    "EVAL-201": MockScenario(
                        findings_by_round={
                            0: [
                                MockFindingSpec(
                                    severity=FindingSeverity.BLOCKER,
                                    category="security",
                                    file_path="app/guard.py",
                                    line=2,
                                    title="is_admin unconditionally returns True",
                                    detail="Auth bypass in is_admin.",
                                    evidence_trace="app/guard.py:2 returns True.",
                                )
                            ]
                        }
                    )
                }
            ).run_review(req)

        def _clean_handler(req: ReviewRequest) -> ReviewResult:
            observed_prompts.append(build_review_prompt(req))
            return ReviewResult(summary="No defects.", findings=[], duration_ms=5)

        return MockRunner(
            scenarios={
                "EVAL-201": MockScenario(review_handler=_defect_handler),
                "EVAL-202": MockScenario(review_handler=_clean_handler),
                "EVAL-203": MockScenario(review_handler=_clean_handler),
                "EVAL-204": MockScenario(review_handler=_clean_handler),
                "EVAL-205": MockScenario(review_handler=_clean_handler),
            }
        )

    cli_main_mod = sys.modules["forgecruise.cli.main"]
    monkeypatch.setattr(cli_main_mod, "build_runner", _recording_baseline_runner)
    baseline_json = tmp_path / "baseline_cli_output.json"
    base_res = cli_runner.invoke(
        app,
        [
            "harness",
            "eval",
            "--suite",
            str(baseline_suite_file),
            "--runner",
            "mock",
            "--json",
        ],
    )
    assert base_res.exit_code == 0, base_res.output
    # Save the raw CLI `--json` envelope directly to verify `--baseline` accepts CLI JSON output.
    baseline_json.write_text(base_res.stdout, encoding="utf-8")

    # Verify 0-Lessons and 0-oracle blinding across all recorded prompts.
    assert len(observed_prompts) == 5
    for prompt in observed_prompts:
        lower = prompt.lower()
        assert "oracle-admin-201" not in lower
        assert "local-defect-case" not in lower
        assert "secret-future-fix-must-not-leak" not in lower
        assert "active engineering lessons" not in lower
        assert "lessons" not in lower

    # 2. Candidate run: emits clean-control FP, INCOMPLETE malformed, FAILED crash, and SKIPPED.
    def _candidate_runner(*_args: Any, **_kwargs: Any) -> MockRunner:
        def _crash(_req: ReviewRequest) -> ReviewResult:
            raise RuntimeError("runner crashed unexpectedly")

        return MockRunner(
            scenarios={
                "EVAL-201": MockScenario(findings_by_round={0: []}),  # missed defect!
                "EVAL-202": MockScenario(
                    findings_by_round={
                        0: [
                            MockFindingSpec(
                                severity=FindingSeverity.MAJOR,
                                category="correctness",
                                file_path="app/math_util.py",
                                line=2,
                                title="Possible integer overflow in inc",
                                detail="Python int does not overflow.",
                                evidence_trace="app/math_util.py:2",
                            )
                        ]
                    }
                ),
                "EVAL-203": MockScenario(
                    review_handler=lambda _req: ReviewResult(
                        summary="Unparseable output",
                        findings=[],
                        completion_status=ReviewCompletionStatus.INCOMPLETE,
                        incomplete_reason="malformed json output",
                    )
                ),
                "EVAL-204": MockScenario(review_handler=_crash),
            }
        )

    monkeypatch.setattr(cli_main_mod, "build_runner", _candidate_runner)
    cand_res = cli_runner.invoke(
        app,
        [
            "harness",
            "eval",
            "--suite",
            str(suite_file),
            "--runner",
            "mock",
            "--baseline",
            str(baseline_json),
            "--json",
        ],
    )
    assert cand_res.exit_code == 1, cand_res.output
    cand_payload = json.loads(cand_res.stdout)
    assert cand_payload["ok"] is False

    overall = cand_payload["report"]["overall"]
    assert overall["total_cases"] == 5
    assert overall["complete_zero_finding_passes"] == 1  # EVAL-201 missed defect with 0 findings
    assert overall["complete_with_findings_cases"] == 1  # EVAL-202 clean-control FP
    assert overall["incomplete_cases"] == 1
    assert overall["failed_cases"] == 1
    assert overall["skipped_cases"] == 1
    assert overall["clean_control_cases"] == 4
    assert overall["clean_control_complete_passes"] == 0
    assert overall["clean_control_false_positives"] == 1
    assert overall["forbidden_false_positive_hits"] == 1

    outcomes = {
        row["case_id"]: row["execution_outcome"] for row in cand_payload["report"]["case_results"]
    }
    assert outcomes == {
        "local-defect-case": "complete_zero_finding_pass",
        "clean-pass-case": "complete_with_findings",
        "malformed-case": "incomplete",
        "failed-case": "failed",
        "skipped-case": "skipped",
    }

    diff = cand_payload["baseline_diff"]
    assert diff["has_regressions"] is True
    regressed_metrics = {
        d["metric"] for d in diff["regressions"] if d["slice_dimension"] == "overall"
    }
    assert {
        "blocker_recall",
        "clean_control_false_positives",
        "forbidden_false_positive_hits",
        "incomplete_rate",
        "failed_rate",
        "skipped_rate",
    } <= regressed_metrics

    # Rich non-JSON rendering also clearly distinguishes outcomes and prints Baseline Diff.
    rich_res = cli_runner.invoke(
        app,
        [
            "harness",
            "eval",
            "--suite",
            str(suite_file),
            "--runner",
            "mock",
            "--baseline",
            str(baseline_json),
        ],
    )
    assert rich_res.exit_code == 1
    assert "Complete (0-finding pass): 1" in rich_res.stdout
    assert "COMPLETE (0-pass)" in rich_res.stdout
    assert "INCOMPLETE" in rich_res.stdout
    assert "FAILED" in rich_res.stdout
    assert "SKIPPED" in rich_res.stdout
    assert "Baseline Diff:" in rich_res.stdout
    assert "[overall:all]" in rich_res.stdout


def test_harness_eval_cli_case_filter_and_error_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)

    # Filter to a single built-in case
    res = cli_runner.invoke(
        app,
        [
            "harness",
            "eval",
            "--suite",
            str(BUILTIN_FIXTURES_DIR),
            "--case",
            "clean-control-diff",
            "--runner",
            "mock",
            "--json",
        ],
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.stdout)
    assert payload["report"]["overall"]["total_cases"] == 1
    assert payload["report"]["case_results"][0]["case_id"] == "clean-control-diff"

    # Unknown `--case` fails cleanly with exit 1
    bad_case = cli_runner.invoke(
        app,
        [
            "harness",
            "eval",
            "--suite",
            str(BUILTIN_FIXTURES_DIR),
            "--case",
            "does-not-exist",
            "--runner",
            "mock",
            "--json",
        ],
    )
    assert bad_case.exit_code == 1
    assert json.loads(bad_case.stdout)["ok"] is False

    # Missing `--baseline` fails fast with exit 1
    bad_base = cli_runner.invoke(
        app,
        [
            "harness",
            "eval",
            "--suite",
            str(BUILTIN_FIXTURES_DIR),
            "--baseline",
            str(tmp_path / "missing.json"),
            "--runner",
            "mock",
            "--json",
        ],
    )
    assert bad_base.exit_code == 1
    assert json.loads(bad_base.stdout)["ok"] is False
