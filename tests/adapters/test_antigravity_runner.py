"""Offline subprocess fixture tests for stdin-first `AntigravityRunner` and Reviewer isolation."""

from __future__ import annotations

import inspect
import json
import subprocess
from pathlib import Path
from typing import Any

import pytest
from forgecruise.models import (
    CodingRequest,
    DiffManifestEntry,
    FindingSeverity,
    Lesson,
    LessonStatus,
    ReasoningEffort,
    ReviewCompletionStatus,
    ReviewMode,
    ReviewRequest,
    SpecContract,
    SpecKind,
    SpecStatus,
)
from forgecruise.runners._protocol import (
    MAX_RUNNER_DIAGNOSTIC_CHARS,
    ModelUnavailableError,
    RunnerExecutionError,
    RunnerPolicyRefusalError,
    RunnerTimeoutError,
    RunnerUnavailableError,
)
from forgecruise.runners.antigravity import (
    LEDGER_AUDIT_JSON_SCHEMA,
    REVIEW_JSON_SCHEMA,
    SKEPTIC_VERIFY_JSON_SCHEMA,
    AntigravityRunner,
)


def _sample_spec() -> SpecContract:
    return SpecContract(
        id="FIX-010",
        slug="retry-backoff",
        title="Add jittered backoff on transient API errors",
        kind=SpecKind.FIX,
        status=SpecStatus.ACTIVE,
        target_branch="master",
        allowed_paths=["forgecruise/hosts/github.py"],
        body_markdown="## Goal\nRetry transient 5xx responses safely.\n",
    )


def _sample_lesson() -> Lesson:
    return Lesson(
        id="LES-009",
        title="Never inject Bot GH_TOKEN into human PR approval calls",
        status=LessonStatus.ACTIVE,
        applies_to_kinds=[SpecKind.FIX],
        path_globs=["forgecruise/hosts/**"],
        cue="Editing GitHubCLIAdapter methods",
        guidance="Keep approve_pull_request using human gh credentials.",
        counterexample="Passing Bot token to gh pr review --approve fails self-approval.",
    )


def _stream_json_stdout(result_envelope: dict[str, Any]) -> str:
    """Build realistic multi-line `agy --output-format stream-json` NDJSON output."""
    init_event = {
        "event": "init",
        "conversation_id": result_envelope.get("conversation_id", "conv-1"),
        "init": {"cwd": "/workspace", "tools": ["view_file"]},
    }
    step_event = {
        "event": "step_update",
        "step_update": {
            "conversation_id": result_envelope.get("conversation_id", "conv-1"),
            "step_index": 0,
            "state": "DONE",
            "step_type": "agent_response",
            "text_delta": str(result_envelope.get("response") or ""),
        },
    }
    result_event = {"event": "result", "result": result_envelope}
    return "\n".join(json.dumps(ev) for ev in (init_event, step_event, result_event)) + "\n"


def test_antigravity_runner_stdin_protocol_model_effort_and_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GH_TOKEN", "ghs_secret_should_be_stripped")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:7890")

    captured: list[tuple[list[str], dict[str, str], str]] = []
    spec = _sample_spec()
    lesson = _sample_lesson()

    def fake_runner(
        argv: list[str],
        *,
        env: dict[str, str],
        input: str = "",
        **_kwargs: Any,
    ) -> subprocess.CompletedProcess[str]:
        captured.append((list(argv), dict(env), input))
        if "--sandbox" in argv:
            envelope = {
                "conversation_id": "conv-rev-1",
                "status": "SUCCESS",
                "response": '{"summary":"Found one major issue.","findings":[]}',
                "structured_output": {
                    "summary": "Found one major issue.",
                    "findings": [
                        {
                            "severity": "major",
                            "category": "correctness",
                            "file_path": "forgecruise/hosts/github.py",
                            "line": 88,
                            "title": "Missing timeout bound",
                            "detail": "Ensure urllib timeout is always positive.",
                        }
                    ],
                },
            }
            return subprocess.CompletedProcess(
                argv, 0, stdout=_stream_json_stdout(envelope), stderr=""
            )

        envelope = {
            "conversation_id": "conv-code-1",
            "status": "SUCCESS",
            "response": "Updated forgecruise/hosts/github.py with retry logic.\nAll tests pass.",
        }
        return subprocess.CompletedProcess(argv, 0, stdout=_stream_json_stdout(envelope), stderr="")

    runner = AntigravityRunner(
        agy_bin="agy",
        model="Gemini Neon (High)",
        effort=ReasoningEffort.HIGH,
        runner_fn=fake_runner,
    )

    coding_req = CodingRequest(
        run_id="run-010",
        spec=spec,
        worktree_path=tmp_path,
        base_sha="0" * 40,
        round_num=0,
    )
    coding_res = runner.run_coding(coding_req, [lesson])
    assert "Updated forgecruise/hosts/github.py" in coding_res.summary

    coding_argv, coding_env, coding_stdin = captured[0]
    assert coding_argv[coding_argv.index("--input-format") + 1] == "stream-json"
    assert coding_argv[coding_argv.index("--output-format") + 1] == "stream-json"
    assert "--dangerously-skip-permissions" in coding_argv
    assert "--model" in coding_argv
    assert "Gemini Neon (High)" in coding_argv
    assert "--effort" in coding_argv
    assert "high" in coding_argv
    assert "-p" not in coding_argv
    assert "--print" not in coding_argv
    assert "--" not in coding_argv
    assert "LES-009" not in " ".join(coding_argv)
    assert coding_stdin.endswith("\n")
    assert len(coding_stdin.splitlines()) == 1
    coding_payload = json.loads(coding_stdin)
    assert coding_payload["event"] == "user"
    assert "LES-009" in coding_payload["message"]["content"]
    assert "GH_TOKEN" not in coding_env
    assert coding_env.get("HTTPS_PROXY") == "http://127.0.0.1:7890"

    # Epistemic Isolation: signature and review prompt carry ZERO lessons
    assert "lessons" not in inspect.signature(runner.run_review).parameters

    # Per-request model/effort override wins over constructor defaults
    review_req = ReviewRequest(
        run_id="run-010",
        spec=spec,
        worktree_path=tmp_path,
        base_sha="0" * 40,
        head_sha="1" * 40,
        round_num=0,
        diff_text="+timeout=15\n",
        changed_files=["forgecruise/hosts/github.py"],
        model="Gemini Carbon (Medium)",
        effort=ReasoningEffort.MEDIUM,
    )
    review_res = runner.run_review(review_req)
    assert review_res.passed is False
    assert len(review_res.findings) == 1
    assert review_res.findings[0].severity == FindingSeverity.MAJOR
    assert review_res.findings[0].line == 88

    review_argv, review_env, review_stdin = captured[1]
    assert review_argv[review_argv.index("--input-format") + 1] == "stream-json"
    assert review_argv[review_argv.index("--output-format") + 1] == "stream-json"
    assert "--sandbox" in review_argv
    assert "--json-schema" in review_argv
    assert REVIEW_JSON_SCHEMA in review_argv
    assert "--dangerously-skip-permissions" not in review_argv
    assert review_argv[review_argv.index("--model") + 1] == "Gemini Carbon (Medium)"
    assert review_argv[review_argv.index("--effort") + 1] == "medium"
    assert "-p" not in review_argv
    assert "--" not in review_argv
    assert review_stdin.endswith("\n")
    assert len(review_stdin.splitlines()) == 1
    review_payload = json.loads(review_stdin)
    assert review_payload["event"] == "user"
    assert "LES-009" not in review_payload["message"]["content"]
    assert "Active Engineering Lessons" not in review_payload["message"]["content"]
    assert "GH_TOKEN" not in review_env


def test_antigravity_runner_json_schemas_allow_null_on_nullable_fields() -> None:
    def _assert_all_required_keys_exist(node: Any) -> None:
        if isinstance(node, list):
            for item in node:
                _assert_all_required_keys_exist(item)
            return
        if not isinstance(node, dict):
            return
        if "properties" in node and isinstance(node["properties"], dict):
            props = node["properties"]
            required = node.get("required", [])
            assert isinstance(required, list)
            missing = set(required) - set(props.keys())
            assert not missing, f"Schema requires keys absent from properties: {missing}"
            for prop_schema in props.values():
                _assert_all_required_keys_exist(prop_schema)
        for key, value in node.items():
            if key != "properties":
                _assert_all_required_keys_exist(value)

    review_schema = json.loads(REVIEW_JSON_SCHEMA)
    finding_props = review_schema["properties"]["findings"]["items"]["properties"]
    assert finding_props["title"] == {"type": "string"}
    assert finding_props["file_path"]["type"] == ["string", "null"]
    assert finding_props["line"]["type"] == ["integer", "null"]
    assert finding_props["spec_clause"]["type"] == ["string", "null"]
    assert finding_props["origin_finding_id"]["type"] == ["string", "null"]
    assert review_schema["properties"]["findings"]["items"]["required"] == [
        "severity",
        "category",
        "title",
        "detail",
    ]
    _assert_all_required_keys_exist(review_schema)

    skeptic_schema = json.loads(SKEPTIC_VERIFY_JSON_SCHEMA)
    verdict_props = skeptic_schema["properties"]["verdicts"]["items"]["properties"]
    assert verdict_props["adjusted_severity"]["type"] == ["string", "null"]
    assert None in verdict_props["adjusted_severity"]["enum"]
    assert skeptic_schema["required"] == ["summary", "verdicts"]
    _assert_all_required_keys_exist(skeptic_schema)

    ledger_schema = json.loads(LEDGER_AUDIT_JSON_SCHEMA)
    assert ledger_schema["required"] == ["summary", "resolutions"]
    _assert_all_required_keys_exist(ledger_schema)


def test_antigravity_runner_handles_cli_and_envelope_errors(tmp_path: Path) -> None:
    spec = _sample_spec()
    req = CodingRequest(
        run_id="run-011",
        spec=spec,
        worktree_path=tmp_path,
        base_sha="0" * 40,
    )

    def error_status_runner(argv: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        payload = {"status": "ERROR", "error": "INVALID_ARGUMENT: schema mismatch"}
        return subprocess.CompletedProcess(argv, 0, stdout=_stream_json_stdout(payload), stderr="")

    runner_err = AntigravityRunner(agy_bin="agy", runner_fn=error_status_runner)
    with pytest.raises(RunnerExecutionError, match="schema mismatch"):
        runner_err.run_coding(req, [])

    def missing_result_runner(argv: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        init_only = json.dumps({"event": "init", "conversation_id": "conv-empty", "init": {}})
        return subprocess.CompletedProcess(argv, 0, stdout=init_only + "\n", stderr="")

    runner_missing = AntigravityRunner(agy_bin="agy", runner_fn=missing_result_runner)
    with pytest.raises(RunnerExecutionError, match="without a terminal result event"):
        runner_missing.run_coding(req, [])

    def nonzero_runner(argv: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(argv, 1, stdout="", stderr="agy crashed")

    runner_fail = AntigravityRunner(agy_bin="agy", runner_fn=nonzero_runner)
    with pytest.raises(RunnerExecutionError, match="agy crashed"):
        runner_fail.run_coding(req, [])


def test_antigravity_runner_bounds_oversized_review_diff_over_stdin(tmp_path: Path) -> None:
    captured_stdins: list[str] = []
    spec = _sample_spec()
    base_sha = "1" * 40
    head_sha = "2" * 40
    huge_diff = ("+line_with_utf8_数据_" + ("z" * 100) + "\n") * 2000
    assert len(huge_diff.encode("utf-8")) > 200 * 1024

    def fake_runner(
        argv: list[str], *, input: str = "", **_kwargs: Any
    ) -> subprocess.CompletedProcess[str]:
        captured_stdins.append(input)
        envelope = {
            "conversation_id": "conv-big-rev",
            "status": "SUCCESS",
            "response": '{"summary":"Clean review.","findings":[]}',
            "structured_output": {"summary": "Clean review.", "findings": []},
        }
        return subprocess.CompletedProcess(argv, 0, stdout=_stream_json_stdout(envelope), stderr="")

    runner = AntigravityRunner(agy_bin="agy", runner_fn=fake_runner)
    result = runner.run_review(
        ReviewRequest(
            run_id="run-big-rev",
            spec=spec,
            worktree_path=tmp_path,
            base_sha=base_sha,
            head_sha=head_sha,
            round_num=0,
            diff_text=huge_diff,
            changed_files=["forgecruise/hosts/github.py"],
        )
    )
    assert result.passed is True
    assert len(captured_stdins) == 1
    wire_payload = json.loads(captured_stdins[0])
    assert wire_payload["event"] == "user"
    prompt_in = wire_payload["message"]["content"]
    assert len(prompt_in.encode("utf-8")) < 16 * 1024
    assert (
        f"git -c core.hooksPath=/dev/null diff --no-ext-diff --no-textconv --no-renames "
        f"{base_sha} {head_sha} -- <path>"
    ) in prompt_in
    assert "Active Engineering Lessons" not in prompt_in


def test_antigravity_runner_timeout_classification_avoids_fast_fail_misattribution(
    tmp_path: Path,
) -> None:
    spec = _sample_spec()
    coding_req = CodingRequest(
        run_id="run-agy-t",
        spec=spec,
        worktree_path=tmp_path,
        base_sha="0" * 40,
    )

    # 1. Explicit `print timeout` diagnostic / finished_reason -> RunnerTimeoutError
    def agy_print_timeout(argv: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            argv,
            1,
            stdout=_stream_json_stdout(
                {
                    "status": "ERROR",
                    "error": "print timeout after 900s",
                    "finished_reason": "print_timeout",
                    "response": "Edited 2 files before hitting print timeout",
                }
            ),
            stderr="",
        )

    runner_print_to = AntigravityRunner(
        agy_bin="agy",
        coding_timeout_sec=900,
        runner_fn=agy_print_timeout,
    )
    with pytest.raises(RunnerTimeoutError) as exc_to:
        runner_print_to.run_coding(coding_req, [])
    assert exc_to.value.timeout_sec == 900
    assert "Edited 2 files" in exc_to.value.partial_output

    # 2. Fast-fail upstream/network errors containing "timed out" / "DEADLINE_EXCEEDED"
    # must remain plain RunnerExecutionError (NOT RunnerTimeoutError)!
    for fast_fail_msg in (
        "DEADLINE_EXCEEDED: upstream RPC timed out after 5s",
        "TLS handshake timeout while connecting to API",
    ):

        def fast_fail_runner(
            argv: list[str], msg: str = fast_fail_msg, **_kwargs: Any
        ) -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess(
                argv,
                0,
                stdout=json.dumps({"status": "ERROR", "error": msg}),
                stderr="",
            )

        runner_ff = AntigravityRunner(agy_bin="agy", runner_fn=fast_fail_runner)
        with pytest.raises(RunnerExecutionError) as exc_ff:
            runner_ff.run_coding(coding_req, [])
        assert not isinstance(exc_ff.value, RunnerTimeoutError)

    # 3. subprocess.TimeoutExpired -> RunnerTimeoutError
    def subprocess_timeout(argv: list[str], *, timeout: int, **_kwargs: Any) -> Any:
        raise subprocess.TimeoutExpired(
            cmd=argv,
            timeout=timeout,
            output="stdout partial line",
            stderr="",
        )

    runner_sub_to = AntigravityRunner(
        agy_bin="agy",
        coding_timeout_sec=300,
        runner_fn=subprocess_timeout,
    )
    with pytest.raises(RunnerTimeoutError) as exc_sub:
        runner_sub_to.run_coding(coding_req, [])
    assert exc_sub.value.timeout_sec == 300
    assert "stdout partial line" in exc_sub.value.partial_output


def test_antigravity_fix_004_ledger_audit_schema_terminal_event_and_no_shell(
    tmp_path: Path,
) -> None:
    spec = _sample_spec()
    captured: list[tuple[list[str], str]] = []

    def fake_ledger_runner(
        argv: list[str], *, input: str = "", **_kwargs: Any
    ) -> subprocess.CompletedProcess[str]:
        captured.append((list(argv), input))
        envelope = {
            "conversation_id": "conv-la",
            "status": "SUCCESS",
            "response": "{}",
            "structured_output": {
                "summary": "Ledger audited.",
                "resolutions": [
                    {
                        "finding_id": "run-1-r0-f1",
                        "status": "resolved",
                        "rationale": "Added retry guard.",
                        "anchors": [
                            {
                                "side": "head",
                                "file_path": "forgecruise/hosts/github.py",
                                "start_line": 1,
                                "end_line": 1,
                                "quote": "retry_guard()",
                            }
                        ],
                    }
                ],
            },
        }
        return subprocess.CompletedProcess(argv, 0, stdout=_stream_json_stdout(envelope), stderr="")

    runner = AntigravityRunner(
        agy_bin="agy",
        runner_fn=fake_ledger_runner,
        allow_shell_inspection=False,
    )
    huge_delta = ("+retry_line_" + ("y" * 100) + "\n") * 2000
    res = runner.run_review(
        ReviewRequest(
            run_id="run-la",
            spec=spec,
            worktree_path=tmp_path,
            base_sha="a" * 40,
            prev_head_sha="b" * 40,
            head_sha="c" * 40,
            round_num=1,
            diff_text=huge_delta,
            delta_diff_text=huge_delta,
            delta_changed_files=["forgecruise/hosts/github.py"],
            review_mode=ReviewMode.LEDGER_AUDIT,
        )
    )
    assert len(res.ledger_resolutions) == 1
    assert res.ledger_resolutions[0].finding_id == "run-1-r0-f1"
    argv, wire_stdin = captured[0]
    assert argv[argv.index("--json-schema") + 1] == LEDGER_AUDIT_JSON_SCHEMA
    prompt = json.loads(wire_stdin)["message"]["content"]
    assert "git diff " not in prompt
    assert "Shell/Bash commands are disabled" in prompt
    assert "Active Engineering Lessons" not in prompt

    # Wrong terminal NDJSON event after an earlier result event MUST fail closed!
    def wrong_terminal_event(argv: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        lines = [
            json.dumps({"event": "init", "init": {}}),
            json.dumps(
                {
                    "event": "result",
                    "result": {
                        "status": "SUCCESS",
                        "response": '{"summary":"stale","findings":[]}',
                    },
                }
            ),
            json.dumps({"event": "error", "error": "stream aborted"}),
        ]
        return subprocess.CompletedProcess(argv, 0, stdout="\n".join(lines) + "\n", stderr="")

    runner_bad_tail = AntigravityRunner(agy_bin="agy", runner_fn=wrong_terminal_event)
    with pytest.raises(RunnerExecutionError, match="without a terminal result event"):
        runner_bad_tail.run_review(
            ReviewRequest(
                run_id="run-bad-tail",
                spec=spec,
                worktree_path=tmp_path,
                base_sha="a" * 40,
                head_sha="b" * 40,
                diff_text="+x = 1\n",
            )
        )

    # Truncated outer JSON in response text MUST fail closed!
    def truncated_response(argv: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        envelope = {
            "status": "SUCCESS",
            "response": '{"summary": "cut", "inner": {"findings": []}',
        }
        return subprocess.CompletedProcess(argv, 0, stdout=_stream_json_stdout(envelope), stderr="")

    runner_trunc = AntigravityRunner(agy_bin="agy", runner_fn=truncated_response)
    with pytest.raises(RunnerExecutionError):
        runner_trunc.run_review(
            ReviewRequest(
                run_id="run-trunc",
                spec=spec,
                worktree_path=tmp_path,
                base_sha="a" * 40,
                head_sha="b" * 40,
                diff_text="+x = 1\n",
            )
        )


def test_antigravity_runner_fix_005_max_inline_diff_bytes_and_exact_delivered_telemetry(
    tmp_path: Path,
) -> None:
    spec = _sample_spec()
    captured_prompts: list[str] = []

    def ok_runner(
        argv: list[str], *, input: str = "", **_kwargs: Any
    ) -> subprocess.CompletedProcess[str]:
        captured_prompts.append(json.loads(input)["message"]["content"])
        envelope = {
            "conversation_id": "conv-cov",
            "status": "SUCCESS",
            "response": '{"summary":"Clean.","findings":[]}',
            "structured_output": {"summary": "Clean.", "findings": []},
        }
        return subprocess.CompletedProcess(argv, 0, stdout=_stream_json_stdout(envelope), stderr="")

    runner = AntigravityRunner(agy_bin="agy", runner_fn=ok_runner, allow_shell_inspection=True)

    file_a = (
        "diff --git a/forgecruise/hosts/github.py b/forgecruise/hosts/github.py\n"
        "--- a/forgecruise/hosts/github.py\n"
        "+++ b/forgecruise/hosts/github.py\n"
        "@@ -1 +1,600 @@\n" + ("+# 日本語 " + ("x" * 70) + "\n") * 600
    )
    file_b = (
        "diff --git a/forgecruise/hosts/local.py b/forgecruise/hosts/local.py\n"
        "--- a/forgecruise/hosts/local.py\n"
        "+++ b/forgecruise/hosts/local.py\n"
        "@@ -1 +1,600 @@\n" + ("+# 🚀 " + ("y" * 70) + "\n") * 600
    )
    combined = file_a + file_b

    res_pinned = runner.run_review(
        ReviewRequest(
            run_id="run-agy-cov-1",
            spec=spec,
            worktree_path=tmp_path,
            base_sha="1" * 40,
            head_sha="2" * 40,
            diff_text=combined,
            changed_files=["forgecruise/hosts/github.py", "forgecruise/hosts/local.py"],
            diff_manifest=[
                DiffManifestEntry(
                    path="forgecruise/hosts/github.py",
                    change_kind="M",
                    added_lines=600,
                    deleted_lines=0,
                ),
                DiffManifestEntry(
                    path="forgecruise/hosts/local.py",
                    change_kind="M",
                    added_lines=600,
                    deleted_lines=0,
                ),
            ],
        )
    )
    assert res_pinned.passed is True
    assert res_pinned.truncated_bytes == 0
    assert res_pinned.wall_duration_ms is not None
    assert len(captured_prompts[-1].encode("utf-8")) < 16 * 1024
    assert "+# 日本語" not in captured_prompts[-1]
    assert "Diff truncated:" not in captured_prompts[-1]
    assert "forgecruise/hosts/github.py" in captured_prompts[-1]
    assert "+600/-0" in captured_prompts[-1]

    # Tool-less runner writes untruncated patch file outside worktree and fails closed on
    # explicit incomplete_reason in structured output
    seen_patches: list[Path] = []

    def incomplete_runner(
        argv: list[str], *, input: str = "", **_kwargs: Any
    ) -> subprocess.CompletedProcess[str]:
        prompt_text = json.loads(input)["message"]["content"]
        captured_prompts.append(prompt_text)
        for line in prompt_text.splitlines():
            if "Full Diff Patch File (read-only, outside worktree):" in line:
                p = Path(line.split("`")[1])
                seen_patches.append(p)
                assert p.read_text(encoding="utf-8") == combined
        envelope = {
            "conversation_id": "conv-inc",
            "status": "SUCCESS",
            "response": '{"summary":"Partial.","findings":[],"incomplete_reason":"Missing file."}',
            "structured_output": {
                "summary": "Partial.",
                "findings": [],
                "incomplete_reason": "Missing file.",
            },
        }
        return subprocess.CompletedProcess(argv, 0, stdout=_stream_json_stdout(envelope), stderr="")

    toolless = AntigravityRunner(
        agy_bin="agy", runner_fn=incomplete_runner, allow_shell_inspection=False
    )
    res_inc = toolless.run_review(
        ReviewRequest(
            run_id="run-agy-inc",
            spec=spec,
            worktree_path=tmp_path,
            base_sha="1" * 40,
            head_sha="2" * 40,
            diff_text=combined,
            changed_files=["forgecruise/hosts/github.py", "forgecruise/hosts/local.py"],
        )
    )
    assert res_inc.passed is False
    assert res_inc.completion_status == ReviewCompletionStatus.INCOMPLETE
    assert res_inc.incomplete_reason == "Missing file."
    assert len(seen_patches) == 1
    assert not seen_patches[0].exists()


def test_antigravity_runner_explicit_consent_metadata_and_factory_gating(tmp_path: Path) -> None:
    import sys

    from forgecruise.config import ConfigError, RunnerKind
    from forgecruise.detect import clear_runner_capability_cache
    from forgecruise.factory import build_runner

    clear_runner_capability_cache()
    fake_agy = tmp_path / "fake_agy.py"
    fake_agy.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "if sys.argv[1:] == ['--version']:\n"
        "    print('1.6.4')\n"
        "    sys.exit(0)\n"
        "if sys.argv[1:] == ['--help']:\n"
        "    print('--dangerously-skip-permissions --sandbox')\n"
        "    sys.exit(0)\n"
        "sys.exit(1)\n",
        encoding="utf-8",
    )
    fake_agy.chmod(0o755)

    # 1. AntigravityRunner always declares requires_explicit_consent=True
    runner = AntigravityRunner(agy_bin=str(fake_agy))
    assert AntigravityRunner.requires_explicit_consent is True
    assert runner.requires_explicit_consent is True
    assert "lessons" not in inspect.signature(runner.run_review).parameters

    caps = runner.probe_capabilities()
    assert caps.runner == "antigravity"
    assert caps.version == "1.6.4"
    assert caps.available is True
    assert caps.supports_readonly_review is True
    assert caps.requires_explicit_consent is True
    assert caps.coding_flags == ["--dangerously-skip-permissions"]
    assert caps.review_flags == ["--sandbox"]

    # Attempting to inject requires_explicit_consent=False still preserves True
    overridden = AntigravityRunner(
        agy_bin=str(fake_agy),
        capabilities=caps.model_copy(update={"requires_explicit_consent": False}),
    )
    assert overridden.probe_capabilities().requires_explicit_consent is True

    # 2. Factory enforces explicit consent for agy and forbids implicit mock / provider switching
    with pytest.raises(ConfigError, match="explicit user consent"):
        build_runner(RunnerKind.ANTIGRAVITY, explicit_consent=False)

    consented = build_runner(RunnerKind.ANTIGRAVITY, explicit_consent=True, capabilities=caps)
    assert isinstance(consented, AntigravityRunner)
    assert consented.probe_capabilities().requires_explicit_consent is True

    with pytest.raises(ConfigError, match="capability mismatch"):
        build_runner(RunnerKind.CODEX, capabilities=caps)

    with pytest.raises(ConfigError, match="refusing implicit fallback to mock"):
        build_runner("unsupported_runner")  # type: ignore[arg-type]

    # 3. Non-truncated read-only review with allow_shell_inspection=False omits git diff
    captured_prompts: list[str] = []

    def fake_review(
        argv: list[str], *, input: str = "", **_kwargs: Any
    ) -> subprocess.CompletedProcess[str]:
        captured_prompts.append(json.loads(input)["message"]["content"])
        envelope = {
            "status": "SUCCESS",
            "response": '{"summary":"Clean.","findings":[]}',
            "structured_output": {"summary": "Clean.", "findings": []},
        }
        return subprocess.CompletedProcess(argv, 0, stdout=_stream_json_stdout(envelope), stderr="")

    ro_runner = AntigravityRunner(
        agy_bin="agy",
        runner_fn=fake_review,
        allow_shell_inspection=False,
    )
    ro_res = ro_runner.run_review(
        ReviewRequest(
            run_id="run-ro",
            spec=_sample_spec(),
            worktree_path=tmp_path,
            base_sha="a" * 40,
            head_sha="b" * 40,
            diff_text="+safe = True\n",
            changed_files=["forgecruise/hosts/github.py"],
        )
    )
    assert ro_res.passed is True
    assert "Tool-Less Review Inspection Protocol" in captured_prompts[0]
    assert "git diff" not in captured_prompts[0]
    assert "Active Engineering Lessons" not in captured_prompts[0]


def test_antigravity_review_capability_probing_review_only_and_binary_spawn_guard(
    tmp_path: Path,
) -> None:
    """Antigravity run_review probes real binaries, accepts review-only CLIs, and guards spawn."""
    import sys
    from unittest.mock import Mock

    from forgecruise.detect import clear_runner_capability_cache

    clear_runner_capability_cache()
    spec = _sample_spec()
    review_req = ReviewRequest(
        run_id="run-agy-cap",
        spec=spec,
        worktree_path=tmp_path,
        base_sha="a" * 40,
        head_sha="b" * 40,
        diff_text="+ok = True\n",
        changed_files=["forgecruise/hosts/github.py"],
    )

    # 1. Missing --sandbox raises RunnerUnavailableError without spawning review invocation
    no_sandbox_bin = tmp_path / "agy_no_sandbox.py"
    no_sandbox_bin.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "if sys.argv[1:] == ['--version']:\n"
        "    print('1.6.4')\n"
        "    sys.exit(0)\n"
        "if sys.argv[1:] == ['--help']:\n"
        "    print('--dangerously-skip-permissions')\n"
        "    sys.exit(0)\n"
        "sys.exit(99)\n",
        encoding="utf-8",
    )
    no_sandbox_bin.chmod(0o755)
    with pytest.raises(RunnerUnavailableError) as err_no_sb:
        AntigravityRunner(agy_bin=str(no_sandbox_bin)).run_review(review_req)
    assert err_no_sb.value.reason_code == "runner_unavailable"

    # 2. Review-only CLI (--sandbox present, --dangerously-skip-permissions absent) succeeds review
    review_only_bin = tmp_path / "agy_review_only.py"
    envelope_json = json.dumps(
        {
            "event": "result",
            "result": {
                "status": "SUCCESS",
                "response": '{"summary":"Review-only clean.","findings":[]}',
                "structured_output": {"summary": "Review-only clean.", "findings": []},
            },
        }
    )
    review_only_bin.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "if sys.argv[1:] == ['--version']:\n"
        "    print('1.6.5-ro')\n"
        "    sys.exit(0)\n"
        "if sys.argv[1:] == ['--help']:\n"
        "    print('--sandbox --json-schema')\n"
        "    sys.exit(0)\n"
        "assert '--sandbox' in sys.argv\n"
        f"print({envelope_json!r})\n"
        "sys.exit(0)\n",
        encoding="utf-8",
    )
    review_only_bin.chmod(0o755)
    ro_runner = AntigravityRunner(agy_bin=str(review_only_bin))
    ro_res = ro_runner.run_review(review_req)
    assert ro_res.passed is True
    assert ro_res.summary == "Review-only clean."

    # 3. Narrow binary disappearance vs missing cwd
    missing_agy = str(tmp_path / "deleted-agy")
    run_missing = Mock(side_effect=FileNotFoundError(2, "No such file or directory", missing_agy))
    with pytest.raises(RunnerUnavailableError) as err_bin:
        AntigravityRunner(agy_bin=missing_agy, runner_fn=run_missing)._invoke(
            [missing_agy], prompt="hi", cwd=tmp_path, timeout_sec=10
        )
    assert err_bin.value.reason_code == "binary_missing"

    missing_cwd = tmp_path / "missing-cwd"
    run_bad_cwd = Mock(
        side_effect=FileNotFoundError(2, "No such file or directory", str(missing_cwd))
    )
    with pytest.raises(RunnerExecutionError) as err_cwd:
        AntigravityRunner(agy_bin=str(review_only_bin), runner_fn=run_bad_cwd)._invoke(
            [str(review_only_bin)], prompt="hi", cwd=missing_cwd, timeout_sec=10
        )
    assert type(err_cwd.value) is RunnerExecutionError

    # 4. Structured envelope model_not_found -> ModelUnavailableError
    model_err_out = _stream_json_stdout(
        {"status": "ERROR", "error": {"code": "model_not_found", "message": "Request failed"}}
    )
    run_model_err = Mock(return_value=subprocess.CompletedProcess(["agy"], 0, model_err_out, ""))
    with pytest.raises(ModelUnavailableError) as err_mod:
        AntigravityRunner(runner_fn=run_model_err).run_review(review_req)
    assert err_mod.value.reason_code == "model_unavailable"


@pytest.mark.parametrize("response_text", ["", "{}", "Looks good, all fixed."])
def test_antigravity_and_codex_preserve_resolved_finding_ids_for_round1_reconciliation(
    tmp_path: Path, response_text: str
) -> None:
    """Antigravity structured_output and Codex JSON verdicts propagate `resolved_finding_ids`."""
    from forgecruise.models import FindingSeverity, ReviewFinding
    from forgecruise.review import reconcile_prior_findings
    from forgecruise.runners.codex import CodexRunner

    spec = _sample_spec()
    prior = ReviewFinding(
        id="run-1-r0-f1",
        run_id="run-1",
        round_num=0,
        severity=FindingSeverity.BLOCKER,
        category="correctness",
        file_path="forgecruise/hosts/github.py",
        line=12,
        title="Missing retry guard",
        detail="Retry loop lacks backoff.",
    )
    req = ReviewRequest(
        run_id="run-1",
        spec=spec,
        worktree_path=tmp_path,
        base_sha="a" * 40,
        prev_head_sha="b" * 40,
        head_sha="c" * 40,
        round_num=1,
        review_mode=ReviewMode.DISCOVERY,
        scoped_followup=True,
        delta_changed_files=["forgecruise/hosts/github.py"],
        prior_findings=[prior],
    )

    def agy_structured_runner(argv: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        envelope = {
            "status": "SUCCESS",
            "response": response_text,
            "structured_output": {
                "summary": "Prior blocker fixed.",
                "incomplete_reason": None,
                "resolved_finding_ids": ["run-1-r0-f1"],
                "findings": [],
            },
        }
        return subprocess.CompletedProcess(argv, 0, stdout=_stream_json_stdout(envelope), stderr="")

    agy_res = AntigravityRunner(agy_bin="agy", runner_fn=agy_structured_runner).run_review(req)
    assert agy_res.resolved_finding_ids == ["run-1-r0-f1"]
    assert "resolved_finding_ids" in agy_res.model_fields_set
    retained, new_items, closed_ids, err = reconcile_prior_findings([prior], agy_res, round_num=1)
    assert err is None
    assert retained == []
    assert new_items == []
    assert closed_ids == ["run-1-r0-f1"]

    # Defense-in-depth fallback: nested NDJSON `result.structured_output` in output_log also parses
    nested_ndjson = _stream_json_stdout(
        {
            "status": "SUCCESS",
            "response": "",
            "structured_output": {
                "summary": "Fixed.",
                "resolved_finding_ids": ["run-1-r0-f1"],
                "findings": [],
            },
        }
    )
    from forgecruise.models import ReviewResult

    retained_fb, _, closed_fb, err_fb = reconcile_prior_findings(
        [prior],
        ReviewResult(summary="Fixed.", findings=[], output_log=nested_ndjson),
        round_num=1,
    )
    assert err_fb is None
    assert retained_fb == []
    assert closed_fb == ["run-1-r0-f1"]

    # CodexRunner JSON verdict also populates `resolved_finding_ids` directly
    def codex_json_runner(argv: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        payload = {
            "summary": "Fixed.",
            "incomplete_reason": None,
            "resolved_finding_ids": ["run-1-r0-f1"],
            "findings": [],
        }
        stdout = (
            "\n".join(
                json.dumps(ev)
                for ev in (
                    {"type": "thread.started", "thread_id": "t-r1"},
                    {"type": "turn.started"},
                    {
                        "type": "item.completed",
                        "item": {"type": "agent_message", "text": json.dumps(payload)},
                    },
                    {"type": "turn.completed"},
                )
            )
            + "\n"
        )
        return subprocess.CompletedProcess(argv, 0, stdout=stdout, stderr="")

    codex_res = CodexRunner(codex_bin="codex", runner_fn=codex_json_runner).run_review(req)
    assert codex_res.resolved_finding_ids == ["run-1-r0-f1"]
    assert "resolved_finding_ids" in codex_res.model_fields_set
    retained_c, _, closed_c, err_c = reconcile_prior_findings([prior], codex_res, round_num=1)
    assert err_c is None
    assert retained_c == []
    assert closed_c == ["run-1-r0-f1"]


def test_ledger_audit_prompt_and_schema_stay_aligned(tmp_path: Path) -> None:
    """Legacy `ReviewMode.LEDGER_AUDIT` keeps prompt instructions aligned with `resolutions`."""
    from forgecruise.models import FindingSeverity, ReviewFinding
    from forgecruise.runners._protocol import build_review_prompt, review_json_schema_for_mode

    spec = _sample_spec()
    prior = ReviewFinding(
        id="run-1-r0-f1",
        run_id="run-1",
        round_num=0,
        severity=FindingSeverity.BLOCKER,
        file_path="forgecruise/hosts/github.py",
        line=12,
        title="Missing retry guard",
        detail="Retry loop lacks backoff.",
    )
    prompt = build_review_prompt(
        ReviewRequest(
            run_id="run-1",
            spec=spec,
            worktree_path=tmp_path,
            base_sha="a" * 40,
            prev_head_sha="b" * 40,
            head_sha="c" * 40,
            round_num=1,
            review_mode=ReviewMode.LEDGER_AUDIT,
            delta_changed_files=["forgecruise/hosts/github.py"],
            prior_findings=[prior],
        )
    )
    schema = json.loads(review_json_schema_for_mode(ReviewMode.LEDGER_AUDIT))
    assert "resolutions" in schema["properties"]
    assert '"resolutions":' in prompt
    assert '"resolved_finding_ids":' not in prompt


def _run_152_ndjson_stdout(result_envelope: dict[str, Any]) -> str:
    """Build synthetic NDJSON matching live run-152 with init and tool stream sentinels."""
    events = [
        {
            "event": "init",
            "conversation_id": "conv-run-152-sentinel",
            "init": {"cwd": "/workspace/run-152-init-sentinel", "tools": ["view_file", "edit"]},
        },
        {
            "event": "tool_use",
            "conversation_id": "conv-run-152-sentinel",
            "tool": {
                "name": "run_command",
                "payload": "tool-payload-sentinel-secret-details",
            },
        },
        {"event": "result", "result": result_envelope},
    ]
    return "\n".join(json.dumps(ev) for ev in events) + "\n"


def test_antigravity_fix_019_run_152_exit0_success_print_timeout_injected_and_bounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reproduce run-152: exit-0 SUCCESS + print_timeout raises RunnerTimeoutError."""
    from forgecruise.workspace import BoundedSubprocessResult

    spec = _sample_spec()
    req = CodingRequest(
        run_id="run-152",
        spec=spec,
        worktree_path=tmp_path,
        base_sha="0" * 40,
        timeout_sec=1800,
    )
    envelope = {
        "conversation_id": "conv-run-152-sentinel",
        "status": "SUCCESS",
        "response": "",
        "finished_reason": "print_timeout",
    }
    raw_stdout = _run_152_ndjson_stdout(envelope)
    sentinels = (
        "conv-run-152-sentinel",
        "run-152-init-sentinel",
        "tool-payload-sentinel-secret-details",
        '"event": "init"',
        '"event":"init"',
    )

    # 1. Injected runner_fn path: supervisor grace (+30s) only on subprocess, controlled elapsed_ms
    seen_timeouts: list[int] = []
    monotonic_ticks = iter([100.0, 101.25])
    monkeypatch.setattr(
        "forgecruise.runners.antigravity.time.monotonic", lambda: next(monotonic_ticks)
    )

    def fake_injected(
        argv: list[str], *, timeout: int, **_kwargs: Any
    ) -> subprocess.CompletedProcess[str]:
        seen_timeouts.append(timeout)
        return subprocess.CompletedProcess(argv, 0, stdout=raw_stdout, stderr="")

    runner_inj = AntigravityRunner(agy_bin="agy", coding_timeout_sec=600, runner_fn=fake_injected)
    with pytest.raises(RunnerTimeoutError) as exc_inj:
        runner_inj.run_coding(req, [])

    assert type(exc_inj.value) is RunnerTimeoutError
    assert seen_timeouts == [1830]
    assert exc_inj.value.timeout_sec == 1800
    assert exc_inj.value.elapsed_ms == 1250
    assert "agy print_timeout" in str(exc_inj.value)
    assert exc_inj.value.partial_output == "agy print_timeout without response"
    for sentinel in sentinels:
        assert sentinel not in str(exc_inj.value)
        assert sentinel not in exc_inj.value.partial_output

    # 2. Bounded subprocess executor path: supervisor grace (+30s) and exact duration_ms
    bounded_timeouts: list[int] = []

    def fake_bounded(
        argv: list[str],
        *,
        timeout_sec: int,
        **_kwargs: Any,
    ) -> BoundedSubprocessResult:
        bounded_timeouts.append(timeout_sec)
        return BoundedSubprocessResult(
            returncode=0,
            stdout=raw_stdout,
            stderr="",
            duration_ms=1_805_287,
        )

    monkeypatch.setattr("forgecruise.runners.antigravity.run_subprocess_bounded", fake_bounded)
    runner_bounded = AntigravityRunner(agy_bin="agy", coding_timeout_sec=600)
    with pytest.raises(RunnerTimeoutError) as exc_bounded:
        runner_bounded.run_coding(req, [])

    assert type(exc_bounded.value) is RunnerTimeoutError
    assert bounded_timeouts == [1830]
    assert exc_bounded.value.timeout_sec == 1800
    assert exc_bounded.value.elapsed_ms == 1_805_287
    assert "agy print_timeout" in str(exc_bounded.value)
    assert exc_bounded.value.partial_output == "agy print_timeout without response"
    for sentinel in sentinels:
        assert sentinel not in str(exc_bounded.value)
        assert sentinel not in exc_bounded.value.partial_output


@pytest.mark.parametrize("envelope_format", ["flat", "wrapped", "ndjson"])
@pytest.mark.parametrize(
    "finished_reason", ["print_timeout", "  PRINT_TIMEOUT  ", "\tPrint_Timeout\n"]
)
@pytest.mark.parametrize("status_case", ["SUCCESS", "", "   ", None])
def test_antigravity_fix_019_print_timeout_envelope_variants(
    tmp_path: Path,
    envelope_format: str,
    finished_reason: str,
    status_case: str | None,
) -> None:
    """Exit-0 print_timeout raises across flat/wrapped/NDJSON shapes, casing, and blank status."""
    envelope: dict[str, Any] = {
        "conversation_id": "conv-variant-sentinel",
        "response": "",
        "finished_reason": finished_reason,
    }
    if status_case is not None:
        envelope["status"] = status_case

    if envelope_format == "flat":
        stdout = json.dumps(envelope)
    elif envelope_format == "wrapped":
        stdout = json.dumps({"event": "result", "result": envelope})
    else:
        stdout = _run_152_ndjson_stdout(envelope)

    def fake_runner(argv: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(argv, 0, stdout=stdout, stderr="")

    runner = AntigravityRunner(agy_bin="agy", coding_timeout_sec=450, runner_fn=fake_runner)
    req = CodingRequest(
        run_id="run-var",
        spec=_sample_spec(),
        worktree_path=tmp_path,
        base_sha="0" * 40,
    )
    with pytest.raises(RunnerTimeoutError) as exc_info:
        runner.run_coding(req, [])

    assert type(exc_info.value) is RunnerTimeoutError
    assert exc_info.value.timeout_sec == 450
    assert "agy print_timeout" in str(exc_info.value)
    assert "conv-variant-sentinel" not in str(exc_info.value)
    assert exc_info.value.partial_output == "agy print_timeout without response"


@pytest.mark.parametrize("empty_response", ["", "   \n\t  ", None, "<MISSING>"])
def test_antigravity_fix_019_print_timeout_empty_whitespace_missing_response(
    tmp_path: Path, empty_response: str | None
) -> None:
    """Empty, whitespace, None, or missing response on print_timeout yields fixed diagnostic."""
    envelope: dict[str, Any] = {
        "status": "SUCCESS",
        "finished_reason": "print_timeout",
    }
    if empty_response != "<MISSING>":
        envelope["response"] = empty_response

    def fake_runner(argv: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            argv, 0, stdout=_run_152_ndjson_stdout(envelope), stderr=""
        )

    runner = AntigravityRunner(agy_bin="agy", coding_timeout_sec=300, runner_fn=fake_runner)
    req = CodingRequest(
        run_id="run-empty-to",
        spec=_sample_spec(),
        worktree_path=tmp_path,
        base_sha="0" * 40,
    )
    with pytest.raises(RunnerTimeoutError) as exc_info:
        runner.run_coding(req, [])

    assert exc_info.value.partial_output == "agy print_timeout without response"
    assert "run-152-init-sentinel" not in exc_info.value.partial_output
    assert "tool-payload-sentinel" not in exc_info.value.partial_output


def test_antigravity_fix_019_print_timeout_partial_output_redaction_and_bounding(
    tmp_path: Path,
) -> None:
    """Non-empty response on print_timeout is redacted before bounding to 2,400 chars tail-first."""
    req = CodingRequest(
        run_id="run-partial-to",
        spec=_sample_spec(),
        worktree_path=tmp_path,
        base_sha="0" * 40,
    )

    # 1. Short progress survives intact (with secret redacted) and stays out of exception text
    short_secret = "ghp_" + "1234567890abcdef123456"
    short_response = f"Patched retry loop using token {short_secret} before timeout."

    def short_runner(argv: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        envelope = {
            "status": "SUCCESS",
            "finished_reason": "print_timeout",
            "response": f"  {short_response}  ",
        }
        return subprocess.CompletedProcess(
            argv, 0, stdout=_run_152_ndjson_stdout(envelope), stderr=""
        )

    runner_short = AntigravityRunner(agy_bin="agy", coding_timeout_sec=300, runner_fn=short_runner)
    with pytest.raises(RunnerTimeoutError) as exc_short:
        runner_short.run_coding(req, [])

    assert "Patched retry loop" in exc_short.value.partial_output
    assert "[REDACTED]" in exc_short.value.partial_output
    assert short_secret not in exc_short.value.partial_output
    assert "Patched retry loop" not in str(exc_short.value)
    assert short_secret not in str(exc_short.value)

    # 2. Oversized response with credentials is redacted first, bounded <= 2,400 chars, tail kept
    bearer_secret = "Bearer " + "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9"
    url_secret = "https://alice:supersecretpass@git.example.com/org/repo.git"
    openai_secret = "sk-proj-" + "abcdefghijklmnopqrstuvwxyz012345"
    tail_sentinel = "TAIL-PROGRESS-SENTINEL-LINE-999"
    oversized_response = (
        f"HEAD-LINE auth={bearer_secret}\n"
        + "\n".join(f"progress line {i}: " + ("x" * 60) for i in range(60))
        + f"\nclone={url_secret}\napi={openai_secret}\n{tail_sentinel}"
    )
    assert len(oversized_response) > 4000

    def big_runner(argv: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        envelope = {
            "status": "SUCCESS",
            "finished_reason": "print_timeout",
            "response": oversized_response,
        }
        return subprocess.CompletedProcess(
            argv, 0, stdout=_run_152_ndjson_stdout(envelope), stderr=""
        )

    runner_big = AntigravityRunner(agy_bin="agy", coding_timeout_sec=300, runner_fn=big_runner)
    with pytest.raises(RunnerTimeoutError) as exc_big:
        runner_big.run_coding(req, [])

    partial = exc_big.value.partial_output
    assert len(partial) <= 2400
    assert tail_sentinel in partial
    assert "[REDACTED]" in partial
    for secret in ("eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9", "alice:supersecretpass", openai_secret):
        assert secret not in partial
        assert secret not in str(exc_big.value)
    assert tail_sentinel not in str(exc_big.value)


@pytest.mark.parametrize(
    ("review_mode", "structured_payload"),
    [
        (
            ReviewMode.FULL,
            {"summary": "Looks clean.", "findings": []},
        ),
        (
            ReviewMode.SKEPTIC_VERIFY,
            {
                "summary": "Verified.",
                "verdicts": [
                    {
                        "finding_id": "run-1-r0-f1",
                        "confirmed": True,
                        "adjusted_severity": None,
                        "rationale": "Confirmed issue.",
                    }
                ],
            },
        ),
        (
            ReviewMode.LEDGER_AUDIT,
            {
                "summary": "Audited.",
                "resolutions": [
                    {
                        "finding_id": "run-1-r0-f1",
                        "status": "resolved",
                        "rationale": "Fixed in commit.",
                        "anchors": [],
                    }
                ],
            },
        ),
    ],
)
@pytest.mark.parametrize("include_structured", [False, True])
def test_antigravity_fix_019_review_modes_print_timeout_precedes_parsing_and_cleans_patch(
    tmp_path: Path,
    review_mode: ReviewMode,
    structured_payload: dict[str, Any],
    include_structured: bool,
) -> None:
    """print_timeout raises RunnerTimeoutError before structured parsing across review modes."""
    spec = _sample_spec()
    large_diff = ("+line_for_patch_file_" + ("z" * 100) + "\n") * 1000
    seen_patches: list[Path] = []

    def timeout_review_runner(
        argv: list[str], *, input: str = "", **_kwargs: Any
    ) -> subprocess.CompletedProcess[str]:
        prompt_text = json.loads(input)["message"]["content"]
        for line in prompt_text.splitlines():
            if "Full Diff Patch File (read-only, outside worktree):" in line:
                patch_path = Path(line.split("`")[1])
                seen_patches.append(patch_path)
                assert patch_path.exists()
        envelope: dict[str, Any] = {
            "status": "SUCCESS",
            "response": "",
            "finished_reason": "print_timeout",
        }
        if include_structured:
            envelope["structured_output"] = structured_payload
        return subprocess.CompletedProcess(
            argv, 0, stdout=_run_152_ndjson_stdout(envelope), stderr=""
        )

    req = ReviewRequest(
        run_id="run-rev-to",
        spec=spec,
        worktree_path=tmp_path,
        base_sha="a" * 40,
        prev_head_sha="b" * 40,
        head_sha="c" * 40,
        round_num=1,
        diff_text=large_diff,
        delta_diff_text=large_diff,
        changed_files=["forgecruise/hosts/github.py"],
        delta_changed_files=["forgecruise/hosts/github.py"],
        review_mode=review_mode,
        timeout_sec=900,
    )

    runner_to = AntigravityRunner(
        agy_bin="agy",
        runner_fn=timeout_review_runner,
        allow_shell_inspection=False,
    )
    with pytest.raises(RunnerTimeoutError) as exc_info:
        runner_to.run_review(req)

    assert type(exc_info.value) is RunnerTimeoutError
    assert exc_info.value.timeout_sec == 900
    assert "agy print_timeout" in str(exc_info.value)
    assert exc_info.value.partial_output == "agy print_timeout without response"
    assert len(seen_patches) == 1
    assert not seen_patches[0].exists()

    # Ordinary structured success without finished_reason="print_timeout" still parses cleanly
    def ok_review_runner(argv: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        envelope = {
            "status": "SUCCESS",
            "response": "",
            "structured_output": structured_payload,
        }
        return subprocess.CompletedProcess(argv, 0, stdout=_stream_json_stdout(envelope), stderr="")

    runner_ok = AntigravityRunner(agy_bin="agy", runner_fn=ok_review_runner)
    res_ok = runner_ok.run_review(req)
    assert res_ok.summary == structured_payload["summary"]
    if review_mode == ReviewMode.FULL:
        assert res_ok.passed is True
    elif review_mode == ReviewMode.SKEPTIC_VERIFY:
        assert len(res_ok.verdicts) == 1
    else:
        assert len(res_ok.ledger_resolutions) == 1


@pytest.mark.parametrize("empty_response", ["", "   \n\t  ", None, "<MISSING>"])
def test_antigravity_fix_019_clean_empty_coding_success_omits_raw_stream(
    tmp_path: Path, empty_response: str | None
) -> None:
    """Clean empty coding response returns default summary and empty output_log without NDJSON."""
    envelope: dict[str, Any] = {
        "conversation_id": "conv-clean-empty",
        "status": "SUCCESS",
    }
    if empty_response != "<MISSING>":
        envelope["response"] = empty_response

    def fake_runner(argv: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            argv, 0, stdout=_run_152_ndjson_stdout(envelope), stderr=""
        )

    runner = AntigravityRunner(agy_bin="agy", runner_fn=fake_runner)
    res = runner.run_coding(
        CodingRequest(
            run_id="run-clean-empty",
            spec=_sample_spec(),
            worktree_path=tmp_path,
            base_sha="0" * 40,
        ),
        [],
    )
    assert res.summary == "Antigravity coding completed"
    assert res.output_log == ""
    assert "init" not in res.summary
    assert "conv-run-152-sentinel" not in res.summary


def test_antigravity_fix_019_multiline_coding_summary_and_zero_false_positives(
    tmp_path: Path,
) -> None:
    """Multiline coding keeps 160-char first line & PR notes; non-timeout mentions do not raise."""
    spec = _sample_spec()
    req = CodingRequest(
        run_id="run-clean-multi",
        spec=spec,
        worktree_path=tmp_path,
        base_sha="0" * 40,
    )

    # 1. Multiline response: first stripped non-empty line capped at 160 chars + full PR notes kept
    long_first_line = "Implemented jittered backoff " + ("A" * 200)
    pr_notes_block = (
        "```forgecruise-pr-notes\n"
        '{"eli5": "Added retry backoff.", "what_changed": ["Updated retry loop"]}\n'
        "```"
    )
    full_response = f"\n  \n  {long_first_line}  \nSecond detail line.\n{pr_notes_block}\n"

    def multi_runner(argv: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        envelope = {"status": "SUCCESS", "response": full_response}
        return subprocess.CompletedProcess(argv, 0, stdout=_stream_json_stdout(envelope), stderr="")

    res_multi = AntigravityRunner(agy_bin="agy", runner_fn=multi_runner).run_coding(req, [])
    assert res_multi.summary == long_first_line[:160]
    assert len(res_multi.summary) == 160
    assert pr_notes_block in res_multi.output_log
    assert "Second detail line." in res_multi.output_log

    # 2. Zero false positives when response/stderr/earlier stream mention timeout or unknown reason
    false_positive_cases: list[tuple[str, str]] = [
        # Response text mentions "print timeout" and "print_timeout"
        (
            _stream_json_stdout(
                {
                    "status": "SUCCESS",
                    "response": "Fixed print timeout and print_timeout handling in adapter.",
                }
            ),
            "",
        ),
        # stderr mentions "print timeout" on clean exit-0 success
        (
            _stream_json_stdout({"status": "SUCCESS", "response": "Completed cleanly."}),
            "warning: --print-timeout print timeout flag notice",
        ),
        # Earlier stream event mentions print_timeout before clean terminal result event
        (
            "\n".join(
                json.dumps(ev)
                for ev in (
                    {"event": "init", "init": {"note": "print timeout"}},
                    {
                        "event": "step_update",
                        "step_update": {
                            "text_delta": "checking print timeout",
                            "finished_reason": "print_timeout",
                        },
                    },
                    {
                        "event": "result",
                        "result": {
                            "status": "SUCCESS",
                            "response": "Finished after inspecting timeout logic.",
                        },
                    },
                )
            )
            + "\n",
            "",
        ),
        # Unknown/absent finished_reason values must NOT map to RunnerTimeoutError
        (
            _stream_json_stdout(
                {
                    "status": "SUCCESS",
                    "response": "Done with stop reason.",
                    "finished_reason": "stop",
                }
            ),
            "",
        ),
        (
            _stream_json_stdout(
                {
                    "status": "SUCCESS",
                    "response": "Done with max_turns.",
                    "finished_reason": "max_turns",
                }
            ),
            "",
        ),
    ]

    for idx, (stdout_payload, stderr_payload) in enumerate(false_positive_cases):

        def clean_runner(
            argv: list[str],
            out: str = stdout_payload,
            err: str = stderr_payload,
            **_kwargs: Any,
        ) -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess(argv, 0, stdout=out, stderr=err)

        res = AntigravityRunner(agy_bin="agy", runner_fn=clean_runner).run_coding(req, [])
        assert res.summary, f"Case {idx} should succeed without raising RunnerTimeoutError"
        assert res.output_log, f"Case {idx} should preserve response text"


def test_antigravity_fix_021_policy_refusal_classification_and_false_positive_guards(
    tmp_path: Path,
) -> None:
    """Antigravity classifies explicit terminal refusal metadata before availability heuristics."""
    spec = _sample_spec()
    review_req = ReviewRequest(
        run_id="run-021-agy-ref",
        spec=spec,
        worktree_path=tmp_path,
        base_sha="a" * 40,
        head_sha="b" * 40,
        diff_text="+x = 1\n",
        changed_files=["forgecruise/hosts/github.py"],
    )

    # 1. Explicit terminal provider refusal envelopes & terminal error events
    refusal_cases: list[tuple[int, str, str]] = [
        # Exit-0 SUCCESS envelope with SAFETY finished_reason
        (
            0,
            _stream_json_stdout(
                {
                    "status": "SUCCESS",
                    "response": "",
                    "finished_reason": "SAFETY",
                }
            ),
            "",
        ),
        # Exit-0 SUCCESS envelope with PROHIBITED_CONTENT finished_reason
        (
            0,
            _stream_json_stdout(
                {
                    "status": "SUCCESS",
                    "response": "partial",
                    "finished_reason": "PROHIBITED_CONTENT",
                }
            ),
            "",
        ),
        # Exit-0 ERROR envelope with content_policy_violation + 403 Forbidden message
        (
            0,
            _stream_json_stdout(
                {
                    "status": "ERROR",
                    "error": {
                        "code": "content_policy_violation",
                        "message": "HTTP 403 Forbidden: safety block",
                    },
                }
            ),
            "",
        ),
        # Exit-0 ERROR envelope with gRPC details[*].reason = PROHIBITED_CONTENT
        (
            0,
            _stream_json_stdout(
                {
                    "status": "ERROR",
                    "error": {
                        "code": 400,
                        "status": "INVALID_ARGUMENT",
                        "message": "403 forbidden by policy",
                        "details": [{"reason": "PROHIBITED_CONTENT"}],
                    },
                }
            ),
            "",
        ),
        # Exit-0 REFUSED status
        (
            0,
            _stream_json_stdout({"status": "REFUSED", "error": "blocked"}),
            "",
        ),
        # Nonzero exit with terminal {"event": "error"} policy refusal
        (
            1,
            "\n".join(
                json.dumps(ev)
                for ev in (
                    {"event": "init", "init": {"tools": ["view_file"]}},
                    {
                        "event": "error",
                        "error": {"code": "policy_refusal", "message": "403 Forbidden"},
                    },
                )
            )
            + "\n",
            "",
        ),
        # Nonzero exit with standalone validated JSON provider error object on stderr
        (
            1,
            "",
            json.dumps(
                {
                    "error": {
                        "code": "safety_violation",
                        "message": "403 Forbidden: blocked by safety policy",
                    }
                }
            ),
        ),
    ]

    for rc, out, err in refusal_cases:
        runner = AntigravityRunner(
            agy_bin="agy",
            runner_fn=lambda argv, r=rc, o=out, e=err, **_kw: subprocess.CompletedProcess(
                argv, r, o, e
            ),
        )
        with pytest.raises(RunnerPolicyRefusalError) as exc_info:
            runner.run_review(review_req)
        assert type(exc_info.value) is RunnerPolicyRefusalError
        assert len(str(exc_info.value)) <= MAX_RUNNER_DIAGNOSTIC_CHARS

    # 2. Generic stderr refusal phrases MUST NOT trigger RunnerPolicyRefusalError
    for stderr_phrase, expected_type in (
        ("Request refused due to safety policy", RunnerExecutionError),
        ("HTTP 403 Forbidden: content_policy_violation", RunnerUnavailableError),
        ("I cannot assist with that request", RunnerExecutionError),
    ):
        runner_p = AntigravityRunner(
            agy_bin="agy",
            runner_fn=lambda argv, e=stderr_phrase, **_kw: subprocess.CompletedProcess(
                argv, 1, "", e
            ),
        )
        with pytest.raises(RunnerExecutionError) as exc_p:
            runner_p.run_review(review_req)
        assert type(exc_p.value) is expected_type

    # 3. Earlier non-terminal step_update refusal + review findings quoting refusal metadata
    #    MUST NOT trigger RunnerPolicyRefusalError
    safe_ndjson = (
        "\n".join(
            json.dumps(ev)
            for ev in (
                {"event": "init", "init": {"note": "SAFETY PROHIBITED_CONTENT"}},
                {
                    "event": "step_update",
                    "step_update": {
                        "step_type": "tool_result",
                        "finished_reason": "SAFETY",
                        "text_delta": "policy_refusal",
                    },
                },
                {
                    "event": "result",
                    "result": {
                        "status": "SUCCESS",
                        "finished_reason": "stop",
                        "response": '{"summary":"Checked SAFETY refusal path.","findings":[]}',
                        "structured_output": {
                            "summary": "Checked SAFETY and content_policy_violation refusal path.",
                            "findings": [
                                {
                                    "severity": "minor",
                                    "category": "correctness",
                                    "file_path": "forgecruise/hosts/github.py",
                                    "line": 10,
                                    "title": "Mention policy_refusal in docs",
                                    "detail": "Document PROHIBITED_CONTENT handling.",
                                }
                            ],
                        },
                    },
                },
            )
        )
        + "\n"
    )
    res_safe = AntigravityRunner(
        agy_bin="agy",
        runner_fn=lambda argv, **_kw: subprocess.CompletedProcess(argv, 0, safe_ndjson, ""),
    ).run_review(review_req)
    assert res_safe.passed is True
    assert len(res_safe.findings) == 1


def test_antigravity_fix_021_bounded_diagnostics_timeout_partial_and_untruncated_review(
    tmp_path: Path,
) -> None:
    """Antigravity bounds error text & timeout partials independently <=512 without stream leaks."""
    spec = _sample_spec()
    coding_req = CodingRequest(
        run_id="run-021-agy-diag",
        spec=spec,
        worktree_path=tmp_path,
        base_sha="0" * 40,
        timeout_sec=600,
    )
    review_req = ReviewRequest(
        run_id="run-021-agy-diag",
        spec=spec,
        worktree_path=tmp_path,
        base_sha="0" * 40,
        head_sha="1" * 40,
        diff_text="+x = 1\n",
        changed_files=["forgecruise/hosts/github.py"],
    )

    secret_gh = "ghp_" + "1234567890abcdef123456"
    secret_openai = "sk-proj-" + "abcdefghijklmnopqrstuvwxyz012345"
    init_sentinel = "AGY-RUN-094-GIANT-INIT-SENTINEL"

    # 1. Timeout with giant init stream + safe assistant step_update delta + secret
    giant_init = json.dumps(
        {
            "event": "init",
            "conversation_id": "conv-to-094",
            "init": {
                "sentinel": init_sentinel,
                "secret": secret_gh,
                "tools": [{"name": f"tool_{i}", "schema": "X" * 200} for i in range(40)],
            },
        }
    )
    assistant_step = json.dumps(
        {
            "event": "step_update",
            "step_update": {
                "step_type": "agent_response",
                "text_delta": (
                    f"HEAD_PROGRESS {secret_openai}\n"
                    + ("working line " + ("w" * 40) + "\n") * 30
                    + "TAIL_SAFE_PROGRESS"
                ),
            },
        }
    )
    timeout_stream = f"{giant_init}\n{assistant_step}\n"

    def _timeout_fn(argv: list[str], *, timeout: int, **_kw: Any) -> Any:
        assert timeout == 630
        raise subprocess.TimeoutExpired(
            cmd=argv, timeout=timeout, output=timeout_stream, stderr=f"err {secret_gh}"
        )

    with pytest.raises(RunnerTimeoutError) as exc_to:
        AntigravityRunner(agy_bin="agy", runner_fn=_timeout_fn).run_coding(coding_req, [])
    assert exc_to.value.timeout_sec == 600
    assert len(str(exc_to.value)) <= MAX_RUNNER_DIAGNOSTIC_CHARS
    assert len(exc_to.value.partial_output) <= MAX_RUNNER_DIAGNOSTIC_CHARS
    assert exc_to.value.__cause__ is None
    assert exc_to.value.__context__ is None
    assert init_sentinel not in exc_to.value.partial_output
    assert init_sentinel not in str(exc_to.value)
    assert secret_gh not in exc_to.value.partial_output
    assert secret_openai not in exc_to.value.partial_output
    assert "TAIL_SAFE_PROGRESS" in exc_to.value.partial_output

    # 2. Exit-0 missing terminal result event after giant init stream -> zero raw stream leak
    with pytest.raises(RunnerExecutionError) as exc_missing:
        AntigravityRunner(
            agy_bin="agy",
            runner_fn=lambda argv, **_kw: subprocess.CompletedProcess(
                argv, 0, f"{giant_init}\n", ""
            ),
        ).run_coding(coding_req, [])
    assert len(str(exc_missing.value)) <= MAX_RUNNER_DIAGNOSTIC_CHARS
    assert "without a terminal result event" in str(exc_missing.value)
    assert init_sentinel not in str(exc_missing.value)
    assert secret_gh not in str(exc_missing.value)

    # 3. Successful large review payload (>2000 chars) stays completely UNTRUNCATED
    long_detail = "Detailed review analysis: " + ("R" * 2400) + " END_DETAIL"
    big_struct = {
        "summary": "Comprehensive review " + ("S" * 600) + " END_SUMMARY",
        "findings": [
            {
                "severity": "major",
                "category": "correctness",
                "file_path": "forgecruise/hosts/github.py",
                "line": 15,
                "title": "Large payload preserved",
                "detail": long_detail,
            }
        ],
    }
    res_big = AntigravityRunner(
        agy_bin="agy",
        runner_fn=lambda argv, **_kw: subprocess.CompletedProcess(
            argv,
            0,
            _stream_json_stdout(
                {
                    "status": "SUCCESS",
                    "response": json.dumps(big_struct),
                    "structured_output": big_struct,
                }
            ),
            "",
        ),
    ).run_review(review_req)
    assert len(res_big.summary) > 600
    assert res_big.summary.endswith("END_SUMMARY")
    assert res_big.findings[0].detail == long_detail
    assert len(res_big.output_log) > 3000


def test_fix_021_run_094_giant_init_stream_nonzero_persisted_bounded_in_runtime_store(
    temp_repo: Path, tmp_path: Path
) -> None:
    """Verify run-094 giant init-stream nonzero failure stays bounded & clean in RuntimeStore."""
    from forgecruise.config import HostKind, ProjectConfig
    from forgecruise.engine import WorkflowEngine
    from forgecruise.hosts.local import LocalGitAdapter
    from forgecruise.models import RunPhase, StepKind, StepStatus
    from forgecruise.runners.codex import CodexRunner
    from forgecruise.runners.mock import MockRunner
    from forgecruise.specs import FilesystemSpecStore
    from forgecruise.store import RuntimeStore
    from forgecruise.workspace import GitWorktreeSandbox

    secret_gh = "ghp_" + "run094secretabcdef123456"
    secret_openai = "sk-proj-" + "run094secret0123456789abcdefgh"
    init_sentinel = "RUN-094-GIANT-INIT-PAYLOAD-SENTINEL"

    giant_agy_init = (
        json.dumps(
            {
                "event": "init",
                "conversation_id": "conv-run-094",
                "init": {
                    "cwd": "/workspace/run-094",
                    "sentinel": init_sentinel,
                    "env_token": secret_gh,
                    "api_key": secret_openai,
                    "tools": [{"name": f"tool_{i}", "desc": "T" * 400} for i in range(60)],
                },
            }
        )
        + "\n"
    )
    assert len(giant_agy_init) > 20_000

    giant_codex_stream = (
        "\n".join(
            json.dumps(ev)
            for ev in (
                {"type": "thread.started", "thread_id": "t-run-094"},
                {
                    "type": "item.completed",
                    "item": {
                        "type": "command_execution",
                        "text": f"{init_sentinel} {secret_gh} {secret_openai} " + ("C" * 20_000),
                    },
                },
            )
        )
        + "\n"
    )

    for label, coding_runner in (
        (
            "antigravity",
            AntigravityRunner(
                agy_bin="agy",
                runner_fn=lambda argv, **_kw: subprocess.CompletedProcess(
                    argv, 1, giant_agy_init, ""
                ),
            ),
        ),
        (
            "codex",
            CodexRunner(
                codex_bin="codex",
                runner_fn=lambda argv, **_kw: subprocess.CompletedProcess(
                    argv, 1, giant_codex_stream, ""
                ),
            ),
        ),
    ):
        cfg = ProjectConfig(
            host=HostKind.LOCAL,
            default_branch="main",
            default_verify_cmd="true",
        )
        spec_store = FilesystemSpecStore(temp_repo / "specs", repo_root=temp_repo)
        spec_store.ensure_dirs()
        spec = spec_store.create_spec(
            kind=SpecKind.FIX,
            slug=f"run-094-{label}",
            title=f"Run 094 bounded failure ({label})",
            target_branch="main",
            spec_review=False,
            allowed_paths=["app/"],
        )
        spec_store.mark_ready(spec.id)
        db_path = tmp_path / f"runtime-{label}.db"
        with RuntimeStore(db_path) as store:
            sandbox = GitWorktreeSandbox(
                temp_repo,
                protected_paths=cfg.protected_paths,
                worktrees_root=tmp_path / f"wt-{label}",
                state_dir=tmp_path / f"state-{label}",
            )
            engine = WorkflowEngine(
                repo_root=temp_repo,
                config=cfg,
                spec_store=spec_store,
                store=store,
                sandbox=sandbox,
                runner=coding_runner,
                review_runner=MockRunner(),
                host=LocalGitAdapter(temp_repo, store),
            )
            run = engine.execute_spec(spec_store.get_spec(spec.id))
            assert run.phase == RunPhase.NEEDS_HUMAN

            persisted_run = store.get_run(run.id)
            assert persisted_run is not None
            steps = store.list_steps(run.id)
            coding_steps = [s for s in steps if s.kind == StepKind.CODING]
            assert len(coding_steps) == 1
            step = coding_steps[0]
            assert step.status == StepStatus.FAILED

            # Persisted summary, output_excerpt, and run.status_reason all stay bounded & clean
            assert len(step.summary) <= MAX_RUNNER_DIAGNOSTIC_CHARS + 32
            assert len(step.output_excerpt) <= MAX_RUNNER_DIAGNOSTIC_CHARS
            assert len(persisted_run.status_reason) <= MAX_RUNNER_DIAGNOSTIC_CHARS + 32
            for field_text in (step.summary, step.output_excerpt, persisted_run.status_reason):
                assert init_sentinel not in field_text
                assert secret_gh not in field_text
                assert secret_openai not in field_text
                assert '"event": "init"' not in field_text
                assert '"event":"init"' not in field_text
                assert '"thread.started"' not in field_text
