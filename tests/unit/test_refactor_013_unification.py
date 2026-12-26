"""Focused regression tests for REFACTOR-013 unified primitives and decoupled control paths."""

from __future__ import annotations

import os
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from forgecruise import detect
from forgecruise._safe_files import (
    atomic_write_bytes_nofollow,
    atomic_write_json_checked,
    read_bytes_nofollow,
    read_json_nofollow,
    validate_state_file_target,
)
from forgecruise.detect import (
    RunnerCapabilities,
    _has_python_src_layout,
    _resolve_git_branch_state,
    check_python_import_shadowing,
    detect_solo_environment,
    normalize_runner_name,
)
from forgecruise.models import (
    ControlIntent,
    ControlIntentKind,
    ControlIntentStatus,
    NeedsHumanGate,
    RunPhase,
    RunRecord,
    SpecContract,
    SpecKind,
    SpecStatus,
    StepKind,
    StepOutcomeCode,
    StepStatus,
    TelemetryReport,
    TimelineStep,
)
from forgecruise.ops.evaluator import SubprocessHarnessEvaluator
from forgecruise.ops.harness_brief import (
    EngineDriftStatus,
    HarnessEvaluationBrief,
    TransientInterruptionSummary,
    _enforce_brief_byte_budget,
    _is_transient_interruption,
    _serialized_size_bytes,
)
from forgecruise.runners._protocol import RunnerExecutionError
from forgecruise.scheduler import ConcurrentScheduler, ScheduledProject
from forgecruise.solo import evaluate_solo_trust_requirement
from forgecruise.solo_store import SoloTrustRecord


def test_safe_files_nofollow_rejects_symlinks_and_oversize_json(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    target = state_dir / "state.json"
    atomic_write_json_checked(target, {"ok": True, "count": 3}, state_dir=state_dir)

    parsed, exists, err = read_json_nofollow(target)
    assert exists is True
    assert err is None
    assert parsed == {"ok": True, "count": 3}

    # Oversize JSON fails closed without reading unbounded data.
    parsed_big, exists_big, err_big = read_json_nofollow(target, max_bytes=8)
    assert parsed_big is None
    assert exists_big is True
    assert err_big is not None and "exceeds maximum allowed size" in err_big

    # Symlink reads and writes both fail closed.
    link = state_dir / "link.json"
    link.symlink_to(target)
    raw, link_exists, link_err = read_bytes_nofollow(link)
    assert raw is None
    assert link_exists is True
    assert link_err is not None and "symlink" in link_err.lower()

    with pytest.raises(ValueError, match="symlink"):
        atomic_write_json_checked(link, {"ok": False}, state_dir=state_dir)


def test_unified_solo_trust_and_runner_alias_normalization(tmp_path: Path) -> None:
    common_dir = tmp_path / ".git"
    common_dir.mkdir()
    assert normalize_runner_name("AGY") == "antigravity"
    assert normalize_runner_name("  codex ") == "codex"

    trust = SoloTrustRecord(
        repo_common_dir=str(common_dir),
        verify_cmd_source="pyproject.toml",
        verify_cmd="pytest -q",
        verify_config_fingerprint="fp-123",
        coding_runner="agy",
        review_runner="codex",
    )
    caps = {
        "antigravity": RunnerCapabilities(
            runner="antigravity", available=True, requires_explicit_consent=True
        ),
        "codex": RunnerCapabilities(runner="codex", available=True, supports_readonly_review=True),
    }

    matched = evaluate_solo_trust_requirement(
        repo_common_dir=common_dir,
        trust_record=trust,
        capabilities=caps,
        coding_runner="antigravity",
        review_runner="codex",
        verify_cmd="pytest -q",
        verify_cmd_source="pyproject.toml",
        verify_config_fingerprint="fp-123",
    )
    assert matched.trust_matched is True
    assert matched.matched_record == trust
    assert matched.is_repo_sourced_verify is True
    assert matched.needs_runner_consent is True

    mismatched = evaluate_solo_trust_requirement(
        repo_common_dir=common_dir,
        trust_record=trust,
        capabilities=caps,
        coding_runner="antigravity",
        review_runner="codex",
        verify_cmd="pytest -q",
        verify_cmd_source="pyproject.toml",
        verify_config_fingerprint="fp-changed",
    )
    assert mismatched.trust_matched is False
    assert mismatched.matched_record is None


def test_scheduler_approve_pr_offloads_remote_lookup_off_main_tick_loop() -> None:
    main_tid = threading.get_ident()
    lookup_tids: list[int] = []

    spec = SpecContract(
        id="FIX-001",
        title="Fix bug",
        kind=SpecKind.FIX,
        status=SpecStatus.ACTIVE,
        target_branch="main",
        allowed_paths=["src/"],
        slug="fix-bug",
    )
    run = RunRecord(
        id="run-1",
        spec_id="FIX-001",
        phase=RunPhase.NEEDS_HUMAN,
        needs_human_gate=NeedsHumanGate.AWAITING_PR_APPROVAL,
        branch_name="fc/FIX-001-fix-bug",
        target_branch="main",
        head_sha="abc123",
        pr_number=7,
    )
    intent = ControlIntent(
        id=1,
        kind=ControlIntentKind.APPROVE_PR,
        spec_id="FIX-001",
        payload={"approver": "alice", "expected_run_id": "run-1", "head_sha": "abc123"},
    )

    def _record_thread(**_kwargs: object) -> object:
        lookup_tids.append(threading.get_ident())
        return SimpleNamespace(branch_name="fc/FIX-001-fix-bug", target_branch="main")

    store = Mock()
    store.list_pending_intents.return_value = [intent]
    store.get_latest_run_for_spec.return_value = run
    store.complete_intent.return_value = True

    runtime = Mock()
    runtime.safe_get_pull_request.side_effect = _record_thread
    runtime.resolve_live_pr_head_sha.return_value = "abc123"

    engine = Mock()
    engine.store = store
    engine.runtime = runtime
    engine.spec_store.get_spec.return_value = spec
    engine.config.max_concurrent_runs = 1
    engine.config.shutdown_grace_sec = 0
    engine.approve_pr.return_value = run.model_copy(update={"phase": RunPhase.MERGED})

    proj = ScheduledProject(project_id="proj-a", engine=engine, max_concurrent_runs=1)
    scheduler = ConcurrentScheduler(projects=[proj])
    with ThreadPoolExecutor(max_workers=1) as executor:
        dispatched = scheduler._drain_control_intents(executor, lambda _: None)
    assert dispatched == 1
    assert lookup_tids and all(tid != main_tid for tid in lookup_tids)
    engine.approve_pr.assert_called_once()
    assert store.complete_intent.call_count == 0 or (
        store.complete_intent.call_args.kwargs["status"] != ControlIntentStatus.FAILED
    )


def test_harness_brief_structured_transient_and_single_pass_byte_budget() -> None:
    aborted_run = RunRecord(
        id="run-1",
        spec_id="FIX-001",
        phase=RunPhase.ABORTED,
        branch_name="fc/FIX-001",
        target_branch="main",
    )
    prose_step = TimelineStep(
        id="step-1",
        run_id="run-1",
        kind=StepKind.CODING,
        status=StepStatus.FAILED,
        summary="Agent cancelled draft and discussed SIGTERM / timeout handling in prose",
        output_excerpt="Explaining why user interrupted the demo test in module foo",
    )
    assert _is_transient_interruption(aborted_run, [prose_step]) is False

    structured_step = TimelineStep(
        id="step-2",
        run_id="run-1",
        kind=StepKind.CODING,
        status=StepStatus.FAILED,
        outcome_code="runner_timeout",
        summary="Timed out",
    )
    assert _is_transient_interruption(aborted_run, [structured_step]) is True

    brief = HarnessEvaluationBrief(
        project_id="demo",
        telemetry=TelemetryReport(),
        transient_interruptions=[
            TransientInterruptionSummary(
                run_id=f"run-{i}",
                spec_id=f"FIX-{i:03d}",
                outcome_code="timeout",
                reason_excerpt="x" * 180,
                updated_at="2026-01-01T00:00:00Z",
            )
            for i in range(25)
        ],
        engine_drift=EngineDriftStatus(watch_branch="main", remote_ref="refs/remotes/origin/main"),
    )
    bounded = _enforce_brief_byte_budget(brief, max_brief_bytes=2048)
    assert bounded.truncated is True
    assert _serialized_size_bytes(bounded) <= 2048


def test_safe_files_rejects_symlink_dirs_dotdot_and_enforces_state_dir_with_dir_mode(
    tmp_path: Path,
) -> None:
    state_dir = tmp_path / "state"
    real_sub = state_dir / "real"
    real_sub.mkdir(parents=True)
    link_sub = state_dir / "link"
    link_sub.symlink_to(real_sub)

    # f1: lexical symlink directory and '..' traversal inside state_dir must fail closed.
    with pytest.raises(ValueError, match="symlink directory"):
        validate_state_file_target(link_sub / "daemon_state.json", state_dir=state_dir)
    with pytest.raises(ValueError, match="symlink directory"):
        atomic_write_json_checked(link_sub / "daemon_state.json", {"ok": True}, state_dir=state_dir)
    with pytest.raises(ValueError, match="parent traversal"):
        validate_state_file_target(
            state_dir / "real" / ".." / "daemon_state.json", state_dir=state_dir
        )

    # f7: dir_mode must NOT bypass state_dir containment or symlink validation.
    with pytest.raises(ValueError, match="outside state directory"):
        atomic_write_bytes_nofollow(
            state_dir / ".." / "escape.json",
            b"{}\n",
            state_dir=state_dir,
            dir_mode=0o700,
        )
    with pytest.raises(ValueError, match="symlink directory"):
        atomic_write_bytes_nofollow(
            link_sub / "state.json",
            b"{}\n",
            state_dir=state_dir,
            dir_mode=0o700,
        )


@pytest.mark.parametrize(
    "code",
    [
        StepOutcomeCode.CODING_TIMEOUT,
        StepOutcomeCode.CODING_INTERRUPTED,
        StepOutcomeCode.REVIEW_TIMEOUT,
        StepOutcomeCode.REVIEW_INTERRUPTED,
        StepOutcomeCode.VERIFY_TRANSIENT_INFRA,
        StepOutcomeCode.MERGE_CANCELLED,
        StepOutcomeCode.INTERRUPTED_RECOVERY,
    ],
)
def test_harness_brief_recognizes_canonical_step_outcome_codes_and_pre_pr_recovery(
    code: StepOutcomeCode,
) -> None:
    aborted = RunRecord(
        id="run-canon",
        spec_id="FIX-002",
        phase=RunPhase.ABORTED,
        branch_name="fc/FIX-002",
        target_branch="main",
    )
    step = TimelineStep(
        id="step-canon",
        run_id="run-canon",
        kind=StepKind.CODING,
        status=StepStatus.FAILED,
        outcome_code=code.value,
        summary="",
    )
    assert _is_transient_interruption(aborted, [step], run_steps=[step]) is True

    recovery_only = TimelineStep(
        id="step-rec",
        run_id="run-canon",
        kind=StepKind.RECOVERY,
        status=StepStatus.PASSED,
        outcome_code=StepOutcomeCode.PASSED.value,
        summary="Reset interrupted pre-PR run back to ready queue.",
    )
    assert _is_transient_interruption(aborted, [], run_steps=[recovery_only]) is True


def test_detect_pep660_finder_handles_symlinks_apostrophes_and_ignores_non_mapping_strings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Symlinked repo path & apostrophe in repo directory name must still be detected.
    repo = tmp_path / "bob's repo"
    (repo / "pkg").mkdir(parents=True)
    symlink_repo = tmp_path / "repo-link"
    symlink_repo.symlink_to(repo)
    sp = repo / ".venv" / "lib" / "python3.12" / "site-packages"
    sp.mkdir(parents=True)
    (sp / "__editable___demo_finder.py").write_text(
        f'MAPPING = {{"pkg": {str(symlink_repo / "pkg")!r}}}\n',
        encoding="utf-8",
    )
    (sp / "__editable__.demo.pth").write_text("import __editable___demo_finder\n", encoding="utf-8")

    wt = tmp_path / "wt"
    wt.mkdir()
    warnings = check_python_import_shadowing(repo, worktree_path=wt)
    assert any("__editable__.demo.pth" in w for w in warnings)

    # 2. Comments/docstrings/unrelated string literals mentioning repo_root must NOT false-positive
    #    even when cwd == repo_root.
    clean_repo = tmp_path / "clean-repo"
    clean_repo.mkdir()
    clean_wt = clean_repo / ".wt" / "t1"
    clean_wt.mkdir(parents=True)
    clean_sp = clean_repo / ".venv" / "lib" / "python3.12" / "site-packages"
    clean_sp.mkdir(parents=True)
    (clean_sp / "unrelated_hook.py").write_text(
        f'"""Loaded from {clean_wt}"""\n'
        f'MSG = "Loaded from {clean_wt}"\n'
        f'MAPPING = {{"pkg": {str(clean_wt / "pkg")!r}}}\n',
        encoding="utf-8",
    )
    (clean_sp / "unrelated.pth").write_text("import unrelated_hook\n", encoding="utf-8")

    monkeypatch.chdir(clean_repo)
    assert check_python_import_shadowing(clean_repo, worktree_path=clean_wt) == []


def test_detect_src_layout_supports_pyproject_pep420_and_skips_unreadable_sibling(
    tmp_path: Path,
) -> None:
    # PEP 420 nested namespace package configured via pyproject.toml.
    repo = tmp_path / "pep420"
    (repo / "src" / "acme" / "service").mkdir(parents=True)
    (repo / "src" / "acme" / "service" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "pyproject.toml").write_text(
        '[tool.setuptools.packages.find]\nwhere = ["src"]\n',
        encoding="utf-8",
    )
    assert _has_python_src_layout(repo) is True

    # Unreadable sibling directory inside src/ must not abort scanning valid sibling packages.
    if os.geteuid() != 0:
        unreadable_repo = tmp_path / "unreadable-src"
        locked = unreadable_repo / "src" / "aaa_locked"
        valid = unreadable_repo / "src" / "zzz_valid"
        locked.mkdir(parents=True)
        valid.mkdir(parents=True)
        (valid / "mod.py").write_text("X = 1\n", encoding="utf-8")
        locked.chmod(0o000)
        try:
            assert _has_python_src_layout(unreadable_repo) is True
        finally:
            locked.chmod(0o700)


def test_detect_branch_state_rejects_non_local_symbolic_ref_and_empty_stdout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "nonlocal-head"
    repo.mkdir()
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True)
    (repo / "README.md").write_text("hi\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)
    sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()
    subprocess.run(["git", "update-ref", "refs/remotes/origin/main", sha], cwd=repo, check=True)
    subprocess.run(
        ["git", "symbolic-ref", "HEAD", "refs/remotes/origin/main"], cwd=repo, check=True
    )

    monkeypatch.setattr(
        detect,
        "probe_runner_capabilities",
        lambda kind, *, binary=None, bypass_cache=False: RunnerCapabilities(
            runner=str(kind), available=False, error="stub"
        ),
    )
    env = detect_solo_environment(repo)
    assert env.precondition_error is not None
    assert "refs/heads/" in env.precondition_error

    # Empty stdout on symbolic-ref exit 0 must be treated as detached HEAD, not "".
    def _fake_git(git_bin: str, args: list[str], *, cwd: Path, timeout_sec: float = 5.0) -> object:
        if args[:1] == ["symbolic-ref"]:
            return SimpleNamespace(returncode=0, stdout="\n", stderr="")
        return SimpleNamespace(returncode=0, stdout=f"{sha}\n", stderr="")

    monkeypatch.setattr(detect, "_run_git_readonly", _fake_git)
    branch, resolved_sha, err = _resolve_git_branch_state("git", repo, None)
    assert branch is None
    assert resolved_sha is None
    assert err is not None and "detached" in err.lower()


def test_scheduler_approve_pr_precheck_fails_on_main_thread_after_in_flight_eviction() -> None:
    main_tid = threading.get_ident()
    complete_tids: list[int] = []
    in_flight_at_complete: list[int] = []

    spec = SpecContract(
        id="FIX-010",
        title="Fix precheck",
        kind=SpecKind.FIX,
        status=SpecStatus.ACTIVE,
        target_branch="main",
        allowed_paths=["src/"],
        slug="fix-precheck",
    )
    run = RunRecord(
        id="run-10",
        spec_id="FIX-010",
        phase=RunPhase.NEEDS_HUMAN,
        needs_human_gate=NeedsHumanGate.AWAITING_PR_APPROVAL,
        branch_name="fc/FIX-010-fix-precheck",
        target_branch="main",
        head_sha="abc123",
        pr_number=10,
    )
    intent = ControlIntent(
        id=42,
        kind=ControlIntentKind.APPROVE_PR,
        spec_id="FIX-010",
        payload={"approver": "alice", "expected_run_id": "run-10", "head_sha": "abc123"},
    )

    store = Mock()
    store.list_pending_intents.return_value = [intent]
    store.get_latest_run_for_spec.return_value = run

    runtime = Mock()
    runtime.safe_get_pull_request.return_value = None  # triggers precheck failure

    engine = Mock()
    engine.store = store
    engine.runtime = runtime
    engine.spec_store.get_spec.return_value = spec
    engine.config.max_concurrent_runs = 1
    engine.config.shutdown_grace_sec = 0

    proj = ScheduledProject(project_id="proj-a", engine=engine, max_concurrent_runs=1)
    scheduler = ConcurrentScheduler(projects=[proj])

    def _record_complete(intent_id: int, *, status: ControlIntentStatus, error: str = "") -> bool:
        complete_tids.append(threading.get_ident())
        in_flight_at_complete.append(len(scheduler._in_flight))
        return True

    store.complete_intent.side_effect = _record_complete

    with ThreadPoolExecutor(max_workers=1) as executor:
        assert scheduler._drain_control_intents(executor, lambda _: None) == 1

    # Worker has finished, but main thread has not reaped yet: intent must NOT have failed yet.
    assert complete_tids == []
    assert scheduler._intents_failed == 0

    assert scheduler._reap_completed() == 1
    assert complete_tids == [main_tid]
    assert in_flight_at_complete == [0]
    assert scheduler._intents_failed == 1
    assert store.complete_intent.call_args.kwargs["status"] == ControlIntentStatus.FAILED


@pytest.mark.parametrize("runner_kind", ["codex", "antigravity"])
def test_evaluator_redacts_secrets_from_runner_failure_exceptions(runner_kind: str) -> None:
    secret_tok = "ghp_" + "0123456789abcdefghijklmnopqrstuvwxyz"
    bearer_tok = "Bearer " + "eyJhbGciOiJIUzI1NiJ9.secretpayload.sig"

    def _failing_runner(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args=[runner_kind],
            returncode=1,
            stdout="",
            stderr=f"auth error token={secret_tok} header={bearer_tok}",
        )

    caps = RunnerCapabilities(
        runner=runner_kind,
        binary=f"/usr/bin/{runner_kind}",
        available=True,
        review_flags=["--sandbox", "read-only"] if runner_kind == "codex" else ["--sandbox"],
        supports_readonly_review=True,
        requires_explicit_consent=(runner_kind == "antigravity"),
    )
    evaluator = SubprocessHarnessEvaluator(
        runner_kind=runner_kind,  # type: ignore[arg-type]
        binary=f"/usr/bin/{runner_kind}",
        runner_fn=_failing_runner,
        capabilities=caps,
    )
    brief = HarnessEvaluationBrief(
        project_id="demo",
        telemetry=TelemetryReport(),
        engine_drift=EngineDriftStatus(watch_branch="main", remote_ref="refs/remotes/origin/main"),
    )

    with pytest.raises(RunnerExecutionError) as exc_info:
        evaluator.evaluate(brief)
    msg = str(exc_info.value)
    assert secret_tok not in msg
    assert bearer_tok not in msg
    assert exc_info.value.__cause__ is None
