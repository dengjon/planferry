"""Focused regression tests for REFACTOR-013 unified primitives and decoupled control paths."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from forgecruise._safe_files import (
    atomic_write_json_checked,
    read_bytes_nofollow,
    read_json_nofollow,
)
from forgecruise.detect import RunnerCapabilities, normalize_runner_name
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
    StepStatus,
    TelemetryReport,
    TimelineStep,
)
from forgecruise.ops.harness_brief import (
    EngineDriftStatus,
    HarnessEvaluationBrief,
    TransientInterruptionSummary,
    _enforce_brief_byte_budget,
    _is_transient_interruption,
    _serialized_size_bytes,
)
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
