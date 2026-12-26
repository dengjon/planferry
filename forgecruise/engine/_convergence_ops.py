"""PR sync, head_sha CI polling, and verify evaluation helpers for `ConvergenceLoop`."""

from __future__ import annotations

import contextlib
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from forgecruise.engine._conflict_resolve import (
    ConflictResolutionOutcome,
    check_run_lease_valid,
    is_conflict_auto_resolve_eligible,
    probe_pinned_conflict,
    resolve_merge_conflict,
)
from forgecruise.engine._helpers import (
    _excerpt,
    _format_fast_verify_failure,
    _format_local_verify_failure,
    _format_verify_failure,
    call_with_optional_stop_event,
    elapsed_ms_since,
    render_pr_body,
)
from forgecruise.engine._review_ops import maybe_execute_advisory_council
from forgecruise.engine._runtime import EngineRuntime
from forgecruise.hosts.local import LocalGitAdapter
from forgecruise.models import (
    CheckStatus,
    CommandExecutionResult,
    FindingDelta,
    FindingDisposition,
    HandoffStage,
    PathBoundaryCheck,
    PullRequestInfo,
    PullRequestState,
    ReviewFinding,
    RunPhase,
    RunRecord,
    SpecContract,
    StepKind,
    StepOutcomeCode,
    StepStatus,
    TimelineStep,
    compute_spec_sha,
)
from forgecruise.ports import AgentRunner
from forgecruise.pr_report import (
    CodingPrNotes,
    PromotionMemberRow,
    PrReportContext,
)
from forgecruise.projections import redact_text
from forgecruise.review import build_issue_ledger, evaluate_convergence_progress
from forgecruise.workspace import WorkspaceError, extract_transient_verify_failure


@dataclass(frozen=True)
class ConvergenceConfig:
    """Parameterized configuration driving the single shared `ConvergenceLoop`."""

    stage: str
    handoff_stage: HandoffStage
    max_autofix_rounds: int
    verify_cmd: str
    coding_runner: AgentRunner
    review_runner: AgentRunner
    fast_verify_cmd: str | None = None
    sync_pr: bool = True
    sync_pr_after_local_checks: bool = False
    check_remote_ci: bool = True
    force_push: bool = True
    commit_round0: bool = True
    skip_review: bool = False
    verify_with_trial_merge: bool = False
    allow_autofix: bool = True
    skip_initial_local_checks: bool = False
    post_review_comments: bool = True
    pr_body: str | None = None
    pr_body_renderer: Callable[[PrReportContext], str] | None = None
    review_label: str = "Independent Review"
    commit_scope: str = "converge"
    ci_poll_attempts: int = 3
    ci_poll_sleep_sec: float = 0.25
    full_review_round: int | None = None
    expected_remote_sha: str | None = None


@dataclass(frozen=True)
class ConvergenceOutcome:
    """Result of executing `ConvergenceLoop.run()`."""

    run: RunRecord
    passed: bool
    head_sha: str
    base_sha: str
    round_num: int
    pr: PullRequestInfo | None = None
    diff_text: str = ""
    reviewed_head_sha: str | None = None
    external_merge_pr: PullRequestInfo | None = None
    force_push: bool = True


def build_promotion_member_rows(
    runtime: EngineRuntime, merged_members: Sequence[SpecContract]
) -> list[PromotionMemberRow]:
    """Collect control-plane PR/merge metadata rows for Promotion member Specs."""
    rows: list[PromotionMemberRow] = []
    for member in merged_members:
        runs = runtime.store.list_runs(spec_id=member.id, phases=[RunPhase.MERGED])
        m_run = runs[0] if runs else runtime.store.get_latest_run_for_spec(member.id)
        rows.append(
            PromotionMemberRow(
                spec_id=member.id,
                title=member.title,
                owner=member.owner,
                pr_number=m_run.pr_number if m_run is not None else None,
                merge_sha=m_run.merge_sha if m_run is not None else None,
            )
        )
    return rows


def build_pr_report_context(
    runtime: EngineRuntime,
    *,
    spec: SpecContract,
    run: RunRecord | None = None,
    branch_name: str | None = None,
    base_sha: str | None = None,
    head_sha: str | None = None,
    diff_text: str = "",
    changed_files: Sequence[str] = (),
    path_boundary_passed: bool | None = None,
    path_boundary_reason: str = "",
    stage: str = "converge",
    verify_cmd: str | None = None,
    verify_mode: str | None = None,
    verify_status: str = "pending",
    verify_exit_code: int | None = None,
    verify_duration_ms: int | None = None,
    remote_ci_status: str = "pending",
    remote_ci_summary: str = "",
    review_status: str = "pending",
    review_label: str = "Independent Review",
    review_rounds: int = 0,
    review_summary: str = "",
    review_blocking_count: int = 0,
    review_non_blocking_count: int = 0,
    review_refuted_count: int = 0,
    autofix_rounds: int = 0,
    lessons_used_in_coding: Sequence[str] | None = None,
    coding_notes: CodingPrNotes | None = None,
    is_final: bool = False,
) -> PrReportContext:
    """Build deterministic control-plane `PrReportContext` from runtime state."""
    eff_notes = coding_notes if runtime.config.pr_report.enable_coding_notes else None
    eff_lessons = (
        list(lessons_used_in_coding)
        if lessons_used_in_coding is not None
        else (list(run.lessons_used) if run is not None else [])
    )
    eff_branch = branch_name or (run.branch_name if run is not None else None)
    return PrReportContext(
        run_id=run.id if run is not None else None,
        stage=stage,
        branch_name=eff_branch,
        base_sha=base_sha if base_sha is not None else (run.base_sha if run is not None else None),
        head_sha=head_sha if head_sha is not None else (run.head_sha if run is not None else None),
        diff_text=diff_text,
        changed_files=list(changed_files),
        protected_paths=list(runtime.config.protected_paths),
        protected_target_branch=runtime.config.is_protected_branch(spec.target_branch),
        path_boundary_passed=path_boundary_passed,
        path_boundary_reason=path_boundary_reason,
        verify_cmd=verify_cmd,
        verify_status=verify_status,
        verify_exit_code=verify_exit_code,
        verify_duration_ms=verify_duration_ms,
        verify_mode=verify_mode,
        remote_ci_status=remote_ci_status,
        remote_ci_summary=remote_ci_summary,
        review_status=review_status,
        review_label=review_label,
        review_rounds=review_rounds,
        review_summary=review_summary,
        review_blocking_count=review_blocking_count,
        review_non_blocking_count=review_non_blocking_count,
        review_refuted_count=review_refuted_count,
        autofix_rounds=autofix_rounds,
        lessons_used_in_coding=eff_lessons,
        merge_strategy=runtime.resolve_merge_strategy(spec).value,
        coding_notes=eff_notes,
        is_final=is_final,
    )


def build_post_convergence_pr_context(
    runtime: EngineRuntime,
    *,
    spec: SpecContract,
    run: RunRecord,
    pr: PullRequestInfo | None,
    base_sha: str,
    head_sha: str,
    diff_text: str,
    changed_files: Sequence[str],
    round_num: int,
    stage: str,
    verify_cmd: str,
    verify_mode: str | None,
    skip_review: bool,
    review_label: str,
    check_remote_ci: bool,
    coding_notes: CodingPrNotes | None = None,
    dispatch_only: bool = False,
) -> PrReportContext:
    """Assemble post-convergence `PrReportContext` from recorded timeline steps and findings."""
    steps = runtime.store.list_steps(run.id)
    findings = runtime.store.list_findings(run.id)

    review_steps = [step for step in steps if step.kind == StepKind.REVIEW]
    verify_steps = [step for step in steps if step.kind == StepKind.VERIFY]

    if skip_review:
        review_status = "skipped"
        review_rounds = 0
        review_summary = "Skipped (integration_review: false)."
    elif review_steps:
        review_status = "dispatch_passed" if dispatch_only else "passed"
        review_rounds = len(review_steps)
        review_summary = review_steps[-1].summary
    else:
        review_status = "dispatch_passed" if dispatch_only else "passed"
        review_rounds = 1
        review_summary = "Previously verified head_sha unchanged."

    stage_key = "converge" if stage == "promotion" else stage
    other_stage_key = "dispatch" if stage_key == "converge" else "converge"
    other_stage_run_prefix = f"{run.id}-{other_stage_key}-r"
    if not skip_review and review_steps:
        final_round = review_steps[-1].round_num
        round_findings = [
            f for f in findings if f.round_num == final_round and f.delta != FindingDelta.FIXED
        ]
        stage_prefix = f"{run.id}-{stage_key}-r{final_round}-"
        other_prefix = f"{run.id}-{other_stage_key}-r{final_round}-"
        if any(f.id.startswith(stage_prefix) for f in round_findings):
            latest_findings = [f for f in round_findings if f.id.startswith(stage_prefix)]
        elif any(f.id.startswith(other_prefix) for f in round_findings):
            latest_findings = [f for f in round_findings if not f.id.startswith(other_prefix)]
        else:
            latest_findings = round_findings
    else:
        latest_findings = []
    blocking_count = sum(
        1
        for f in latest_findings
        if f.severity.blocks_merge and f.disposition == FindingDisposition.ACTIVE
    )
    scoped_all_findings = (
        [f for f in findings if not f.id.startswith(other_stage_run_prefix)]
        if any(f.id.startswith(f"{run.id}-{stage_key}-r") for f in findings)
        else findings
    )
    refuted_count = sum(
        1 for f in scoped_all_findings if f.disposition == FindingDisposition.REFUTED_BY_VERIFIER
    )
    non_blocking_count = sum(
        1
        for f in latest_findings
        if not (f.severity.blocks_merge and f.disposition == FindingDisposition.ACTIVE)
        and f.disposition != FindingDisposition.REFUTED_BY_VERIFIER
    )

    verify_duration_ms = verify_steps[-1].duration_ms if verify_steps else run.verify_ms
    verify_status = "dispatch_passed" if dispatch_only else "passed"
    if dispatch_only or not check_remote_ci or pr is None:
        remote_ci_status = "pending" if dispatch_only else "not_applicable"
        remote_ci_summary = ""
    else:
        remote_ci_status = pr.checks_status.value
        remote_ci_summary = pr.checks_summary

    return build_pr_report_context(
        runtime,
        spec=spec,
        run=run,
        base_sha=base_sha,
        head_sha=head_sha,
        diff_text=diff_text,
        changed_files=changed_files,
        path_boundary_passed=True,
        stage=stage,
        verify_cmd=verify_cmd,
        verify_mode=verify_mode,
        verify_status=verify_status,
        verify_exit_code=0,
        verify_duration_ms=verify_duration_ms,
        remote_ci_status=remote_ci_status,
        remote_ci_summary=remote_ci_summary,
        review_status=review_status,
        review_label=review_label,
        review_rounds=review_rounds,
        review_summary=review_summary,
        review_blocking_count=blocking_count,
        review_non_blocking_count=non_blocking_count,
        review_refuted_count=refuted_count,
        autofix_rounds=round_num,
        lessons_used_in_coding=run.lessons_used,
        coding_notes=coding_notes,
        is_final=not dispatch_only,
    )


def build_pre_review_pr_context(
    runtime: EngineRuntime,
    spec: SpecContract,
    run: RunRecord,
    base_sha: str,
    head_sha: str,
    diff_text: str,
    changed_files: Sequence[str],
    round_num: int,
    cfg: Any,
    coding_notes: CodingPrNotes | None = None,
) -> PrReportContext:
    """Build honest pre-review `PrReportContext` from a `ConvergenceConfig`."""
    verify_mode = (
        spec.base_sync_strategy.value
        if spec.is_promotion
        else ("trial_merge" if cfg.verify_with_trial_merge else "worktree")
    )
    return build_pr_report_context(
        runtime,
        spec=spec,
        run=run,
        base_sha=base_sha,
        head_sha=head_sha,
        diff_text=diff_text,
        changed_files=changed_files,
        path_boundary_passed=True,
        stage="promotion" if spec.is_promotion else cfg.stage,
        verify_cmd=cfg.verify_cmd,
        verify_mode=verify_mode,
        verify_status="pending",
        remote_ci_status="pending" if cfg.check_remote_ci else "not_applicable",
        review_status="skipped" if cfg.skip_review else "pending",
        review_label=cfg.review_label,
        autofix_rounds=round_num,
        lessons_used_in_coding=run.lessons_used,
        coding_notes=coding_notes,
    )


def refresh_pr_body_after_convergence(
    runtime: EngineRuntime,
    spec: SpecContract,
    outcome: Any,
    changed_files: Sequence[str],
    cfg: Any,
    coding_notes: CodingPrNotes | None = None,
) -> None:
    """Refresh an open PR body with final passed evidence without pushing."""
    pr = outcome.pr
    if pr is None or not (cfg.sync_pr and runtime.config.pr_report.refresh_after_convergence):
        return
    if cfg.pr_body_renderer is None and cfg.pr_body is not None:
        return

    verify_mode = (
        spec.base_sync_strategy.value
        if spec.is_promotion
        else ("trial_merge" if cfg.verify_with_trial_merge else "worktree")
    )
    final_ctx = build_post_convergence_pr_context(
        runtime,
        spec=spec,
        run=outcome.run,
        pr=pr,
        base_sha=outcome.base_sha,
        head_sha=outcome.head_sha,
        diff_text=outcome.diff_text,
        changed_files=changed_files,
        round_num=outcome.round_num,
        stage="promotion" if spec.is_promotion else cfg.stage,
        verify_cmd=cfg.verify_cmd,
        verify_mode=verify_mode,
        skip_review=cfg.skip_review,
        review_label=cfg.review_label,
        check_remote_ci=cfg.check_remote_ci,
        coding_notes=coding_notes,
        dispatch_only=False,
    )
    body = (
        cfg.pr_body_renderer(final_ctx)
        if cfg.pr_body_renderer is not None
        else render_pr_body(spec, ctx=final_ctx, config=runtime.config.pr_report)
    )
    try:
        runtime.host.ensure_pull_request(
            spec=spec,
            branch_name=outcome.run.branch_name,
            target_branch=spec.target_branch,
            head_sha=outcome.head_sha,
            body=body,
            force_push=False,
            refresh_number=pr.number,
        )
    except Exception as exc:
        with contextlib.suppress(Exception):
            runtime.store.append_event(
                "pr.body_refresh_failed",
                f"Non-fatal error refreshing PR #{pr.number} body after convergence: {exc}",
                spec_id=spec.id,
                run_id=outcome.run.id,
                payload={"pr_number": pr.number, "error": str(exc)},
            )


def resume_review_after_fast_verify(
    runtime: EngineRuntime,
    run: RunRecord,
    stage: str,
    prev_head_sha: str | None,
    ledger: list[ReviewFinding],
) -> tuple[str | None, list[ReviewFinding]]:
    """Recover the review baseline when Auto-Fix advanced without a review."""
    events = runtime.store.list_events_by_types(["run.needs_human"], run_ids=[run.id])
    pause = next(
        (
            e.payload
            for e in reversed(events)
            if e.payload.get("pause_revision") == run.pause_revision
        ),
        {},
    )
    if pause.get("review_stage") != stage:
        return prev_head_sha, ledger

    # A stage-aware pause records the actual baseline. An absent SHA means
    # no review yet, even if the legacy resume path inferred HEAD~1.
    baseline = pause.get("prev_head_sha")
    if not isinstance(baseline, str) or not baseline.strip():
        return None, []

    # A clean review has no findings. Select the completed review first so
    # we never revive older blockers after a clean round.
    for step in reversed(runtime.store.list_steps(run.id)):
        if (
            step.kind == StepKind.REVIEW
            and step.status in {StepStatus.PASSED, StepStatus.FAILED}
            and step.round_num < run.autofix_round
        ):
            prefix = f"{run.id}-{stage}-r{step.round_num}-"
            findings = runtime.store.list_findings(run.id, round_num=step.round_num)
            return baseline.strip(), build_issue_ledger(
                [item for item in findings if item.id.startswith(prefix)]
            )
    return prev_head_sha, ledger


def evaluate_round_path_boundary(
    runtime: EngineRuntime,
    *,
    spec: SpecContract,
    eval_spec: SpecContract,
    effective_spec_sha: str,
    run: RunRecord,
    worktree_path: Path,
    base_sha: str,
    head_sha: str,
    round_num: int,
    initial_round: int,
    first_iter: bool,
    prev_head_sha: str | None,
    cfg: Any,
    skip_next_commit: bool = False,
    boundary_spec_resolver: Callable[[str, str], tuple[SpecContract, str]] | None = None,
    boundary_spec_sha_resolver: Callable[[str, str], str] | None = None,
) -> tuple[bool, RunRecord, PathBoundaryCheck, str]:
    """Run Step-1 PathGuard, committing locally on waivable pauses for exact-SHA approval."""
    path_t0 = time.monotonic()
    boundary = runtime.sandbox.check_path_boundaries(
        worktree_path,
        base_sha,
        eval_spec,
        grant=run.boundary_approval,
        spec_sha=effective_spec_sha,
    )
    b_summary = (
        f"Path boundary check clean ({len(boundary.changed_files)} file(s))"
        if boundary.passed
        else boundary.reason
    )
    b_status = StepStatus.PASSED if boundary.passed else StepStatus.FAILED
    runtime.record_step(
        run.id,
        round_num,
        StepKind.PATH_CHECK,
        b_status,
        b_summary,
        duration_ms=elapsed_ms_since(path_t0),
        outcome_code=(
            StepOutcomeCode.PASSED.value
            if boundary.passed
            else StepOutcomeCode.BOUNDARY_VIOLATION.value
        ),
        duration_measured=True,
    )
    run = runtime.store.update_run(
        run.model_copy(update={"changed_files": boundary.changed_files, "boundary_check": boundary})
    )
    if boundary.passed:
        return True, run, boundary, head_sha

    pause_spec_sha = effective_spec_sha
    if boundary.waivable and runtime.is_worktree_retained_on_needs_human():
        if not skip_next_commit and (
            (round_num > initial_round) or (first_iter and cfg.commit_round0)
        ):
            pause_msg = (
                f"{spec.kind.value}: {spec.title} ({spec.id})"
                if round_num == 0
                else (
                    f"fix: address {cfg.commit_scope} review and verification "
                    f"feedback (round {round_num})"
                )
            )
            head_sha = runtime.sandbox.commit_all(worktree_path, pause_msg)
        else:
            head_sha = runtime.sandbox.get_head_sha(worktree_path)
        pause_eval_spec = eval_spec
        if boundary_spec_resolver is not None:
            pause_eval_spec, pause_spec_sha = boundary_spec_resolver(base_sha, head_sha)
        elif boundary_spec_sha_resolver is not None:
            pause_spec_sha = boundary_spec_sha_resolver(base_sha, head_sha)
        boundary = runtime.sandbox.check_path_boundaries(
            worktree_path,
            base_sha,
            pause_eval_spec,
            grant=run.boundary_approval,
            spec_sha=pause_spec_sha,
        )
        run = runtime.store.update_run(
            run.model_copy(
                update={
                    "head_sha": head_sha,
                    "changed_files": boundary.changed_files,
                    "boundary_check": boundary,
                }
            )
        )
        if boundary.passed:
            return True, run, boundary, head_sha
    paused = runtime.pause_path(
        spec,
        run,
        boundary.reason,
        handoff_stage=cfg.handoff_stage,
        boundary_check=boundary,
        spec_sha=pause_spec_sha,
        prev_head_sha=prev_head_sha,
        # A pending full review still has no same-stage coverage on a second pause.
        review_stage=None if cfg.full_review_round == round_num else cfg.stage,
    )
    return False, paused, boundary, head_sha


def finalize_passed_convergence(
    runtime: EngineRuntime,
    spec: SpecContract,
    eval_spec: SpecContract,
    worktree_path: Path,
    outcome: Any,
    changed_files: list[str],
    cfg: Any,
    council_plan: Any,
    skip_local: bool,
    coding_notes: CodingPrNotes | None,
    stop_event: threading.Event | None,
    prev_head_sha: str | None = None,
) -> tuple[bool, RunRecord]:
    """Run optional Advisory Council, record verification fingerprint, and refresh PR body."""
    adv_status, run = maybe_execute_advisory_council(
        runtime,
        spec,
        eval_spec,
        outcome.run,
        worktree_path,
        outcome.base_sha,
        outcome.head_sha,
        outcome.diff_text,
        changed_files,
        outcome.round_num,
        cfg,
        skip_local,
        council_plan,
        outcome.pr,
        stop_event,
        prev_head_sha,
    )
    if adv_status == "paused":
        return False, run
    fp = runtime.verification_fingerprint(
        spec,
        outcome.head_sha,
        cfg.stage,
        boundary_approval=run.boundary_approval,
        council_plan=council_plan,
    )
    runtime.store.record_verification(run.id, fp)
    pr_info = outcome.pr
    pr_head_synced = not cfg.check_remote_ci or (
        pr_info is not None and (not pr_info.head_sha or pr_info.head_sha == outcome.head_sha)
    )
    if pr_head_synced:
        refresh_pr_body_after_convergence(runtime, spec, outcome, changed_files, cfg, coding_notes)
    return True, run


def sync_pr_for_round(
    runtime: EngineRuntime,
    *,
    spec: SpecContract,
    run: RunRecord,
    worktree_path: Path,
    base_sha: str,
    head_sha: str,
    diff_text: str,
    changed_files: Sequence[str],
    round_num: int,
    cfg: Any,
    coding_notes: CodingPrNotes | None = None,
    eval_spec: SpecContract | None = None,
    spec_sha: str | None = None,
    pause_on_conflict: bool = True,
) -> tuple[bool, PullRequestInfo | None, RunRecord]:
    effective_spec_sha = spec_sha or compute_spec_sha(spec)
    recheck_t0 = time.monotonic()
    recheck = runtime.sandbox.check_path_boundaries(
        worktree_path,
        base_sha,
        eval_spec or spec,
        grant=run.boundary_approval,
        expected_head_sha=head_sha,
        spec_sha=effective_spec_sha,
    )
    if not recheck.passed:
        runtime.record_step(
            run.id,
            round_num,
            StepKind.PATH_CHECK,
            StepStatus.FAILED,
            recheck.reason,
            duration_ms=elapsed_ms_since(recheck_t0),
            outcome_code=StepOutcomeCode.BOUNDARY_VIOLATION.value,
            duration_measured=True,
        )
        return (
            False,
            None,
            runtime.pause_path(
                spec,
                run,
                recheck.reason,
                handoff_stage=cfg.handoff_stage,
                boundary_check=recheck,
                spec_sha=effective_spec_sha,
            ),
        )
    pre_ctx = build_pre_review_pr_context(
        runtime,
        spec,
        run,
        base_sha,
        head_sha,
        diff_text,
        changed_files,
        round_num,
        cfg,
        coding_notes,
    )
    if cfg.pr_body_renderer is not None:
        body = cfg.pr_body_renderer(pre_ctx)
    elif cfg.pr_body is not None:
        body = cfg.pr_body
    else:
        body = render_pr_body(spec, ctx=pre_ctx, config=runtime.config.pr_report)
    sync_t0 = time.monotonic()
    try:
        publication_host = runtime.git_ops.publish_candidate(
            worktree_path,
            run.branch_name,
            head_sha,
            force=cfg.force_push,
            expected_remote_sha=cfg.expected_remote_sha,
            handoff=runtime.handoff_enabled(),
        )
        pr = publication_host.ensure_pull_request(
            spec=spec,
            branch_name=run.branch_name,
            target_branch=spec.target_branch,
            head_sha=head_sha,
            body=body,
            force_push=cfg.force_push,
        )
    except Exception as exc:
        runtime.record_step(
            run.id,
            round_num,
            StepKind.PR_SYNC,
            StepStatus.FAILED,
            f"Failed to synchronize PR: {exc}",
            duration_ms=elapsed_ms_since(sync_t0),
            output_excerpt=_excerpt(str(exc)),
            outcome_code=StepOutcomeCode.PR_SYNC_ERROR.value,
            duration_measured=True,
        )
        return (
            False,
            None,
            runtime.pause_cb(
                spec,
                run,
                f"Failed to synchronize PR: {exc}",
                handoff_stage=cfg.handoff_stage,
                error_excerpt=str(exc),
            ),
        )

    runtime.safe_attach_worktree_reference(worktree_path, url=pr.url)
    # Bounded wait when host PR head_sha lags behind freshly pushed commit.
    if pr.head_sha and pr.head_sha != head_sha:
        polled, _failed = poll_pr_for_head_sha(
            runtime,
            spec=spec,
            run=run,
            current_pr=pr,
            expected_head_sha=head_sha,
            attempts=cfg.ci_poll_attempts,
            sleep_sec=cfg.ci_poll_sleep_sec,
        )
        if polled is not None:
            pr = polled

    head_synced = not pr.head_sha or pr.head_sha == head_sha
    # Never treat stale host `mergeable=False` as a conflict when `pr.head_sha != head_sha`.
    step_passed = pr.mergeable or not head_synced
    runtime.record_step(
        run.id,
        round_num,
        StepKind.PR_SYNC,
        StepStatus.PASSED if step_passed else StepStatus.FAILED,
        f"Synchronized PR #{pr.number} at {head_sha[:8]}",
        duration_ms=elapsed_ms_since(sync_t0),
        diff_excerpt=_excerpt(diff_text),
        outcome_code=(
            StepOutcomeCode.PASSED.value if step_passed else StepOutcomeCode.PR_MERGE_CONFLICT.value
        ),
        duration_measured=True,
    )
    run = runtime.store.update_run(
        run.model_copy(
            update={
                "head_sha": head_sha,
                "pr_number": pr.number,
                "pr_url": pr.url,
                "pr_approved": pr.approved if head_synced else False,
            }
        )
    )
    if head_synced and not pr.mergeable:
        if pause_on_conflict:
            msg = f"PR #{pr.number} has a Git merge conflict with {spec.target_branch}."
            return False, pr, runtime.pause_cb(spec, run, msg, handoff_stage=cfg.handoff_stage)
        return False, pr, run
    return True, pr, run


def poll_pr_for_head_sha(
    runtime: EngineRuntime,
    *,
    spec: SpecContract,
    run: RunRecord,
    current_pr: PullRequestInfo,
    expected_head_sha: str,
    attempts: int,
    sleep_sec: float,
) -> tuple[PullRequestInfo | None, bool]:
    """Poll host PR with bounded retries until `head_sha` catches up to `expected_head_sha`."""
    max_tries = 1 if isinstance(runtime.host, LocalGitAdapter) else max(1, attempts)
    last_pr: PullRequestInfo | None = None
    for idx in range(max_tries):
        fetched = runtime.safe_get_pull_request(
            branch_name=run.branch_name,
            pr_number=current_pr.number,
            spec_id=spec.id,
            run_id=run.id,
        )
        if fetched is not None:
            last_pr = fetched
            if (
                fetched.state == PullRequestState.MERGED
                or not fetched.head_sha
                or fetched.head_sha == expected_head_sha
            ):
                return fetched, False
        if idx + 1 < max_tries and sleep_sec > 0:
            time.sleep(sleep_sec)
    return (None, True) if last_pr is None else (last_pr, False)


def evaluate_verify_result(
    runtime: EngineRuntime,
    *,
    cmd_res: CommandExecutionResult,
    refreshed_pr: PullRequestInfo | None,
    head_sha: str,
    verify_cmd: str,
    check_remote_ci: bool,
) -> tuple[bool, str, str, PullRequestInfo | None]:
    """Assemble local verify + same-SHA CI outcomes independently of `pr.mergeable` (LES-003)."""
    if refreshed_pr is None or not check_remote_ci:
        ok = cmd_res.succeeded
        fail = _format_local_verify_failure(cmd_res) if not ok else ""
        summary = (
            f"Local verification passed ({verify_cmd})"
            if ok
            else f"Local verification failed (exit={cmd_res.exit_code})"
        )
        return ok, fail, summary, refreshed_pr

    synced = not refreshed_pr.head_sha or refreshed_pr.head_sha == head_sha
    eff_pr = (
        refreshed_pr
        if synced
        else refreshed_pr.model_copy(
            update={
                "checks_status": CheckStatus.PENDING,
                "checks_summary": (
                    f"Host PR head_sha ({refreshed_pr.head_sha[:8]}) lags behind "
                    f"pushed commit ({head_sha[:8]})."
                ),
            }
        )
    )
    ci_failed = synced and eff_pr.checks_status == CheckStatus.FAILED
    ok = cmd_res.succeeded and not ci_failed
    ci_log = runtime.fetch_remote_ci_log(eff_pr, fallback_head_sha=head_sha) if ci_failed else ""
    fail = _format_verify_failure(cmd_res, eff_pr, remote_ci_log=ci_log) if not ok else ""
    summary = (
        f"Verification passed ({verify_cmd}) and host checks {eff_pr.checks_status.value}"
        if ok
        else f"Verification failed (exit={cmd_res.exit_code}, checks={eff_pr.checks_status.value})"
    )
    return ok, fail, summary, eff_pr


def execute_verify_and_ci(
    runtime: EngineRuntime,
    *,
    spec: SpecContract,
    eval_spec: SpecContract,
    run: RunRecord,
    worktree_path: Path,
    base_sha: str,
    head_sha: str,
    last_diff: str,
    changed_files: Sequence[str],
    round_num: int,
    current_pr: PullRequestInfo | None,
    skip_local: bool,
    cfg: Any,
    coding_notes: CodingPrNotes | None = None,
    spec_sha: str | None = None,
    stop_event: threading.Event | None = None,
) -> tuple[str, RunRecord, PullRequestInfo | None, str]:
    """Run local verify + head_sha-aligned remote CI check, strictly separated from conflicts."""
    run = runtime.set_run_phase(run, RunPhase.VERIFYING)
    verify_step: TimelineStep | None = None
    verify_cmd = cfg.verify_cmd
    effective_spec_sha = spec_sha or compute_spec_sha(spec)
    verify_t0 = time.monotonic()
    local_exit_code: int | None = None
    if skip_local:
        cmd_res = CommandExecutionResult(command=verify_cmd, exit_code=0, duration_ms=0)
    else:
        recheck = runtime.sandbox.check_path_boundaries(
            worktree_path,
            base_sha,
            eval_spec,
            grant=run.boundary_approval,
            expected_head_sha=head_sha,
            spec_sha=effective_spec_sha,
        )
        if not recheck.passed:
            return (
                "paused",
                runtime.pause_path(
                    spec,
                    run,
                    recheck.reason,
                    handoff_stage=cfg.handoff_stage,
                    boundary_check=recheck,
                    spec_sha=effective_spec_sha,
                ),
                current_pr,
                "",
            )
        trial = None
        if spec.is_promotion and cfg.verify_with_trial_merge:
            target_sha = runtime.resolve_target_branch_sha(spec.target_branch)
            audited = runtime.audit_promotion(spec, run, target_sha, stop_event=stop_event)
            if isinstance(audited, RunRecord):
                return "paused", audited, current_pr, ""
            trial = audited
        verify_step = runtime.record_step(
            run.id,
            round_num,
            StepKind.VERIFY,
            StepStatus.RUNNING,
            f"Executing verify_cmd: {verify_cmd}",
            finished=False,
            duration_measured=False,
        )
        verify_t0 = time.monotonic()
        if trial is not None:
            try:
                cmd_res = runtime.verify_merge_trial(trial, verify_cmd, stop_event=stop_event)
            except (WorkspaceError, OSError, ValueError) as exc:
                cmd_res = CommandExecutionResult(
                    command=verify_cmd,
                    exit_code=1,
                    stdout="",
                    stderr=redact_text(str(exc)),
                    duration_ms=elapsed_ms_since(verify_t0),
                )
        elif cfg.verify_with_trial_merge:
            cmd_res = call_with_optional_stop_event(
                runtime.sandbox.run_verify_with_trial_merge,
                worktree_path,
                spec.target_branch,
                verify_cmd,
                stop_event=stop_event,
            )
        else:
            cmd_res = call_with_optional_stop_event(
                runtime.sandbox.run_verify,
                worktree_path,
                verify_cmd,
                stop_event=stop_event,
            )
        local_exit_code = cmd_res.exit_code

    step_duration_ms = (
        cmd_res.duration_ms if cmd_res.duration_ms > 0 else elapsed_ms_since(verify_t0)
    )
    transient_failure = extract_transient_verify_failure(cmd_res)
    if transient_failure is not None:
        transient_tag = (
            f"transient verification infra failure "
            f"({transient_failure.reason_code}, "
            f"attempts={transient_failure.attempts}/{transient_failure.max_attempts})"
        )
        local_fail = _format_local_verify_failure(cmd_res)
        failure_excerpt = f"[{transient_tag}]\n{local_fail}"
        step_summary = (
            f"Local verification failed due to {transient_tag} (exit={cmd_res.exit_code})"
        )
        if verify_step is not None:
            runtime.finish_step(
                verify_step,
                StepStatus.FAILED,
                step_summary,
                duration_ms=step_duration_ms,
                output_excerpt=_excerpt(failure_excerpt),
                outcome_code=StepOutcomeCode.VERIFY_TRANSIENT_INFRA.value,
                local_exit_code=local_exit_code,
                duration_measured=True,
            )
        else:
            runtime.record_step(
                run.id,
                round_num,
                StepKind.VERIFY,
                StepStatus.FAILED,
                step_summary,
                duration_ms=step_duration_ms,
                output_excerpt=_excerpt(failure_excerpt),
                outcome_code=StepOutcomeCode.VERIFY_TRANSIENT_INFRA.value,
                local_exit_code=local_exit_code,
                duration_measured=True,
            )
        run = runtime.store.update_run(
            run.model_copy(update={"verify_ms": run.verify_ms + cmd_res.duration_ms})
        )
        pause_reason = (
            f"Verification paused due to {transient_tag} ({verify_cmd}); Auto-Fix skipped."
        )
        paused = runtime.pause_cb(
            spec,
            run,
            pause_reason,
            handoff_stage=cfg.handoff_stage,
            error_excerpt=failure_excerpt,
        )
        return "paused", paused, current_pr, ""

    sync_deferred = bool(getattr(cfg, "sync_pr_after_local_checks", False))
    needs_post_local_sync = (
        sync_deferred and cfg.sync_pr and (current_pr is None or current_pr.head_sha != head_sha)
    ) or (not cfg.sync_pr and cfg.check_remote_ci and current_pr is None)
    if needs_post_local_sync and cmd_res.succeeded:
        if stop_event is not None and stop_event.is_set():
            if verify_step is not None:
                runtime.finish_step(
                    verify_step,
                    StepStatus.PASSED,
                    f"Local verification passed ({verify_cmd}); shutdown before push",
                    duration_ms=step_duration_ms,
                    output_excerpt=_excerpt(cmd_res.combined_output),
                    outcome_code=StepOutcomeCode.PASSED.value,
                    local_exit_code=local_exit_code,
                    duration_measured=True,
                )
            msg = f"Graceful shutdown requested before pushing {spec.id} ({head_sha[:8]})."
            return (
                "paused",
                runtime.pause_cb(spec, run, msg, handoff_stage=cfg.handoff_stage),
                current_pr,
                "",
            )
        if lease_err := check_run_lease_valid(runtime, run):
            if verify_step is not None:
                runtime.finish_step(
                    verify_step,
                    StepStatus.PASSED,
                    f"Local verification passed ({verify_cmd}); lease lost before push",
                    duration_ms=step_duration_ms,
                    outcome_code=StepOutcomeCode.PASSED.value,
                    local_exit_code=local_exit_code,
                    duration_measured=True,
                )
            db_run = runtime.store.get_run(run.id)
            if db_run is not None and not db_run.phase.is_transient:
                return "paused", db_run, current_pr, ""
            return (
                "paused",
                runtime.pause_cb(
                    spec, run, f"Refusing push: {lease_err}", handoff_stage=cfg.handoff_stage
                ),
                current_pr,
                "",
            )
        pr_ok, current_pr, run = sync_pr_for_round(
            runtime,
            spec=spec,
            eval_spec=eval_spec,
            spec_sha=effective_spec_sha,
            run=run,
            worktree_path=worktree_path,
            base_sha=base_sha,
            head_sha=head_sha,
            diff_text=last_diff,
            changed_files=changed_files,
            round_num=round_num,
            cfg=cfg,
            coding_notes=coding_notes,
            pause_on_conflict=False,
        )
        if not pr_ok:
            if verify_step is not None:
                runtime.finish_step(
                    verify_step,
                    StepStatus.PASSED,
                    f"Local verification passed ({verify_cmd})",
                    duration_ms=step_duration_ms,
                    output_excerpt=_excerpt(cmd_res.combined_output),
                    outcome_code=StepOutcomeCode.PASSED.value,
                    local_exit_code=local_exit_code,
                    duration_measured=True,
                )
            run = runtime.store.update_run(
                run.model_copy(update={"verify_ms": run.verify_ms + cmd_res.duration_ms})
            )
            if current_pr is not None and not current_pr.mergeable:
                return "conflict", run, current_pr, ""
            return "paused", run, current_pr, ""

    refreshed_pr = current_pr
    if cfg.check_remote_ci and current_pr is not None:
        polled_pr, poll_failed = poll_pr_for_head_sha(
            runtime,
            spec=spec,
            run=run,
            current_pr=current_pr,
            expected_head_sha=head_sha,
            attempts=cfg.ci_poll_attempts,
            sleep_sec=cfg.ci_poll_sleep_sec,
        )
        if poll_failed:
            if verify_step is not None:
                runtime.finish_step(
                    verify_step,
                    StepStatus.PASSED if cmd_res.succeeded else StepStatus.FAILED,
                    (
                        f"Local verification passed ({verify_cmd}); "
                        "PR status polling failed transiently"
                        if cmd_res.succeeded
                        else f"Local verification failed (exit={cmd_res.exit_code})"
                    ),
                    duration_ms=step_duration_ms,
                    output_excerpt=_excerpt(cmd_res.combined_output),
                    outcome_code=(
                        StepOutcomeCode.PASSED.value
                        if cmd_res.succeeded
                        else StepOutcomeCode.VERIFY_FAILED.value
                    ),
                    local_exit_code=local_exit_code,
                    duration_measured=True,
                )
            paused = runtime.pause_cb(
                spec,
                run,
                f"Transient host error polling PR #{current_pr.number} status.",
                handoff_stage=cfg.handoff_stage,
            )
            return "paused", paused, current_pr, ""
        assert polled_pr is not None
        refreshed_pr = polled_pr
        if refreshed_pr.state == PullRequestState.MERGED:
            if verify_step is not None:
                runtime.finish_step(
                    verify_step,
                    StepStatus.PASSED,
                    f"PR #{refreshed_pr.number} already merged.",
                    duration_ms=step_duration_ms,
                    outcome_code=StepOutcomeCode.PASSED.value,
                    local_exit_code=local_exit_code,
                    remote_checks_status=refreshed_pr.checks_status,
                    duration_measured=True,
                )
            return "external_merge", run, refreshed_pr, ""

    verify_ok, failure_log, verify_summary, refreshed_pr = evaluate_verify_result(
        runtime,
        cmd_res=cmd_res,
        refreshed_pr=refreshed_pr,
        head_sha=head_sha,
        verify_cmd=verify_cmd,
        check_remote_ci=cfg.check_remote_ci,
    )
    remote_checks_status = (
        refreshed_pr.checks_status if (refreshed_pr is not None and cfg.check_remote_ci) else None
    )
    verify_outcome = (
        StepOutcomeCode.PASSED.value if verify_ok else StepOutcomeCode.VERIFY_FAILED.value
    )
    if verify_step is not None:
        runtime.finish_step(
            verify_step,
            StepStatus.PASSED if verify_ok else StepStatus.FAILED,
            verify_summary,
            duration_ms=step_duration_ms,
            output_excerpt=_excerpt(failure_log if not verify_ok else cmd_res.combined_output),
            outcome_code=verify_outcome,
            local_exit_code=local_exit_code,
            remote_checks_status=remote_checks_status,
            duration_measured=True,
        )
    elif not verify_ok:
        runtime.record_step(
            run.id,
            round_num,
            StepKind.VERIFY,
            StepStatus.FAILED,
            verify_summary,
            duration_ms=elapsed_ms_since(verify_t0),
            output_excerpt=_excerpt(failure_log),
            outcome_code=StepOutcomeCode.VERIFY_FAILED.value,
            local_exit_code=local_exit_code,
            remote_checks_status=remote_checks_status,
            duration_measured=True,
        )

    synced_pr = refreshed_pr is not None and (
        not refreshed_pr.head_sha or refreshed_pr.head_sha == head_sha
    )
    updates: dict[str, Any] = {"verify_ms": run.verify_ms + cmd_res.duration_ms}
    if refreshed_pr is not None:
        updates.update(
            pr_number=refreshed_pr.number,
            pr_url=refreshed_pr.url,
            pr_approved=refreshed_pr.approved if synced_pr else False,
        )
    run = runtime.store.update_run(run.model_copy(update=updates))

    # Never swallow real verify_cmd or same-SHA CI failures behind a conflict signal.
    if not verify_ok:
        return "failed", run, refreshed_pr, failure_log

    if synced_pr and refreshed_pr is not None and not refreshed_pr.mergeable:
        runtime.store.append_event(
            "run.merge_conflict_detected",
            f"PR #{refreshed_pr.number} reports a merge conflict with {spec.target_branch}.",
            spec_id=spec.id,
            run_id=run.id,
            payload={
                "pr_number": refreshed_pr.number,
                "target_branch": spec.target_branch,
                "head_sha": head_sha,
            },
        )
        return "conflict", run, refreshed_pr, ""
    return "passed", run, refreshed_pr, ""


def execute_fast_verify(
    runtime: EngineRuntime,
    *,
    spec: SpecContract,
    eval_spec: SpecContract,
    run: RunRecord,
    worktree_path: Path,
    base_sha: str,
    head_sha: str,
    round_num: int,
    fast_verify_cmd: str,
    cfg: Any,
    spec_sha: str | None = None,
    stop_event: threading.Event | None = None,
) -> tuple[str, RunRecord, str]:
    """Run opt-in pre-review `fast_verify_cmd` inside the worktree without writing `verified_runs`.

    Records a `StepKind.VERIFY` timeline step and updates `verify_ms`, but never substitutes
    for authoritative post-review `verify_cmd`, `trial_merge`, or Remote CI.
    """
    run = runtime.set_run_phase(run, RunPhase.VERIFYING)
    effective_spec_sha = spec_sha or compute_spec_sha(spec)
    recheck = runtime.sandbox.check_path_boundaries(
        worktree_path,
        base_sha,
        eval_spec,
        grant=run.boundary_approval,
        expected_head_sha=head_sha,
        spec_sha=effective_spec_sha,
    )
    if not recheck.passed:
        return (
            "paused",
            runtime.pause_path(
                spec,
                run,
                recheck.reason,
                handoff_stage=cfg.handoff_stage,
                boundary_check=recheck,
                spec_sha=effective_spec_sha,
            ),
            "",
        )

    safe_cmd = redact_text(fast_verify_cmd)
    verify_step = runtime.record_step(
        run.id,
        round_num,
        StepKind.VERIFY,
        StepStatus.RUNNING,
        f"Executing fast_verify_cmd: {safe_cmd}",
        finished=False,
        duration_measured=False,
    )
    verify_t0 = time.monotonic()
    cmd_res = call_with_optional_stop_event(
        runtime.sandbox.run_verify,
        worktree_path,
        fast_verify_cmd,
        stop_event=stop_event,
    )
    step_duration_ms = (
        cmd_res.duration_ms if cmd_res.duration_ms > 0 else elapsed_ms_since(verify_t0)
    )

    transient_failure = extract_transient_verify_failure(cmd_res)
    if transient_failure is not None:
        transient_tag = (
            f"transient verification infra failure "
            f"({transient_failure.reason_code}, "
            f"attempts={transient_failure.attempts}/{transient_failure.max_attempts})"
        )
        local_fail = _format_fast_verify_failure(cmd_res)
        failure_excerpt = f"[{transient_tag}]\n{local_fail}"
        step_summary = (
            f"Fast pre-review verification failed due to {transient_tag} (exit={cmd_res.exit_code})"
        )
        runtime.finish_step(
            verify_step,
            StepStatus.FAILED,
            step_summary,
            duration_ms=step_duration_ms,
            output_excerpt=_excerpt(failure_excerpt),
            outcome_code=StepOutcomeCode.VERIFY_TRANSIENT_INFRA.value,
            local_exit_code=cmd_res.exit_code,
            duration_measured=True,
        )
        run = runtime.store.update_run(
            run.model_copy(update={"verify_ms": run.verify_ms + step_duration_ms})
        )
        pause_reason = (
            f"Fast pre-review verification paused due to {transient_tag} "
            f"({safe_cmd}); Auto-Fix skipped."
        )
        paused = runtime.pause_cb(
            spec,
            run,
            pause_reason,
            handoff_stage=cfg.handoff_stage,
            error_excerpt=failure_excerpt,
        )
        return "paused", paused, ""

    run = runtime.store.update_run(
        run.model_copy(update={"verify_ms": run.verify_ms + step_duration_ms})
    )
    if cmd_res.succeeded:
        runtime.finish_step(
            verify_step,
            StepStatus.PASSED,
            f"Fast pre-review verification passed ({safe_cmd})",
            duration_ms=step_duration_ms,
            output_excerpt=_excerpt(cmd_res.combined_output),
            outcome_code=StepOutcomeCode.PASSED.value,
            local_exit_code=cmd_res.exit_code,
            duration_measured=True,
        )
        return "passed", run, ""

    failure_log = _format_fast_verify_failure(cmd_res)
    runtime.finish_step(
        verify_step,
        StepStatus.FAILED,
        f"Fast pre-review verification failed (exit={cmd_res.exit_code})",
        duration_ms=step_duration_ms,
        output_excerpt=_excerpt(failure_log),
        outcome_code=StepOutcomeCode.VERIFY_FAILED.value,
        local_exit_code=cmd_res.exit_code,
        duration_measured=True,
    )
    return "failed", run, failure_log


def handle_review_failure_and_autofix(
    runtime: EngineRuntime,
    coding_executor: Any,
    *,
    spec: SpecContract,
    eval_spec: SpecContract,
    spec_sha: str,
    run: RunRecord,
    worktree_path: Path,
    base_sha: str,
    round_num: int,
    blocking: list[ReviewFinding],
    counts: list[int],
    fingerprints: list[set[str]],
    prior_ledger_closed: list[bool],
    active_lessons: list[Any],
    immutability_guard: Any,
    cfg: Any,
    stop_event: threading.Event | None = None,
) -> tuple[bool, RunRecord, int]:
    """Run review stagnation/budget gate and bounded Auto-Fix; return `(ok, run, next_round)`."""
    paused = check_review_autofix_gate(
        runtime,
        spec=spec,
        run=run,
        round_num=round_num,
        blocking=blocking,
        counts=counts,
        fingerprints=fingerprints,
        prior_ledger_closed=prior_ledger_closed,
        allow_autofix=cfg.allow_autofix,
        max_autofix_rounds=cfg.max_autofix_rounds,
        handoff_stage=cfg.handoff_stage,
        stop_event=stop_event,
    )
    if paused is not None:
        return False, paused, round_num

    next_round = round_num + 1
    brief = "\n".join(f"- [{f.severity.value}] {f.title}" for f in blocking[:5])
    zero_msg = (
        f"Convergence guard tripped: Auto-Fix round {next_round} made "
        "zero worktree changes after review failure."
    )
    run, cont = execute_autofix_round(
        runtime,
        coding_executor,
        spec=spec,
        eval_spec=eval_spec,
        run=run,
        worktree_path=worktree_path,
        base_sha=base_sha,
        round_num=next_round,
        active_lessons=active_lessons,
        prior_findings=blocking,
        verify_failure_output="",
        guard=immutability_guard,
        cfg=cfg,
        stop_event=stop_event,
        boundary_spec_sha=spec_sha,
        zero_change_msg=zero_msg,
        zero_change_excerpt=brief,
    )
    return cont, run, next_round


def handle_verify_failure_and_autofix(
    runtime: EngineRuntime,
    coding_executor: Any,
    *,
    spec: SpecContract,
    eval_spec: SpecContract,
    spec_sha: str,
    run: RunRecord,
    worktree_path: Path,
    base_sha: str,
    round_num: int,
    failure_log: str,
    verify_cmd: str,
    zero_change_label: str,
    active_lessons: list[Any],
    immutability_guard: Any,
    cfg: Any,
    stop_event: threading.Event | None = None,
) -> tuple[bool, RunRecord, int]:
    """Run verify budget/shutdown gate and bounded Auto-Fix; return `(ok, run, round)`."""
    paused_verify = check_verify_autofix_gate(
        runtime,
        spec=spec,
        run=run,
        round_num=round_num,
        failure_log=failure_log,
        verify_cmd=verify_cmd,
        allow_autofix=cfg.allow_autofix,
        max_autofix_rounds=cfg.max_autofix_rounds,
        handoff_stage=cfg.handoff_stage,
        stop_event=stop_event,
    )
    if paused_verify is not None:
        return False, paused_verify, round_num

    next_round = round_num + 1
    zero_msg = (
        f"Verify stagnation guard tripped: Auto-Fix round {next_round} made "
        f"zero worktree changes after {zero_change_label} ({verify_cmd})."
    )
    run, ok = execute_autofix_round(
        runtime,
        coding_executor,
        spec=spec,
        eval_spec=eval_spec,
        run=run,
        worktree_path=worktree_path,
        base_sha=base_sha,
        round_num=next_round,
        active_lessons=active_lessons,
        prior_findings=[],
        verify_failure_output=failure_log,
        guard=immutability_guard,
        cfg=cfg,
        stop_event=stop_event,
        boundary_spec_sha=spec_sha,
        zero_change_msg=zero_msg,
        zero_change_excerpt=failure_log,
    )
    return ok, run, next_round


def run_pre_review_fast_verify(
    runtime: EngineRuntime,
    coding_executor: Any,
    *,
    spec: SpecContract,
    eval_spec: SpecContract,
    spec_sha: str,
    run: RunRecord,
    worktree_path: Path,
    base_sha: str,
    head_sha: str,
    round_num: int,
    skip_local: bool,
    active_lessons: list[Any],
    immutability_guard: Any,
    cfg: Any,
    stop_event: threading.Event | None = None,
) -> tuple[str, RunRecord, int]:
    """Run opt-in `fast_verify_cmd` before PR sync & Review, routing failures to Auto-Fix."""
    raw_cmd = cfg.fast_verify_cmd
    fast_cmd = (
        (raw_cmd.strip() or None) if raw_cmd is not None else runtime.resolve_fast_verify_cmd(spec)
    )
    if not fast_cmd or skip_local:
        return "passed", run, round_num

    fv_status, run, failure_log = execute_fast_verify(
        runtime,
        spec=spec,
        eval_spec=eval_spec,
        spec_sha=spec_sha,
        run=run,
        worktree_path=worktree_path,
        base_sha=base_sha,
        head_sha=head_sha,
        round_num=round_num,
        fast_verify_cmd=fast_cmd,
        cfg=cfg,
        stop_event=stop_event,
    )
    if fv_status == "paused":
        return "paused", run, round_num
    if fv_status == "passed":
        return "passed", run, round_num

    ok, run, next_round = handle_verify_failure_and_autofix(
        runtime,
        coding_executor,
        spec=spec,
        eval_spec=eval_spec,
        spec_sha=spec_sha,
        run=run,
        worktree_path=worktree_path,
        base_sha=base_sha,
        round_num=round_num,
        failure_log=failure_log,
        verify_cmd=redact_text(fast_cmd),
        zero_change_label="fast pre-review verification failure",
        active_lessons=active_lessons,
        immutability_guard=immutability_guard,
        cfg=cfg,
        stop_event=stop_event,
    )
    return ("autofixed" if ok else "paused"), run, next_round


def handle_convergence_conflict(
    runtime: EngineRuntime,
    *,
    spec: SpecContract,
    eval_spec: SpecContract,
    run: RunRecord,
    pr: PullRequestInfo | None,
    worktree_path: Path,
    head_sha: str,
    round_num: int,
    active_lessons: list[Any],
    immutability_guard: Any,
    cfg: Any,
    stop_event: threading.Event | None,
) -> ConflictResolutionOutcome:
    """Verify host-reported conflict locally and resolve iff verified in-scope and eligible."""
    pr_label = f"PR #{pr.number}" if pr is not None else f"Branch {run.branch_name}"
    if cfg.stage == "dispatch" or not is_conflict_auto_resolve_eligible(runtime.config, spec):
        msg = f"{pr_label} has a Git merge conflict with {spec.target_branch}."
        paused = runtime.pause_cb(spec, run, msg, handoff_stage=cfg.handoff_stage)
        return ConflictResolutionOutcome(
            resolved=False,
            run=paused,
            base_sha=run.base_sha or "",
            head_sha=head_sha,
            reason=msg,
        )

    probe = probe_pinned_conflict(
        runtime,
        target_branch=spec.target_branch,
        head_sha=head_sha,
        fetch=True,
    )
    if probe.status != "conflict":
        detail = (
            "local merge-tree probe returned clean (preserving host mergeability gate)"
            if probe.status == "clean"
            else f"local merge-tree probe error: {probe.error}"
        )
        msg = (
            f"{pr_label} reported unmergeable with {spec.target_branch}, "
            f"but {detail}; pausing without invoking conflict resolver."
        )
        paused = runtime.pause_cb(spec, run, msg, handoff_stage=cfg.handoff_stage)
        return ConflictResolutionOutcome(
            resolved=False,
            run=paused,
            base_sha=run.base_sha or "",
            head_sha=head_sha,
            reason=msg,
        )

    return resolve_merge_conflict(
        runtime,
        spec=spec,
        eval_spec=eval_spec,
        run=run,
        worktree_path=worktree_path,
        target_sha=probe.target_sha,
        head_sha=head_sha,
        round_num=round_num,
        active_lessons=active_lessons,
        immutability_guard=immutability_guard,
        coding_runner=cfg.coding_runner,
        stage=cfg.stage,
        handoff_stage=cfg.handoff_stage,
        stop_event=stop_event,
    )


def build_post_conflict_convergence_cfg(cfg: Any) -> Any:
    """Return a copy of `ConvergenceConfig` enforcing non-force push after local checks."""
    return type(cfg)(
        **{
            **cfg.__dict__,
            "force_push": False,
            "sync_pr": True,
            "sync_pr_after_local_checks": True,
            "commit_round0": False,
            "skip_initial_local_checks": False,
        }
    )


def check_immutability_and_paths(
    runtime: EngineRuntime,
    coding_executor: Any,
    *,
    spec: SpecContract,
    eval_spec: SpecContract,
    effective_spec_sha: str,
    run: RunRecord,
    worktree_path: Path,
    base_sha: str,
    head_sha: str,
    round_num: int,
    initial_round: int,
    first_iter: bool,
    skip_next_commit: bool,
    prev_head_sha: str | None,
    immutability_guard: Any,
    cfg: Any,
    boundary_spec_resolver: Callable[[str, str], tuple[SpecContract, str]] | None = None,
    boundary_spec_sha_resolver: Callable[[str, str], str] | None = None,
) -> tuple[bool, RunRecord, PathBoundaryCheck | None, str]:
    """Run `SpecImmutabilityGuard` + path boundary check before committing or pushing."""
    guard_detail = immutability_guard.check_and_restore_detail()
    if guard_detail is not None:
        violation, nw_reason = guard_detail
        return (
            False,
            coding_executor.trip_path_violation(
                spec,
                run,
                round_num,
                violation,
                cfg.handoff_stage,
                nonwaivable_reason=nw_reason,
                spec_sha=effective_spec_sha,
            ),
            None,
            head_sha,
        )
    return evaluate_round_path_boundary(
        runtime,
        spec=spec,
        eval_spec=eval_spec,
        effective_spec_sha=effective_spec_sha,
        run=run,
        worktree_path=worktree_path,
        base_sha=base_sha,
        head_sha=head_sha,
        round_num=round_num,
        initial_round=initial_round,
        first_iter=first_iter,
        skip_next_commit=skip_next_commit,
        prev_head_sha=prev_head_sha,
        cfg=cfg,
        boundary_spec_resolver=boundary_spec_resolver,
        boundary_spec_sha_resolver=boundary_spec_sha_resolver,
    )


def commit_round_changes(
    runtime: EngineRuntime,
    *,
    spec: SpecContract,
    worktree_path: Path,
    round_num: int,
    initial_round: int,
    first_iter: bool,
    skip_next_commit: bool,
    cfg: Any,
) -> str:
    """Commit worktree edits when required for this round, or return existing HEAD SHA."""
    if not skip_next_commit and ((round_num > initial_round) or (first_iter and cfg.commit_round0)):
        fix_msg = (
            f"fix: address {cfg.commit_scope} review and verification feedback (round {round_num})"
        )
        msg = f"{spec.kind.value}: {spec.title} ({spec.id})" if round_num == 0 else fix_msg
        return runtime.sandbox.commit_all(worktree_path, msg)
    return runtime.sandbox.get_head_sha(worktree_path)


def commit_and_check_stagnation(
    runtime: EngineRuntime,
    *,
    spec: SpecContract,
    run: RunRecord,
    worktree_path: Path,
    round_num: int,
    initial_round: int,
    first_iter: bool,
    skip_next_commit: bool,
    seen_tree_oids: dict[str, int],
    last_committed_tree_oid: str | None,
    cfg: Any,
) -> tuple[str, RunRecord | None, str]:
    """Commit when required, run tree-OID anti-stagnation guard, and persist tree OID."""
    head_sha = commit_round_changes(
        runtime,
        spec=spec,
        worktree_path=worktree_path,
        round_num=round_num,
        initial_round=initial_round,
        first_iter=first_iter,
        skip_next_commit=skip_next_commit,
        cfg=cfg,
    )
    if skip_next_commit:
        tree_oid = runtime.sandbox.get_tree_oid(worktree_path, "HEAD")
        seen_tree_oids[tree_oid] = round_num
        runtime.store.record_reviewed_tree_oid(run.id, tree_oid, round_num)
        return head_sha, None, tree_oid
    paused_tree, tree_oid = check_tree_oid_stagnation(
        runtime,
        spec=spec,
        run=run,
        worktree_path=worktree_path,
        round_num=round_num,
        initial_round=initial_round,
        seen_tree_oids=seen_tree_oids,
        last_committed_tree_oid=last_committed_tree_oid,
        handoff_stage=cfg.handoff_stage,
    )
    if paused_tree is None:
        runtime.store.record_reviewed_tree_oid(run.id, tree_oid, round_num)
    return head_sha, paused_tree, tree_oid


def sync_existing_pr_metadata(
    runtime: EngineRuntime,
    run: RunRecord,
    current_pr: PullRequestInfo,
    head_sha: str,
) -> RunRecord:
    """Update run PR metadata without backfilling `pr_approved` from a lagging `head_sha`."""
    pr_synced = not current_pr.head_sha or current_pr.head_sha == head_sha
    eff_approved = current_pr.approved if pr_synced else False
    if (run.pr_number, run.pr_url, run.pr_approved) != (
        current_pr.number,
        current_pr.url,
        eff_approved,
    ):
        return runtime.store.update_run(
            run.model_copy(
                update={
                    "pr_number": current_pr.number,
                    "pr_url": current_pr.url,
                    "pr_approved": eff_approved,
                }
            )
        )
    return run


def sync_pr_pre_review_step(
    runtime: EngineRuntime,
    *,
    spec: SpecContract,
    eval_spec: SpecContract | None = None,
    spec_sha: str | None = None,
    run: RunRecord,
    worktree_path: Path,
    base_sha: str,
    head_sha: str,
    last_diff: str,
    changed_files: Sequence[str],
    round_num: int,
    current_pr: PullRequestInfo | None,
    cfg: Any,
    coding_notes: CodingPrNotes | None,
    cov_warns: Any,
) -> tuple[str, PullRequestInfo | None, RunRecord]:
    """Run pre-review PR sync or metadata refresh; return `('ok'|'conflict'|'failed', pr, run)`."""
    if cfg.sync_pr_after_local_checks:
        return "ok", current_pr, run
    if cfg.sync_pr and (current_pr is None or current_pr.head_sha != head_sha):
        pr_ok, synced_pr, run = sync_pr_for_round(
            runtime,
            spec=spec,
            eval_spec=eval_spec,
            spec_sha=spec_sha,
            run=run,
            worktree_path=worktree_path,
            base_sha=base_sha,
            head_sha=head_sha,
            diff_text=last_diff,
            changed_files=changed_files,
            round_num=round_num,
            cfg=cfg,
            coding_notes=coding_notes,
            pause_on_conflict=(cfg.stage == "dispatch"),
        )
        if not pr_ok:
            if synced_pr is not None and not synced_pr.mergeable:
                return "conflict", synced_pr, run
            return "failed", synced_pr, run
        cov_warns.flush(synced_pr)
        return "ok", synced_pr, run
    if current_pr is not None:
        run = sync_existing_pr_metadata(runtime, run, current_pr, head_sha)
    return "ok", current_pr, run


AUTOFIX_ROUND_ARG_NAMES = (
    "spec",
    "eval_spec",
    "run",
    "worktree_path",
    "base_sha",
    "round_num",
    "active_lessons",
    "prior_findings",
    "verify_failure_output",
    "guard",
    "cfg",
    "stop_event",
)


def execute_autofix_round(
    runtime: EngineRuntime,
    coding_executor: Any,
    *,
    spec: SpecContract,
    eval_spec: SpecContract,
    run: RunRecord,
    worktree_path: Path,
    base_sha: str,
    round_num: int,
    active_lessons: list[Any],
    prior_findings: list[ReviewFinding],
    verify_failure_output: str,
    guard: Any,
    cfg: Any,
    stop_event: threading.Event | None,
    boundary_spec_sha: str | None = None,
    zero_change_msg: str | None = None,
    zero_change_excerpt: str = "",
) -> tuple[RunRecord, bool]:
    """Run one Auto-Fix round with optional before/after worktree snapshot stagnation guard."""
    lesson_ids = list(dict.fromkeys([*run.lessons_used, *(item.id for item in active_lessons)]))
    run = runtime.store.update_run(
        run.model_copy(
            update={
                "phase": RunPhase.AUTO_FIXING,
                "autofix_round": round_num,
                "lessons_used": lesson_ids,
            }
        )
    )
    runtime.store.append_event(
        "run.phase_changed",
        f"Run {run.id} ({spec.id}) starting Auto-Fix round {round_num}.",
        spec_id=spec.id,
        run_id=run.id,
        payload={"phase": RunPhase.AUTO_FIXING.value, "round": round_num},
    )
    before_snap = (
        runtime.sandbox.snapshot_worktree_state(worktree_path)
        if zero_change_msg is not None
        else None
    )
    run, ok = coding_executor.run_coding(
        spec=eval_spec,
        run=run,
        worktree_path=worktree_path,
        base_sha=base_sha,
        round_num=round_num,
        is_autofix=True,
        active_lessons=active_lessons,
        prior_findings=prior_findings,
        verify_failure_output=verify_failure_output,
        immutability_guard=guard,
        immutability_spec=spec,
        runner=cfg.coding_runner,
        stage=cfg.stage,
        session_ref=run.coding_session_ref,
        handoff_stage=cfg.handoff_stage,
        boundary_spec_sha=boundary_spec_sha,
        stop_event=stop_event,
    )
    if not ok:
        return run, False
    if (
        before_snap is not None
        and zero_change_msg is not None
        and runtime.sandbox.snapshot_worktree_state(worktree_path) == before_snap
    ):
        paused = runtime.pause_cb(
            spec,
            run,
            zero_change_msg,
            handoff_stage=cfg.handoff_stage,
            error_excerpt=zero_change_excerpt or zero_change_msg,
        )
        return paused, False
    return run, True


def check_tree_oid_stagnation(
    runtime: EngineRuntime,
    *,
    spec: SpecContract,
    run: RunRecord,
    worktree_path: Path,
    round_num: int,
    initial_round: int,
    seen_tree_oids: dict[str, int],
    last_committed_tree_oid: str | None,
    handoff_stage: HandoffStage,
) -> tuple[RunRecord | None, str]:
    """Check `HEAD^{tree}` against prior rounds to block empty/tree-equivalent or A->B->A loops."""
    current_tree_oid = runtime.sandbox.get_tree_oid(worktree_path, "HEAD")
    resumed_prior_oscillation = (
        round_num > 0
        and current_tree_oid in seen_tree_oids
        and seen_tree_oids[current_tree_oid] < round_num
    )
    if round_num > initial_round or resumed_prior_oscillation:
        if (
            round_num > initial_round
            and last_committed_tree_oid is not None
            and current_tree_oid == last_committed_tree_oid
        ):
            msg = (
                f"Convergence guard tripped: Auto-Fix round {round_num} produced an empty or "
                f"tree-equivalent commit (tree OID {current_tree_oid[:12]} unchanged)."
            )
            return (
                runtime.pause_cb(spec, run, msg, handoff_stage=handoff_stage, error_excerpt=msg),
                current_tree_oid,
            )
        if current_tree_oid in seen_tree_oids and seen_tree_oids[current_tree_oid] < round_num:
            prior_round = seen_tree_oids[current_tree_oid]
            msg = (
                f"Convergence guard tripped: Auto-Fix round {round_num} reverted worktree to "
                f"prior tree OID {current_tree_oid[:12]} from round {prior_round} "
                "(A -> B -> A tree oscillation)."
            )
            return (
                runtime.pause_cb(spec, run, msg, handoff_stage=handoff_stage, error_excerpt=msg),
                current_tree_oid,
            )
    seen_tree_oids[current_tree_oid] = round_num
    return None, current_tree_oid


def check_review_autofix_gate(
    runtime: EngineRuntime,
    *,
    spec: SpecContract,
    run: RunRecord,
    round_num: int,
    blocking: list[ReviewFinding],
    counts: list[int],
    fingerprints: list[set[str]],
    allow_autofix: bool,
    max_autofix_rounds: int,
    handoff_stage: HandoffStage,
    stop_event: Any | None,
    prior_ledger_closed: list[bool] | None = None,
) -> RunRecord | None:
    """Return a paused `RunRecord` if review stagnation/budget/shutdown trips, else `None`."""
    brief = "\n".join(f"- [{f.severity.value}] {f.title}" for f in blocking[:5])
    ok, reason = evaluate_convergence_progress(
        counts,
        fingerprints,
        round_prior_ledger_closed=prior_ledger_closed,
    )
    if not ok:
        return runtime.pause_cb(
            spec,
            run,
            reason,
            handoff_stage=handoff_stage,
            error_excerpt=brief or reason,
        )
    if reason:
        runtime.store.append_event(
            "review.convergence_warning",
            reason,
            spec_id=spec.id,
            run_id=run.id,
            payload={"round": round_num, "blocking_counts": list(counts)},
        )
    if not allow_autofix or round_num >= max_autofix_rounds:
        titles = ", ".join(f.title for f in blocking[:3])
        reason = (
            f"Circuit breaker tripped after {round_num} autofix round(s); "
            f"unresolved review findings: {titles}"
        )
        return runtime.pause_cb(
            spec, run, reason, handoff_stage=handoff_stage, error_excerpt=brief or reason
        )
    if stop_event is not None and stop_event.is_set():
        msg = (
            f"Graceful shutdown requested before starting Auto-Fix round "
            f"{round_num + 1} for {spec.id}."
        )
        return runtime.pause_cb(spec, run, msg, handoff_stage=handoff_stage)
    return None


def check_verify_autofix_gate(
    runtime: EngineRuntime,
    *,
    spec: SpecContract,
    run: RunRecord,
    round_num: int,
    failure_log: str,
    verify_cmd: str,
    allow_autofix: bool,
    max_autofix_rounds: int,
    handoff_stage: HandoffStage,
    stop_event: Any | None,
) -> RunRecord | None:
    """Return a paused `RunRecord` if verify budget or shutdown trips, else `None`."""
    if not allow_autofix or round_num >= max_autofix_rounds:
        msg = (
            f"Circuit breaker tripped: verification failed after {round_num} "
            f"autofix round(s) ({verify_cmd})."
        )
        return runtime.pause_cb(
            spec, run, msg, handoff_stage=handoff_stage, error_excerpt=failure_log
        )
    if stop_event is not None and stop_event.is_set():
        msg = (
            f"Graceful shutdown requested before starting verify Auto-Fix round "
            f"{round_num + 1} for {spec.id}."
        )
        return runtime.pause_cb(
            spec,
            run,
            msg,
            handoff_stage=handoff_stage,
            error_excerpt=failure_log or msg,
        )
    return None
