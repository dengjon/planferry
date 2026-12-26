"""Scratch trial-merge and freshness-mergeability helpers for `MergeQueue`."""

from __future__ import annotations

import contextlib
import inspect
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from forgecruise.engine._helpers import (
    _excerpt,
    _format_local_verify_failure,
    call_with_optional_stop_event,
    elapsed_ms_since,
    is_interrupted_exception,
)
from forgecruise.engine._pr_guard import validate_pr_branch_identity
from forgecruise.engine._runtime import EngineRuntime, MergeTrial
from forgecruise.hosts.local import LocalGitAdapter
from forgecruise.models import (
    CheckStatus,
    CommandExecutionResult,
    MergeStrategy,
    PathBoundaryCheck,
    PullRequestInfo,
    PullRequestState,
    RunPhase,
    RunRecord,
    SpecContract,
    StepKind,
    StepOutcomeCode,
    StepStatus,
    compute_spec_sha,
    utc_now_iso,
)
from forgecruise.projections import redact_text
from forgecruise.workspace import (
    GitWorktreeSandbox,
    TransientVerifyFailure,
    WorkspaceError,
    extract_transient_verify_failure,
)


@dataclass(frozen=True)
class MergeConflictInfo:
    """Structured verified Git merge conflict sampled inside `MergeQueue`'s branch lock."""

    target_branch: str
    target_sha: str
    head_sha: str
    conflict_files: tuple[str, ...]
    reason: str


def is_pr_checks_and_approval_ready(
    runtime: EngineRuntime, target_branch: str, pr: PullRequestInfo
) -> bool:
    """Return True when non-mergeability PR gates (CI checks + protected approval) pass."""
    if runtime.config.is_protected_branch(target_branch):
        return pr.approved and pr.checks_status == CheckStatus.PASSED
    if runtime.config.require_checks_on_unprotected:
        return pr.checks_status == CheckStatus.PASSED
    return pr.checks_status != CheckStatus.FAILED


def validate_in_lock_pr_before_drift(
    runtime: EngineRuntime,
    spec: SpecContract,
    run: RunRecord,
    pr_number: int,
    pr: PullRequestInfo | None,
) -> str | None:
    """Validate in-lock PR identity, open state, head_sha, and non-mergeability gates."""
    if pr is None or pr.number != pr_number or pr.state != PullRequestState.OPEN:
        return f"Cannot confirm open PR #{pr_number} immediately before merge."
    if reason := validate_pr_branch_identity(spec, run.branch_name, pr):
        return reason
    if (
        not run.head_sha
        or runtime.resolve_live_pr_head_sha(run.branch_name, pr) != run.head_sha
        or (pr.head_sha and pr.head_sha != run.head_sha)
    ):
        return f"PR #{pr_number} head_sha changed before merge."
    if not is_pr_checks_and_approval_ready(runtime, spec.target_branch, pr):
        return f"PR #{pr_number} no longer ready to merge."
    return None


def check_pr_already_merged_in_lock(
    runtime: EngineRuntime,
    spec: SpecContract,
    run: RunRecord,
    pr_number: int,
) -> PullRequestInfo | None:
    """Return `PullRequestInfo` if `pr_number` is already merged before re-probing drift."""
    fetched = runtime.safe_get_pull_request(
        branch_name=run.branch_name,
        pr_number=pr_number,
        spec_id=spec.id,
        run_id=run.id,
    )
    if (
        fetched is not None
        and fetched.number == pr_number
        and fetched.state == PullRequestState.MERGED
    ):
        return fetched
    return None


def is_target_unchanged(
    runtime: EngineRuntime,
    effective_base_sha: str | None,
    cur_target_sha: str,
    branch_name: str,
    head_sha: str | None,
) -> bool:
    if effective_base_sha is not None and cur_target_sha == effective_base_sha:
        return True
    if head_sha:
        proc = runtime.run_target_git(
            ["merge-base", "--is-ancestor", cur_target_sha, head_sha], check=False
        )
        return proc.returncode == 0
    return runtime.sandbox.is_ancestor(cur_target_sha, branch_name)


def check_freshness_mergeability(
    runtime: EngineRuntime,
    branch_name: str,
    target_branch: str,
    cur_target_sha: str,
    head_sha: str | None,
) -> tuple[bool, list[str], str | None]:
    """Classify pinned `(cur_target_sha, head_sha)` mergeability using NUL `merge-tree`."""
    resolved_head = (head_sha or "").strip()
    if not resolved_head:
        try:
            resolved_head = runtime.sandbox.resolve_branch_sha(branch_name)
        except WorkspaceError as exc:
            return False, [], f"Missing head commit for {branch_name!r}: {exc}"
    if not cur_target_sha.strip():
        return False, [], f"Missing target commit SHA for {target_branch!r}."

    probe = runtime.sandbox.probe_merge_tree(cur_target_sha, resolved_head)
    if probe.status == "clean":
        return True, [], None
    if probe.status == "conflict":
        return False, list(probe.conflict_files), None
    return False, [], probe.error or "git merge-tree failed"


def _execute_scratch_trial_merge(
    runtime: EngineRuntime,
    spec: SpecContract,
    run: RunRecord,
    worktree_path: Path | None,
    cur_target_sha: str,
    head_sha: str | None,
    verify_cmd: str,
    *,
    stop_event: threading.Event | None = None,
) -> CommandExecutionResult:
    sandbox_sha: str | None = None
    with contextlib.suppress(WorkspaceError):
        sandbox_sha = runtime.sandbox.resolve_branch_sha(spec.target_branch)
    if (
        isinstance(runtime.host, LocalGitAdapter)
        and isinstance(runtime.sandbox, GitWorktreeSandbox)
        and sandbox_sha != cur_target_sha
        and head_sha
    ):
        return runtime.sandbox.run_detached_trial_merge_verify(
            head_sha,
            cur_target_sha,
            spec.target_branch,
            verify_cmd,
            stop_event=stop_event,
        )
    temp_wt: Path | None = None
    wt = worktree_path
    if wt is None or not wt.exists():
        try:
            temp_wt, _base = runtime.sandbox.checkout_existing_branch(
                spec.id, run.branch_name, spec.target_branch
            )
            wt = temp_wt
        except WorkspaceError as exc:
            return CommandExecutionResult(
                command=verify_cmd,
                exit_code=1,
                stderr=f"Failed to prepare worktree for trial-merge verify: {exc}",
                duration_ms=0,
            )
    try:
        if head_sha and runtime.sandbox.get_head_sha(wt) != head_sha:
            return CommandExecutionResult(
                command=verify_cmd,
                exit_code=1,
                duration_ms=0,
                stderr="Trial checkout differs from reviewed PR head",
            )
        return call_with_optional_stop_event(
            runtime.sandbox.run_verify_with_trial_merge,
            wt,
            spec.target_branch,
            verify_cmd,
            stop_event=stop_event,
        )
    finally:
        if temp_wt is not None:
            runtime.sandbox.cleanup_worktree(temp_wt)


def run_trial_merge_verify(
    runtime: EngineRuntime,
    spec: SpecContract,
    run: RunRecord,
    worktree_path: Path | None,
    cur_target_sha: str,
    head_sha: str | None,
    verify_cmd: str,
    round_num: int,
    *,
    trial: MergeTrial | None = None,
    stop_event: threading.Event | None = None,
) -> tuple[RunRecord, bool, str, TransientVerifyFailure | None]:
    step = runtime.record_step(
        run.id,
        round_num,
        StepKind.VERIFY,
        StepStatus.RUNNING,
        (
            f"Re-verifying via trial-merge with updated {spec.target_branch!r} "
            f"({cur_target_sha[:8]}): {verify_cmd}"
        ),
        finished=False,
        duration_measured=False,
    )
    trial_t0 = time.monotonic()
    try:
        if trial is not None:
            res = runtime.verify_merge_trial(trial, verify_cmd, stop_event=stop_event)
        else:
            res = _execute_scratch_trial_merge(
                runtime,
                spec,
                run,
                worktree_path,
                cur_target_sha,
                head_sha,
                verify_cmd,
                stop_event=stop_event,
            )
    except (WorkspaceError, OSError, ValueError) as exc:
        res = CommandExecutionResult(
            command=verify_cmd,
            exit_code=1,
            stdout="",
            stderr=redact_text(str(exc)),
            duration_ms=elapsed_ms_since(trial_t0),
        )
    step_duration_ms = res.duration_ms if res.duration_ms > 0 else elapsed_ms_since(trial_t0)
    transient = extract_transient_verify_failure(res)
    if res.succeeded:
        fail_log = ""
        summary = (
            f"Trial-merge verification passed against {spec.target_branch!r} ({cur_target_sha[:8]})"
        )
        trial_outcome = StepOutcomeCode.PASSED
    elif transient is not None:
        transient_tag = (
            f"transient verification infra failure "
            f"({transient.reason_code}, attempts={transient.attempts}/{transient.max_attempts})"
        )
        local_fail = _format_local_verify_failure(res)
        fail_log = f"[{transient_tag}]\n{local_fail}"
        summary = (
            f"Trial-merge verification failed against {spec.target_branch!r} "
            f"({cur_target_sha[:8]}) due to {transient_tag} (exit={res.exit_code})"
        )
        trial_outcome = StepOutcomeCode.VERIFY_TRANSIENT_INFRA
    else:
        fail_log = _format_local_verify_failure(res)
        summary = (
            f"Trial-merge verification failed against {spec.target_branch!r} "
            f"({cur_target_sha[:8]}, exit={res.exit_code})"
        )
        trial_outcome = StepOutcomeCode.VERIFY_FAILED
    runtime.finish_step(
        step,
        StepStatus.PASSED if res.succeeded else StepStatus.FAILED,
        summary,
        duration_ms=step_duration_ms,
        output_excerpt=_excerpt(fail_log if not res.succeeded else res.combined_output),
        outcome_code=trial_outcome.value,
        local_exit_code=res.exit_code,
        duration_measured=True,
    )
    run = runtime.store.update_run(
        run.model_copy(update={"verify_ms": run.verify_ms + res.duration_ms})
    )
    status_word = "passed" if res.succeeded else "failed"
    event_payload: dict[str, object] = {
        "target_branch": spec.target_branch,
        "target_sha": cur_target_sha,
        "passed": res.succeeded,
    }
    if transient is not None:
        event_payload["transient_reason_code"] = transient.reason_code
        event_payload["attempts"] = transient.attempts
        event_payload["max_attempts"] = transient.max_attempts
    runtime.store.append_event(
        "run.merge_reverified",
        (
            f"Trial-merge verification {status_word} for {spec.id} "
            f"against {spec.target_branch!r} ({cur_target_sha[:8]})."
        ),
        spec_id=spec.id,
        run_id=run.id,
        payload=event_payload,
    )
    return run, res.succeeded, fail_log, transient


@dataclass(frozen=True)
class BranchFreshnessResult:
    """Outcome of sampling target-branch drift inside `MergeQueue`'s branch lock."""

    run: RunRecord
    cur_target_sha: str
    already_merged_pr: PullRequestInfo | None = None
    in_lock_pr: PullRequestInfo | None = None
    in_lock_pr_error: str | None = None
    regated_run: RunRecord | None = None
    trial: MergeTrial | None = None
    trial_verify_ran: bool = False
    conflict_info: MergeConflictInfo | None = None
    conflict_err: str | None = None
    verify_failure: str | None = None
    verify_transient: TransientVerifyFailure | None = None


def evaluate_branch_freshness_in_lock(
    runtime: EngineRuntime,
    *,
    spec: SpecContract,
    run: RunRecord,
    pr_number: int,
    base_sha: str | None,
    pinned_head_sha: str | None,
    active_wt: Path | None,
    verify_cmd: str,
    step_round: int,
    stop_event: threading.Event | None = None,
) -> BranchFreshnessResult:
    """Check in-lock PR state, target drift, mergeability, and optional trial-merge verify."""
    from forgecruise.config import MergeFreshnessPolicy

    if not isinstance(runtime.host, LocalGitAdapter) or runtime.handoff_enabled():
        runtime.fetch_target_origin()
    if isinstance(runtime.host, LocalGitAdapter) and runtime.handoff_enabled():
        runtime.sync_local_target_branch_from_origin(spec.target_branch)

    in_lock_pr = runtime.safe_get_pull_request(
        branch_name=run.branch_name,
        pr_number=pr_number,
        spec_id=spec.id,
        run_id=run.id,
    )
    if (
        in_lock_pr is not None
        and in_lock_pr.number == pr_number
        and in_lock_pr.state == PullRequestState.MERGED
    ):
        return BranchFreshnessResult(
            run=run,
            cur_target_sha="",
            already_merged_pr=in_lock_pr,
            in_lock_pr=in_lock_pr,
        )

    if pr_err := validate_in_lock_pr_before_drift(runtime, spec, run, pr_number, in_lock_pr):
        return BranchFreshnessResult(
            run=run,
            cur_target_sha="",
            in_lock_pr=in_lock_pr,
            in_lock_pr_error=pr_err,
        )
    assert in_lock_pr is not None

    cur_target_sha = runtime.resolve_target_branch_sha(spec.target_branch)
    trial = (
        runtime.audit_promotion(spec, run, cur_target_sha, stop_event=stop_event)
        if spec.is_promotion
        else None
    )
    if isinstance(trial, RunRecord):
        return BranchFreshnessResult(
            run=trial,
            cur_target_sha=cur_target_sha,
            in_lock_pr=in_lock_pr,
            regated_run=trial,
        )
    target_unchanged = is_target_unchanged(
        runtime, base_sha or run.base_sha, cur_target_sha, run.branch_name, pinned_head_sha
    )
    if (
        target_unchanged
        and in_lock_pr.mergeable
        and (spec.is_promotion or cur_target_sha == run.base_sha)
    ):
        if (
            not spec.is_promotion
            and pinned_head_sha
            and runtime.resolve_merge_strategy(spec) == MergeStrategy.REBASE
        ):
            try:
                expected_tree = runtime.run_target_git(
                    ["rev-parse", f"{pinned_head_sha}^{{tree}}"], check=True
                ).stdout.strip()
                runtime._verify_promotion_rebase_replay_tree(
                    cur_target_sha, pinned_head_sha, expected_tree
                )
            except (WorkspaceError, OSError, ValueError) as exc:
                return BranchFreshnessResult(
                    run=run,
                    cur_target_sha=cur_target_sha,
                    in_lock_pr=in_lock_pr,
                    in_lock_pr_error=f"Cannot audit rebase replay tree: {exc}",
                )
        return BranchFreshnessResult(
            run=run,
            trial=trial,
            cur_target_sha=cur_target_sha,
            in_lock_pr=in_lock_pr,
        )

    mergeable, conflicts, check_err = check_freshness_mergeability(
        runtime, run.branch_name, spec.target_branch, cur_target_sha, pinned_head_sha
    )
    if check_err is not None:
        return BranchFreshnessResult(
            run=run,
            cur_target_sha=cur_target_sha,
            in_lock_pr=in_lock_pr,
            conflict_err=(
                f"Failed to check mergeability for {spec.id} against updated "
                f"{spec.target_branch!r}: {check_err}"
            ),
        )
    if not mergeable:
        files = ", ".join(conflicts) if conflicts else "(unresolved conflicts)"
        return BranchFreshnessResult(
            run=run,
            cur_target_sha=cur_target_sha,
            in_lock_pr=in_lock_pr,
            conflict_info=MergeConflictInfo(
                target_branch=spec.target_branch,
                target_sha=cur_target_sha,
                head_sha=pinned_head_sha or "",
                conflict_files=tuple(conflicts),
                reason=(
                    f"Target branch {spec.target_branch!r} advanced with Git merge "
                    f"conflicts for {spec.id} in: {files}"
                ),
            ),
        )
    if not spec.is_promotion and in_lock_pr.mergeable and cur_target_sha != run.base_sha:
        current = runtime.spec_store.get_spec(spec.id)
        trial = runtime.audit_merge_tree(
            current,
            run,
            cur_target_sha,
            compute_spec_sha(current),
            run.boundary_check or PathBoundaryCheck(passed=True),
        )
        if isinstance(trial, RunRecord):
            return BranchFreshnessResult(
                run=trial,
                cur_target_sha=cur_target_sha,
                in_lock_pr=in_lock_pr,
                regated_run=trial,
            )
    if target_unchanged or not in_lock_pr.mergeable:
        # Local merge-tree is clean; skip trial-merge verify and let pre_merge_error
        # enforce the host mergeability gate.
        return BranchFreshnessResult(
            run=run,
            cur_target_sha=cur_target_sha,
            in_lock_pr=in_lock_pr,
            trial=trial,
        )
    if runtime.config.merge_freshness_policy == MergeFreshnessPolicy.TRIAL_MERGE_VERIFY:
        if reason := runtime.approval_error(spec, run):
            return BranchFreshnessResult(
                run=run,
                cur_target_sha=cur_target_sha,
                in_lock_pr=in_lock_pr,
                trial=trial,
                in_lock_pr_error=reason,
            )
        run, passed, trial_fail, trial_transient = run_trial_merge_verify(
            runtime,
            spec,
            run,
            active_wt,
            cur_target_sha,
            pinned_head_sha,
            verify_cmd,
            step_round,
            trial=trial,
            stop_event=stop_event,
        )
        if not passed:
            return BranchFreshnessResult(
                run=run,
                cur_target_sha=cur_target_sha,
                in_lock_pr=in_lock_pr,
                trial=trial,
                trial_verify_ran=True,
                verify_failure=trial_fail,
                verify_transient=trial_transient,
            )
        return BranchFreshnessResult(
            run=run,
            cur_target_sha=cur_target_sha,
            in_lock_pr=in_lock_pr,
            trial=trial,
            trial_verify_ran=True,
        )
    return BranchFreshnessResult(
        run=run,
        cur_target_sha=cur_target_sha,
        in_lock_pr=in_lock_pr,
        trial=trial,
    )


def format_trial_merge_pause_reason(
    target_branch: str,
    verify_cmd: str,
    transient: TransientVerifyFailure | None,
) -> str:
    """Build a safe human pause reason for a trial-merge verification failure."""
    if transient is not None:
        return (
            f"Trial-merge verification paused against updated {target_branch!r} "
            f"due to transient verification infra failure "
            f"({transient.reason_code}, attempts={transient.attempts}/{transient.max_attempts}; "
            f"{verify_cmd}); Auto-Fix skipped."
        )
    return f"Trial-merge verification failed against updated {target_branch!r} ({verify_cmd})."


def execute_merge_step_in_lock(
    runtime: EngineRuntime,
    *,
    spec: SpecContract,
    run: RunRecord,
    pr_number: int,
    step_round: int,
    cur_target_sha: str,
    strategy: MergeStrategy,
    cleanup_worktrees: Any,
    stop_event: threading.Event | None = None,
) -> tuple[RunRecord | None, str, str | None, bool]:
    """Execute host PR merge + optional origin push while recording measured `StepKind.MERGE`."""
    merge_step = runtime.record_step(
        run.id,
        step_round,
        StepKind.MERGE,
        StepStatus.RUNNING,
        f"Merging ({strategy.value}) PR #{pr_number} into {spec.target_branch}",
        finished=False,
        duration_measured=False,
    )
    merge_t0 = time.monotonic()

    def _end_merge(
        status: StepStatus,
        msg: str,
        code: StepOutcomeCode,
        *,
        excerpt: str = "",
    ) -> None:
        runtime.finish_step(
            merge_step,
            status,
            msg,
            duration_ms=elapsed_ms_since(merge_t0),
            output_excerpt=_excerpt(excerpt) if excerpt else None,
            outcome_code=code.value,
            duration_measured=True,
        )

    cleanup_worktrees()
    merge_sha: str | None = None
    merge_err: str | None = None
    try:
        merge = runtime.host.merge_pull_request
        options: dict[str, Any] = {}
        params = inspect.signature(merge).parameters
        if "expected_head_sha" in params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        ):
            options["expected_head_sha"] = run.head_sha
        if spec.is_promotion:
            options["delete_source_branch"] = False
        if "expected_target_sha" in params:
            options["expected_target_sha"] = cur_target_sha
        if stop_event is not None and stop_event.is_set():
            _end_merge(StepStatus.FAILED, "Landing cancelled", StepOutcomeCode.MERGE_CANCELLED)
            return None, "", "Landing cancelled", True
        merge_sha = merge(
            pr_number=pr_number,
            target_branch=spec.target_branch,
            commit_title=f"{spec.kind.value}: {spec.title} ({spec.id})",
            merge_strategy=strategy,
            **options,
        )
    except Exception as exc:
        rechecked_pr = runtime.safe_get_pull_request(
            branch_name=run.branch_name,
            pr_number=pr_number,
            spec_id=spec.id,
            run_id=run.id,
        )
        if (
            rechecked_pr is not None
            and rechecked_pr.state == PullRequestState.MERGED
            and not validate_pr_branch_identity(spec, run.branch_name, rechecked_pr)
            and (not rechecked_pr.head_sha or rechecked_pr.head_sha == run.head_sha)
            and (rechecked_pr.merge_sha or not isinstance(runtime.host, LocalGitAdapter))
        ):
            merge_sha = (rechecked_pr.merge_sha or "").strip() or "merged"
            if not isinstance(runtime.host, LocalGitAdapter) or runtime.has_target_origin():
                with contextlib.suppress(Exception):
                    runtime.fetch_target_origin()
        else:
            code = (
                StepOutcomeCode.MERGE_CANCELLED
                if is_interrupted_exception(exc, stop_event)
                else StepOutcomeCode.MERGE_ERROR
            )
            _end_merge(StepStatus.FAILED, f"Merge failed: {exc}", code, excerpt=str(exc))
            merge_err = f"Failed to {strategy.value}-merge PR #{pr_number}: {exc}"

    if merge_err is not None:
        return None, "", merge_err, False

    assert merge_sha is not None
    if isinstance(runtime.host, LocalGitAdapter) and runtime.handoff_enabled():
        try:
            runtime.push_target_branch_to_origin(runtime.repo_root, spec.target_branch, force=False)
        except WorkspaceError as exc:
            merge_err = (
                f"Merged PR #{pr_number} locally into {spec.target_branch!r}, "
                f"but failed to push {spec.target_branch!r} to origin: {exc}"
            )
            _end_merge(StepStatus.FAILED, merge_err, StepOutcomeCode.MERGE_ERROR, excerpt=merge_err)
            return None, "", merge_err, False

    merged_summary = f"Merged PR #{pr_number} into {spec.target_branch} ({merge_sha[:8]})"
    now_ts = utc_now_iso()
    _end_merge(StepStatus.PASSED, merged_summary, StepOutcomeCode.PASSED)
    merged_run = runtime.store.update_run(
        run.model_copy(
            update={
                "phase": RunPhase.MERGED,
                "pr_approved": True,
                "merge_sha": merge_sha,
                "needs_human_gate": None,
                "status_reason": f"Merged into {spec.target_branch} ({merge_sha[:8]}).",
                "suggested_cli": None,
                "finished_at": now_ts,
            }
        )
    )
    runtime.store.append_event(
        "run.merged",
        f"Merged {spec.id} into {spec.target_branch} ({merge_sha[:8]}).",
        spec_id=spec.id,
        run_id=run.id,
        payload={"merge_sha": merge_sha, "pr_number": pr_number},
    )
    return merged_run, merged_summary, None, False
