"""Drift-autofix landing loop shared by Full Execution and Converge stages."""

from __future__ import annotations

import threading
from pathlib import Path

from forgecruise.engine._coding import SpecImmutabilityGuard
from forgecruise.engine._conflict_resolve import (
    has_committed_conflict_resolution,
    resolve_merge_conflict,
)
from forgecruise.engine._pr_guard import validate_pr_branch_identity
from forgecruise.engine._review_ops import guard_final_audit_before_land
from forgecruise.engine._runtime import EngineRuntime
from forgecruise.engine.convergence import ConvergenceConfig, ConvergenceLoop
from forgecruise.engine.merge_queue import MergeQueue
from forgecruise.models import (
    HandoffStage,
    Lesson,
    NeedsHumanGate,
    PullRequestInfo,
    RunRecord,
    SpecContract,
)


def land_or_gate_with_drift_autofix(
    runtime: EngineRuntime,
    convergence: ConvergenceLoop,
    merge_queue: MergeQueue,
    *,
    spec: SpecContract,
    run: RunRecord,
    pr: PullRequestInfo,
    worktree_path: Path,
    base_sha: str,
    round_num: int,
    verify_cmd: str,
    active_lessons: list[Lesson],
    immutability_guard: SpecImmutabilityGuard,
    stop_event: threading.Event | None,
    no_force_push: bool = False,
) -> RunRecord:
    """Enforce Gate #4 or land via `MergeQueue.land()`, running bounded drift Auto-Fix if needed."""
    current_pr = pr
    no_force_push = no_force_push or has_committed_conflict_resolution(
        runtime, spec_id=spec.id, branch_name=run.branch_name
    )
    while True:
        if identity_error := validate_pr_branch_identity(spec, run.branch_name, current_pr):
            return runtime.pause_cb(spec, run, identity_error, handoff_stage=HandoffStage.CONVERGE)
        head_sha_lagging = bool(
            current_pr.head_sha and run.head_sha and current_pr.head_sha != run.head_sha
        )
        if head_sha_lagging or not runtime.is_pr_ready_to_merge(spec.target_branch, current_pr):
            if head_sha_lagging:
                reason = (
                    f"Waiting for host PR #{current_pr.number} head_sha to catch up "
                    f"and CI checks to settle on {spec.target_branch!r}."
                )
                cli = f"forgecruise run once --spec {spec.id}{runtime.cli_flag}"
            elif runtime.config.is_protected_branch(spec.target_branch):
                reason = (
                    f"All checks and AI review passed; awaiting human PR approval on "
                    f"protected branch {spec.target_branch!r} (PR #{current_pr.number})."
                )
                cli = f"forgecruise pr approve {spec.id}{runtime.cli_flag}"
            else:
                reason = (
                    f"Waiting for CI checks to pass on {spec.target_branch!r} "
                    f"(PR #{current_pr.number}, checks={current_pr.checks_status.value})."
                )
                cli = f"forgecruise run once --spec {spec.id}{runtime.cli_flag}"
            return runtime.pause_needs_human(
                spec=spec,
                run=run,
                gate=NeedsHumanGate.AWAITING_PR_APPROVAL,
                reason=reason,
                suggested_cli=cli,
                handoff_stage=HandoffStage.CONVERGE,
            )

        if paused_audit := guard_final_audit_before_land(
            runtime,
            spec=spec,
            run=run,
            pr_number=current_pr.number,
            handoff_stage=HandoffStage.CONVERGE,
        ):
            return paused_audit

        land_out = merge_queue.land(
            spec,
            run,
            current_pr,
            worktree_path=worktree_path,
            base_sha=base_sha,
            verify_cmd=verify_cmd,
            allow_drift_autofix=True,
            round_num=round_num,
            handoff_stage=HandoffStage.CONVERGE,
            stop_event=stop_event,
        )
        if land_out.merged:
            return land_out.run

        if land_out.drift_conflict is not None:
            conflict = land_out.drift_conflict
            run = land_out.run
            no_force_push = True
            res = resolve_merge_conflict(
                runtime,
                spec=spec,
                eval_spec=spec,
                run=run,
                worktree_path=worktree_path,
                target_sha=conflict.target_sha,
                head_sha=conflict.head_sha,
                round_num=round_num,
                active_lessons=active_lessons,
                immutability_guard=immutability_guard,
                coding_runner=runtime.converge_runner,
                stage="converge",
                handoff_stage=HandoffStage.CONVERGE,
                stop_event=stop_event,
            )
            if not res.resolved:
                return res.run
            run = res.run
            base_sha = res.base_sha
            conv_cfg = ConvergenceConfig(
                stage="converge",
                handoff_stage=HandoffStage.CONVERGE,
                max_autofix_rounds=runtime.config.max_autofix_rounds,
                verify_cmd=verify_cmd,
                coding_runner=runtime.converge_runner,
                review_runner=runtime.converge_review_runner,
                sync_pr=True,
                sync_pr_after_local_checks=True,
                check_remote_ci=True,
                force_push=False,
                commit_round0=False,
                skip_review=bool(spec.is_promotion and not spec.integration_review),
                skip_initial_local_checks=False,
                post_review_comments=True,
            )
            re_out = convergence.run(
                spec=spec,
                run=run,
                worktree_path=worktree_path,
                base_sha=base_sha,
                cfg=conv_cfg,
                active_lessons=active_lessons,
                immutability_guard=immutability_guard,
                initial_pr=None,
                initial_round=round_num,
                conflict_reentry_full_and_delta=True,
                stop_event=stop_event,
            )
            if not re_out.passed:
                return re_out.run
            if re_out.external_merge_pr is not None:
                return merge_queue.record_external_merge(spec, re_out.run, re_out.external_merge_pr)
            assert re_out.pr is not None
            run, current_pr, base_sha, round_num = (
                re_out.run,
                re_out.pr,
                re_out.base_sha,
                re_out.round_num,
            )
            continue

        if land_out.drift_verify_failure is None:
            return land_out.run

        drift_fail = land_out.drift_verify_failure
        run = land_out.run

        if round_num >= runtime.config.max_autofix_rounds:
            msg = (
                f"Circuit breaker tripped: trial-merge verification against updated "
                f"{spec.target_branch!r} failed after {round_num} autofix round(s) ({verify_cmd})."
            )
            return runtime.pause_cb(
                spec, run, msg, handoff_stage=HandoffStage.CONVERGE, error_excerpt=drift_fail
            )
        if stop_event is not None and stop_event.is_set():
            msg = (
                f"Graceful shutdown requested before starting drift Auto-Fix round "
                f"{round_num + 1} for {spec.id}."
            )
            return runtime.pause_cb(
                spec, run, msg, handoff_stage=HandoffStage.CONVERGE, error_excerpt=drift_fail
            )

        sync_ok, new_base, new_head = runtime.sandbox.merge_target_into_worktree(
            worktree_path, spec.target_branch
        )
        if not sync_ok:
            msg = (
                f"Failed to merge updated {spec.target_branch!r} into worktree "
                f"for {spec.id} before drift Auto-Fix."
            )
            return runtime.pause_cb(
                spec, run, msg, handoff_stage=HandoffStage.CONVERGE, error_excerpt=drift_fail
            )

        base_sha = new_base
        tracked = runtime.resolve_live_pr_head_sha(run.branch_name, current_pr) or run.head_sha
        run = runtime.store.update_run(
            run.model_copy(update={"base_sha": base_sha, "head_sha": tracked})
        )

        round_num += 1
        before_snap = runtime.sandbox.snapshot_worktree_state(worktree_path)
        conv_cfg = ConvergenceConfig(
            stage="converge",
            handoff_stage=HandoffStage.CONVERGE,
            max_autofix_rounds=runtime.config.max_autofix_rounds,
            verify_cmd=verify_cmd,
            coding_runner=runtime.converge_runner,
            review_runner=runtime.converge_review_runner,
            sync_pr=True,
            check_remote_ci=True,
            force_push=not no_force_push,
            commit_round0=True,
            skip_review=bool(spec.is_promotion and not spec.integration_review),
            post_review_comments=True,
        )
        run, ok = convergence.run_autofix_round(
            spec,
            spec,
            run,
            worktree_path,
            base_sha,
            round_num,
            active_lessons,
            [],
            drift_fail,
            immutability_guard,
            conv_cfg,
            stop_event,
        )
        if not ok:
            return run
        if runtime.sandbox.snapshot_worktree_state(worktree_path) == before_snap:
            msg = (
                f"Verify stagnation guard tripped: Auto-Fix round {round_num} made zero "
                f"worktree changes after trial-merge verification failure ({verify_cmd})."
            )
            return runtime.pause_cb(
                spec, run, msg, handoff_stage=HandoffStage.CONVERGE, error_excerpt=drift_fail
            )

        re_out = convergence.run(
            spec=spec,
            run=run,
            worktree_path=worktree_path,
            base_sha=base_sha,
            cfg=conv_cfg,
            active_lessons=active_lessons,
            immutability_guard=immutability_guard,
            initial_pr=current_pr,
            initial_round=round_num,
            initial_prev_head_sha=new_head,
            stop_event=stop_event,
        )
        if not re_out.passed:
            return re_out.run
        if re_out.external_merge_pr is not None:
            return merge_queue.record_external_merge(spec, re_out.run, re_out.external_merge_pr)
        if not re_out.force_push:
            no_force_push = True
        assert re_out.pr is not None
        run, current_pr, base_sha, round_num = (
            re_out.run,
            re_out.pr,
            re_out.base_sha,
            re_out.round_num,
        )
