"""Parameterized single `ConvergenceLoop` shared by Dispatch, Converge, Full, and Promotion."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

from forgecruise.engine._coding import CodingExecutor, SpecImmutabilityGuard
from forgecruise.engine._convergence_ops import (
    AUTOFIX_ROUND_ARG_NAMES,
    ConvergenceConfig,
    ConvergenceOutcome,
    build_post_conflict_convergence_cfg,
    check_immutability_and_paths,
    commit_and_check_stagnation,
    execute_autofix_round,
    execute_verify_and_ci,
    finalize_passed_convergence,
    handle_convergence_conflict,
    handle_review_failure_and_autofix,
    handle_verify_failure_and_autofix,
    resume_review_after_fast_verify,
    run_pre_review_fast_verify,
    sync_pr_pre_review_step,
)
from forgecruise.engine._review_ops import (
    CoverageWarningTracker,
    evaluate_pre_round_audit_guard,
    execute_review_step_for_cfg,
    run_convergent_review,
)
from forgecruise.engine._runtime import EngineRuntime
from forgecruise.models import (
    Lesson,
    PullRequestInfo,
    ReviewFinding,
    ReviewResult,
    RunRecord,
    SpecContract,
    compute_spec_sha,
)
from forgecruise.review import normalize_finding_fingerprint

__all__ = [
    "CodingExecutor",
    "ConvergenceConfig",
    "ConvergenceLoop",
    "ConvergenceOutcome",
    "SpecImmutabilityGuard",
]


class ConvergenceLoop:
    """Single parameterized Commit -> PathGuard -> Review -> Verify -> Stagnation -> AutoFix."""

    def __init__(self, runtime: EngineRuntime, coding_executor: CodingExecutor) -> None:
        self.runtime = runtime
        self.coding_executor = coding_executor

    def run_convergent_review(self, **kwargs: Any) -> ReviewResult:
        return run_convergent_review(self.runtime, **kwargs)

    def run(
        self,
        *,
        spec: SpecContract,
        run: RunRecord,
        worktree_path: Path,
        base_sha: str,
        cfg: ConvergenceConfig,
        active_lessons: list[Lesson],
        immutability_guard: SpecImmutabilityGuard,
        boundary_spec: SpecContract | None = None,
        boundary_spec_sha: str | None = None,
        boundary_spec_resolver: Callable[[str, str], tuple[SpecContract, str]] | None = None,
        boundary_spec_sha_resolver: Callable[[str, str], str] | None = None,
        initial_pr: PullRequestInfo | None = None,
        initial_round: int = 0,
        initial_prev_head_sha: str | None = None,
        initial_frozen_ledger: list[ReviewFinding] | None = None,
        conflict_reentry_full_and_delta: bool = False,
        pre_commit_hook: Any | None = None,
        stop_event: threading.Event | None = None,
    ) -> ConvergenceOutcome:
        """Execute bounded convergence loop cleanly without post-verify commits."""
        eval_spec, round_num = boundary_spec or spec, initial_round
        council_plan = self.runtime.resolve_council_plan(
            spec, stage=cfg.stage, review_runner=cfg.review_runner, skip_review=cfg.skip_review
        )
        head_sha = self.runtime.sandbox.get_head_sha(worktree_path)

        def _refresh_spec_sha(cur_base: str, cur_head: str) -> tuple[SpecContract, str]:
            if boundary_spec_resolver is not None:
                return boundary_spec_resolver(cur_base, cur_head)
            if boundary_spec_sha_resolver is not None:
                return eval_spec, boundary_spec_sha_resolver(cur_base, cur_head)
            return eval_spec, boundary_spec_sha or compute_spec_sha(spec)

        eval_spec, effective_spec_sha = _refresh_spec_sha(base_sha, head_sha)
        prev_head_sha, current_pr = initial_prev_head_sha, initial_pr
        frozen_ledger: list[ReviewFinding] = list(initial_frozen_ledger or [])
        if run.boundary_approval and initial_round > 0 and initial_frozen_ledger is not None:
            prev_head_sha, frozen_ledger = resume_review_after_fast_verify(
                self.runtime, run, cfg.stage, prev_head_sha, frozen_ledger
            )
        if conflict_reentry_full_and_delta:
            prev_head_sha = None
            frozen_ledger = []
            cfg = replace(cfg, full_review_round=round_num)
        round_counts, round_fps, round_prior_closed = [], [], []
        seen_tree_oids = dict(self.runtime.store.get_review_audit_state(run.id).reviewed_tree_oids)
        last_committed_tree_oid: str | None = None
        skip_local, last_diff, first_iter = cfg.skip_initial_local_checks, "", True
        skip_next_commit = False
        cov_warns = CoverageWarningTracker(self.runtime, spec.id, run.id, cfg.post_review_comments)

        def _fail(paused_run: RunRecord) -> ConvergenceOutcome:
            return ConvergenceOutcome(
                paused_run, False, head_sha, base_sha, round_num, force_push=cfg.force_push
            )

        def _done(
            pr_info: PullRequestInfo | None,
            *,
            reviewed: str | None = None,
            ext_merge: PullRequestInfo | None = None,
        ) -> ConvergenceOutcome:
            return ConvergenceOutcome(
                run,
                True,
                head_sha,
                base_sha,
                round_num,
                pr_info,
                last_diff,
                reviewed,
                ext_merge,
                cfg.force_push,
            )

        def _resolve_conflict(conflict_pr: PullRequestInfo | None) -> bool:
            nonlocal run, base_sha, head_sha, current_pr, skip_local
            nonlocal prev_head_sha, frozen_ledger, skip_next_commit, first_iter, cfg
            c_res = handle_convergence_conflict(
                self.runtime,
                spec=spec,
                eval_spec=eval_spec,
                run=run,
                pr=conflict_pr,
                worktree_path=worktree_path,
                head_sha=head_sha,
                round_num=round_num,
                active_lessons=active_lessons,
                immutability_guard=immutability_guard,
                cfg=cfg,
                stop_event=stop_event,
            )
            if not c_res.resolved:
                run = c_res.run
                return False
            run, base_sha, head_sha = c_res.run, c_res.base_sha, c_res.head_sha
            current_pr, skip_local = None, False
            prev_head_sha, frozen_ledger = None, []
            skip_next_commit, first_iter = True, False
            cfg = replace(build_post_conflict_convergence_cfg(cfg), full_review_round=round_num)
            return True

        while True:
            eval_spec, effective_spec_sha = _refresh_spec_sha(base_sha, head_sha)
            review_baseline = prev_head_sha
            if not first_iter:
                skip_local = False

            # 1. Spec immutability + path boundary check BEFORE committing or pushing
            b_ok, run, boundary, head_sha = check_immutability_and_paths(
                self.runtime,
                self.coding_executor,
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
                prev_head_sha=review_baseline,
                immutability_guard=immutability_guard,
                cfg=cfg,
                boundary_spec_resolver=boundary_spec_resolver,
                boundary_spec_sha_resolver=boundary_spec_sha_resolver,
            )
            if not b_ok:
                return _fail(run)
            assert boundary is not None

            if first_iter and pre_commit_hook is not None:
                ok_hook, base_sha, head_sha, run, boundary = pre_commit_hook(
                    base_sha, head_sha, run, boundary
                )
                if not ok_hook:
                    return _fail(run)
                eval_spec, effective_spec_sha = _refresh_spec_sha(base_sha, head_sha)

            # 2. Commit BEFORE review & verify (NEVER after verify!) + tree-OID guard
            head_sha, paused_tree, last_committed_tree_oid = commit_and_check_stagnation(
                self.runtime,
                spec=spec,
                run=run,
                worktree_path=worktree_path,
                round_num=round_num,
                initial_round=initial_round,
                first_iter=first_iter,
                skip_next_commit=skip_next_commit,
                seen_tree_oids=seen_tree_oids,
                last_committed_tree_oid=last_committed_tree_oid,
                cfg=cfg,
            )
            skip_next_commit, first_iter = False, False
            if paused_tree is not None:
                return _fail(paused_tree)
            eval_spec, effective_spec_sha = _refresh_spec_sha(base_sha, head_sha)

            last_diff = self.runtime.sandbox.get_diff(worktree_path, base_sha)
            run = self.runtime.store.update_run(run.model_copy(update={"head_sha": head_sha}))
            notes = self.coding_executor.get_coding_notes(run.id)

            # 2.5 Opt-in Fast Deterministic Pre-Review Gate (short-circuits before PR_SYNC/REVIEW)
            prev_round_num = round_num
            fv_status, run, round_num = run_pre_review_fast_verify(
                self.runtime,
                self.coding_executor,
                spec=spec,
                eval_spec=eval_spec,
                spec_sha=effective_spec_sha,
                run=run,
                worktree_path=worktree_path,
                base_sha=base_sha,
                head_sha=head_sha,
                round_num=round_num,
                skip_local=skip_local,
                active_lessons=active_lessons,
                immutability_guard=immutability_guard,
                cfg=cfg,
                stop_event=stop_event,
            )
            if fv_status == "paused":
                return _fail(run)
            if fv_status == "autofixed":
                if current_pr is not None:
                    cfg = replace(cfg, sync_pr=True, skip_initial_local_checks=False)
                if cfg.full_review_round == prev_round_num:
                    cfg = replace(cfg, full_review_round=round_num)
                continue

            # 3. PR sync when enabled pre-review (deferred when sync_pr_after_local_checks=True)
            pr_status, current_pr, run = sync_pr_pre_review_step(
                self.runtime,
                spec=spec,
                eval_spec=eval_spec,
                spec_sha=effective_spec_sha,
                run=run,
                worktree_path=worktree_path,
                base_sha=base_sha,
                head_sha=head_sha,
                last_diff=last_diff,
                changed_files=boundary.changed_files,
                round_num=round_num,
                current_pr=current_pr,
                cfg=cfg,
                coding_notes=notes,
                cov_warns=cov_warns,
            )
            if pr_status == "conflict":
                if _resolve_conflict(current_pr):
                    continue
                return _fail(run)
            if pr_status == "failed":
                return _fail(run)
            if cfg.sync_pr and not cfg.sync_pr_after_local_checks and cfg.force_push:
                cfg = replace(cfg, expected_remote_sha=head_sha)

            # 4. Epistemically Isolated 0-Lessons Independent Review
            paused_audit, skip_local = evaluate_pre_round_audit_guard(
                self.runtime,
                spec=spec,
                run=run,
                head_sha=head_sha,
                base_sha=base_sha,
                cfg=cfg,
                skip_local=skip_local,
                council_plan=council_plan,
            )
            if paused_audit is not None:
                return _fail(paused_audit)
            if not skip_local and not cfg.skip_review:
                review_pr = (
                    None
                    if cfg.sync_pr_after_local_checks
                    and (current_pr is None or current_pr.head_sha != head_sha)
                    else current_pr
                )
                rev_status, run, blocking, prior_closed = execute_review_step_for_cfg(
                    self.runtime,
                    spec=spec,
                    eval_spec=eval_spec,
                    run=run,
                    worktree_path=worktree_path,
                    base_sha=base_sha,
                    head_sha=head_sha,
                    last_diff=last_diff,
                    changed_files=boundary.changed_files,
                    round_num=round_num,
                    cfg=cfg,
                    prev_head_sha=prev_head_sha,
                    frozen_ledger=frozen_ledger,
                    current_pr=review_pr,
                    boundary_check=boundary,
                    stop_event=stop_event,
                    council_plan=council_plan,
                    coverage_warnings=cov_warns,
                )
                if rev_status == "paused":
                    return _fail(run)
                prev_head_sha = head_sha
                frozen_ledger = blocking
                round_counts.append(len(blocking))
                round_fps.append({normalize_finding_fingerprint(f) for f in blocking})
                round_prior_closed.append(prior_closed)
                if rev_status == "failed":
                    cont, run, round_num = handle_review_failure_and_autofix(
                        self.runtime,
                        self.coding_executor,
                        spec=spec,
                        eval_spec=eval_spec,
                        spec_sha=effective_spec_sha,
                        run=run,
                        worktree_path=worktree_path,
                        base_sha=base_sha,
                        round_num=round_num,
                        blocking=blocking,
                        counts=round_counts,
                        fingerprints=round_fps,
                        prior_ledger_closed=round_prior_closed,
                        active_lessons=active_lessons,
                        immutability_guard=immutability_guard,
                        cfg=cfg,
                        stop_event=stop_event,
                    )
                    if not cont:
                        return _fail(run)
                    continue

            # 5. Deterministic Verification + head_sha-aligned Remote CI Check
            v_status, run, refreshed_pr, failure_log = execute_verify_and_ci(
                self.runtime,
                spec=spec,
                eval_spec=eval_spec,
                spec_sha=effective_spec_sha,
                run=run,
                worktree_path=worktree_path,
                base_sha=base_sha,
                head_sha=head_sha,
                last_diff=last_diff,
                changed_files=boundary.changed_files,
                round_num=round_num,
                current_pr=current_pr,
                skip_local=skip_local,
                cfg=cfg,
                coding_notes=notes,
                stop_event=stop_event,
            )
            current_pr = refreshed_pr
            cov_warns.flush(current_pr)
            if v_status == "paused":
                return _fail(run)
            if v_status == "conflict":
                if _resolve_conflict(refreshed_pr):
                    continue
                return _fail(run)
            if v_status == "external_merge":
                return _done(refreshed_pr, ext_merge=refreshed_pr)
            if v_status == "passed":
                outcome = _done(refreshed_pr, reviewed=head_sha)
                ok, run = finalize_passed_convergence(
                    self.runtime,
                    spec,
                    eval_spec,
                    worktree_path,
                    outcome,
                    boundary.changed_files,
                    cfg,
                    council_plan,
                    skip_local,
                    notes,
                    stop_event,
                    review_baseline,
                )
                return outcome if ok else _fail(run)

            # Verify / Remote CI failed -> budget, zero-change guard & Auto-Fix
            ok, run, round_num = handle_verify_failure_and_autofix(
                self.runtime,
                self.coding_executor,
                spec=spec,
                eval_spec=eval_spec,
                spec_sha=effective_spec_sha,
                run=run,
                worktree_path=worktree_path,
                base_sha=base_sha,
                round_num=round_num,
                failure_log=failure_log,
                verify_cmd=cfg.verify_cmd,
                zero_change_label="verification failure",
                active_lessons=active_lessons,
                immutability_guard=immutability_guard,
                cfg=cfg,
                stop_event=stop_event,
            )
            if not ok:
                return _fail(run)
            if current_pr is not None:
                cfg = replace(cfg, sync_pr=True, skip_initial_local_checks=False)

    def run_autofix_round(self, *args: Any, **kwargs: Any) -> tuple[RunRecord, bool]:
        """Delegate one Auto-Fix round with optional stagnation guard."""
        bound = {**dict(zip(AUTOFIX_ROUND_ARG_NAMES, args, strict=False)), **kwargs}
        return execute_autofix_round(self.runtime, self.coding_executor, **bound)
