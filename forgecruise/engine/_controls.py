"""Control-plane lifecycle operations (poll, claim, retry, abort, review/handoff primitives)."""

from __future__ import annotations

import contextlib
import re
import threading
from collections.abc import Collection
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

from pydantic import ValidationError

from forgecruise.config import HandoffMode, WorkerRole
from forgecruise.engine._convergence_ops import build_pr_report_context
from forgecruise.engine._git_ops import PromotionRefMissing
from forgecruise.engine._helpers import (
    PathBoundaryViolationError,
    _matches_owner,
    _normalize_worker_role,
    build_handoff_envelope,
)
from forgecruise.engine._lifecycle import open_pr_and_build_handoff
from forgecruise.engine._planner_rules import plan_matches_latest_run
from forgecruise.engine._pr_guard import validate_pr_branch_identity
from forgecruise.engine._promotion_ops import (
    check_promotion_source_drift,
    lookup_paused_promote_from_remote_sha,
)
from forgecruise.engine._runtime import EngineRuntime
from forgecruise.engine.convergence import ConvergenceLoop
from forgecruise.engine.merge_queue import MergeQueue
from forgecruise.engine.planner import (
    RESUME_AFTER_BOUNDARY_APPROVAL,
    WorkPlan,
    WorkPlanner,
)
from forgecruise.handoff import HandoffError
from forgecruise.hosts.local import LocalGitAdapter
from forgecruise.models import (
    BoundaryApprovalGrant,
    CheckStatus,
    ControlIntent,
    ControlIntentKind,
    ControlIntentStatus,
    HandoffEnvelope,
    HandoffStage,
    HandoffState,
    Lesson,
    NeedsHumanGate,
    PathBoundaryCheck,
    PullRequestState,
    ReviewFinding,
    ReviewMode,
    ReviewResult,
    ReviewScopePolicy,
    RunPhase,
    RunRecord,
    RunStage,
    SpecContract,
    SpecStatus,
    compute_spec_sha,
    utc_now_iso,
)
from forgecruise.ports import AgentRunner
from forgecruise.projections import redact_text
from forgecruise.workspace import WorkspaceError, resolve_subprocess_stop_event

if TYPE_CHECKING:
    from forgecruise.engine.promotion import PromotionCoordinator

_TERMINAL_OR_DRAFT = frozenset({SpecStatus.MERGED, SpecStatus.CLOSED, SpecStatus.DRAFT})
_FULL_HEX_SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")


def run_review_worktree(
    runtime: EngineRuntime,
    convergence: ConvergenceLoop,
    spec: SpecContract,
    worktree_path: Path,
    *,
    base_sha: str | None = None,
    round_num: int = 0,
    run_id: str | None = None,
    runner: AgentRunner | None = None,
    prev_head_sha: str | None = None,
    prior_findings: list[ReviewFinding] | None = None,
    review_mode: ReviewMode | None = None,
) -> ReviewResult:
    base = base_sha or runtime.sandbox.resolve_base_sha(worktree_path, spec.target_branch)
    head = runtime.sandbox.get_head_sha(worktree_path)
    diff = runtime.sandbox.get_diff(worktree_path, base)
    boundary = runtime.sandbox.check_path_boundaries(worktree_path, base, spec)
    pol = runtime.config.review_policy
    eff_round = round_num
    if review_mode == ReviewMode.FULL:
        pol = pol.model_copy(update={"scope_policy": ReviewScopePolicy.FULL})
    elif review_mode == ReviewMode.DELTA_VERIFY:
        pol = pol.model_copy(update={"scope_policy": ReviewScopePolicy.FROZEN_DELTA})
        if prev_head_sha is not None and eff_round < 1:
            eff_round = 1
    return convergence.run_convergent_review(
        run_id=run_id or f"review-{uuid4().hex[:8]}",
        spec=spec,
        worktree_path=worktree_path,
        base_sha=base,
        head_sha=head,
        round_num=eff_round,
        diff_text=diff,
        changed_files=boundary.changed_files,
        stage="dispatch",
        prev_head_sha=prev_head_sha,
        prior_findings=prior_findings,
        runner=runner,
        policy=pol,
        review_mode=review_mode,
        boundary_check=boundary,
    )


def run_handoff_worktree(
    runtime: EngineRuntime,
    spec: SpecContract,
    worktree_path: Path,
    *,
    base_sha: str | None = None,
    branch_name: str | None = None,
    commit_message: str | None = None,
    coding_ms: int = 0,
    local_review_ms: int = 0,
    dispatch_rounds: int = 0,
    lessons_used: list[str] | None = None,
    ade_provider: str | None = None,
    ade_workspace_ref: str | None = None,
    ade_session_ref: str | None = None,
    reviewed_head_sha: str | None = None,
    review_profile: str | None = None,
    verify_profile: str | None = None,
    grant: BoundaryApprovalGrant | None = None,
    spec_sha: str | None = None,
) -> HandoffEnvelope:
    if base_sha:
        resolve_oid = getattr(runtime.sandbox, "resolve_commit_oid", None)
        base = resolve_oid(worktree_path, base_sha) if callable(resolve_oid) else base_sha
    else:
        base = runtime.sandbox.resolve_base_sha(worktree_path, spec.target_branch)
    resolved_branch = branch_name or f"fc/{spec.id}-{spec.slug}"
    if grant is not None:
        latest_run = runtime.store.get_latest_run_for_spec(spec.id)
        owning_run = runtime.store.get_run(grant.run_id)
        try:
            wt_resolved = worktree_path.resolve(strict=True)
            owning_wt_resolved = (
                Path(owning_run.worktree_path).resolve(strict=True)
                if owning_run is not None and owning_run.worktree_path
                else None
            )
        except OSError:
            wt_resolved = None
            owning_wt_resolved = None
        if (
            owning_run is None
            or latest_run is None
            or owning_run.id != latest_run.id
            or owning_run.spec_id != spec.id
            or owning_run.boundary_approval != grant
            or owning_run.phase in {RunPhase.ABORTED, RunPhase.MERGED, RunPhase.HANDED_OFF}
            or owning_run.executor_host != runtime.config.resolved_host_id()
            or owning_run.branch_name != resolved_branch
            or wt_resolved is None
            or owning_wt_resolved is None
            or wt_resolved != owning_wt_resolved
            or grant.base_sha != base
        ):
            raise ValueError(
                f"Invalid boundary approval grant for {spec.id}: "
                f"grant does not match active stored run {grant.run_id!r}."
            )

    def check_handoff(head: str | None = None) -> PathBoundaryCheck:
        eval_spec = spec
        digest = compute_spec_sha(spec)
        if grant is not None:
            current = runtime.spec_store.get_spec(spec.id)
            if compute_spec_sha(current) != digest:
                raise ValueError(f"Stale handoff contract for {spec.id}")
            if current.is_promotion:
                from forgecruise.engine.promotion import PromotionEnvelope

                _, eval_spec, digest = PromotionEnvelope(
                    runtime
                ).compute_promotion_envelope_and_digest(
                    current,
                    source_sha=head or runtime.sandbox.get_head_sha(worktree_path),
                    target_sha=runtime.resolve_target_branch_sha(current.target_branch),
                    audit_base_sha=base,
                )
            if grant.spec_sha != digest:
                raise ValueError(f"Stale boundary approval grant for {spec.id}")
        if spec_sha is not None and spec_sha != digest:
            raise ValueError(f"Stale handoff digest for {spec.id}")
        # An inspection base can narrow the diff, but cannot narrow publication policy.
        target_bases = {runtime.sandbox.resolve_base_sha(worktree_path, spec.target_branch)}
        if isinstance(runtime.host, LocalGitAdapter):
            # The sandbox prefers origin (or a retained remote-tracking ref even without a
            # configured remote URL), while local landing uses the local target branch.
            target = runtime.resolve_target_branch_sha(spec.target_branch)
            target_bases.add(
                runtime.run_target_git(
                    ["merge-base", target, head or "HEAD"], cwd=worktree_path, check=True
                ).stdout.strip()
            )
        for target_base in sorted(target_bases - {base}):
            target_check = runtime.sandbox.check_path_boundaries(
                worktree_path, target_base, eval_spec, expected_head_sha=head
            )
            if not target_check.passed:
                return target_check
        return runtime.sandbox.check_path_boundaries(
            worktree_path, base, eval_spec, grant=grant, spec_sha=digest, expected_head_sha=head
        )

    boundary = check_handoff()
    if not boundary.passed:
        raise PathBoundaryViolationError(boundary)
    msg = commit_message or f"{spec.kind.value}: {spec.title} ({spec.id})"
    head = runtime.sandbox.commit_all(worktree_path, msg)
    committed = check_handoff(head)
    if not committed.passed:
        raise PathBoundaryViolationError(committed)
    resolved_branch = branch_name or f"fc/{spec.id}-{spec.slug}"
    diff_text = runtime.sandbox.get_diff(worktree_path, base)
    local_review_passed = bool(reviewed_head_sha and reviewed_head_sha.strip() == head)
    handoff_pr_ctx = build_pr_report_context(
        runtime,
        spec=spec,
        branch_name=resolved_branch,
        base_sha=base,
        head_sha=head,
        diff_text=diff_text,
        changed_files=boundary.changed_files,
        path_boundary_passed=True,
        stage="handoff",
        verify_cmd=runtime.resolve_verify_cmd(spec, stage="dispatch"),
        verify_mode="worktree",
        verify_status="pending",
        remote_ci_status="pending",
        review_status="dispatch_passed" if local_review_passed else "pending",
        review_rounds=(dispatch_rounds + 1) if local_review_passed else 0,
        autofix_rounds=dispatch_rounds,
        lessons_used_in_coding=lessons_used or [],
    )
    if (
        grant is not None
        and runtime.should_check_remote_publication()
        and runtime.has_target_origin()
    ):
        ls_ok, remote_sha = runtime.ls_remote_branch_sha(resolved_branch)
        if not ls_ok:
            raise ValueError(
                f"Cannot verify remote branch {resolved_branch!r} before grant-backed handoff."
            )
        if remote_sha:
            anc = runtime.run_target_git(
                ["merge-base", "--is-ancestor", remote_sha, head],
                cwd=worktree_path,
                check=False,
            )
            if anc.returncode != 0:
                raise ValueError(
                    f"Remote branch {resolved_branch!r} ({remote_sha[:8]}) drifted ahead of "
                    f"approved handoff {head[:8]}."
                )
    env, _pr = open_pr_and_build_handoff(
        runtime,
        spec=spec,
        worktree_path=worktree_path,
        branch_name=resolved_branch,
        head_sha=head,
        coding_ms=coding_ms,
        local_review_ms=local_review_ms,
        dispatch_rounds=dispatch_rounds,
        lessons_used=lessons_used or [],
        ade_provider=ade_provider,
        ade_workspace_ref=ade_workspace_ref,
        ade_session_ref=ade_session_ref,
        reviewed_head_sha=reviewed_head_sha,
        review_profile=review_profile,
        verify_profile=verify_profile,
        force_push=(grant is None),
        publish_state=True,
        pr_report_ctx=handoff_pr_ctx,
    )
    return env


def run_poll_approved_prs(
    runtime: EngineRuntime,
    merge_queue: MergeQueue,
    *,
    spec_id: str | None = None,
    exclude_spec_ids: Collection[str] | None = None,
    worker_role: WorkerRole | str | None = None,
    owner_filter: str | None = None,
) -> list[RunRecord]:
    role = _normalize_worker_role(worker_role, runtime.config.worker_role)
    if role not in {WorkerRole.ALL, WorkerRole.CONVERGE}:
        return []
    owner = (
        owner_filter.strip() or None if owner_filter is not None else runtime.config.owner_filter
    )
    norm_id = spec_id.strip().upper() if spec_id and spec_id.strip() else None
    excluded = {item.strip().upper() for item in (exclude_spec_ids or ()) if item.strip()}
    specs = runtime.sync_specs()
    by_id = {s.id: s for s in specs}
    processed: list[RunRecord] = []

    for spec in specs:
        if (
            (norm_id and spec.id != norm_id)
            or spec.id in excluded
            or not _matches_owner(spec, owner)
            or spec.archived
            or spec.status in {SpecStatus.MERGED, SpecStatus.CLOSED}
        ):
            continue
        latest = runtime.store.get_latest_run_for_spec(spec.id)
        if latest is None or latest.phase != RunPhase.NEEDS_HUMAN:
            continue
        awaiting = latest.needs_human_gate == NeedsHumanGate.AWAITING_PR_APPROVAL
        if latest.pr_number is None and (spec.is_promotion or not awaiting):
            continue
        pr = runtime.safe_get_pull_request(
            branch_name=latest.branch_name,
            pr_number=latest.pr_number,
            spec_id=spec.id,
            run_id=latest.id,
        )
        if pr is None:
            continue
        reason = validate_pr_branch_identity(spec, latest.branch_name, pr)
        if reason:
            if latest.status_reason != reason:
                processed.append(runtime.pause_cb(spec, latest, reason))
        elif pr.state == PullRequestState.MERGED:
            processed.append(merge_queue.record_external_merge(spec, latest, pr))
        elif (
            awaiting
            and runtime.are_dependencies_merged(spec, by_id)
            and runtime.is_pr_ready_to_merge(spec.target_branch, pr)
        ):
            out = merge_queue.land(spec, latest, pr, allow_drift_autofix=False)
            if (
                out.merged
                or out.run.phase != latest.phase
                or out.run.needs_human_gate != latest.needs_human_gate
            ):
                processed.append(out.run)
    return processed


def _allow_resumable_needs_human(
    runtime: EngineRuntime,
    spec: SpecContract,
    *,
    stage: RunStage,
    plan: WorkPlan | None,
    latest: RunRecord | None,
) -> bool:
    if (
        plan is not None
        and plan.spec.id == spec.id
        and plan.stage == stage
        and plan_matches_latest_run(plan, latest)
    ):
        return plan.allow_resumable_needs_human
    if stage != RunStage.CONVERGE or spec.is_promotion:
        return False
    if latest is None or latest.phase != RunPhase.NEEDS_HUMAN:
        return False
    if latest.pr_number is not None and latest.head_sha:
        pr = runtime.safe_get_pull_request(
            branch_name=latest.branch_name,
            pr_number=latest.pr_number,
            spec_id=spec.id,
            run_id=latest.id,
        )
        if pr is not None and validate_pr_branch_identity(spec, latest.branch_name, pr):
            return False
        if pr is not None and pr.state == PullRequestState.OPEN:
            live = runtime.resolve_live_pr_head_sha(latest.branch_name, pr)
            if live and live != latest.head_sha:
                return True
    env = runtime.read_handoff_envelopes(pull_first=False).get(spec.id.upper())
    return bool(
        env is not None
        and env.state == HandoffState.READY_FOR_CONVERGE
        and not (latest.head_sha and env.head_sha and latest.head_sha == env.head_sha)
    )


def _validate_boundary_resume_context(
    runtime: EngineRuntime,
    promotion: PromotionCoordinator,
    spec_id: str,
    *,
    run_id: str | None,
    expected_sha: str,
    pull_handoff: bool = False,
) -> tuple[SpecContract, RunRecord, Path, SpecContract, str, str, list[str], str | None]:
    """Fail-closed validation of a waivable Gate #2 pause prior to queuing or resuming."""
    normalized_sha = expected_sha.strip().lower()
    if not _FULL_HEX_SHA_RE.fullmatch(normalized_sha):
        raise ValueError(
            f"--sha must be a full 40-character hexadecimal Git commit SHA, got {expected_sha!r}."
        )

    spec = runtime.spec_store.get_spec(spec_id)
    if spec.archived or spec.status in _TERMINAL_OR_DRAFT:
        raise ValueError(
            f"Cannot approve boundary for Spec {spec.id} in terminal/draft state "
            f"(status={spec.status.value}, archived={spec.archived})."
        )
    if spec.spec_review and not spec.spec_approved:
        raise ValueError(
            f"Cannot approve boundary for Spec {spec.id}: upfront spec approval "
            "(Gate #1) is missing or revoked."
        )

    latest = runtime.store.get_latest_run_for_spec(spec.id)
    if latest is None:
        raise ValueError(f"Spec {spec.id} has no run to approve.")
    if run_id is not None and latest.id != run_id.strip():
        raise ValueError(
            f"Run ID mismatch for {spec.id}: expected {run_id.strip()!r}, "
            f"latest run is {latest.id!r}."
        )
    if (
        latest.phase != RunPhase.NEEDS_HUMAN
        or latest.needs_human_gate != NeedsHumanGate.PATH_BOUNDARY_VIOLATION
    ):
        raise ValueError(
            f"Run {latest.id} ({spec.id}) is not paused at path_boundary_violation "
            f"(phase={latest.phase.value}, gate={latest.needs_human_gate})."
        )
    if not latest.head_sha or latest.head_sha.strip().lower() != normalized_sha:
        raise ValueError(
            f"HEAD SHA mismatch for {spec.id} ({latest.id}): expected {normalized_sha}, "
            f"paused run head_sha is {latest.head_sha!r}."
        )
    if not latest.base_sha or not latest.base_sha.strip():
        raise ValueError(f"Paused run {latest.id} ({spec.id}) is missing base_sha evidence.")
    if (
        latest.boundary_check is None
        or not latest.boundary_check.waivable
        or bool(latest.boundary_check.nonwaivable_reasons)
    ):
        reasons = (
            ", ".join(r.value for r in latest.boundary_check.nonwaivable_reasons)
            if latest.boundary_check is not None and latest.boundary_check.nonwaivable_reasons
            else "missing_boundary_evidence"
        )
        raise ValueError(
            f"Boundary pause on {spec.id} ({latest.id}) is non-waivable ({reasons}); "
            "use `forgecruise run retry` instead."
        )

    local_host = runtime.config.resolved_host_id()
    if latest.executor_host != local_host:
        raise ValueError(
            f"Boundary approval & resume are owner-host-only: run {latest.id} belongs to "
            f"{latest.executor_host!r}, not local host {local_host!r}."
        )
    env_blob_oid: str | None = None
    if runtime.config.handoff_mode == HandoffMode.GIT_STATE:
        if not runtime.handoff_enabled():
            raise ValueError(f"Missing fc/state channel for {spec.id}")
        assert runtime.handoff_channel is not None
        env, env_blob_oid = runtime.handoff_channel.get_envelope_with_oid(
            runtime.channel_project_id(), spec.id, pull_first=pull_handoff
        )
        if env is None:
            raise ValueError(f"Missing fc/state pause for {spec.id}")
        if env.executor_host != local_host:
            raise ValueError(
                f"fc/state ownership mismatch for {spec.id}: owned by {env.executor_host!r}, "
                f"not local host {local_host!r}."
            )
        if (
            env.state != HandoffState.NEEDS_HUMAN
            or env.gate != NeedsHumanGate.PATH_BOUNDARY_VIOLATION
            or (env.head_sha or "").strip().lower() != normalized_sha
        ):
            raise ValueError(
                f"fc/state envelope for {spec.id} does not match paused Gate #2 state "
                f"(state={env.state.value}, gate={env.gate}, head_sha={env.head_sha!r})."
            )

    if not latest.worktree_path:
        raise ValueError(f"Paused run {latest.id} ({spec.id}) has no retained worktree_path.")
    wt_path = runtime.validate_retained_worktree(latest)

    policy_digest = runtime.boundary_policy_digest()
    if spec.is_promotion:
        if not spec.promote_from:
            raise ValueError(f"Promotion Spec {spec.id} is missing promote_from.")
        paused_remote_source_sha = lookup_paused_promote_from_remote_sha(runtime, latest)
        if drift_reason := check_promotion_source_drift(
            runtime,
            spec,
            wt_path=wt_path,
            worktree_head_sha=normalized_sha,
            paused_remote_source_sha=paused_remote_source_sha,
        ):
            raise ValueError(drift_reason)
        target_sha = runtime.resolve_target_branch_sha(spec.target_branch).strip().lower()
        _unpromoted, eval_spec, effective_spec_sha = (
            promotion.compute_promotion_envelope_and_digest(
                spec,
                source_sha=normalized_sha,
                target_sha=target_sha,
                audit_base_sha=latest.base_sha,
            )
        )
    else:
        eval_spec = spec
        effective_spec_sha = compute_spec_sha(spec)
        anc_proc = runtime.run_target_git(
            ["merge-base", "--is-ancestor", latest.base_sha, normalized_sha],
            cwd=wt_path,
            check=False,
        )
        if anc_proc.returncode != 0:
            raise ValueError(
                f"Paused base_sha ({latest.base_sha[:8]}) is not an ancestor of "
                f"HEAD ({normalized_sha[:8]})."
            )

    # Verify spec_sha, base_sha, and policy_digest still match the recorded Gate #2 pause event.
    pause_events = runtime.store.list_events_by_types(["run.needs_human"], run_ids=[latest.id])
    for ev in reversed(pause_events):
        ev_payload = ev.payload if isinstance(ev.payload, dict) else {}
        if ev_payload.get("pause_revision") != latest.pause_revision:
            continue
        if ev_payload.get("gate") != NeedsHumanGate.PATH_BOUNDARY_VIOLATION.value:
            continue
        if (
            ev_payload.get("handoff_mode") != runtime.config.handoff_mode.value
            or ev_payload.get("executor_host") != local_host
        ):
            raise ValueError(
                f"Gate #2 handoff mode or executor changed for {latest.id}; retry instead."
            )
        if not spec.is_promotion:
            # Older pauses could advertise a waiver even when ls-remote failed.
            remote = ev_payload.get("publication_remote_sha", "unavailable")
            if remote is not None and (
                not isinstance(remote, str) or not _FULL_HEX_SHA_RE.fullmatch(remote)
            ):
                raise ValueError(f"Missing publication evidence for {latest.id}. Retry instead.")
        paused_spec_sha = ev_payload.get("spec_sha")
        if ev_payload.get("head_sha") != latest.head_sha:
            raise ValueError(f"Missing or stale Gate #2 HEAD evidence for {latest.id}")
        if paused_spec_sha != effective_spec_sha:
            raise ValueError(
                f"Spec contract or Promotion envelope drifted since Gate #2 pause on {spec.id} "
                f"({latest.id}); retry instead."
            )
        paused_policy = ev_payload.get("policy_digest")
        if paused_policy != policy_digest:
            raise ValueError(
                f"Boundary policy changed since Gate #2 pause on {spec.id} ({latest.id}); "
                "retry to re-evaluate under the updated policy."
            )
        paused_base = ev_payload.get("base_sha")
        if paused_base != latest.base_sha:
            raise ValueError(
                f"Base SHA mismatch since Gate #2 pause on {spec.id} ({latest.id}); retry instead."
            )
        break
    else:
        raise ValueError(f"Missing Gate #2 pause evidence for {latest.id}. Retry instead.")

    live_check = runtime.sandbox.check_path_boundaries(
        wt_path,
        latest.base_sha,
        eval_spec,
        grant=latest.boundary_approval,
        spec_sha=effective_spec_sha,
    )
    if live_check.nonwaivable_reasons:
        reasons = ", ".join(r.value for r in live_check.nonwaivable_reasons)
        raise ValueError(
            f"Live worktree check for {spec.id} ({latest.id}) detected non-waivable violation(s): "
            f"{reasons}."
        )
    if live_check.passed or not live_check.waivable:
        raise ValueError(
            f"Live worktree check for {spec.id} ({latest.id}) no longer matches a waivable "
            "Gate #2 violation; retry instead."
        )
    paused_offending = sorted(
        {*latest.boundary_check.unauthorized_protected, *latest.boundary_check.outside_allowed}
    )
    live_offending = sorted({*live_check.unauthorized_protected, *live_check.outside_allowed})
    if not live_offending or live_offending != paused_offending:
        raise ValueError(
            f"Offending paths drifted for {spec.id} ({latest.id}): "
            f"paused={paused_offending}, live={live_offending}."
        )

    prior_verified: set[str] = set()
    if latest.boundary_approval is not None:
        prior_verified = runtime.sandbox.verify_boundary_grant(
            wt_path,
            latest.base_sha,
            normalized_sha,
            effective_spec_sha,
            policy_digest,
            latest.boundary_approval,
        )
    required_grant_paths = sorted({*live_offending, *prior_verified})

    return (
        spec,
        latest,
        wt_path,
        eval_spec,
        effective_spec_sha,
        policy_digest,
        required_grant_paths,
        env_blob_oid,
    )


def run_request_boundary_approval(
    runtime: EngineRuntime,
    promotion: PromotionCoordinator,
    spec_id: str,
    *,
    run_id: str | None = None,
    expected_sha: str,
    requester: str | None = None,
) -> ControlIntent:
    """Validate Gate #2 pause, snapshot literal blobs, and enqueue `APPROVE_BOUNDARY` intent."""
    (
        spec,
        latest,
        wt_path,
        _eval_spec,
        effective_spec_sha,
        policy_digest,
        offending_paths,
        _env_blob_oid,
    ) = _validate_boundary_resume_context(
        runtime,
        promotion,
        spec_id,
        run_id=run_id,
        expected_sha=expected_sha,
        pull_handoff=False,
    )
    assert latest.base_sha is not None
    normalized_sha = expected_sha.strip().lower()
    entries = runtime.sandbox.snapshot_path_blobs(
        wt_path,
        latest.base_sha,
        normalized_sha,
        offending_paths,
    )
    grant = BoundaryApprovalGrant(
        run_id=latest.id,
        base_sha=latest.base_sha,
        head_sha=normalized_sha,
        spec_sha=effective_spec_sha,
        policy_digest=policy_digest,
        approved_entries=entries,
    )
    dedupe_key = (
        f"approve-boundary:{latest.id}:{latest.pause_revision}:{normalized_sha}:{policy_digest}"
    )
    return runtime.store.enqueue_intent(
        kind=ControlIntentKind.APPROVE_BOUNDARY,
        spec_id=spec.id,
        payload={
            "run_id": latest.id,
            "pause_revision": latest.pause_revision,
            "base_sha": latest.base_sha,
            "spec_sha": effective_spec_sha,
            "policy_digest": policy_digest,
            "grant": grant.model_dump(mode="json"),
            # Durable correlation for recovery if the process exits between Git CAS and COMMIT.
            "transition_id": uuid4().hex,
            "handoff_required": runtime.handoff_enabled(),
        },
        project_id=runtime.project_id,
        expected_run_id=latest.id,
        head_sha=normalized_sha,
        requester=requester,
        dedupe_key=dedupe_key,
    )


def boundary_claim_marker(intent: ControlIntent) -> str:
    return (
        f"Resuming {intent.spec_id} ({intent.payload['run_id']}) after boundary approval "
        f"{intent.payload['transition_id']}."
    )


def restore_interrupted_boundary_claim(runtime: EngineRuntime, intent: ControlIntent) -> bool:
    """Repair a pending transition before eligibility checks. False means defer and retry."""
    channel = runtime.handoff_channel
    handoff_required = bool(intent.payload.get("handoff_required"))
    if not runtime.handoff_enabled() or channel is None:
        # Preserve pending recovery if the intent originally published a git_state claim
        # and the process restarted with handoff_mode=none before compensation confirmed.
        return not handoff_required
    run_id = intent.payload.get("run_id")
    transition = intent.payload.get("transition_id")
    if not isinstance(run_id, str) or not isinstance(transition, str) or not transition:
        return True  # A malformed intent could never have published a claim.
    if (
        runtime.store.get_intent(intent.id) != intent
        or intent.status != ControlIntentStatus.PENDING
    ):
        return False
    try:
        env, oid = channel.get_envelope_with_oid(
            runtime.channel_project_id(), intent.spec_id, pull_first=True
        )
        if env is None or env.reason != boundary_claim_marker(intent):
            return True
        # SQLite may have moved to another revision, phase or run. Only the exact
        # owner-host marker and its remote blob can authorize compensation.
        local_host = runtime.config.resolved_host_id()
        dispatch = env.stage == HandoffStage.DISPATCH
        state = HandoffState.RUNNING if dispatch else HandoffState.CONVERGING
        if (
            not oid
            or env.executor_host != local_host
            or env.spec_id != intent.spec_id
            or env.head_sha != intent.payload.get("head_sha")
            or env.state != state
            or runtime.store.get_intent(intent.id) != intent
        ):
            return False
        run = runtime.store.get_run(run_id)
        if run is not None and run.phase == RunPhase.ABORTED:
            channel.clear_envelope(
                runtime.channel_project_id(),
                intent.spec_id,
                expected_blob_oid=oid,
                expected_host=local_host,
                execution_id=run_id,
                expected_stage=env.stage,
                expected_state=state,
            )
            return True
        if run is not None and run.phase in {RunPhase.MERGED, RunPhase.HANDED_OFF}:
            terminal_state = (
                HandoffState.MERGED
                if run.phase == RunPhase.MERGED
                else HandoffState.READY_FOR_CONVERGE
            )
            terminal_reason = (
                run.status_reason
                or f"Superseded interrupted boundary approval for terminal run {run_id}."
            )
            channel.publish_envelope(
                env.model_copy(
                    update={
                        "state": terminal_state,
                        "gate": None,
                        "reason": terminal_reason,
                        "error_excerpt": terminal_reason,
                        "updated_at": utc_now_iso(),
                    }
                ),
                expected_blob_oid=oid,
                expected_executor_host=local_host,
                expected_stage=env.stage,
                expected_state=state,
                expected_head_sha=env.head_sha,
                execution_id=run_id,
            )
            return True
        reason = (
            run.status_reason
            if run
            and run.pause_revision == intent.payload.get("pause_revision")
            and run.status_reason
            else "Boundary approval interrupted. Recheck the paused run."
        )
        channel.publish_envelope(
            env.model_copy(
                update={
                    "state": HandoffState.NEEDS_HUMAN,
                    "gate": NeedsHumanGate.PATH_BOUNDARY_VIOLATION,
                    "reason": reason,
                    "error_excerpt": reason,
                    "updated_at": utc_now_iso(),
                }
            ),
            expected_blob_oid=oid,
            expected_executor_host=local_host,
            expected_stage=env.stage,
            expected_state=state,
            expected_head_sha=env.head_sha,
            execution_id=run_id,
        )
    except HandoffError:
        # An unacknowledged push may have reached the remote. Keep the durable
        # pending intent until a later pull proves the marker is gone.
        return False
    return True


def _claim_boundary_resume_plan(
    runtime: EngineRuntime,
    planner: WorkPlanner,
    promotion: PromotionCoordinator,
    spec: SpecContract,
    plan: WorkPlan,
    stop_event: threading.Event | None,
) -> tuple[RunRecord, list[Lesson]] | None:
    """Atomically validate, acquire `fc/state` ownership CAS, and consume `APPROVE_BOUNDARY`."""
    intent = plan.boundary_intent
    if intent is None:
        return None
    payload = intent.payload
    raw_run_id = payload.get("run_id")
    raw_sha = payload.get("head_sha")
    raw_rev = payload.get("pause_revision")
    raw_spec_sha = payload.get("spec_sha")
    raw_policy_digest = payload.get("policy_digest")
    raw_grant = payload.get("grant")
    transition_id = payload.get("transition_id")

    def _fail_intent(reason: str) -> None:
        runtime.store.complete_intent(
            intent.id,
            status=ControlIntentStatus.FAILED,
            error=reason,
        )

    # Compensate first, even when admission or grant validation will fail.
    if (
        runtime.store.get_intent(intent.id) != intent
        or intent.status != ControlIntentStatus.PENDING
    ):
        return None
    if not restore_interrupted_boundary_claim(runtime, intent):
        return None

    if (
        not isinstance(raw_run_id, str)
        or not isinstance(raw_sha, str)
        or isinstance(raw_rev, bool)
        or not isinstance(raw_rev, int)
        or not isinstance(raw_spec_sha, str)
        or not isinstance(raw_policy_digest, str)
        or not isinstance(raw_grant, dict)
        or not isinstance(transition_id, str)
        or not transition_id
    ):
        _fail_intent("Malformed approve_boundary intent payload.")
        return None

    try:
        grant = BoundaryApprovalGrant.model_validate(raw_grant)
    except ValidationError as exc:
        _fail_intent(f"Invalid boundary approval grant payload: {exc}")
        return None

    marker = boundary_claim_marker(intent)
    try:
        if spec.is_promotion and spec.promote_from and runtime.should_check_remote_publication():
            try:
                runtime.git_ops.fetch_promotion_refs(
                    spec.promote_from, spec.target_branch, stop_event=stop_event
                )
            except PromotionRefMissing as exc:
                _fail_intent(str(exc))
                return None
            except (WorkspaceError, OSError):
                return None  # No fresh evidence. Keep the pause and retry the intent.
            if stop_event is not None and stop_event.is_set():
                return None
            if runtime.handoff_enabled():
                runtime.sync_local_target_branch_from_origin(spec.target_branch)
        (
            live_spec,
            latest,
            wt_path,
            _eval_spec,
            effective_spec_sha,
            policy_digest,
            offending_paths,
            env_blob_oid,
        ) = _validate_boundary_resume_context(
            runtime,
            promotion,
            spec.id,
            run_id=raw_run_id,
            expected_sha=raw_sha,
            pull_handoff=runtime.handoff_enabled(),
        )
    except Exception as exc:
        _fail_intent(str(exc))
        return None

    # Validate pinned refs and envelope before testing ahead count: a remote rewind
    # may leave zero commits to promote, but must still invalidate the queued grant.
    if live_spec.is_promotion and not promotion.is_promotion_drained(
        live_spec, runtime.spec_store.list_specs(include_archived=True)
    ):
        return None

    normalized_sha = raw_sha.strip().lower()
    if (
        latest.pause_revision != raw_rev
        or effective_spec_sha != raw_spec_sha
        or policy_digest != raw_policy_digest
        or grant.run_id != latest.id
        or grant.head_sha.strip().lower() != normalized_sha
        or grant.base_sha != latest.base_sha
        or grant.spec_sha != effective_spec_sha
        or grant.policy_digest != policy_digest
    ):
        _fail_intent(
            f"Stale boundary approval intent #{intent.id} for {spec.id} ({latest.id}): "
            "run revision, spec digest, or policy digest no longer matches."
        )
        return None

    assert latest.base_sha is not None
    verified_paths = runtime.sandbox.verify_boundary_grant(
        wt_path,
        latest.base_sha,
        normalized_sha,
        effective_spec_sha,
        policy_digest,
        grant,
    )
    missing_paths = sorted(set(offending_paths) - verified_paths)
    if missing_paths:
        _fail_intent(
            f"Boundary grant verification failed for {spec.id} ({latest.id}): "
            f"unverified literal path(s) {', '.join(missing_paths)}."
        )
        return None

    # Finish fallible preparation while the pause and intent are still retryable.
    runtime.sync_specs()
    lessons = [] if live_spec.is_promotion else runtime.lesson_provider(live_spec)

    # Acquire fc/state ownership CAS BEFORE mutating local SQLite state.
    local_host = runtime.config.resolved_host_id()
    raw_contract_spec_sha = compute_spec_sha(live_spec)
    if runtime.handoff_enabled():
        assert runtime.handoff_channel is not None
        published_handoff_stage = (
            HandoffStage.DISPATCH if latest.stage == RunStage.DISPATCH else HandoffStage.CONVERGE
        )
        published_target_state = (
            HandoffState.RUNNING if latest.stage == RunStage.DISPATCH else HandoffState.CONVERGING
        )
        resume_env = build_handoff_envelope(
            project_id=runtime.project_id,
            spec=live_spec,
            run=latest,
            executor_host=local_host,
            stage=published_handoff_stage,
            state=published_target_state,
            reason=marker,
        )
        try:
            runtime.handoff_channel.publish_envelope(
                resume_env,
                expected_blob_oid=env_blob_oid,
                expected_executor_host=local_host,
                expected_owner=live_spec.owner,
                expected_stage=published_handoff_stage,
                expected_state=HandoffState.NEEDS_HUMAN,
                expected_gate=NeedsHumanGate.PATH_BOUNDARY_VIOLATION,
                expected_spec_sha=raw_contract_spec_sha,
                expected_head_sha=normalized_sha,
                execution_id=latest.id,
            )
        except HandoffError as exc:
            # A failed push can have an ambiguous outcome if the acknowledgement was lost.
            if not restore_interrupted_boundary_claim(runtime, intent):
                return None
            _fail_intent(f"fc/state ownership CAS failed before boundary resume: {exc}")
            return None

    try:
        claimed = runtime.store.claim_boundary_resume(
            intent_id=intent.id,
            spec_id=live_spec.id,
            run_id=latest.id,
            expected_pause_revision=raw_rev,
            expected_head_sha=normalized_sha,
            grant=grant,
        )
    except Exception:
        # Leave the intent pending if SQLite or compensation fails. A later pickup
        # can retry without replaying a committed approval.
        restore_interrupted_boundary_claim(runtime, intent)
        raise
    if claimed is None:
        if not restore_interrupted_boundary_claim(runtime, intent):
            return None
        _fail_intent(
            f"Atomic CAS failed claiming boundary resume for {live_spec.id} ({latest.id})."
        )
        return None

    resumed_run, _event = claimed
    planner.bind_claimed_plan(resumed_run.id, plan)
    return resumed_run, lessons


def run_claim_spec(
    runtime: EngineRuntime,
    planner: WorkPlanner,
    claim_lock: threading.Lock,
    spec: SpecContract,
    *,
    stage: RunStage = RunStage.FULL,
    plan: WorkPlan | None = None,
    promotion: PromotionCoordinator | None = None,
    stop_event: threading.Event | None = None,
) -> tuple[RunRecord, list[Lesson]] | None:
    host_id = runtime.config.resolved_host_id()
    candidate_plan = plan if plan is not None else planner.get_cached_plan(spec.id)
    latest = runtime.store.get_latest_run_for_spec(spec.id)
    if (
        candidate_plan is not None
        and candidate_plan.action == RESUME_AFTER_BOUNDARY_APPROVAL
        and candidate_plan.spec.id == spec.id
        and plan_matches_latest_run(candidate_plan, latest)
        and promotion is not None
    ):
        planner.invalidate_plan(spec.id)
        with claim_lock:
            return _claim_boundary_resume_plan(
                runtime, planner, promotion, spec, candidate_plan, stop_event
            )

    if spec.is_promotion:
        if not spec.promote_from:
            raise ValueError(f"Spec {spec.id} is not a Promotion Spec (promote_from is unset)")
        eff_stage, phase, branch = RunStage.CONVERGE, RunPhase.VERIFYING, spec.promote_from
        max_rounds = runtime.config.max_autofix_rounds if runtime.config.promotion_autofix else 0
        lessons: list[Lesson] = []
        lesson_ids: list[str] = []
    else:
        eff_stage, branch = stage, f"fc/{spec.id}-{spec.slug}"
        lessons = runtime.lesson_provider(spec)
        lesson_ids = [item.id for item in lessons]
        phase = RunPhase.IN_REVIEW if eff_stage == RunStage.CONVERGE else RunPhase.CODING
        max_rounds = (
            runtime.config.max_dispatch_autofix_rounds
            if eff_stage == RunStage.DISPATCH
            else runtime.config.max_autofix_rounds
        )

    valid_plan = (
        candidate_plan
        if (
            candidate_plan is not None
            and candidate_plan.spec.id == spec.id
            and candidate_plan.stage == eff_stage
            and plan_matches_latest_run(candidate_plan, latest)
        )
        else None
    )
    allow_resume = _allow_resumable_needs_human(
        runtime, spec, stage=eff_stage, plan=valid_plan, latest=latest
    )
    planner.invalidate_plan(spec.id)
    with claim_lock:
        run = runtime.store.claim_and_create_run(
            spec_id=spec.id,
            phase=phase,
            branch_name=branch,
            target_branch=spec.target_branch,
            max_autofix_rounds=max_rounds,
            lessons_used=lesson_ids,
            stage=eff_stage,
            executor_host=host_id,
            allow_resumable_needs_human=allow_resume,
        )
        if run is None:
            return None
    if valid_plan is not None:
        planner.bind_claimed_plan(run.id, valid_plan)

    runtime.sync_specs()
    runtime.store.append_event(
        "run.started",
        (
            f"Started promotion run {run.id} for {spec.id} ({branch} -> {spec.target_branch})."
            if spec.is_promotion
            else f"Started autonomous run {run.id} for {spec.id}."
        ),
        spec_id=spec.id,
        run_id=run.id,
        payload=(
            {"branch": branch, "target_branch": spec.target_branch, "promotion": True}
            if spec.is_promotion
            else {
                "stage": eff_stage.value,
                "branch": branch,
                "lessons": lesson_ids,
                "executor_host": host_id,
            }
        ),
    )
    return run, lessons


def run_approve_pr(
    runtime: EngineRuntime,
    merge_queue: MergeQueue,
    spec_id: str,
    *,
    approver: str = "engineer",
    expected_run_id: str | None = None,
    expected_head_sha: str | None = None,
    stop_event: threading.Event | None = None,
) -> RunRecord:
    spec = runtime.spec_store.get_spec(spec_id)
    run = runtime.store.get_latest_run_for_spec(spec.id)
    if run is None or run.pr_number is None:
        raise ValueError(f"Spec {spec.id} does not have an open Pull Request to approve")
    if expected_run_id is not None and run.id != expected_run_id:
        raise ValueError(f"Expected run {expected_run_id}, found {run.id}")
    if (
        run.phase != RunPhase.NEEDS_HUMAN
        or run.needs_human_gate != NeedsHumanGate.AWAITING_PR_APPROVAL
    ):
        raise ValueError(f"Run {run.id} is not awaiting PR approval")
    pinned_sha = (expected_head_sha or "").strip() or (run.head_sha or "").strip()
    if run.head_sha and pinned_sha != run.head_sha.strip():
        raise ValueError("Expected head_sha differs from reviewed head_sha")
    live_pr = runtime.safe_get_pull_request(
        branch_name=run.branch_name, pr_number=run.pr_number, spec_id=spec.id, run_id=run.id
    )
    if live_pr is None or live_pr.number != run.pr_number or live_pr.state != PullRequestState.OPEN:
        raise ValueError(f"Cannot confirm open PR #{run.pr_number}")
    reason = validate_pr_branch_identity(spec, run.branch_name, live_pr)
    if reason:
        runtime.pause_cb(spec, run, reason)
        raise ValueError(reason)
    if pinned_sha and runtime.resolve_live_pr_head_sha(run.branch_name, live_pr) != pinned_sha:
        reason = f"PR #{run.pr_number} live head_sha differs from reviewed head_sha {pinned_sha}"
        runtime.pause_cb(spec, run, reason)
        raise ValueError(reason)

    immediate = resolve_subprocess_stop_event(stop_event)
    if immediate is not None and immediate.is_set():
        raise ValueError("Approval cancelled")
    if spec.is_promotion:
        if runtime.should_check_remote_publication() and runtime.has_target_origin():
            runtime.fetch_target_origin()
        if isinstance(runtime.host, LocalGitAdapter) and runtime.handoff_enabled():
            runtime.sync_local_target_branch_from_origin(spec.target_branch)
        with runtime.repo_locks.merge_branch(spec.target_branch):
            if paused := runtime.regate_promotion(
                spec,
                run,
                runtime.resolve_target_branch_sha(spec.target_branch),
                stop_event=stop_event,
            ):
                raise ValueError(
                    paused.status_reason
                    or (
                        "Promotion target or member envelope changed. "
                        "Fresh Gate #2 authorization required."
                    )
                )
    if reason := runtime.approval_error(spec, run):
        runtime.pause_cb(spec, run, reason)
        raise ValueError(reason)
    if spec.is_promotion:
        # Re-confirm live PR identity and head right before host approval.
        rechecked_pr = runtime.safe_get_pull_request(
            branch_name=run.branch_name, pr_number=run.pr_number, spec_id=spec.id, run_id=run.id
        )
        if (
            rechecked_pr is None
            or rechecked_pr.number != run.pr_number
            or rechecked_pr.state != PullRequestState.OPEN
        ):
            raise ValueError(f"Cannot confirm open PR #{run.pr_number}")
        if recheck_reason := validate_pr_branch_identity(spec, run.branch_name, rechecked_pr):
            runtime.pause_cb(spec, run, recheck_reason)
            raise ValueError(recheck_reason)
        if (
            pinned_sha
            and runtime.resolve_live_pr_head_sha(run.branch_name, rechecked_pr) != pinned_sha
        ):
            recheck_reason = (
                f"PR #{run.pr_number} live head_sha differs from reviewed head_sha {pinned_sha}"
            )
            runtime.pause_cb(spec, run, recheck_reason)
            raise ValueError(recheck_reason)
    if immediate is not None and immediate.is_set():
        raise ValueError("Approval cancelled")
    pr = runtime.host.approve_pull_request(pr_number=run.pr_number, approver=approver)
    if reason := validate_pr_branch_identity(spec, run.branch_name, pr):
        return runtime.pause_cb(spec, run, reason)
    run = runtime.store.update_run(run.model_copy(update={"pr_approved": pr.approved}))
    runtime.store.append_event(
        "pr.approved",
        f"PR #{pr.number} for {spec.id} approved by {approver}.",
        spec_id=spec.id,
        run_id=run.id,
    )
    if (
        run.phase == RunPhase.NEEDS_HUMAN
        and run.needs_human_gate == NeedsHumanGate.AWAITING_PR_APPROVAL
        and pr.approved
        and pr.checks_status == CheckStatus.PASSED
        and pr.mergeable
    ):
        return merge_queue.land(
            spec,
            run,
            pr,
            allow_drift_autofix=False,
            pause_on_drift=True,
            stop_event=stop_event,
        ).run
    return run


def _guard_retry_pr_state(
    runtime: EngineRuntime,
    spec: SpecContract,
    latest: RunRecord,
) -> None:
    """Fail closed before destructive retry if recorded PR evidence is merged or unverifiable."""
    if latest.pr_number is not None:
        pr = runtime.safe_get_pull_request(
            branch_name=latest.branch_name,
            pr_number=latest.pr_number,
            spec_id=spec.id,
            run_id=latest.id,
        )
        if pr is None:
            raise ValueError(
                redact_text(
                    f"Cannot retry Spec {spec.id} (run {latest.id}): recorded PR "
                    f"#{latest.pr_number} could not be verified on the configured host "
                    "(PR not found or host lookup failed). Verify host access and inspect "
                    "PR/archive identity or allow normal external-merge reconciliation "
                    "before retrying."
                )
            )
        if pr.number != latest.pr_number:
            raise ValueError(
                redact_text(
                    f"Cannot retry Spec {spec.id} (run {latest.id}): recorded PR "
                    f"#{latest.pr_number} mismatch — host returned PR #{pr.number}. "
                    "Inspect PR identity and archive status manually before retrying."
                )
            )
        if not (pr.branch_name or "").strip():
            raise ValueError(
                redact_text(
                    f"Cannot retry Spec {spec.id} (run {latest.id}): PR #{latest.pr_number} "
                    f"returned an empty source branch (expected {latest.branch_name!r}). "
                    "Inspect PR identity and archive status manually before retrying."
                )
            )
        if branch_err := validate_pr_branch_identity(spec, latest.branch_name, pr):
            raise ValueError(
                redact_text(
                    f"Cannot retry Spec {spec.id} (run {latest.id}): PR #{latest.pr_number} "
                    f"identity mismatch ({branch_err}). "
                    "Inspect PR identity and archive status manually before retrying."
                )
            )
        if pr.target_branch != latest.target_branch:
            raise ValueError(
                redact_text(
                    f"Cannot retry Spec {spec.id} (run {latest.id}): PR #{latest.pr_number} "
                    f"target branch {pr.target_branch!r} disagrees with recorded run "
                    f"target_branch {latest.target_branch!r}. "
                    "Inspect PR identity and archive status manually before retrying."
                )
            )
        if pr.state == PullRequestState.MERGED:
            raise ValueError(
                redact_text(
                    f"Cannot retry Spec {spec.id} (run {latest.id}): PR #{latest.pr_number} "
                    f"is already merged into {pr.target_branch!r}. "
                    "Allow normal external-merge reconciliation instead of retrying."
                )
            )
        if pr.state not in {PullRequestState.OPEN, PullRequestState.CLOSED}:
            raise ValueError(
                redact_text(
                    f"Cannot retry Spec {spec.id} (run {latest.id}): PR #{latest.pr_number} "
                    f"is in unexpected state {pr.state!r}. "
                    "Inspect PR identity and archive status manually before retrying."
                )
            )
        return

    raw_pr_url = (latest.pr_url or "").strip()
    if raw_pr_url:
        raise ValueError(
            redact_text(
                f"Cannot retry Spec {spec.id} (run {latest.id}): run records PR URL "
                f"{raw_pr_url!r} without a recorded PR number, so live PR state cannot be "
                "verified safely. Inspect PR identity and archive status manually before retrying."
            )
        )


def run_retry_spec(runtime: EngineRuntime, spec_id: str) -> SpecContract:
    spec = runtime.spec_store.get_spec(spec_id)
    if spec.archived or spec.status in _TERMINAL_OR_DRAFT:
        raise ValueError(
            f"Cannot retry Spec {spec.id} in terminal/draft state "
            f"(status={spec.status.value}, archived={spec.archived})."
        )
    latest = runtime.store.get_latest_run_for_spec(spec.id)
    if latest is not None and latest.phase == RunPhase.MERGED:
        raise ValueError(f"Cannot retry Spec {spec.id}: latest run {latest.id} is already merged.")
    if latest is not None and latest.phase.is_transient:
        raise ValueError(
            redact_text(
                f"Cannot retry Spec {spec.id}: latest run {latest.id} is currently active "
                f"(phase={latest.phase.value}). Wait for it to finish or abort it first."
            )
        )
    if latest is not None:
        _guard_retry_pr_state(runtime, spec, latest)
    if latest is not None and latest.phase in {RunPhase.NEEDS_HUMAN, RunPhase.HANDED_OFF}:
        if latest.worktree_path:
            runtime.sandbox.cleanup_worktree(Path(latest.worktree_path))
        retry_ts = utc_now_iso()
        runtime.reconcile_running_steps(
            latest.id,
            summary_suffix=" (superseded by retry)",
            finished_at=retry_ts,
        )
        runtime.store.update_run(
            latest.model_copy(
                update={
                    "phase": RunPhase.ABORTED,
                    "status_reason": "Superseded by human retry.",
                    "finished_at": retry_ts,
                }
            )
        )
    if runtime.handoff_enabled():
        assert runtime.handoff_channel is not None
        clear_expected_state = (
            HandoffState.NEEDS_HUMAN
            if (latest is None or latest.phase == RunPhase.NEEDS_HUMAN)
            else None
        )
        with contextlib.suppress(HandoffError):
            runtime.handoff_channel.clear_envelope(
                runtime.channel_project_id(),
                spec.id,
                expected_state=clear_expected_state,
            )
    updated = (
        runtime.spec_store.set_status(spec.id, SpecStatus.READY)
        if spec.status != SpecStatus.READY
        else spec
    )
    runtime.sync_specs()
    runtime.store.append_event(
        "spec.retried", f"Reset {spec.id} to ready for retry.", spec_id=spec.id
    )
    return updated


def run_abort_spec(runtime: EngineRuntime, spec_id: str) -> SpecContract:
    spec = runtime.spec_store.get_spec(spec_id)
    if spec.archived or spec.status in _TERMINAL_OR_DRAFT:
        raise ValueError(
            f"Cannot abort Spec {spec.id} in terminal/draft state "
            f"(status={spec.status.value}, archived={spec.archived})."
        )
    latest = runtime.store.get_latest_run_for_spec(spec.id)
    if latest is not None and latest.phase == RunPhase.MERGED:
        raise ValueError(f"Cannot abort Spec {spec.id}: latest run {latest.id} is already merged.")
    if latest is not None and latest.phase not in {RunPhase.MERGED, RunPhase.ABORTED}:
        if latest.worktree_path:
            runtime.sandbox.cleanup_worktree(Path(latest.worktree_path))
        abort_ts = utc_now_iso()
        runtime.reconcile_running_steps(
            latest.id,
            summary_suffix=" (aborted by engineer)",
            finished_at=abort_ts,
        )
        runtime.store.update_run(
            latest.model_copy(
                update={
                    "phase": RunPhase.ABORTED,
                    "status_reason": "Aborted by engineer.",
                    "finished_at": abort_ts,
                }
            )
        )
    if runtime.handoff_enabled():
        assert runtime.handoff_channel is not None
        with contextlib.suppress(HandoffError):
            runtime.handoff_channel.clear_envelope(runtime.channel_project_id(), spec.id)
    updated = runtime.spec_store.set_status(spec.id, SpecStatus.CLOSED)
    runtime.sync_specs()
    runtime.store.append_event(
        "run.aborted",
        f"Aborted execution and closed {spec.id}.",
        spec_id=spec.id,
        run_id=latest.id if latest else None,
    )
    return updated


def reconcile_worker_exception(
    runtime: EngineRuntime, spec: SpecContract, run: RunRecord, exc: Exception
) -> RunRecord:
    err_msg = f"Worker failed unexpectedly on {spec.id} ({run.id}): {exc}"
    now = utc_now_iso()
    with contextlib.suppress(Exception):
        runtime.reconcile_running_steps(
            run.id,
            summary_suffix=f" (aborted: {exc})",
            finished_at=now,
        )
    latest = runtime.store.get_run(run.id) or run
    if not latest.phase.is_transient:
        return latest
    h_stage = HandoffStage.DISPATCH if latest.stage == RunStage.DISPATCH else HandoffStage.CONVERGE
    return runtime.pause_cb(
        spec, latest.model_copy(update={"finished_at": now}), err_msg, handoff_stage=h_stage
    )
