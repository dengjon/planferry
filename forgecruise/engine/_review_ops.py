"""Review step runner and finding delta persistence for `ConvergenceLoop`."""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from forgecruise.council import (
    CouncilExecutionPlan,
    CouncilExecutionResult,
    CouncilIncompleteError,
    CouncilVerdict,
    build_engine_seat_spec,
    compute_council_provenance,
    compute_engine_council_verdict,
    execute_council_seats,
    format_engine_council_comment,
    format_judge_summary_markdown,
)
from forgecruise.engine._helpers import (
    _excerpt,
    classify_review_failure_outcome,
    elapsed_ms_since,
)
from forgecruise.engine._pr_guard import validate_pr_branch_identity
from forgecruise.engine._runtime import EngineRuntime
from forgecruise.models import (
    FinalAuditStatus,
    FindingDisposition,
    HandoffStage,
    PathBoundaryCheck,
    PullRequestInfo,
    ReviewCompletionStatus,
    ReviewFinding,
    ReviewMode,
    ReviewResult,
    ReviewScopePolicy,
    RunPhase,
    RunRecord,
    SkepticExecutionSummary,
    SpecContract,
    StepKind,
    StepOutcomeCode,
    StepStatus,
)
from forgecruise.ports import AgentRunner
from forgecruise.projections import redact_text
from forgecruise.review import (
    ReadOnlyReviewViolationError,
    annotate_finding_deltas,
    assert_readonly_worktree_unchanged,
    build_issue_ledger,
    normalize_finding_fingerprint,
)
from forgecruise.runners._protocol import RunnerTimeoutError
from forgecruise.workspace import resolve_subprocess_stop_event

_MAX_COVERAGE_EVENT_FILES = 20


def _emit_council_completed_event(
    runtime: EngineRuntime,
    *,
    spec: SpecContract,
    run_id: str,
    round_num: int,
    stage: str,
    head_sha: str,
    result: CouncilExecutionResult,
    base_sha: str | None = None,
) -> None:
    """Emit redacted `review.council_completed` runtime event for Blocking or Advisory Council."""
    trigger_val = result.plan.trigger.value if result.plan.trigger is not None else None
    succeeded_n = sum(
        1 for seat in result.seat_results if seat.status == "ok" and seat.review_result is not None
    )
    failed_n = result.plan.seats - succeeded_n
    blocking_n = sum(
        1
        for item in result.findings
        if item.disposition == FindingDisposition.ACTIVE and item.severity.blocks_merge
    )
    non_blocking_n = sum(
        1
        for item in result.findings
        if item.disposition == FindingDisposition.ACTIVE and not item.severity.blocks_merge
    )
    reassigned_n, degraded_homogeneity = compute_council_provenance(
        result.plan, result.seat_results
    )
    reassigned_note = (
        f", {reassigned_n} reassigned" + (", degraded homogeneity" if degraded_homogeneity else "")
        if reassigned_n > 0
        else ""
    )
    message = redact_text(
        f"Council review ({result.plan.effective_mode}, trigger={trigger_val}) "
        f"finished round {round_num} for {spec.id} at {head_sha[:8]}: "
        f"verdict={result.verdict.value} ({succeeded_n}/{result.plan.seats} seat(s) ok"
        f"{reassigned_note}, {blocking_n} blocking, {non_blocking_n} non-blocking)."
    )
    payload: dict[str, Any] = {
        "round": round_num,
        "stage": stage,
        "mode": result.plan.effective_mode,
        "review_mode": "full_council",
        "trigger": trigger_val,
        "verdict": result.verdict.value,
        "head_sha": head_sha,
        "expected_seats": result.plan.seats,
        "succeeded_seats": succeeded_n,
        "failed_seats": failed_n,
        "reassigned_seats": reassigned_n,
        "degraded_homogeneity": degraded_homogeneity,
        "unavailable_seat_policy": result.plan.unavailable_seat_policy,
        "blocking_findings": blocking_n,
        "non_blocking_findings": non_blocking_n,
        "plan_digest": result.plan.plan_digest(),
        "error_summary": redact_text(result.error_summary) if result.error_summary else "",
        "seats": [
            {
                "seat_index": seat.seat_index,
                "seat_id": seat.charter.seat_id,
                "runner": seat.runner_name,
                "model": seat.requested_model,
                "effort": seat.requested_effort.value if seat.requested_effort else None,
                "executed_runner": seat.executed_runner_name,
                "executed_model": seat.executed_model,
                "executed_effort": (seat.executed_effort.value if seat.executed_effort else None),
                "reassigned_from": seat.reassigned_from,
                "reassign_reason_code": seat.reassign_reason_code,
                "reassign_reason": (
                    redact_text(seat.reassign_reason) if seat.reassign_reason else None
                ),
                "status": seat.status,
                "duration_ms": seat.duration_ms,
                "findings": (
                    len(seat.review_result.findings) if seat.review_result is not None else 0
                ),
                "error": redact_text(seat.error) if seat.error else None,
            }
            for seat in result.seat_results
        ],
    }
    if base_sha:
        payload["base_sha"] = base_sha
    runtime.store.append_event(
        "review.council_completed",
        message,
        spec_id=spec.id,
        run_id=run_id,
        payload=payload,
    )


def _emit_frozen_delta_completed_event(
    runtime: EngineRuntime,
    *,
    spec: SpecContract,
    run_id: str,
    round_num: int,
    stage: str,
    base_sha: str,
    prev_head_sha: str,
    head_sha: str,
    plan: CouncilExecutionPlan,
    result: ReviewResult,
) -> None:
    """Emit redacted `review.frozen_delta_completed` for authorized Round 1+ split delta."""
    blocking_n = sum(
        1
        for item in result.findings
        if item.disposition == FindingDisposition.ACTIVE and item.severity.blocks_merge
    )
    non_blocking_n = sum(
        1
        for item in result.findings
        if item.disposition == FindingDisposition.ACTIVE and not item.severity.blocks_merge
    )
    complete = result.completion_status == ReviewCompletionStatus.COMPLETE
    runtime.store.append_event(
        "review.frozen_delta_completed",
        redact_text(
            f"Frozen-delta review finished round {round_num} for {spec.id} "
            f"({prev_head_sha[:8]}..{head_sha[:8]}): "
            f"complete={complete}, {blocking_n} blocking, {non_blocking_n} non-blocking."
        ),
        spec_id=spec.id,
        run_id=run_id,
        payload={
            "round": round_num,
            "stage": stage,
            "review_mode": "frozen_delta",
            "base_sha": base_sha,
            "prev_head_sha": prev_head_sha,
            "head_sha": head_sha,
            "plan_digest": plan.plan_digest(),
            "complete": complete,
            "blocking_findings": blocking_n,
            "non_blocking_findings": non_blocking_n,
        },
    )


def _verify_prior_council_review_history(
    runtime: EngineRuntime,
    *,
    run_id: str,
    stage: str,
    round_num: int,
    base_sha: str,
    prev_head_sha: str | None,
    prior_findings: list[ReviewFinding] | None,
    council_plan: CouncilExecutionPlan | None,
) -> bool:
    """Verify `prev_head_sha` and `prior_findings` against a completed prior Council chain."""
    if (
        stage != "converge"
        or council_plan is None
        or not council_plan.is_blocking
        or round_num < 1
        or not base_sha.strip()
        or not prev_head_sha
        or prior_findings is None
    ):
        return False

    expected_digest = council_plan.plan_digest()
    events = runtime.store.list_events_by_types(
        ["review.council_completed", "review.frozen_delta_completed"],
        run_ids=[run_id],
    )
    if not events:
        return False

    # A retry replaces its round and invalidates descendants, but can still
    # validate against the preceding round, even after a failed attempt.
    completed: dict[int, tuple[str, int]] = {}
    for ev in events:
        payload = ev.payload if isinstance(ev.payload, dict) else {}
        if payload.get("stage") != stage:
            continue
        ev_round = payload.get("round")
        if type(ev_round) is not int or not 0 <= ev_round < round_num:
            continue
        for stale_round in [r for r in completed if r >= ev_round]:
            del completed[stale_round]
        if payload.get("plan_digest") != expected_digest or payload.get("base_sha") != base_sha:
            continue
        ev_head = payload.get("head_sha")
        if not isinstance(ev_head, str) or not ev_head.strip():
            continue
        count = payload.get("blocking_findings")
        if type(count) is not int or count < 0:
            continue

        if ev.event_type == "review.council_completed":
            expected_verdict = (
                CouncilVerdict.DO_NOT_MERGE_RECOMMENDED if count else CouncilVerdict.READY_TO_MERGE
            )
            if (
                payload.get("mode") != "blocking"
                or payload.get("verdict") != expected_verdict.value
                or payload.get("complete", True) is not True
            ):
                continue
        elif ev.event_type == "review.frozen_delta_completed":
            parent = completed.get(ev_round - 1)
            if (
                payload.get("complete") is not True
                or parent is None
                or payload.get("prev_head_sha") != parent[0]
            ):
                continue
        else:
            continue
        completed[ev_round] = (ev_head, count)

    prior_round = round_num - 1
    prior = completed.get(prior_round)
    if prior is None or prior[0] != prev_head_sha:
        return False
    prior_event_blocking = prior[1]
    stage_prefix = f"{run_id}-{stage}-r{prior_round}-"
    stage_re = re.compile(rf"^{re.escape(run_id)}-(.+)-r\d+-")
    persisted_prior: list[ReviewFinding] = []
    for item in runtime.store.list_findings(run_id, round_num=prior_round):
        match = stage_re.match(item.id)
        if match is not None and match.group(1) != stage:
            continue
        if match is None or item.id.startswith(stage_prefix):
            persisted_prior.append(item)

    persisted_ledger = build_issue_ledger(persisted_prior)
    passed_ledger = build_issue_ledger(prior_findings)
    if prior_event_blocking != len(persisted_ledger) or len(passed_ledger) != len(persisted_ledger):
        return False

    # IDs are positional. Compare the stored defect and evidence, excluding transient
    # anchors, project metadata and derived cross-round presentation fields.
    def ledger_records(items: list[ReviewFinding]) -> dict[str, dict[str, Any]]:
        return {
            item.id: item.model_dump(
                exclude={
                    "changed_anchor",
                    "impact_anchor",
                    "project_id",
                    "delta",
                    "previous_severity",
                }
            )
            for item in items
        }

    return ledger_records(passed_ledger) == ledger_records(persisted_ledger)


def _format_frozen_delta_review_comment(
    *,
    round_num: int,
    base_sha: str,
    prev_head_sha: str,
    head_sha: str,
    summary: str,
    findings: Sequence[ReviewFinding],
    is_complete: bool,
    skeptic_summary: Any | None = None,
) -> str:
    """Render an honest Round 1+ Frozen-Delta PR comment without synthetic Council seats/quorum."""
    active_blocking = [
        item
        for item in findings
        if item.disposition == FindingDisposition.ACTIVE and item.severity.blocks_merge
    ]
    non_blocking = [
        item
        for item in findings
        if item.disposition == FindingDisposition.ACTIVE and not item.severity.blocks_merge
    ]
    refuted_n = sum(
        1 for item in findings if item.disposition == FindingDisposition.REFUTED_BY_VERIFIER
    )
    status_label = "INCOMPLETE" if not is_complete else ("BLOCKED" if active_blocking else "PASSED")
    lines: list[str] = [
        f"## ForgeCruise Frozen-Delta Review (Round {round_num})",
        "",
        "- **Review Mode:** `frozen_delta`",
        f"- **Status:** `{status_label}`",
        f"- **Refs:** `{prev_head_sha[:12]}..{head_sha[:12]}` (base `{base_sha[:12]}`)",
        f"- **Reviewed Commit:** `{head_sha}`",
        (
            f"- **Findings:** {len(active_blocking)} active blocking, "
            f"{len(non_blocking)} non-blocking" + (f", {refuted_n} refuted" if refuted_n else "")
        ),
        f"- **Summary:** {redact_text(summary)}",
    ]
    if active_blocking:
        lines.extend(["", "### Active Blocking Findings"])
        for item in active_blocking[:10]:
            loc = (
                f"`{item.file_path}:{item.line}`"
                if item.file_path and item.line is not None
                else (f"`{item.file_path}`" if item.file_path else "(general)")
            )
            lines.append(
                f"- **[{item.severity.value.upper()}]** `{item.category}` {loc} — **{item.title}**"
            )
    lines.extend(format_judge_summary_markdown(skeptic_summary))
    lines.append("")
    return redact_text("\n".join(lines))


def _resolve_coverage_event_mode(
    result: ReviewResult,
    *,
    round_num: int,
    prev_head_sha: str | None,
    review_mode: ReviewMode | None,
    scope_policy: ReviewScopePolicy,
    blocking_council: bool = False,
) -> str:
    _ = (result, round_num, prev_head_sha, scope_policy, blocking_council)
    if review_mode is not None:
        return review_mode.value
    return ReviewMode.DISCOVERY.value


def _format_tier1_warning_note(result: ReviewResult, *, round_num: int, review_label: str) -> str:
    t1_pct = (
        f"{result.tier1_coverage_ratio * 100.0:.1f}%"
        if result.tier1_coverage_ratio is not None
        else "N/A"
    )
    all_pct = (
        f"{result.diff_coverage_ratio * 100.0:.1f}%"
        if result.diff_coverage_ratio is not None
        else "N/A"
    )
    return redact_text(
        f"[Round {round_num} {review_label}] WARNING: Review diff coverage truncated "
        f"(Tier-1 coverage {t1_pct}, overall {all_pct}; {result.tier1_truncated_bytes} Tier-1 B / "
        f"{result.truncated_bytes} total B uncovered across {len(result.truncated_files)} file(s))."
    )


class CoverageWarningTracker:
    """Tracks deferred Tier-1 coverage warnings and posts each once on the first eligible PR."""

    def __init__(
        self, runtime: EngineRuntime, spec_id: str, run_id: str, post_review_comments: bool
    ) -> None:
        self.runtime = runtime
        self.spec_id = spec_id
        self.run_id = run_id
        self.post_review_comments = post_review_comments
        self.pending: list[str] = []
        self.posted: set[str] = set()

    def record(self, note: str, *, posted_now: bool) -> None:
        if posted_now:
            self.posted.add(note)
        elif note not in self.posted and note not in self.pending:
            self.pending.append(note)

    def flush(self, pr_info: PullRequestInfo | None) -> None:
        if not (self.post_review_comments and pr_info is not None and self.pending):
            return
        for warning_body in list(self.pending):
            if warning_body not in self.posted:
                self.runtime.safe_post_comment(
                    pr_number=pr_info.number,
                    body=warning_body,
                    spec_id=self.spec_id,
                    run_id=self.run_id,
                )
                self.posted.add(warning_body)
        self.pending.clear()


def _skeptic_event_summaries(summary: SkepticExecutionSummary) -> Iterator[SkepticExecutionSummary]:
    """Harness counts all submitted candidates, but only verdicts from completed calls."""
    if not summary.batches and len(set(summary.unadjudicated_reasons.values())) <= 1:
        yield summary
        return

    submitted: set[str] = set()
    for batch in summary.batches:
        ids = batch.submitted_finding_ids
        submitted.update(ids)
        reasons = {
            fid: summary.unadjudicated_reasons[fid]
            for fid in ids
            if fid in summary.unadjudicated_reasons
        }
        yield SkepticExecutionSummary(
            mode=summary.mode,
            invoked=True,
            completed=batch.completed,
            candidate_count=len(ids),
            confirmed_count=batch.unchanged_confirmed_count + batch.severity_reduced_count,
            unchanged_confirmed_count=batch.unchanged_confirmed_count,
            severity_reduced_count=batch.severity_reduced_count,
            refuted_count=batch.refuted_count,
            unadjudicated_count=batch.unadjudicated_count,
            relation=batch.relation,
            reviewer_identity=summary.reviewer_identity,
            verifier_identity=batch.verifier_identity,
            batches=[batch],
            unadjudicated_finding_ids=list(reasons),
            unadjudicated_reasons=reasons,
            verdict_rationales={
                fid: summary.verdict_rationales[fid]
                for fid in ids
                if fid in summary.verdict_rationales
            },
        )

    skipped: dict[str, list[str]] = {}
    for fid, reason in summary.unadjudicated_reasons.items():
        if fid not in submitted:
            skipped.setdefault(reason, []).append(fid)
    for reason, skipped_ids in skipped.items():
        yield SkepticExecutionSummary(
            mode=summary.mode,
            skip_reason=reason,
            candidate_count=len(skipped_ids),
            unadjudicated_count=len(skipped_ids),
            unadjudicated_finding_ids=skipped_ids,
            unadjudicated_reasons=dict.fromkeys(skipped_ids, reason),
            reviewer_identity=summary.reviewer_identity,
            verifier_identity=None if submitted else summary.verifier_identity,
            relation=None if submitted else summary.relation,
        )


def _emit_skeptic_event(
    runtime: EngineRuntime,
    *,
    spec: SpecContract,
    run_id: str,
    round_num: int,
    skeptic_summary: SkepticExecutionSummary,
    verdicts_total: int,
) -> None:
    if skeptic_summary.invoked:
        rev_id = skeptic_summary.reviewer_identity
        ver_id = skeptic_summary.verifier_identity
        runtime.store.append_event(
            "review.skeptic_verified",
            redact_text(
                f"Skeptic Verifier audited round {round_num} findings for {spec.id}: "
                f"{skeptic_summary.unchanged_confirmed_count} unchanged confirmed, "
                f"{skeptic_summary.severity_reduced_count} severity reduced, "
                f"{skeptic_summary.refuted_count} refuted, "
                f"{skeptic_summary.unadjudicated_count} unadjudicated "
                f"(candidates={skeptic_summary.candidate_count}, "
                f"completed={skeptic_summary.completed})."
            ),
            spec_id=spec.id,
            run_id=run_id,
            payload={
                "round": round_num,
                "mode": skeptic_summary.mode,
                "invoked": True,
                "completed": skeptic_summary.completed,
                "candidates": skeptic_summary.candidate_count,
                "confirmed": skeptic_summary.confirmed_count,
                "unchanged_confirmed": skeptic_summary.unchanged_confirmed_count,
                "severity_reduced": skeptic_summary.severity_reduced_count,
                "refuted": skeptic_summary.refuted_count,
                "unadjudicated": skeptic_summary.unadjudicated_count,
                "unadjudicated_finding_ids": list(skeptic_summary.unadjudicated_finding_ids),
                "unadjudicated_reasons": {
                    fid: redact_text(reason)
                    for fid, reason in skeptic_summary.unadjudicated_reasons.items()
                },
                "verdict_rationales": {
                    fid: redact_text(rat) for fid, rat in skeptic_summary.verdict_rationales.items()
                },
                "batches": [
                    {
                        "verifier_runner": batch.verifier_identity.runner_kind,
                        "verifier_model": batch.verifier_identity.requested_model,
                        "verifier_certainty": batch.verifier_identity.identity_certainty,
                        "relation": batch.relation,
                        "submitted_finding_ids": list(batch.submitted_finding_ids),
                        "completed": batch.completed,
                        "unchanged_confirmed": batch.unchanged_confirmed_count,
                        "severity_reduced": batch.severity_reduced_count,
                        "refuted": batch.refuted_count,
                        "unadjudicated": batch.unadjudicated_count,
                        "error": redact_text(batch.error) if batch.error else None,
                    }
                    for batch in skeptic_summary.batches
                ],
                "verdicts_total": verdicts_total,
                "relation": skeptic_summary.relation,
                "reviewer_runner": rev_id.runner_kind if rev_id else None,
                "reviewer_model": rev_id.requested_model if rev_id else None,
                "reviewer_certainty": rev_id.identity_certainty if rev_id else None,
                "verifier_runner": ver_id.runner_kind if ver_id else None,
                "verifier_model": ver_id.requested_model if ver_id else None,
                "verifier_certainty": ver_id.identity_certainty if ver_id else None,
            },
        )
    elif skeptic_summary.candidate_count > 0 and skeptic_summary.skip_reason is not None:
        rev_id = skeptic_summary.reviewer_identity
        ver_id = skeptic_summary.verifier_identity
        runtime.store.append_event(
            "review.skeptic_skipped",
            redact_text(
                f"Skeptic Verifier skipped round {round_num} for {spec.id} "
                f"(reason={skeptic_summary.skip_reason}, "
                f"candidates={skeptic_summary.candidate_count}, "
                f"unadjudicated={skeptic_summary.unadjudicated_count})."
            ),
            spec_id=spec.id,
            run_id=run_id,
            payload={
                "round": round_num,
                "mode": skeptic_summary.mode,
                "skip_reason": skeptic_summary.skip_reason,
                "candidates": skeptic_summary.candidate_count,
                "unadjudicated": skeptic_summary.unadjudicated_count,
                "unadjudicated_finding_ids": list(skeptic_summary.unadjudicated_finding_ids),
                "unadjudicated_reasons": {
                    fid: redact_text(reason)
                    for fid, reason in skeptic_summary.unadjudicated_reasons.items()
                },
                "relation": skeptic_summary.relation,
                "reviewer_runner": rev_id.runner_kind if rev_id else None,
                "reviewer_model": rev_id.requested_model if rev_id else None,
                "reviewer_certainty": rev_id.identity_certainty if rev_id else None,
                "verifier_runner": ver_id.runner_kind if ver_id else None,
                "verifier_model": ver_id.requested_model if ver_id else None,
                "verifier_certainty": ver_id.identity_certainty if ver_id else None,
            },
        )


def run_convergent_review(
    runtime: EngineRuntime,
    *,
    run_id: str,
    spec: SpecContract,
    worktree_path: Path,
    base_sha: str,
    head_sha: str,
    round_num: int,
    diff_text: str,
    changed_files: list[str],
    stage: str = "dispatch",
    prev_head_sha: str | None = None,
    prior_findings: list[ReviewFinding] | None = None,
    runner: AgentRunner | None = None,
    policy: Any | None = None,
    review_mode: ReviewMode | None = None,
    omitted_tier1_files: Sequence[str] | None = None,
    omitted_tier1_intervals: Mapping[str, Sequence[tuple[int, int]]] | None = None,
    boundary_check: PathBoundaryCheck | None = None,
    stop_event: threading.Event | None = None,
    council_plan: CouncilExecutionPlan | None = None,
    on_council_completed: Callable[[CouncilExecutionResult], None] | None = None,
) -> ReviewResult:
    """Delegate 0-Lessons independent review with resolved `(model, effort)` propagation."""
    eff_model, eff_effort = runtime.resolve_review_model_effort(spec, stage=stage)
    review_spec = spec.model_copy(update={"review_model": eff_model, "review_effort": eff_effort})
    orchestrator = runtime.get_review_orchestrator(runner)
    eff_plan: CouncilExecutionPlan = (
        council_plan
        if council_plan is not None
        else runtime.resolve_council_plan(spec, stage=stage, review_runner=orchestrator.runner)
    )
    if eff_plan.is_active and eff_plan.effective_mode == "blocking":
        council_member_targets, council_primary_target = runtime.build_council_bound_targets(
            eff_plan,
            primary_runner=orchestrator.runner,
            spec=spec,
            stage=stage,
        )
    else:
        council_member_targets = None
        council_primary_target = None

    def _handle_council_completed(council_res: CouncilExecutionResult) -> None:
        _emit_council_completed_event(
            runtime,
            spec=spec,
            run_id=run_id,
            round_num=round_num,
            stage=stage,
            head_sha=head_sha,
            result=council_res,
            base_sha=base_sha,
        )
        if on_council_completed is not None:
            on_council_completed(council_res)

    effective_policy = policy or runtime.config.review_policy
    prior_review_verified = _verify_prior_council_review_history(
        runtime,
        run_id=run_id,
        stage=stage,
        round_num=round_num,
        base_sha=base_sha,
        prev_head_sha=prev_head_sha,
        prior_findings=prior_findings,
        council_plan=eff_plan,
    )
    used_council_frozen_delta = bool(
        stage == "converge"
        and review_mode in (None, ReviewMode.DISCOVERY)
        and eff_plan is not None
        and eff_plan.is_blocking
        and effective_policy.scope_policy == ReviewScopePolicy.FROZEN_DELTA
        and round_num >= 1
        and prev_head_sha is not None
        and prior_findings is not None
        and prior_review_verified
    )

    get_head = getattr(runtime.sandbox, "get_head_sha", None)
    inspect_wt = getattr(runtime.sandbox, "inspect_working_tree_changes", None)
    if callable(get_head) and callable(inspect_wt):
        checked_out_head = str(get_head(worktree_path) or "").strip()
        if checked_out_head and checked_out_head != head_sha:
            reason = (
                f"Committed review aborted: worktree HEAD `{checked_out_head}` does not match "
                f"pinned candidate `{head_sha}`."
            )
            return ReviewResult(
                summary=reason,
                findings=[],
                completion_status=ReviewCompletionStatus.INCOMPLETE,
                incomplete_reason=reason,
            )
        wt_state = inspect_wt(worktree_path)
        if isinstance(wt_state, tuple) and len(wt_state) == 2 and bool(wt_state[0]):
            reason = (
                f"Committed review aborted: worktree has uncommitted or untracked changes "
                f"on top of pinned candidate `{head_sha}`."
            )
            return ReviewResult(
                summary=reason,
                findings=[],
                completion_status=ReviewCompletionStatus.INCOMPLETE,
                incomplete_reason=reason,
            )

    result = orchestrator.execute_review(
        run_id=run_id,
        spec=review_spec,
        worktree_path=worktree_path,
        base_sha=base_sha,
        head_sha=head_sha,
        round_num=round_num,
        diff_text=diff_text,
        changed_files=changed_files,
        stage=stage,
        prev_head_sha=prev_head_sha,
        prior_findings=prior_findings,
        policy=policy,
        review_mode=review_mode,
        include_working_tree=False,
        omitted_tier1_files=omitted_tier1_files,
        omitted_tier1_intervals=omitted_tier1_intervals,
        boundary_check=boundary_check,
        test_integrity_mode=runtime.config.boundary_policy.test_integrity_mode,
        stop_event=stop_event,
        council_plan=eff_plan,
        council_member_targets=council_member_targets,
        council_primary_target=council_primary_target,
        on_council_completed=_handle_council_completed,
        prior_review_verified=prior_review_verified,
    )
    if (
        used_council_frozen_delta
        and eff_plan is not None
        and prev_head_sha is not None
        and result.completion_status == ReviewCompletionStatus.COMPLETE
    ):
        _emit_frozen_delta_completed_event(
            runtime,
            spec=spec,
            run_id=run_id,
            round_num=round_num,
            stage=stage,
            base_sha=base_sha,
            prev_head_sha=prev_head_sha,
            head_sha=head_sha,
            plan=eff_plan,
            result=result,
        )
    if result.skeptic_summary is not None:
        for summary in _skeptic_event_summaries(result.skeptic_summary):
            _emit_skeptic_event(
                runtime,
                spec=spec,
                run_id=run_id,
                round_num=round_num,
                skeptic_summary=summary,
                verdicts_total=(
                    summary.confirmed_count + summary.refuted_count
                    if summary.batches
                    else len(result.verdicts)
                ),
            )
    elif result.verdicts or any(
        f.disposition == FindingDisposition.REFUTED_BY_VERIFIER for f in result.findings
    ):
        f_ids = {f.id for f in result.findings}
        matched = [v for v in result.verdicts if v.finding_id in f_ids]
        refuted = sum(
            1 for f in result.findings if f.disposition == FindingDisposition.REFUTED_BY_VERIFIER
        )
        confirmed = sum(1 for v in matched if v.confirmed)
        runtime.store.append_event(
            "review.skeptic_verified",
            (
                f"Skeptic Verifier audited round {round_num} findings for {spec.id}: "
                f"{confirmed} confirmed, {refuted} refuted."
            ),
            spec_id=spec.id,
            run_id=run_id,
            payload={
                "round": round_num,
                "invoked": True,
                "completed": True,
                "candidates": max(len(result.verdicts), confirmed + refuted),
                "confirmed": confirmed,
                "refuted": refuted,
                "verdicts_total": len(result.verdicts),
            },
        )
    if result.truncated_bytes > 0 or result.tier1_truncated_bytes > 0:
        is_blocking_council = (
            stage == "converge"
            and review_mode in (None, ReviewMode.DISCOVERY, ReviewMode.FULL)
            and eff_plan is not None
            and eff_plan.is_blocking
            and not used_council_frozen_delta
        )
        effective_mode = _resolve_coverage_event_mode(
            result,
            round_num=round_num,
            prev_head_sha=prev_head_sha,
            review_mode=review_mode,
            scope_policy=effective_policy.scope_policy,
            blocking_council=is_blocking_council,
        )
        bounded_files = [
            redact_text(path) for path in result.truncated_files[:_MAX_COVERAGE_EVENT_FILES]
        ]
        omitted_files_count = max(0, len(result.truncated_files) - len(bounded_files))
        t1_pct = (
            f"{result.tier1_coverage_ratio * 100.0:.1f}%"
            if result.tier1_coverage_ratio is not None
            else "N/A"
        )
        all_pct = (
            f"{result.diff_coverage_ratio * 100.0:.1f}%"
            if result.diff_coverage_ratio is not None
            else "N/A"
        )
        runtime.store.append_event(
            "review.coverage_truncated",
            redact_text(
                f"Review diff coverage truncated in round {round_num} ({stage}/{effective_mode}) "
                f"for {spec.id}: Tier-1 {t1_pct} ({result.tier1_truncated_bytes} B uncovered), "
                f"overall {all_pct} ({result.truncated_bytes} B across "
                f"{len(result.truncated_files)} file(s))."
            ),
            spec_id=spec.id,
            run_id=run_id,
            payload={
                "run_id": run_id,
                "stage": stage,
                "round": round_num,
                "mode": effective_mode,
                "base_sha": base_sha,
                "head_sha": head_sha,
                "prev_head_sha": prev_head_sha,
                "diff_coverage_ratio": result.diff_coverage_ratio,
                "tier1_coverage_ratio": result.tier1_coverage_ratio,
                "truncated_bytes": result.truncated_bytes,
                "tier1_truncated_bytes": result.tier1_truncated_bytes,
                "truncated_files_count": len(result.truncated_files),
                "truncated_files": bounded_files,
                "truncated_files_omitted": omitted_files_count,
                "wall_duration_ms": result.wall_duration_ms,
                "fail_closed": result.completion_status != ReviewCompletionStatus.COMPLETE,
            },
        )
    return result


def compute_final_audit_policy_digest(
    runtime: EngineRuntime,
    *,
    spec: SpecContract,
    stage: str,
) -> str:
    """Return deterministic SHA-256 digest for historical `run_review_audit_state` comparison."""
    payload = {
        "review_profile": runtime.resolve_review_profile(stage=stage, spec=spec),
        "is_promotion": spec.is_promotion,
        "integration_review": spec.integration_review,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def can_skip_initial_local_checks(
    runtime: EngineRuntime,
    *,
    spec: SpecContract,
    run_id: str,
    head_sha: str,
    base_sha: str,
    stage: str,
    skip_review: bool,
    council_plan: CouncilExecutionPlan | None = None,
    has_verified_unified_evidence: bool = False,
) -> bool:
    """Return True only when durable audit state permits skipping initial local review/verify."""
    if skip_review:
        return True
    eff_plan = (
        council_plan
        if council_plan is not None
        else (runtime.resolve_council_plan(spec, stage=stage) if stage == "converge" else None)
    )
    audit_state = runtime.store.get_review_audit_state(run_id)
    if audit_state.final_audit_status in {
        FinalAuditStatus.RUNNING,
        FinalAuditStatus.INCOMPLETE,
        FinalAuditStatus.PENDING,
    }:
        return False
    policy_digest = compute_final_audit_policy_digest(runtime, spec=spec, stage=stage)
    if audit_state.final_audit_status == FinalAuditStatus.COMPLETED:
        if audit_state.matches_certificate(
            head_sha=head_sha,
            base_sha=base_sha,
            policy_digest=policy_digest,
        ):
            return True
        return bool(
            stage == "converge"
            and eff_plan is not None
            and eff_plan.is_blocking
            and has_verified_unified_evidence
        )
    return True


def evaluate_pre_round_audit_guard(
    runtime: EngineRuntime,
    *,
    spec: SpecContract,
    run: RunRecord,
    head_sha: str,
    base_sha: str,
    cfg: Any,
    skip_local: bool,
    council_plan: CouncilExecutionPlan | None = None,
    has_verified_unified_evidence: bool = False,
) -> tuple[RunRecord | None, bool]:
    """Fail closed on ambiguous/incomplete audit claims and block stale-head check skipping."""
    if cfg.skip_review:
        return None, skip_local
    audit_state = runtime.store.get_review_audit_state(run.id)
    if audit_state.final_audit_status == FinalAuditStatus.RUNNING:
        msg = (
            "Ambiguous final blocker audit state: claim is already RUNNING for this run "
            "(likely interrupted mid-dispatch); refusing to re-dispatch or auto-pass."
        )
        return runtime.pause_cb(spec, run, msg, handoff_stage=cfg.handoff_stage), False
    if audit_state.final_audit_status == FinalAuditStatus.INCOMPLETE:
        msg = "Final blocker audit previously ended INCOMPLETE for this run; refusing to auto-pass."
        return runtime.pause_cb(spec, run, msg, handoff_stage=cfg.handoff_stage), False

    if skip_local:
        eff_plan = (
            council_plan
            if council_plan is not None
            else (
                runtime.resolve_council_plan(spec, stage=cfg.stage, review_runner=cfg.review_runner)
                if cfg.stage == "converge"
                else None
            )
        )
        eff_unified = has_verified_unified_evidence
        if (
            not eff_unified
            and cfg.stage == "converge"
            and eff_plan is not None
            and eff_plan.is_blocking
            and audit_state.final_audit_status == FinalAuditStatus.COMPLETED
        ):
            expected_fp = runtime.verification_fingerprint(
                spec, head_sha, stage=cfg.stage, council_plan=eff_plan
            )
            eff_unified = runtime.store.verification_matches(run.id, expected_fp)
        if not can_skip_initial_local_checks(
            runtime,
            spec=spec,
            run_id=run.id,
            head_sha=head_sha,
            base_sha=base_sha,
            stage=cfg.stage,
            skip_review=cfg.skip_review,
            council_plan=eff_plan,
            has_verified_unified_evidence=eff_unified,
        ):
            return None, False
    return None, skip_local


def guard_final_audit_before_land(
    runtime: EngineRuntime,
    spec: SpecContract,
    run: RunRecord,
    pr_number: int,
    handoff_stage: HandoffStage,
) -> RunRecord | None:
    """Fail closed before landing if a run's final blocker audit is RUNNING or INCOMPLETE."""
    if spec.is_promotion and not spec.integration_review:
        return None
    audit_state = runtime.store.get_review_audit_state(run.id)
    if audit_state.final_audit_status in {FinalAuditStatus.RUNNING, FinalAuditStatus.INCOMPLETE}:
        return runtime.pause_cb(
            spec,
            run,
            f"Cannot land PR #{pr_number}: final blocker audit state is "
            f"{audit_state.final_audit_status.value}.",
            handoff_stage=handoff_stage,
        )
    return None


def persist_annotated_findings(
    runtime: EngineRuntime,
    run_id: str,
    round_num: int,
    raw_findings: list[ReviewFinding],
    *,
    stage: str = "converge",
) -> list[ReviewFinding]:
    """Atomically replace stage/round findings and upsert cross-round `FindingDelta`s."""
    id_prefix = f"{run_id}-{stage}-r{round_num}-"
    already_scoped = (
        bool(raw_findings)
        and all(f.id.startswith(id_prefix) for f in raw_findings)
        and len({f.id for f in raw_findings}) == len(raw_findings)
    )
    if already_scoped:
        scoped = [f.model_copy(update={"round_num": round_num}) for f in raw_findings]
    else:
        scoped = [
            f.model_copy(update={"id": f"{id_prefix}f{idx}", "round_num": round_num})
            for idx, f in enumerate(raw_findings, start=1)
        ]
    stage_re = re.compile(rf"^{re.escape(run_id)}-(.+)-r\d+-")
    by_round: dict[int, list[ReviewFinding]] = {}
    for item in runtime.store.list_findings(run_id):
        stage_match = stage_re.match(item.id)
        if stage_match is not None and stage_match.group(1) != stage:
            continue
        if item.round_num == round_num and item.id.startswith(id_prefix):
            continue
        by_round.setdefault(item.round_num, []).append(item)
    by_round.setdefault(round_num, []).extend(scoped)
    annotated = annotate_finding_deltas(by_round)
    scoped_ids = {f.id for f in scoped}
    current_annotated = [f for f in annotated.get(round_num, []) if f.id in scoped_ids]
    prior_annotated = [
        f
        for r, items in annotated.items()
        for f in items
        if not (r == round_num and f.id in scoped_ids)
    ]
    runtime.store.replace_round_findings(
        run_id,
        round_num,
        id_prefix,
        current_annotated,
        updated_prior_findings=prior_annotated,
    )
    return current_annotated


def execute_review_step(
    runtime: EngineRuntime,
    *,
    spec: SpecContract,
    eval_spec: SpecContract,
    run: RunRecord,
    worktree_path: Path,
    base_sha: str,
    head_sha: str,
    last_diff: str,
    changed_files: list[str],
    round_num: int,
    stage: str,
    review_label: str,
    review_runner: AgentRunner,
    prev_head_sha: str | None,
    frozen_ledger: list[ReviewFinding],
    current_pr: PullRequestInfo | None,
    post_review_comments: bool,
    handoff_stage: HandoffStage,
    review_mode: ReviewMode | None = None,
    boundary_check: PathBoundaryCheck | None = None,
    stop_event: threading.Event | None = None,
    council_plan: CouncilExecutionPlan | None = None,
    coverage_warnings: CoverageWarningTracker | None = None,
) -> tuple[str, RunRecord, list[ReviewFinding], bool]:
    """Run 0-Lessons review + optional one-time `FINAL_BLOCKER_AUDIT`, then persist atomically."""
    audit_state = runtime.store.get_review_audit_state(run.id)
    if audit_state.final_audit_status in {FinalAuditStatus.RUNNING, FinalAuditStatus.INCOMPLETE}:
        msg = (
            "Ambiguous final blocker audit state: claim is already RUNNING for this run "
            "(likely interrupted mid-dispatch); refusing to re-dispatch or auto-pass."
            if audit_state.final_audit_status == FinalAuditStatus.RUNNING
            else "Final blocker audit previously ended INCOMPLETE for this run; "
            "refusing to auto-pass."
        )
        return "paused", runtime.pause_cb(spec, run, msg, handoff_stage=handoff_stage), [], False
    run = runtime.set_run_phase(run, RunPhase.IN_REVIEW)
    runtime.safe_report_worktree_status(
        worktree_path, status="in_review", comment=f"{review_label} round {round_num}."
    )
    rev_step = runtime.record_step(
        run.id,
        round_num,
        StepKind.REVIEW,
        StepStatus.RUNNING,
        f"Dispatching Independent Reviewer (round {round_num})",
        finished=False,
        duration_measured=False,
    )
    rev_started_mono = time.monotonic()
    pr_head_synced = current_pr is not None and (
        not current_pr.head_sha or current_pr.head_sha == head_sha
    )
    eff_plan = (
        council_plan
        if council_plan is not None
        else (
            runtime.resolve_council_plan(spec, stage=stage, review_runner=review_runner)
            if stage == "converge"
            else None
        )
    )
    council_results: list[CouncilExecutionResult] = []
    try:
        rev_res = run_convergent_review(
            runtime,
            run_id=run.id,
            spec=eval_spec,
            worktree_path=worktree_path,
            base_sha=base_sha,
            head_sha=head_sha,
            round_num=round_num,
            diff_text=last_diff,
            changed_files=changed_files,
            stage=stage,
            prev_head_sha=prev_head_sha,
            prior_findings=frozen_ledger,
            runner=review_runner,
            review_mode=review_mode,
            boundary_check=boundary_check,
            stop_event=stop_event,
            council_plan=eff_plan,
            on_council_completed=council_results.append,
        )
    except Exception as exc:
        rev_elapsed_ms = elapsed_ms_since(rev_started_mono)
        if isinstance(exc, RunnerTimeoutError):
            rev_elapsed_ms = max(exc.elapsed_ms, rev_elapsed_ms)
        safe_err = redact_text(str(exc)) or type(exc).__name__
        if (
            isinstance(exc, CouncilIncompleteError)
            and exc.execution_result is not None
            and post_review_comments
            and pr_head_synced
            and current_pr is not None
        ):
            runtime.safe_post_comment(
                pr_number=current_pr.number,
                body=format_engine_council_comment(
                    exc.execution_result,
                    head_sha=head_sha,
                    round_num=round_num,
                    base_sha=base_sha,
                ),
                spec_id=spec.id,
                run_id=run.id,
            )
        runtime.finish_step(
            rev_step,
            StepStatus.FAILED,
            f"Independent review failed: {safe_err}",
            duration_ms=rev_elapsed_ms,
            output_excerpt=_excerpt(safe_err),
            outcome_code=classify_review_failure_outcome(exc, stop_event).value,
            duration_measured=True,
        )
        paused = runtime.pause_cb(
            spec,
            run,
            f"Independent review failed: {safe_err}",
            handoff_stage=handoff_stage,
            error_excerpt=safe_err,
        )
        return "paused", paused, [], False

    if rev_res.tier1_truncated_bytes > 0:
        runtime.store.record_tier1_truncation(
            run.id,
            truncated_files=rev_res.truncated_files,
            omitted_intervals=rev_res.omitted_tier1_intervals,
        )
        if coverage_warnings is not None:
            warning_note = _format_tier1_warning_note(
                rev_res, round_num=round_num, review_label=review_label
            )
            coverage_warnings.record(
                warning_note, posted_now=bool(post_review_comments and pr_head_synced)
            )

    combined_findings = list(rev_res.findings)
    combined_duration_ms = rev_res.duration_ms
    combined_summary = rev_res.summary
    combined_output_log = rev_res.output_log
    combined_completion_status = rev_res.completion_status
    combined_incomplete_reason = rev_res.incomplete_reason

    persisted = persist_annotated_findings(
        runtime, run.id, round_num, combined_findings, stage=stage
    )
    blocking = build_issue_ledger(persisted)
    is_complete = combined_completion_status == ReviewCompletionStatus.COMPLETE
    review_passed = is_complete and len(blocking) == 0

    if post_review_comments and pr_head_synced and current_pr is not None:
        if council_results:
            comment_body = format_engine_council_comment(
                council_results[-1],
                head_sha=head_sha,
                round_num=round_num,
                findings=persisted,
                verdict=compute_engine_council_verdict(
                    complete=is_complete,
                    findings=persisted,
                ),
                base_sha=base_sha,
                skeptic_summary=rev_res.skeptic_summary,
            )
        elif (
            stage == "converge"
            and eff_plan is not None
            and eff_plan.is_blocking
            and round_num >= 1
            and prev_head_sha is not None
            and runtime.config.review_policy.scope_policy == ReviewScopePolicy.FROZEN_DELTA
        ):
            comment_body = _format_frozen_delta_review_comment(
                round_num=round_num,
                base_sha=base_sha,
                prev_head_sha=prev_head_sha,
                head_sha=head_sha,
                summary=combined_summary,
                findings=persisted,
                is_complete=is_complete,
                skeptic_summary=rev_res.skeptic_summary,
            )
        else:
            comment_body = f"[Round {round_num} {review_label}] {combined_summary}"
        runtime.safe_post_comment(
            pr_number=current_pr.number,
            body=comment_body,
            spec_id=spec.id,
            run_id=run.id,
        )
    if review_passed:
        rev_outcome = StepOutcomeCode.PASSED
    elif not is_complete:
        rev_outcome = (
            StepOutcomeCode.REVIEW_RUNNER_ERROR
            if combined_completion_status == ReviewCompletionStatus.FAILED
            else StepOutcomeCode.REVIEW_INCOMPLETE
        )
    else:
        rev_outcome = StepOutcomeCode.REVIEW_BLOCKED
    step_duration_ms = (
        combined_duration_ms if combined_duration_ms > 0 else elapsed_ms_since(rev_started_mono)
    )
    runtime.finish_step(
        rev_step,
        StepStatus.PASSED if review_passed else StepStatus.FAILED,
        combined_summary,
        duration_ms=step_duration_ms,
        output_excerpt=_excerpt(combined_output_log),
        lessons_injected=[],
        outcome_code=rev_outcome.value,
        duration_measured=True,
    )
    run_updates: dict[str, Any] = {"review_ms": run.review_ms + combined_duration_ms}
    if is_complete and boundary_check is not None:
        run_updates["boundary_check"] = boundary_check.model_copy(
            update={"audited_by_review": True}
        )
    run = runtime.store.update_run(run.model_copy(update=run_updates))
    if not is_complete:
        diagnostic = (
            combined_incomplete_reason
            or combined_summary
            or f"Independent review returned {combined_completion_status.value}."
        )
        paused = runtime.pause_cb(
            spec,
            run,
            diagnostic,
            handoff_stage=handoff_stage,
            error_excerpt=_excerpt(combined_output_log or diagnostic),
        )
        return "paused", paused, blocking, False

    prior_ledger_ids = {f.id for f in frozen_ledger} | {
        f.origin_finding_id for f in frozen_ledger if f.origin_finding_id
    }
    prior_ledger_fps = {normalize_finding_fingerprint(f) for f in frozen_ledger}
    still_open_from_ledger = any(
        (f.origin_finding_id in prior_ledger_ids)
        or (normalize_finding_fingerprint(f) in prior_ledger_fps)
        for f in blocking
    )
    prior_ledger_closed = bool(
        round_num >= 1
        and frozen_ledger
        and (rev_res.resolved_finding_ids or rev_res.ledger_resolutions)
        and not still_open_from_ledger
    )
    return ("passed" if review_passed else "failed"), run, blocking, prior_ledger_closed


def execute_review_step_for_cfg(
    runtime: EngineRuntime,
    *,
    spec: SpecContract,
    eval_spec: SpecContract,
    run: RunRecord,
    worktree_path: Path,
    base_sha: str,
    head_sha: str,
    last_diff: str,
    changed_files: list[str],
    round_num: int,
    cfg: Any,
    prev_head_sha: str | None,
    frozen_ledger: list[ReviewFinding],
    current_pr: PullRequestInfo | None,
    boundary_check: PathBoundaryCheck | None = None,
    stop_event: threading.Event | None = None,
    council_plan: CouncilExecutionPlan | None = None,
    coverage_warnings: CoverageWarningTracker | None = None,
) -> tuple[str, RunRecord, list[ReviewFinding], bool]:
    """Convenience adapter calling `execute_review_step` with fields from `ConvergenceConfig`."""
    return execute_review_step(
        runtime,
        spec=spec,
        eval_spec=eval_spec,
        run=run,
        worktree_path=worktree_path,
        base_sha=base_sha,
        head_sha=head_sha,
        last_diff=last_diff,
        changed_files=changed_files,
        round_num=round_num,
        stage=cfg.stage,
        review_label=cfg.review_label,
        review_runner=cfg.review_runner,
        review_mode=ReviewMode.FULL if cfg.full_review_round == round_num else None,
        prev_head_sha=prev_head_sha,
        frozen_ledger=frozen_ledger,
        current_pr=current_pr,
        post_review_comments=cfg.post_review_comments,
        handoff_stage=cfg.handoff_stage,
        boundary_check=boundary_check,
        stop_event=stop_event,
        council_plan=council_plan,
        coverage_warnings=coverage_warnings,
    )


def execute_advisory_council(
    runtime: EngineRuntime,
    *,
    spec: SpecContract,
    eval_spec: SpecContract,
    run: RunRecord,
    worktree_path: Path,
    base_sha: str,
    head_sha: str,
    last_diff: str,
    changed_files: list[str],
    round_num: int,
    stage: str,
    review_runner: AgentRunner,
    council_plan: CouncilExecutionPlan,
    current_pr: PullRequestInfo | None,
    post_review_comments: bool,
    handoff_stage: HandoffStage,
    stop_event: threading.Event | None = None,
    prev_head_sha: str | None = None,
) -> tuple[str, RunRecord]:
    """Run isolated Advisory Council once per converged candidate without StepKind.REVIEW writes."""
    assert council_plan.trigger is not None
    current_head = runtime.sandbox.get_head_sha(worktree_path)
    if current_head != head_sha:
        reason = (
            f"Advisory Council aborted: worktree HEAD ({current_head[:12]}) != "
            f"converged head_sha ({head_sha[:12]})."
        )
        return (
            "paused",
            runtime.pause_cb(spec, run, reason, handoff_stage=handoff_stage, error_excerpt=reason),
        )

    orchestrator = runtime.get_review_orchestrator(review_runner)
    member_targets, primary_target = runtime.build_council_bound_targets(
        council_plan,
        primary_runner=orchestrator.runner,
        spec=spec,
        stage=stage,
    )
    effective_timeout = eval_spec.review_timeout_sec or runtime.config.review_timeout_sec
    trigger_reason = council_plan.trigger

    before_snapshot = runtime.sandbox.snapshot_worktree_state(worktree_path)

    def _check_advisory_integrity() -> str | None:
        current = runtime.sandbox.snapshot_worktree_state(worktree_path)
        try:
            assert_readonly_worktree_unchanged(
                before_snapshot,
                current,
                label="Advisory Council",
                round_num=round_num,
            )
        except ReadOnlyReviewViolationError as err:
            return str(err)
        return None

    import forgecruise.review as _review_mod

    advisory_manifest = []
    manifest_getter = getattr(runtime.sandbox, "get_diff_manifest", None)

    council_exc: Exception | None = None
    council_res: CouncilExecutionResult | None = None
    try:
        if callable(manifest_getter):
            advisory_manifest = list(manifest_getter(worktree_path, base_sha, head_sha))
        council_res = execute_council_seats(
            plan=council_plan,
            run_id=f"{run.id}-advisory",
            round_num=round_num,
            worktree_path=worktree_path,
            base_sha=base_sha,
            head_sha=head_sha,
            diff_text=last_diff,
            changed_files=changed_files,
            diff_manifest=advisory_manifest,
            target_branch=eval_spec.target_branch,
            include_working_tree=False,
            timeout_sec=effective_timeout,
            build_seat_spec_fn=lambda charter, member: build_engine_seat_spec(
                eval_spec,
                charter,
                trigger=trigger_reason,
                member_model=member.model,
                member_effort=member.effort,
            ),
            member_targets=member_targets,
            primary_target=primary_target,
            invoke_fn=orchestrator.council_invoker(
                spec=eval_spec,
                worktree_path=worktree_path,
                head_sha=head_sha,
                boundary_check=run.boundary_check,
                test_integrity_mode=runtime.config.boundary_policy.test_integrity_mode,
                prev_head_sha=prev_head_sha,
            ),
            stop_event=stop_event,
            agent_call_semaphore=runtime.agent_call_semaphore,
            worktree_integrity_check=_check_advisory_integrity,
            transient_retry_delays=_review_mod._REVIEW_RETRY_DELAYS,
        )
    except Exception as exc:
        council_exc = exc

    after_snapshot = runtime.sandbox.snapshot_worktree_state(worktree_path)
    try:
        assert_readonly_worktree_unchanged(
            before_snapshot,
            after_snapshot,
            label="Advisory Council",
            round_num=round_num,
            cause=council_exc,
        )
        if isinstance(council_exc, ReadOnlyReviewViolationError):
            raise council_exc
    except ReadOnlyReviewViolationError as violation:
        safe_msg = redact_text(str(violation))
        return (
            "paused",
            runtime.pause_cb(
                spec,
                run,
                safe_msg,
                handoff_stage=handoff_stage,
                error_excerpt=safe_msg,
            ),
        )

    immediate_stop = resolve_subprocess_stop_event(stop_event)
    if council_exc is not None or (immediate_stop is not None and immediate_stop.is_set()):
        safe_err = redact_text(str(council_exc) if council_exc else "Advisory Council cancelled")
        return (
            "paused",
            runtime.pause_cb(
                spec,
                run,
                f"Advisory Council aborted: {safe_err}",
                handoff_stage=handoff_stage,
                error_excerpt=safe_err,
            ),
        )

    assert council_res is not None
    final_findings = list(council_res.findings)
    final_verdict = compute_engine_council_verdict(
        complete=council_res.complete,
        findings=final_findings,
    )
    final_council_res = CouncilExecutionResult(
        plan=council_res.plan,
        seat_results=council_res.seat_results,
        findings=final_findings,
        merged_result=council_res.merged_result.model_copy(update={"findings": final_findings}),
        verdict=final_verdict,
        complete=council_res.complete,
        duration_ms=council_res.duration_ms,
        error_summary=council_res.error_summary,
    )
    _emit_council_completed_event(
        runtime,
        spec=spec,
        run_id=run.id,
        round_num=round_num,
        stage=stage,
        head_sha=head_sha,
        result=final_council_res,
        base_sha=base_sha,
    )

    if (
        post_review_comments
        and current_pr is not None
        and validate_pr_branch_identity(spec, run.branch_name, current_pr) is None
        and bool(current_pr.head_sha and current_pr.head_sha == head_sha)
    ):
        runtime.safe_post_comment(
            pr_number=current_pr.number,
            body=format_engine_council_comment(
                final_council_res,
                head_sha=head_sha,
                round_num=round_num,
                findings=final_findings,
                verdict=final_verdict,
                base_sha=base_sha,
            ),
            spec_id=spec.id,
            run_id=run.id,
        )

    return "ok", run


def maybe_execute_advisory_council(
    runtime: EngineRuntime,
    spec: SpecContract,
    eval_spec: SpecContract,
    run: RunRecord,
    worktree_path: Path,
    base_sha: str,
    head_sha: str,
    last_diff: str,
    changed_files: list[str],
    round_num: int,
    cfg: Any,
    skip_local: bool,
    council_plan: CouncilExecutionPlan,
    current_pr: PullRequestInfo | None,
    stop_event: threading.Event | None = None,
    prev_head_sha: str | None = None,
) -> tuple[str, RunRecord]:
    """Run Advisory Council when enabled for the converged candidate, else no-op."""
    if not (
        cfg.stage == "converge"
        and not cfg.skip_review
        and not skip_local
        and council_plan.is_active
        and council_plan.effective_mode == "advisory"
    ):
        return "ok", run
    return execute_advisory_council(
        runtime,
        spec=spec,
        eval_spec=eval_spec,
        run=run,
        worktree_path=worktree_path,
        base_sha=base_sha,
        head_sha=head_sha,
        last_diff=last_diff,
        changed_files=changed_files,
        round_num=round_num,
        stage=cfg.stage,
        review_runner=cfg.review_runner,
        council_plan=council_plan,
        current_pr=current_pr,
        post_review_comments=cfg.post_review_comments,
        handoff_stage=cfg.handoff_stage,
        stop_event=stop_event,
        prev_head_sha=prev_head_sha,
    )
