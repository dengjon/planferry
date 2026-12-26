"""Typed `WorkPlan` routing, exclusivity filtering, and non-mutating review gate projection."""

from __future__ import annotations

import threading
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import Any

from forgecruise.config import WorkerRole
from forgecruise.engine._helpers import _matches_owner, _normalize_worker_role
from forgecruise.engine._planner_rules import (
    PromotionCheck,
    cached_get_pr,
    collect_active_running_specs,
    collect_boundary_resume_plans,
    dispatch_promotion_check,
    filter_interrupted_boundary_envelopes,
    find_path_overlap_conflict,
    format_pending_work_item,
    has_branch_promotion_conflict,
    plan_awaiting_or_paused_phase1,
    plan_matches_latest_run,
    plan_ready_phase2,
    project_spec_review_gates,
    promotion_members_ready,
    rotate_promotion_candidates,
)
from forgecruise.engine._runtime import EngineRuntime
from forgecruise.engine.promotion import find_missing_prior_promotion_evidence
from forgecruise.models import (
    ControlIntent,
    HandoffEnvelope,
    HandoffState,
    PullRequestInfo,
    PullRequestState,
    RunPhase,
    RunRecord,
    RunStage,
    SpecContract,
    SpecStatus,
)

RESUME_AFTER_BOUNDARY_APPROVAL = "resume_after_boundary_approval"


@dataclass(frozen=True)
class WorkPlan:
    """Single-source-of-truth work decision for one Spec in an orchestration tick."""

    spec: SpecContract
    action: str
    stage: RunStage
    reason: str
    pr: PullRequestInfo | None = None
    latest_run: RunRecord | None = None
    handoff: HandoffEnvelope | None = None
    head_sha: str | None = None
    resume_verified_head_sha: str | None = None
    allow_resumable_needs_human: bool = False
    intent_id: int | None = None
    boundary_intent: ControlIntent | None = None

    @property
    def resume_verified_converge(self) -> bool:
        return self.resume_verified_head_sha is not None


class WorkPlanner:
    """Plans pending work, enforces `depends_on` & exclusivity, and caches per-tick PR lookups."""

    def __init__(self, runtime: EngineRuntime, *, is_promotion_drained: PromotionCheck) -> None:
        self.runtime = runtime
        self._is_promotion_drained = is_promotion_drained
        self._last_plans_by_spec: dict[str, WorkPlan] = {}
        self._claimed_plans_by_run: dict[str, WorkPlan] = {}
        self._promotion_cursor: int = 0

    @staticmethod
    def sort_dispatch_candidates(specs: Sequence[SpecContract]) -> list[SpecContract]:
        return sorted(specs, key=lambda item: item.id)

    @staticmethod
    def has_branch_promotion_conflict(
        candidate: SpecContract, running_specs: Sequence[SpecContract]
    ) -> bool:
        return has_branch_promotion_conflict(candidate, running_specs)

    def find_path_overlap_conflict(
        self, candidate: SpecContract, running_specs: Sequence[SpecContract]
    ) -> str | None:
        return find_path_overlap_conflict(self.runtime, candidate, running_specs)

    def _plan_converge_phase1(
        self,
        spec: SpecContract,
        *,
        latest: RunRecord | None,
        envelope: HandoffEnvelope | None,
        deps_merged: bool,
        effective_role: WorkerRole,
        pr_cache: dict[tuple[str, int | None], PullRequestInfo | None],
    ) -> WorkPlan | None:
        handled, phase1_plan = plan_awaiting_or_paused_phase1(
            self.runtime,
            spec,
            latest=latest,
            envelope=envelope,
            deps_merged=deps_merged,
            pr_cache=pr_cache,
            make_plan=WorkPlan,
        )
        if handled:
            return phase1_plan

        # 1c. Handoff envelope marked ready_for_converge on fc/state
        if envelope is not None and envelope.state == HandoffState.READY_FOR_CONVERGE:
            in_flight = latest is not None and latest.phase.is_transient
            same_paused = (
                latest is not None
                and latest.phase == RunPhase.NEEDS_HUMAN
                and latest.head_sha is not None
                and envelope.head_sha is not None
                and latest.head_sha == envelope.head_sha
            )
            if deps_merged and not in_flight and not same_paused:
                return WorkPlan(
                    spec,
                    "converge",
                    RunStage.CONVERGE,
                    f"Handoff ready_for_converge from {envelope.executor_host}.",
                    latest_run=latest,
                    handoff=envelope,
                    head_sha=envelope.head_sha,
                    allow_resumable_needs_human=(
                        latest is not None and latest.phase == RunPhase.NEEDS_HUMAN
                    ),
                )
            return None

        # 1d. Completed same-host Dispatch (`HANDED_OFF`) waiting for Converge
        if not self.runtime.handoff_enabled() and latest and latest.phase == RunPhase.HANDED_OFF:
            if deps_merged:
                return WorkPlan(
                    spec,
                    "converge",
                    RunStage.CONVERGE,
                    "Completed same-host dispatch waiting for converge.",
                    latest_run=latest,
                    handoff=envelope,
                    head_sha=latest.head_sha,
                )
            return None

        # 1e. Dedicated converge host picking up open fc/<ID>-<slug> PR without fc/state
        if (
            effective_role == WorkerRole.CONVERGE
            and latest is None
            and envelope is None
            and spec.status == SpecStatus.READY
            and not (spec.spec_review and not spec.spec_approved)
            and deps_merged
        ):
            pr = cached_get_pr(self.runtime, pr_cache, f"fc/{spec.id}-{spec.slug}", None, spec.id)
            if pr is not None and pr.state == PullRequestState.OPEN:
                return WorkPlan(
                    spec,
                    "converge",
                    RunStage.CONVERGE,
                    f"Open PR #{pr.number} awaiting converge.",
                    pr=pr,
                    head_sha=pr.head_sha,
                )
        return None

    def collect_plans(
        self,
        *,
        specs: list[SpecContract],
        envelopes_by_id: dict[str, HandoffEnvelope],
        effective_role: WorkerRole,
        effective_owner: str | None,
        normalized_spec_id: str | None,
        promotion_check: PromotionCheck | None = None,
    ) -> list[WorkPlan]:
        by_id = {spec.id: spec for spec in specs}
        pr_cache: dict[tuple[str, int | None], PullRequestInfo | None] = {}
        promotion_drained = promotion_check or self._is_promotion_drained
        plans, queued_ids = collect_boundary_resume_plans(
            self.runtime,
            specs=specs,
            by_id=by_id,
            envelopes_by_id=envelopes_by_id,
            effective_role=effective_role,
            effective_owner=effective_owner,
            normalized_spec_id=normalized_spec_id,
            promotion_drained=promotion_drained,
            action_name=RESUME_AFTER_BOUNDARY_APPROVAL,
            make_plan=WorkPlan,
        )

        if effective_role in {WorkerRole.ALL, WorkerRole.CONVERGE}:
            for spec in specs:
                if (
                    spec.id in queued_ids
                    or (normalized_spec_id and spec.id != normalized_spec_id)
                    or not _matches_owner(spec, effective_owner)
                ):
                    continue
                if spec.archived or spec.status in {SpecStatus.MERGED, SpecStatus.CLOSED}:
                    continue
                plan = self._plan_converge_phase1(
                    spec,
                    latest=self.runtime.store.get_latest_run_for_spec(spec.id),
                    envelope=envelopes_by_id.get(spec.id.upper()),
                    deps_merged=self.runtime.are_dependencies_merged(spec, by_id),
                    effective_role=effective_role,
                    pr_cache=pr_cache,
                )
                if plan is not None:
                    plans.append(plan)
                    queued_ids.add(spec.id)

        for spec in specs:
            if spec.id in queued_ids or (normalized_spec_id and spec.id != normalized_spec_id):
                continue
            if (
                not _matches_owner(spec, effective_owner)
                or spec.archived
                or spec.status != SpecStatus.READY
            ):
                continue
            plan2 = plan_ready_phase2(
                self.runtime,
                spec=spec,
                specs=specs,
                by_id=by_id,
                envelope=envelopes_by_id.get(spec.id.upper()),
                latest=self.runtime.store.get_latest_run_for_spec(spec.id),
                effective_role=effective_role,
                pr_cache=pr_cache,
                is_promotion_drained=promotion_drained,
                make_plan=WorkPlan,
            )
            if plan2 is not None:
                plans.append(plan2)
                queued_ids.add(spec.id)
        return plans

    def inspect_pending_work(
        self,
        *,
        spec_id: str | None = None,
        worker_role: WorkerRole | str | None = None,
        owner_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        role = _normalize_worker_role(worker_role, self.runtime.config.worker_role)
        owner = (
            owner_filter.strip() or None
            if owner_filter is not None
            else self.runtime.config.owner_filter
        )
        norm_id = spec_id.strip().upper() if spec_id and spec_id.strip() else None
        plans = self.collect_plans(
            specs=self.runtime.spec_store.list_specs(include_archived=True),
            envelopes_by_id=self.runtime.read_handoff_envelopes(pull_first=False),
            effective_role=role,
            effective_owner=owner,
            normalized_spec_id=norm_id,
        )
        return [format_pending_work_item(p) for p in plans]

    def select_dispatchable_plans(
        self,
        *,
        max_slots: int,
        stop_event: threading.Event | None = None,
        spec_id: str | None = None,
        in_flight_specs: Sequence[SpecContract] | None = None,
        exclude_spec_ids: Collection[str] | None = None,
        worker_role: WorkerRole | str | None = None,
        owner_filter: str | None = None,
    ) -> tuple[list[WorkPlan], list[tuple[str, str]]]:
        if max_slots <= 0:
            return [], []
        role = _normalize_worker_role(worker_role, self.runtime.config.worker_role)
        owner = (
            owner_filter.strip() or None
            if owner_filter is not None
            else self.runtime.config.owner_filter
        )
        norm_id = spec_id.strip().upper() if spec_id and spec_id.strip() else None

        prev_indexed = {item.id: item for item in self.runtime.store.list_indexed_specs()}
        specs = self.runtime.sync_specs()
        project_spec_review_gates(
            self.runtime,
            specs=specs,
            prev_indexed_by_id=prev_indexed,
            effective_role=role,
            effective_owner=owner,
            normalized_spec_id=norm_id,
        )
        specs_by_id = {item.id: item for item in specs}
        envelopes = self.runtime.read_handoff_envelopes(pull_first=False)
        plans = self.collect_plans(
            specs=specs,
            envelopes_by_id=envelopes,
            effective_role=role,
            effective_owner=owner,
            normalized_spec_id=norm_id,
            promotion_check=promotion_members_ready,
        )
        executable = {
            p.spec.id: p
            for p in plans
            if p.action not in {"record_external_merge", "complete_merge"}
        }

        active_envelopes = filter_interrupted_boundary_envelopes(
            self.runtime,
            executable_plans=list(executable.values()),
            envelopes=envelopes,
            in_flight_specs=in_flight_specs,
            resume_action_name=RESUME_AFTER_BOUNDARY_APPROVAL,
        )
        running_by_id = collect_active_running_specs(
            self.runtime,
            specs_by_id=specs_by_id,
            envelopes=active_envelopes,
            in_flight_specs=in_flight_specs,
        )

        running_specs = list(running_by_id.values())
        excluded_ids = {sid.strip().upper() for sid in (exclude_spec_ids or ()) if sid}
        selected: list[WorkPlan] = []
        deferred: list[tuple[str, str]] = []
        drained = dispatch_promotion_check(self.runtime, self._is_promotion_drained, stop_event)
        for sid in [norm_id] if norm_id else specs_by_id:
            self._last_plans_by_spec.pop(sid, None)
        ordered_candidates, self._promotion_cursor = rotate_promotion_candidates(
            self.sort_dispatch_candidates([p.spec for p in executable.values()]),
            executable,
            self._promotion_cursor,
        )
        for cand in ordered_candidates:
            if len(selected) >= max_slots:
                break
            if cand.id in running_by_id or cand.id in excluded_ids:
                continue
            pool = [*running_specs, *(item.spec for item in selected)]
            if has_branch_promotion_conflict(cand, pool):
                label = cand.promote_from or cand.target_branch
                deferred.append(
                    (cand.id, f"Deferred due to Promotion branch exclusivity on {label!r}.")
                )
                continue
            if norm_id is None:
                overlap = find_path_overlap_conflict(self.runtime, cand, pool)
                if overlap is not None:
                    deferred.append(
                        (
                            cand.id,
                            f"Deferred due to allowed_paths overlap with active Spec "
                            f"{overlap} on {cand.target_branch!r}.",
                        )
                    )
                    continue
            plan = executable[cand.id]
            if (
                cand.is_promotion
                and cand.promote_from
                and plan.action in {"promotion", RESUME_AFTER_BOUNDARY_APPROVAL}
                and (
                    missing_reason := find_missing_prior_promotion_evidence(
                        self.runtime, cand.promote_from, cand.target_branch, specs
                    )
                )
            ):
                deferred.append((cand.id, missing_reason))
                continue
            if plan.action == "promotion" and not drained(cand, specs):
                continue
            selected.append(plan)
            self._last_plans_by_spec[cand.id] = plan
        return selected, deferred

    def get_cached_plan(self, spec_id: str) -> WorkPlan | None:
        return self._last_plans_by_spec.get(spec_id.strip().upper())

    def invalidate_plan(self, spec_id: str) -> None:
        self._last_plans_by_spec.pop(spec_id.strip().upper(), None)

    def bind_claimed_plan(self, run_id: str, plan: WorkPlan) -> None:
        self._claimed_plans_by_run[run_id] = plan

    def consume_claimed_plan(self, run_id: str) -> WorkPlan | None:
        return self._claimed_plans_by_run.pop(run_id, None)

    def resolve_claim_stage(
        self,
        spec: SpecContract,
        *,
        effective_role: WorkerRole,
        envelopes_by_id: dict[str, HandoffEnvelope] | None = None,
    ) -> RunStage:
        cached = self.get_cached_plan(spec.id)
        if cached is not None:
            latest = self.runtime.store.get_latest_run_for_spec(spec.id)
            if (
                cached.spec.id == spec.id
                and cached.action == RESUME_AFTER_BOUNDARY_APPROVAL
                and plan_matches_latest_run(cached, latest)
            ):
                return cached.stage
        if spec.is_promotion or effective_role == WorkerRole.CONVERGE:
            return RunStage.CONVERGE
        if effective_role == WorkerRole.DISPATCH:
            return RunStage.DISPATCH
        if cached is not None:
            latest = self.runtime.store.get_latest_run_for_spec(spec.id)
            if (
                cached.spec.id == spec.id
                and cached.stage in {RunStage.CONVERGE, RunStage.FULL}
                and plan_matches_latest_run(cached, latest)
            ):
                return cached.stage
            self.invalidate_plan(spec.id)
        envelopes = (
            envelopes_by_id
            if envelopes_by_id is not None
            else self.runtime.read_handoff_envelopes(pull_first=False)
        )
        plans = self.collect_plans(
            specs=self.runtime.spec_store.list_specs(include_archived=True),
            envelopes_by_id=envelopes,
            effective_role=effective_role,
            effective_owner=None,
            normalized_spec_id=spec.id,
        )
        if plans:
            self._last_plans_by_spec[spec.id] = plans[0]
            return plans[0].stage
        return RunStage.FULL
