"""Integration branch promotion coordinator (`PromotionCoordinator`) without historical leakage."""

from __future__ import annotations

import re
import threading
import time

from forgecruise.engine._coding import SpecImmutabilityGuard
from forgecruise.engine._convergence_ops import build_promotion_member_rows
from forgecruise.engine._planner_rules import promotion_members_ready
from forgecruise.engine._promotion_ops import (
    build_promotion_merge_base_hook,
    compute_promotion_envelope_and_digest,
    converge_and_land_promotion,
    record_promotion_conflict_step,
    resume_promotion_after_boundary_approval,
)
from forgecruise.engine._runtime import EngineRuntime
from forgecruise.engine.convergence import ConvergenceLoop
from forgecruise.engine.merge_queue import MergeQueue
from forgecruise.handoff import ClaimConflictError
from forgecruise.models import (
    HandoffEnvelope,
    HandoffStage,
    HandoffState,
    RunPhase,
    RunRecord,
    RunStage,
    SpecContract,
    SpecStatus,
    compute_spec_sha,
    utc_now_iso,
)
from forgecruise.pr_report import PrReportContext, render_promotion_pr_body_structured
from forgecruise.specs import _exact_spec_id_in_text
from forgecruise.workspace import WorkspaceError


def _merged_peer_promotions(
    source_branch: str, target_branch: str, all_specs: list[SpecContract]
) -> list[SpecContract]:
    return [
        s
        for s in all_specs
        if s.is_promotion
        and s.promote_from == source_branch
        and s.target_branch == target_branch
        and s.status == SpecStatus.MERGED
    ]


def find_missing_prior_promotion_evidence(
    runtime: EngineRuntime, source_branch: str, target_branch: str, all_specs: list[SpecContract]
) -> str | None:
    """Return a fail-closed reason when a merged peer Promotion lacks local MERGED runs."""
    peers = _merged_peer_promotions(source_branch, target_branch, all_specs)
    missing = sorted(
        {
            other.id
            for other in peers
            if not runtime.store.list_runs(spec_id=other.id, phases=[RunPhase.MERGED])
        }
    )
    if not missing:
        return None
    return (
        f"Missing local merged run evidence for prior Promotion {', '.join(missing)} "
        f"({source_branch} -> {target_branch}); reconcile on the host with verified history."
    )


class PromotionEnvelope:
    """Resolve Promotion membership and authorization without constructing a merge queue."""

    def __init__(self, runtime: EngineRuntime) -> None:
        self.runtime = runtime

    def _prior_promoted_source_heads(
        self,
        source_branch: str,
        target_branch: str,
        all_specs: list[SpecContract],
        *,
        target_sha: str,
    ) -> list[str]:
        if missing_reason := find_missing_prior_promotion_evidence(
            self.runtime, source_branch, target_branch, all_specs
        ):
            raise WorkspaceError(missing_reason)
        heads: list[str] = []
        for other in _merged_peer_promotions(source_branch, target_branch, all_specs):
            runs = self.runtime.store.list_runs(spec_id=other.id, phases=[RunPhase.MERGED])
            if not runs:
                raise WorkspaceError(f"Missing local merged run evidence for {other.id}")
            for run in runs:
                # Never drop an uncertain exclusion: that would restore the old member grants.
                head = run.head_sha
                if not head or not re.fullmatch(r"[0-9a-fA-F]{40}", head):
                    raise WorkspaceError(f"Missing prior Promotion head for {other.id}")
                # Direct ancestry proves landing even when a host returned only "merged".
                # A squash needs separate evidence before its head can narrow the audit.
                if not self._is_commit_ancestor(head, target_sha) and not (
                    run.merge_sha
                    and re.fullmatch(r"[0-9a-fA-F]{40}", run.merge_sha)
                    and self._is_commit_ancestor(run.merge_sha, target_sha)
                ):
                    raise WorkspaceError(
                        f"Cannot confirm prior Promotion {other.id} landed on {target_branch}"
                    )
                if head not in heads:
                    heads.append(head)
        return heads

    def _is_commit_ancestor(self, ancestor_sha: str, descendant_sha: str) -> bool:
        proc = self.runtime.run_target_git(
            ["merge-base", "--is-ancestor", ancestor_sha, descendant_sha], check=False
        )
        if proc.returncode not in (0, 1):
            raise WorkspaceError(f"Cannot verify Promotion ancestry: {proc.stderr.strip()}")
        return proc.returncode == 0

    def is_promotion_drained(self, spec: SpecContract, all_specs: list[SpecContract]) -> bool:
        """Return True only when all branch members are merged AND unpromoted commits exist."""
        source_branch = spec.promote_from
        if (
            not source_branch
            or not promotion_members_ready(spec, all_specs)
            or not self.runtime.sandbox.branch_exists(source_branch)
            or not self.runtime.sandbox.branch_exists(spec.target_branch)
        ):
            return False
        try:
            _m, _c, commits_ahead = self.runtime.sandbox.check_branch_mergeability(
                source_branch, spec.target_branch
            )
            if commits_ahead <= 0:
                return False
            source_sha = self.runtime.resolve_target_branch_sha(source_branch)
            target_sha = self.runtime.resolve_target_branch_sha(spec.target_branch)
            prior_heads = self._prior_promoted_source_heads(
                source_branch, spec.target_branch, all_specs, target_sha=target_sha
            )
            return all(not self._is_commit_ancestor(source_sha, p_head) for p_head in prior_heads)
        except WorkspaceError:
            return False

    def select_unpromoted_members(
        self,
        spec: SpecContract,
        all_specs: list[SpecContract],
        *,
        source_sha: str | None = None,
        target_sha: str | None = None,
    ) -> list[SpecContract]:
        """Return ONLY `MERGED` member Specs unmerged on `target..source`."""
        if not spec.promote_from:
            return []
        source_branch, target_branch = spec.promote_from, spec.target_branch
        target_sha = target_sha or self.runtime.resolve_target_branch_sha(target_branch)
        source_sha = source_sha or self.runtime.resolve_target_branch_sha(source_branch)
        prior_heads = self._prior_promoted_source_heads(
            source_branch, target_branch, all_specs, target_sha=target_sha
        )
        log_proc = self.runtime.run_target_git(
            ["log", "--format=%s", source_sha, f"^{target_sha}", *(f"^{p}" for p in prior_heads)],
            check=False,
        )
        unmerged_subjects = log_proc.stdout if log_proc.returncode == 0 else ""

        candidates = sorted(
            (
                item
                for item in all_specs
                if item.id != spec.id
                and item.target_branch == source_branch
                and item.status == SpecStatus.MERGED
            ),
            key=lambda item: item.id,
        )
        unpromoted: list[SpecContract] = []
        for member in candidates:
            runs = self.runtime.store.list_runs(spec_id=member.id, phases=[RunPhase.MERGED])
            merge_sha = runs[0].merge_sha if runs else None
            if merge_sha and merge_sha != "merged":
                if self._is_commit_ancestor(merge_sha, target_sha) or any(
                    self._is_commit_ancestor(merge_sha, p_head) for p_head in prior_heads
                ):
                    continue
                if self._is_commit_ancestor(merge_sha, source_sha):
                    unpromoted.append(member)
                continue
            if _exact_spec_id_in_text(member.id, unmerged_subjects):
                unpromoted.append(member)
        return unpromoted

    @staticmethod
    def build_promotion_envelope(
        spec: SpecContract, merged_members: list[SpecContract]
    ) -> SpecContract:
        envelope_specs = [*merged_members, spec]
        allowed = (
            []
            if merged_members and any(not m.allowed_paths for m in merged_members)
            else sorted({p for item in envelope_specs for p in item.allowed_paths})
        )
        auth_prot = sorted({p for item in envelope_specs for p in item.authorized_protected_paths})
        return spec.model_copy(
            update={"allowed_paths": allowed, "authorized_protected_paths": auth_prot}
        )

    def compute_promotion_envelope_and_digest(
        self, spec: SpecContract, *, source_sha: str, target_sha: str, audit_base_sha: str
    ) -> tuple[list[SpecContract], SpecContract, str]:
        """Rebuild unmerged-member envelope and compute ref-bound Promotion envelope digest."""
        return compute_promotion_envelope_and_digest(
            self, spec, source_sha=source_sha, target_sha=target_sha, audit_base_sha=audit_base_sha
        )


class PromotionCoordinator(PromotionEnvelope):
    """Drains, audits, reviews, and lands integration branch promotions via shared primitives."""

    def __init__(
        self, runtime: EngineRuntime, convergence: ConvergenceLoop, merge_queue: MergeQueue
    ) -> None:
        super().__init__(runtime)
        self.convergence, self.merge_queue = convergence, merge_queue

    def render_promotion_pr_body(
        self,
        spec: SpecContract,
        merged_members: list[SpecContract],
        *,
        ctx: PrReportContext | None = None,
    ) -> str:
        return render_promotion_pr_body_structured(
            spec,
            merged_members,
            member_rows=build_promotion_member_rows(self.runtime, merged_members),
            ctx=ctx,
            config=self.runtime.config.pr_report,
        )

    def execute_promotion(
        self,
        spec: SpecContract,
        *,
        claimed_run: RunRecord | None = None,
        stop_event: threading.Event | None = None,
    ) -> RunRecord:
        if not spec.promote_from:
            raise ValueError(f"Spec {spec.id} is not a Promotion Spec (promote_from is unset)")

        rt = self.runtime
        source_branch, target_branch = spec.promote_from, spec.target_branch
        guard = SpecImmutabilityGuard(rt.spec_store, spec)
        max_rounds = rt.config.max_autofix_rounds if rt.config.promotion_autofix else 0
        host_id, h_stage = rt.config.resolved_host_id(), HandoffStage.CONVERGE

        if rt.handoff_enabled():
            assert rt.handoff_channel is not None
            claim = HandoffEnvelope(
                project_id=rt.project_id,
                spec_id=spec.id,
                spec_sha=compute_spec_sha(spec),
                owner=spec.owner,
                executor_host=host_id,
                stage=h_stage,
                state=HandoffState.CONVERGING,
                branch_name=source_branch,
            )
            try:
                exec_id = claimed_run.id if claimed_run is not None else None
                rt.handoff_channel.claim_spec(
                    claim, allow_same_host_reclaim=True, execution_id=exec_id
                )
            except ClaimConflictError:
                if claimed_run is not None:
                    upd = {
                        "phase": RunPhase.ABORTED,
                        "status_reason": "Skipped promotion due to concurrent fc/state claim.",
                        "finished_at": utc_now_iso(),
                    }
                    rt.store.update_run(claimed_run.model_copy(update=upd))
                raise

        rt.fetch_target_origin()
        if rt.handoff_enabled():
            rt.sync_local_target_branch_from_origin(target_branch)

        if claimed_run is not None:
            run = claimed_run
        else:
            rt.sync_specs()
            run = RunRecord(
                id=rt.store.next_run_id(),
                spec_id=spec.id,
                phase=RunPhase.VERIFYING,
                stage=RunStage.CONVERGE,
                branch_name=source_branch,
                target_branch=target_branch,
                max_autofix_rounds=max_rounds,
                executor_host=host_id,
                lessons_used=[],
            )
            rt.store.create_run(run)
            msg = (
                f"Started promotion run {run.id} for {spec.id} "
                f"({source_branch} -> {target_branch})."
            )
            payload = {"branch": source_branch, "target_branch": target_branch, "promotion": True}
            rt.store.append_event(
                "run.started", msg, spec_id=spec.id, run_id=run.id, payload=payload
            )

        merge_check_t0 = time.monotonic()
        try:
            mergeable, conflicts, ahead = rt.sandbox.check_branch_mergeability(
                source_branch, target_branch
            )
        except WorkspaceError as exc:
            return rt.pause_cb(spec, run, str(exc), handoff_stage=h_stage)

        if ahead == 0:
            zero_msg = (
                f"Promotion branch {source_branch!r} has 0 commits ahead of "
                f"{target_branch!r}; nothing to promote."
            )
            return rt.pause_cb(spec, run, zero_msg, handoff_stage=h_stage)
        if not mergeable:
            files = ", ".join(conflicts) if conflicts else "(unresolved conflicts)"
            msg = (
                f"Promotion branch {source_branch!r} has merge conflicts with "
                f"{target_branch!r} in: {files}"
            )
            record_promotion_conflict_step(rt, run.id, msg, merge_check_t0)
            return rt.pause_cb(spec, run, msg, handoff_stage=h_stage)

        try:
            wt_path, merge_base_sha, head_sha = rt.sandbox.prepare_promotion_worktree(
                spec.id, source_branch, target_branch
            )
        except WorkspaceError as exc:
            return rt.pause_cb(spec, run, str(exc), handoff_stage=h_stage)

        meta = rt.safe_get_worktree_metadata(wt_path)
        run = rt.store.update_run(
            run.model_copy(
                update={
                    "worktree_path": str(wt_path),
                    "base_sha": merge_base_sha,
                    "head_sha": head_sha,
                    "ade_provider": meta.get("ade_provider") or run.ade_provider,
                    "ade_workspace_ref": meta.get("ade_workspace_ref") or run.ade_workspace_ref,
                    "coding_session_ref": meta.get("ade_session_ref") or run.coding_session_ref,
                }
            )
        )
        rt.safe_report_worktree_status(
            wt_path, status="in_progress", comment=f"Promotion started for {spec.id}."
        )

        all_specs = rt.spec_store.list_specs(include_archived=True)
        target_sha = rt.resolve_target_branch_sha(target_branch)
        audit_base_sha = merge_base_sha
        try:
            for p_head in self._prior_promoted_source_heads(
                source_branch, target_branch, all_specs, target_sha=target_sha
            ):
                if (
                    p_head != head_sha
                    and self._is_commit_ancestor(audit_base_sha, p_head)
                    and self._is_commit_ancestor(p_head, head_sha)
                ):
                    audit_base_sha = p_head
            unpromoted, envelope_spec, promo_digest = self.compute_promotion_envelope_and_digest(
                spec, source_sha=head_sha, target_sha=target_sha, audit_base_sha=audit_base_sha
            )
        except WorkspaceError as exc:
            return rt.pause_cb(spec, run, str(exc), handoff_stage=h_stage)

        if audit_base_sha != merge_base_sha:
            run = rt.store.update_run(run.model_copy(update={"base_sha": audit_base_sha}))

        def _resolve_promo_envelope(cur_base: str, cur_head: str) -> tuple[SpecContract, str]:
            _, env, digest = self.compute_promotion_envelope_and_digest(
                spec,
                source_sha=cur_head,
                target_sha=rt.resolve_target_branch_sha(target_branch),
                audit_base_sha=cur_base,
            )
            return env, digest

        merge_base_hook = build_promotion_merge_base_hook(
            rt,
            spec=spec,
            wt_path=wt_path,
            source_branch=source_branch,
            target_branch=target_branch,
            envelope_spec=envelope_spec,
            promo_digest=promo_digest,
            handoff_stage=h_stage,
            resolve_promo_envelope=_resolve_promo_envelope,
        )
        return converge_and_land_promotion(
            self,
            runtime=rt,
            convergence=self.convergence,
            merge_queue=self.merge_queue,
            spec=spec,
            run=run,
            wt_path=wt_path,
            audit_base_sha=audit_base_sha,
            merge_base_sha=merge_base_sha,
            unpromoted=unpromoted,
            envelope_spec=envelope_spec,
            promo_digest=promo_digest,
            verify_cmd=rt.resolve_verify_cmd(spec, stage="converge"),
            max_rounds=max_rounds,
            guard=guard,
            pre_commit_hook=merge_base_hook,
            stop_event=stop_event,
        )

    def resume_promotion_after_boundary_approval(
        self,
        spec: SpecContract,
        run: RunRecord,
        *,
        initial_prev_head_sha: str | None = None,
        stop_event: threading.Event | None = None,
    ) -> RunRecord:
        """Resume a Promotion Spec cleanly after a Promotion-level `BoundaryApprovalGrant`."""
        try:
            return resume_promotion_after_boundary_approval(
                self,
                runtime=self.runtime,
                convergence=self.convergence,
                merge_queue=self.merge_queue,
                spec=spec,
                run=run,
                initial_prev_head_sha=initial_prev_head_sha,
                stop_event=stop_event,
            )
        except WorkspaceError as exc:
            latest = self.runtime.store.get_run(run.id) or run
            return self.runtime.pause_cb(
                spec, latest, str(exc), handoff_stage=HandoffStage.CONVERGE
            )
