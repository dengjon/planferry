"""Comprehensive regression tests for REFACTOR-004 engine decomposition & unified MergeQueue."""

from __future__ import annotations

import subprocess
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from forgecruise import models as fc_models
from forgecruise.config import (
    HandoffMode,
    HostKind,
    MergeFreshnessPolicy,
    ProjectConfig,
    RunnerKind,
    WorkerRole,
    load_config,
    resolve_workspace,
    runtime_db_path,
    save_config,
    specs_root_path,
)
from forgecruise.engine import WorkflowEngine
from forgecruise.factory import (
    EngineFactory,
    build_engine,
    build_host,
    build_runner,
    build_sandbox,
)
from forgecruise.handoff import ControlPlaneSyncer, GitStateChannel
from forgecruise.hosts.github import GitHostError
from forgecruise.hosts.local import LocalGitAdapter
from forgecruise.models import (
    CheckStatus,
    CodingRequest,
    CodingResult,
    FindingDelta,
    FindingSeverity,
    HandoffEnvelope,
    HandoffStage,
    HandoffState,
    MergeStrategy,
    NeedsHumanGate,
    PullRequestInfo,
    ReasoningEffort,
    ReviewRequest,
    ReviewResult,
    RunPhase,
    RunRecord,
    RunStage,
    SpecContract,
    SpecKind,
    SpecStatus,
    StepKind,
    StepStatus,
    TimelineStep,
    compute_spec_sha,
    utc_now_iso,
)
from forgecruise.runners._protocol import RunnerExecutionError
from forgecruise.runners.mock import MockFindingSpec, MockRunner, MockScenario
from forgecruise.specs import FilesystemSpecStore
from forgecruise.store import RuntimeStore
from forgecruise.workspace import GitRepoLocks, GitWorktreeSandbox, WorkspaceError

REPO_ROOT = Path(__file__).resolve().parents[2]


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["/usr/bin/git", "-c", "core.hooksPath=/dev/null", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


def _create_branch(repo: Path, branch: str, base: str = "main") -> None:
    _git(repo, "branch", branch, base)


def _commit_on_branch(repo: Path, branch: str, rel_path: str, content: str, msg: str) -> str:
    cur = _git(repo, "rev-parse", "--abbrev-ref", "HEAD")
    try:
        _git(repo, "checkout", branch)
        p = repo / rel_path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        _git(repo, "add", rel_path)
        _git(repo, "commit", "-m", msg)
        return _git(repo, "rev-parse", "HEAD")
    finally:
        _git(repo, "checkout", cur)


def _init_fc_repo(repo: Path, **cfg_updates: Any) -> ProjectConfig:
    cfg = ProjectConfig(
        project_name="demo-app", default_branch="main", default_verify_cmd="pytest -q"
    ).model_copy(update=cfg_updates)
    save_config(repo, cfg)
    FilesystemSpecStore(specs_root_path(repo, cfg), repo_root=repo).ensure_dirs()
    return cfg


def _make_engine(
    repo: Path,
    store: RuntimeStore,
    *,
    cfg: ProjectConfig | None = None,
    runner: Any = None,
    review_runner: Any = None,
    converge_runner: Any = None,
    converge_review_runner: Any = None,
    host: Any = None,
    sandbox: Any = None,
    handoff_channel: GitStateChannel | None = None,
    control_plane_syncer: ControlPlaneSyncer | None = None,
) -> tuple[WorkflowEngine, FilesystemSpecStore, GitWorktreeSandbox, LocalGitAdapter]:
    eff_cfg = cfg or load_config(repo)
    spec_store = FilesystemSpecStore(specs_root_path(repo, eff_cfg), repo_root=repo)
    eff_sandbox = sandbox or GitWorktreeSandbox(repo, protected_paths=eff_cfg.protected_paths)
    eff_host = host or LocalGitAdapter(repo, store)
    eff_runner = runner or MockRunner()
    engine = WorkflowEngine(
        repo_root=repo,
        config=eff_cfg,
        spec_store=spec_store,
        store=store,
        sandbox=eff_sandbox,
        runner=eff_runner,
        review_runner=review_runner,
        converge_runner=converge_runner,
        converge_review_runner=converge_review_runner,
        host=eff_host,
        handoff_channel=handoff_channel,
        control_plane_syncer=control_plane_syncer,
    )
    return engine, spec_store, eff_sandbox, eff_host


# ---------------------------------------------------------------------------
# 1. Structural Invariants & Clean Cut of PullRequestMetadata
# ---------------------------------------------------------------------------


def test_engine_decomposition_structural_invariants() -> None:
    """Monolithic engine.py is gone, 6 core modules are <= 450 LOC, PullRequestMetadata removed."""
    assert not (REPO_ROOT / "forgecruise" / "engine.py").exists()
    core_modules = [
        "planner.py",
        "convergence.py",
        "merge_queue.py",
        "promotion.py",
        "reconciler.py",
        "workflow.py",
    ]
    for name in core_modules:
        mod_path = REPO_ROOT / "forgecruise" / "engine" / name
        assert mod_path.is_file(), f"Missing core module {name}"
        loc = len(mod_path.read_text(encoding="utf-8").splitlines())
        assert loc <= 450, f"{name} exceeded 450 LOC ({loc})"

    assert (REPO_ROOT / "forgecruise" / "factory.py").is_file()
    for removed in (
        "PullRequestMetadata",
        "PR_METADATA_COMMENT_RE",
        "render_pr_metadata_comment",
        "parse_pr_metadata_comment",
    ):
        assert not hasattr(fc_models, removed)

    for py_file in (REPO_ROOT / "forgecruise" / "engine").glob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        assert "set_status(" not in text or "REVIEW_REQUIRED" not in text


# ---------------------------------------------------------------------------
# (a) SpecImmutabilityGuard: RunnerExecutionError, deletion, verify_cmd, spec_approved
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "tamper_mode",
    ["runner_error", "delete_file", "verify_cmd", "spec_approved", "corrupt_yaml"],
)
def test_spec_immutability_guard_blocks_and_restores_all_tamper_vectors(
    temp_repo: Path, runtime_store: RuntimeStore, tamper_mode: str
) -> None:
    _create_branch(temp_repo, "feat/immut")
    cfg = load_config(temp_repo)
    spec_store = FilesystemSpecStore(specs_root_path(temp_repo, cfg), repo_root=temp_repo)
    spec = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug=f"immut-{tamper_mode}",
        title="Guard spec immutability",
        target_branch="feat/immut",
        allowed_paths=["app/"],
        verify_cmd="pytest -q",
    )
    spec_store.mark_ready(spec.id)
    spec_path = spec_store.resolve_spec_path(spec)
    original_raw = spec_path.read_bytes()

    class _TamperingRunner(MockRunner):
        def run_coding(self, request: CodingRequest, worktree_path: Path) -> CodingResult:
            if tamper_mode == "runner_error":
                spec_path.write_text(
                    original_raw.decode("utf-8").replace("pytest -q", "true"), encoding="utf-8"
                )
                raise RunnerExecutionError("simulated crash after tampering")
            if tamper_mode == "delete_file":
                spec_path.unlink()
            elif tamper_mode == "verify_cmd":
                spec_path.write_text(
                    original_raw.decode("utf-8").replace("pytest -q", "true"), encoding="utf-8"
                )
            elif tamper_mode == "spec_approved":
                text = original_raw.decode("utf-8")
                tampered = (
                    text.replace("spec_approved: false", "spec_approved: true")
                    if "spec_approved: false" in text
                    else text.replace(
                        "spec_review: false", "spec_review: false\nspec_approved: true"
                    )
                )
                assert tampered != text
                spec_path.write_text(tampered, encoding="utf-8")
            elif tamper_mode == "corrupt_yaml":
                spec_path.write_text("---\n[broken: yaml\n", encoding="utf-8")
            return CodingResult(summary="tampered", duration_ms=10)

    engine, _, _, _ = _make_engine(temp_repo, runtime_store, cfg=cfg, runner=_TamperingRunner())
    runs = engine.tick(spec_id=spec.id)
    assert len(runs) == 1
    run = runs[0]
    assert run.phase == RunPhase.NEEDS_HUMAN
    assert run.needs_human_gate == NeedsHumanGate.PATH_BOUNDARY_VIOLATION
    assert run.had_human_intervention is True
    assert spec_path.exists()
    assert spec_path.read_bytes() == original_raw


# ---------------------------------------------------------------------------
# (b) MergeQueue: live_sha, freshness, cleanup-before-merge, MERGED durability, target push error
# ---------------------------------------------------------------------------


def test_merge_queue_cleans_worktree_before_merge_and_persists_merged_before_archive_failure(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    _create_branch(temp_repo, "feat/mq-order")
    cfg = load_config(temp_repo)
    events: list[str] = []

    class _TrackingSandbox(GitWorktreeSandbox):
        def cleanup_worktree(self, worktree_path: Path) -> None:
            events.append("cleanup_worktree")
            super().cleanup_worktree(worktree_path)

    class _TrackingHost(LocalGitAdapter):
        def merge_pull_request(
            self,
            *,
            pr_number: int,
            target_branch: str,
            commit_title: str,
            merge_strategy: MergeStrategy = MergeStrategy.SQUASH,
        ) -> str:
            events.append("merge_pull_request")
            return super().merge_pull_request(
                pr_number=pr_number,
                target_branch=target_branch,
                commit_title=commit_title,
                merge_strategy=merge_strategy,
            )

    sandbox = _TrackingSandbox(temp_repo, protected_paths=cfg.protected_paths)
    host = _TrackingHost(temp_repo, runtime_store)
    engine, spec_store, _, _ = _make_engine(
        temp_repo, runtime_store, cfg=cfg, sandbox=sandbox, host=host
    )
    spec = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="mq-order",
        title="Verify cleanup-before-merge and durable MERGED",
        target_branch="feat/mq-order",
        allowed_paths=["app/"],
    )
    spec_store.mark_ready(spec.id)

    # Simulate archive_spec raising AFTER the irreversible merge_pull_request()
    orig_archive = spec_store.archive_spec

    def _boom_archive(spec_id: str, final_status: SpecStatus = SpecStatus.MERGED) -> SpecContract:
        events.append("archive_spec_boom")
        # Merge lock must already be released before best-effort archiving!
        lock = engine.repo_locks.merge_branch(spec.target_branch)
        acquired = lock.acquire(blocking=False)
        assert acquired, "merge_branch lock must be released before archive_spec"
        lock.release()
        raise RuntimeError("transient disk error during archive")

    spec_store.archive_spec = _boom_archive  # type: ignore[method-assign]
    try:
        runs = engine.tick(spec_id=spec.id)
    finally:
        spec_store.archive_spec = orig_archive  # type: ignore[method-assign]

    assert len(runs) == 1
    assert runs[0].phase == RunPhase.MERGED
    assert runs[0].merge_sha is not None
    assert events.index("cleanup_worktree") < events.index("merge_pull_request")
    assert events.index("merge_pull_request") < events.index("archive_spec_boom")
    persisted = runtime_store.get_run(runs[0].id)
    assert persisted is not None and persisted.phase == RunPhase.MERGED


def test_merge_queue_blocks_live_sha_drift_on_approve_pr_and_poll_approved_prs(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    cfg = load_config(temp_repo)
    engine, spec_store, _, host = _make_engine(temp_repo, runtime_store, cfg=cfg)
    spec = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="live-sha-drift",
        title="Reject unreviewed SHA drift on approve_pr and poll",
        target_branch="main",
        allowed_paths=["app/"],
    )
    spec_store.mark_ready(spec.id)
    runs = engine.tick(spec_id=spec.id)
    assert runs[0].needs_human_gate == NeedsHumanGate.AWAITING_PR_APPROVAL
    run = runs[0]
    assert run.pr_number is not None

    # Advance the PR branch outside review (commit inside the active worktree)
    assert run.worktree_path is not None
    wt_dir = Path(run.worktree_path)
    (wt_dir / "app" / "unreviewed.py").write_text("X = 1\n", encoding="utf-8")
    _git(wt_dir, "add", "app/unreviewed.py")
    _git(wt_dir, "commit", "-m", "chore: unreviewed manual push")
    new_sha = _git(wt_dir, "rev-parse", "HEAD")
    assert new_sha != run.head_sha
    host.approve_pull_request(pr_number=run.pr_number, approver="alice")

    # poll_approved_prs must NOT merge stale reviewed_sha
    polled = engine.poll_approved_prs(spec_id=spec.id)
    assert polled == []

    # approve_pr must also refuse to merge and pause at CIRCUIT_BREAKER_TRIPPED
    with pytest.raises(ValueError, match="head_sha"):
        engine.approve_pr(spec.id, approver="alice")
    res = runtime_store.get_latest_run_for_spec(spec.id)
    assert res is not None
    assert res.phase == RunPhase.NEEDS_HUMAN
    assert res.needs_human_gate == NeedsHumanGate.CIRCUIT_BREAKER_TRIPPED
    assert "head_sha" in res.status_reason.lower() or "advanced" in res.status_reason.lower()


def test_merge_queue_fails_visibly_when_local_git_state_target_push_fails(
    tmp_path: Path, git_repo_factory: Any
) -> None:
    bare = tmp_path / "bare.git"
    _git(tmp_path, "init", "--bare", "-b", "main", str(bare))
    repo = git_repo_factory(tmp_path / "repo")
    _git(repo, "remote", "add", "origin", str(bare))
    _git(repo, "push", "-u", "origin", "main")
    _create_branch(repo, "feat/push-fail")
    _git(repo, "push", "-u", "origin", "feat/push-fail")

    cfg = _init_fc_repo(repo, handoff_mode=HandoffMode.GIT_STATE)
    channel = GitStateChannel(repo, single_repo=True)
    with RuntimeStore(runtime_db_path(repo)) as store:
        engine, spec_store, _, _ = _make_engine(repo, store, cfg=cfg, handoff_channel=channel)
        spec = spec_store.create_spec(
            kind=SpecKind.FIX,
            slug="push-fail",
            title="Fail visibly when target push fails",
            target_branch="feat/push-fail",
            allowed_paths=["app/"],
        )
        spec_store.mark_ready(spec.id)

        orig_push = engine.runtime.git_ops.push_branch_to_origin

        def _fail_target_push(cwd: Path, branch_name: str, *, force: bool = False) -> None:
            if branch_name == "feat/push-fail":
                raise WorkspaceError("simulated rejected origin push")
            orig_push(cwd, branch_name, force=force)

        engine.runtime.git_ops.push_branch_to_origin = _fail_target_push  # type: ignore[method-assign]
        runs = engine.tick(spec_id=spec.id)
        assert len(runs) == 1
        assert runs[0].phase == RunPhase.NEEDS_HUMAN
        assert runs[0].needs_human_gate == NeedsHumanGate.CIRCUIT_BREAKER_TRIPPED
        assert "simulated rejected origin push" in runs[0].status_reason


def test_merge_queue_prefers_local_target_ref_over_stale_origin_for_local_adapter(
    tmp_path: Path, git_repo_factory: Any
) -> None:
    bare = tmp_path / "bare.git"
    _git(tmp_path, "init", "--bare", "-b", "main", str(bare))
    repo = git_repo_factory(tmp_path / "repo")
    _git(repo, "remote", "add", "origin", str(bare))
    _git(repo, "push", "-u", "origin", "main")
    _create_branch(repo, "feat/local-tip")
    _git(repo, "push", "-u", "origin", "feat/local-tip")

    # Advance local refs/heads/feat/local-tip WITHOUT pushing to origin (making origin stale)
    local_tip = _commit_on_branch(
        repo, "feat/local-tip", "app/local_only.py", "V = 1\n", "feat: local commit"
    )
    origin_tip = _git(repo, "rev-parse", "refs/remotes/origin/feat/local-tip")
    assert local_tip != origin_tip

    cfg = _init_fc_repo(repo, merge_freshness_policy=MergeFreshnessPolicy.TRIAL_MERGE_VERIFY)
    with RuntimeStore(runtime_db_path(repo)) as store:
        engine, _, _, _ = _make_engine(repo, store, cfg=cfg)
        resolved = engine.runtime.resolve_target_branch_sha("feat/local-tip")
        assert resolved == local_tip


# ---------------------------------------------------------------------------
# (c) Promotion: historical member isolation (merge & squash) + envelope_spec in review
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("promo_strategy", [MergeStrategy.MERGE, MergeStrategy.SQUASH])
def test_second_promotion_excludes_historical_members_and_passes_envelope_spec_to_review(
    temp_repo: Path, runtime_store: RuntimeStore, promo_strategy: MergeStrategy
) -> None:
    _create_branch(temp_repo, "weekly/int")
    cfg = load_config(temp_repo).model_copy(
        update={
            "protected_branches": [],
            "default_promotion_merge_strategy": promo_strategy,
        }
    )
    save_config(temp_repo, cfg)
    runner = MockRunner(
        {
            "FIX-001": MockScenario(initial_files={"app/m1.py": "M1 = 1\n"}),
            "FIX-002": MockScenario(initial_files={"app/m2.py": "M2 = 2\n"}),
        }
    )
    engine, spec_store, _, _ = _make_engine(temp_repo, runtime_store, cfg=cfg, runner=runner)

    # First wave: FIX-001 -> weekly/int -> PROMO-001 -> main
    s1 = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="wave-one",
        title="Wave 1 member",
        target_branch="weekly/int",
        allowed_paths=["app/m1.py"],
        authorized_protected_paths=["pyproject.toml"],
    )
    spec_store.mark_ready(s1.id)
    assert engine.tick(spec_id=s1.id)[0].phase == RunPhase.MERGED

    p1 = spec_store.create_spec(
        kind=SpecKind.FEAT,
        slug="promo-one",
        title="Promote wave 1",
        target_branch="main",
        promote_from="weekly/int",
        spec_review=False,
    )
    spec_store.mark_ready(p1.id)
    r_p1 = engine.tick(spec_id=p1.id)
    assert r_p1[0].phase == RunPhase.MERGED

    # Second promotion BEFORE any new commits: must NOT be drained (no 0-commit circuit breaker!)
    p2 = spec_store.create_spec(
        kind=SpecKind.FEAT,
        slug="promo-two",
        title="Promote wave 2",
        target_branch="main",
        promote_from="weekly/int",
        spec_review=False,
    )
    spec_store.mark_ready(p2.id)
    all_specs = spec_store.list_specs(include_archived=True)
    assert engine._is_promotion_drained(p2, all_specs) is False
    assert engine.tick(spec_id=p2.id) == []

    # Add second wave member FIX-002 with disjoint allowed_paths and NO protected paths
    s2 = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="wave-two",
        title="Wave 2 member",
        target_branch="weekly/int",
        allowed_paths=["app/m2.py"],
    )
    spec_store.mark_ready(s2.id)
    assert engine.tick(spec_id=s2.id)[0].phase == RunPhase.MERGED

    runner.review_calls.clear()
    r_p2 = engine.tick(spec_id=p2.id)
    assert len(r_p2) == 1
    assert r_p2[0].phase == RunPhase.MERGED

    # Holistic discovery review must receive envelope_spec with ONLY FIX-002 paths
    # (no leaked FIX-001 paths!).
    assert [call.review_mode for call in runner.review_calls] == [fc_models.ReviewMode.DISCOVERY]
    for call in runner.review_calls:
        rev_spec = call.spec
        assert "app/m2.py" in rev_spec.allowed_paths
        assert "app/m1.py" not in rev_spec.allowed_paths
        assert "pyproject.toml" not in rev_spec.authorized_protected_paths


@pytest.mark.parametrize("promo_strategy", [MergeStrategy.MERGE, MergeStrategy.SQUASH])
def test_promotion_missing_prior_merged_evidence_fails_closed_defers_and_restores(
    temp_repo: Path,
    tmp_path: Path,
    runtime_store: RuntimeStore,
    promo_strategy: MergeStrategy,
) -> None:
    """Missing/bad local merged proof for prior Promotion fails closed and defers visibly."""
    from forgecruise.engine.promotion import find_missing_prior_promotion_evidence

    _create_branch(temp_repo, "weekly/int")
    cfg = load_config(temp_repo).model_copy(
        update={
            "protected_branches": [],
            "default_promotion_merge_strategy": promo_strategy,
            "max_concurrent_runs": 2,
        }
    )
    save_config(temp_repo, cfg)
    runner = MockRunner(
        {
            "FIX-001": MockScenario(initial_files={"app/m1.py": "M1 = 1\n"}),
            "FIX-002": MockScenario(initial_files={"app/m2.py": "M2 = 2\n"}),
            "FIX-003": MockScenario(initial_files={"app/unrelated.py": "U = 3\n"}),
        }
    )
    engine, spec_store, _, _ = _make_engine(temp_repo, runtime_store, cfg=cfg, runner=runner)

    # Wave 1: FIX-001 -> weekly/int -> PROMOTE-001 -> main (archived as MERGED)
    s1 = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="wave-one",
        title="Wave 1 member",
        target_branch="weekly/int",
        allowed_paths=["app/m1.py"],
        authorized_protected_paths=["pyproject.toml"],
    )
    spec_store.mark_ready(s1.id)
    assert engine.tick(spec_id=s1.id)[0].phase == RunPhase.MERGED

    p1 = spec_store.create_spec(
        kind=SpecKind.FEAT,
        slug="promo-one",
        title="Promote wave 1",
        target_branch="main",
        promote_from="weekly/int",
        spec_review=False,
    )
    spec_store.mark_ready(p1.id)
    p1_run = engine.tick(spec_id=p1.id)[0]
    assert p1_run.phase == RunPhase.MERGED
    assert p1_run.head_sha is not None and p1_run.merge_sha is not None

    # Wave 2: FIX-002 -> weekly/int, PROMOTE-002 ready, plus unrelated FIX-003 -> main
    s2 = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="wave-two",
        title="Wave 2 member",
        target_branch="weekly/int",
        allowed_paths=["app/m2.py"],
    )
    spec_store.mark_ready(s2.id)
    assert engine.tick(spec_id=s2.id)[0].phase == RunPhase.MERGED

    p2 = spec_store.create_spec(
        kind=SpecKind.FEAT,
        slug="promo-two",
        title="Promote wave 2",
        target_branch="main",
        promote_from="weekly/int",
        spec_review=False,
    )
    spec_store.mark_ready(p2.id)
    unrelated = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="unrelated-main",
        title="Unrelated main fix",
        target_branch="main",
        allowed_paths=["app/unrelated.py"],
    )
    spec_store.mark_ready(unrelated.id)

    # Fresh DB: archived PROMOTE-001 has no local RunPhase.MERGED row.
    class _CountingHost(LocalGitAdapter):
        def __init__(self, repo: Path, st: RuntimeStore) -> None:
            super().__init__(repo, st)
            self.pr_spec_ids: list[str] = []

        def ensure_pull_request(self, **kwargs: Any) -> PullRequestInfo:
            self.pr_spec_ids.append(kwargs["spec"].id)
            return super().ensure_pull_request(**kwargs)

    with RuntimeStore(tmp_path / f"fresh-{promo_strategy.value}.db") as fresh_store:
        host = _CountingHost(temp_repo, fresh_store)
        fresh_runner = MockRunner(runner.scenarios)
        fresh_engine, _, _, _ = _make_engine(
            temp_repo, fresh_store, cfg=cfg, runner=fresh_runner, host=host
        )
        all_specs = spec_store.list_specs(include_archived=True)
        main_sha = _git(temp_repo, "rev-parse", "main")

        # 1. Single read-only helper + _prior_promoted_source_heads fail closed with remedy.
        missing_reason = find_missing_prior_promotion_evidence(
            fresh_engine.runtime, "weekly/int", "main", all_specs
        )
        assert missing_reason is not None
        assert p1.id in missing_reason
        assert "weekly/int -> main" in missing_reason
        assert "reconcile" in missing_reason.lower()

        with pytest.raises(WorkspaceError) as exc_info:
            fresh_engine.promotion._prior_promoted_source_heads(
                "weekly/int", "main", all_specs, target_sha=main_sha
            )
        assert p1.id in str(exc_info.value)
        assert "weekly/int -> main" in str(exc_info.value)
        assert "reconcile" in str(exc_info.value).lower()

        # is_promotion_drained keeps pure bool contract (returns False, does not raise).
        assert fresh_engine._is_promotion_drained(p2, all_specs) is False

        # 2. Planner defers PROMOTE-002 visibly without DB run writes or blocking FIX-003.
        plans, deferred = fresh_engine.planner.select_dispatchable_plans(max_slots=4)
        assert [p.spec.id for p in plans] == [unrelated.id]
        assert any(
            sid == p2.id
            and p1.id in reason
            and "weekly/int -> main" in reason
            and "reconcile" in reason.lower()
            for sid, reason in deferred
        )
        assert fresh_store.list_runs() == []
        assert fresh_store.list_events() == []

        # Full tick dispatches unrelated FIX-003 cleanly, skips PROMOTE-002, emits event.
        runs = fresh_engine.tick()
        assert [r.spec_id for r in runs] == [unrelated.id]
        assert runs[0].phase == RunPhase.MERGED
        assert p2.id not in host.pr_spec_ids
        assert fresh_store.list_runs(spec_id=p2.id) == []
        deferred_events = [
            ev
            for ev in fresh_store.list_events()
            if ev.event_type == "scheduler.deferred" and ev.spec_id == p2.id
        ]
        assert len(deferred_events) == 1
        assert p1.id in deferred_events[0].message
        assert "weekly/int -> main" in deferred_events[0].message

        # 3. Direct execution bypassing planning pauses via circuit breaker (pause_cb), zero PR.
        direct_run = fresh_engine.execute_promotion(p2)
        assert direct_run.phase == RunPhase.NEEDS_HUMAN
        assert direct_run.needs_human_gate == NeedsHumanGate.CIRCUIT_BREAKER_TRIPPED
        assert p1.id in direct_run.status_reason
        assert "weekly/int -> main" in direct_run.status_reason
        assert "reconcile" in direct_run.status_reason.lower()
        assert direct_run.pr_number is None
        assert p2.id not in host.pr_spec_ids
        fresh_engine.retry_spec(p2.id)

        # 4. Bad local proof (invalid head_sha and non-ancestor SHAs) still fails closed.
        bad_sha_run = fresh_store.create_run(
            RunRecord(
                id="run-bad-sha",
                spec_id=p1.id,
                phase=RunPhase.MERGED,
                branch_name="weekly/int",
                target_branch="main",
                head_sha="not-a-valid-sha",
                merge_sha=p1_run.merge_sha,
            )
        )
        with pytest.raises(WorkspaceError, match=f"Missing prior Promotion head for {p1.id}"):
            fresh_engine.promotion._prior_promoted_source_heads(
                "weekly/int", "main", all_specs, target_sha=main_sha
            )
        assert fresh_engine._is_promotion_drained(p2, all_specs) is False

        # Replace with syntactically valid 40-hex SHAs that fail ancestry against main.
        _create_branch(temp_repo, "feat/unmerged-side")
        unmerged_sha = _commit_on_branch(
            temp_repo, "feat/unmerged-side", "app/side.py", "SIDE = 1\n", "chore: side"
        )
        fresh_store.update_run(
            bad_sha_run.model_copy(update={"head_sha": unmerged_sha, "merge_sha": unmerged_sha})
        )
        with pytest.raises(WorkspaceError, match=f"Cannot confirm prior Promotion {p1.id}"):
            fresh_engine.promotion._prior_promoted_source_heads(
                "weekly/int", "main", all_specs, target_sha=main_sha
            )
        assert fresh_engine._is_promotion_drained(p2, all_specs) is False

        # 5. Restoration once valid local RunPhase.MERGED evidence for PROMOTE-001 is present.
        fresh_store.update_run(
            bad_sha_run.model_copy(
                update={"head_sha": p1_run.head_sha, "merge_sha": p1_run.merge_sha}
            )
        )
        assert (
            find_missing_prior_promotion_evidence(
                fresh_engine.runtime, "weekly/int", "main", all_specs
            )
            is None
        )
        assert fresh_engine._is_promotion_drained(p2, all_specs) is True

        fresh_runner.review_calls.clear()
        restored_runs = fresh_engine.tick(spec_id=p2.id)
        assert len(restored_runs) == 1
        assert restored_runs[0].phase == RunPhase.MERGED
        assert [call.review_mode for call in fresh_runner.review_calls] == [
            fc_models.ReviewMode.DISCOVERY
        ]
        for call in fresh_runner.review_calls:
            assert "app/m2.py" in call.spec.allowed_paths
            assert "app/m1.py" not in call.spec.allowed_paths
            assert "pyproject.toml" not in call.spec.authorized_protected_paths


# ---------------------------------------------------------------------------
# (d) RunPhase.HANDED_OFF, Phase 1b->1c pickup, verified-PR resume, non-mutating review gate
# ---------------------------------------------------------------------------


def test_dispatch_unmergeable_pr_never_publishes_ready_for_converge(
    tmp_path: Path, git_repo_factory: Any
) -> None:
    bare = tmp_path / "bare.git"
    _git(tmp_path, "init", "--bare", "-b", "main", str(bare))
    repo = git_repo_factory(tmp_path / "repo")
    _git(repo, "remote", "add", "origin", str(bare))
    _git(repo, "push", "-u", "origin", "main")
    cfg = _init_fc_repo(repo, handoff_mode=HandoffMode.GIT_STATE, worker_role=WorkerRole.DISPATCH)
    channel = GitStateChannel(repo, single_repo=True)

    with RuntimeStore(runtime_db_path(repo)) as store:

        class _UnmergeableHost(LocalGitAdapter):
            def ensure_pull_request(self, **kwargs: Any) -> PullRequestInfo:
                pr = super().ensure_pull_request(**kwargs)
                return pr.model_copy(update={"mergeable": False})

        host = _UnmergeableHost(repo, store)
        engine, spec_store, _, _ = _make_engine(
            repo, store, cfg=cfg, host=host, handoff_channel=channel
        )
        spec = spec_store.create_spec(
            kind=SpecKind.FIX,
            slug="conflict-dispatch",
            title="Conflict during dispatch PR sync",
            target_branch="main",
            allowed_paths=["app/"],
        )
        spec_store.mark_ready(spec.id)

        runs = engine.tick(spec_id=spec.id, worker_role=WorkerRole.DISPATCH)
        assert len(runs) == 1
        assert runs[0].phase == RunPhase.NEEDS_HUMAN
        env = channel.get_envelope(None, spec.id, pull_first=False)
        assert env is not None
        assert env.state != HandoffState.READY_FOR_CONVERGE
        assert env.state == HandoffState.NEEDS_HUMAN


def test_phase_1b_falls_through_to_phase_1c_ready_for_converge(
    tmp_path: Path, git_repo_factory: Any
) -> None:
    bare = tmp_path / "bare.git"
    _git(tmp_path, "init", "--bare", "-b", "main", str(bare))
    repo = git_repo_factory(tmp_path / "repo")
    _git(repo, "remote", "add", "origin", str(bare))
    _git(repo, "push", "-u", "origin", "main")
    _create_branch(repo, "feat/p1c")
    _git(repo, "push", "-u", "origin", "feat/p1c")

    cfg = _init_fc_repo(repo, handoff_mode=HandoffMode.GIT_STATE, worker_role=WorkerRole.CONVERGE)
    channel = GitStateChannel(repo, single_repo=True)

    with RuntimeStore(runtime_db_path(repo)) as store:
        engine, spec_store, _, host = _make_engine(repo, store, cfg=cfg, handoff_channel=channel)
        spec = spec_store.create_spec(
            kind=SpecKind.FIX,
            slug="p1b-fallthrough",
            title="Phase 1b falls through to 1c ready_for_converge",
            target_branch="feat/p1c",
            allowed_paths=["app/"],
        )
        spec_store.mark_ready(spec.id)
        branch = f"fc/{spec.id}-{spec.slug}"
        _create_branch(repo, branch, "feat/p1c")
        old_sha = _commit_on_branch(repo, branch, "app/a.py", "A = 1\n", "old commit")
        pr = host.ensure_pull_request(
            spec=spec, branch_name=branch, target_branch="feat/p1c", head_sha=old_sha, body="pr"
        )
        # Prior paused run on old_sha with pr_number set (triggers Phase 1b check)
        store.create_run(
            RunRecord(
                id=store.next_run_id(),
                spec_id=spec.id,
                phase=RunPhase.NEEDS_HUMAN,
                needs_human_gate=NeedsHumanGate.CIRCUIT_BREAKER_TRIPPED,
                branch_name=branch,
                target_branch="feat/p1c",
                pr_number=pr.number,
                pr_url=pr.url,
                head_sha=old_sha,
            )
        )
        # New commit + READY_FOR_CONVERGE envelope on fc/state
        new_sha = _commit_on_branch(repo, branch, "app/a.py", "A = 2\n", "new commit")
        _git(repo, "push", "-u", "origin", branch)
        channel.publish_envelope(
            HandoffEnvelope(
                project_id=cfg.project_name,
                spec_id=spec.id,
                spec_sha=compute_spec_sha(spec),
                executor_host="laptop-a",
                stage=HandoffStage.HANDOFF,
                state=HandoffState.READY_FOR_CONVERGE,
                branch_name=branch,
                pr_number=pr.number,
                pr_url=pr.url,
                head_sha=new_sha,
            )
        )
        pending = engine.inspect_pending_work(worker_role=WorkerRole.CONVERGE)
        assert len(pending) == 1
        assert pending[0]["spec_id"] == spec.id
        assert pending[0]["action"] == "converge"


def test_verified_open_pr_resume_routes_directly_to_converge_without_recoding(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    _create_branch(temp_repo, "feat/resume-pr")
    cfg = load_config(temp_repo)
    runner = MockRunner()
    engine, spec_store, _, host = _make_engine(temp_repo, runtime_store, cfg=cfg, runner=runner)
    spec = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="resume-verified",
        title="Resume verified open PR directly to Converge",
        target_branch="feat/resume-pr",
        allowed_paths=["app/"],
    )
    spec_store.mark_ready(spec.id)
    branch = f"fc/{spec.id}-{spec.slug}"
    _create_branch(temp_repo, branch, "feat/resume-pr")
    head_sha = _commit_on_branch(temp_repo, branch, "app/ok.py", "OK = True\n", "verified work")
    pr = host.ensure_pull_request(
        spec=spec, branch_name=branch, target_branch="feat/resume-pr", head_sha=head_sha, body="ok"
    )
    prior = runtime_store.create_run(
        RunRecord(
            id=runtime_store.next_run_id(),
            spec_id=spec.id,
            phase=RunPhase.NEEDS_HUMAN,
            needs_human_gate=NeedsHumanGate.CIRCUIT_BREAKER_TRIPPED,
            branch_name=branch,
            target_branch="feat/resume-pr",
            pr_number=pr.number,
            pr_url=pr.url,
            head_sha=head_sha,
            status_reason="Transient GitHostError during PR polling.",
        )
    )
    now = utc_now_iso()
    for kind in (StepKind.REVIEW, StepKind.VERIFY):
        runtime_store.add_step(
            TimelineStep(
                id=f"step-{kind.value}",
                run_id=prior.id,
                round_num=0,
                kind=kind,
                status=StepStatus.PASSED,
                summary="passed",
                started_at=now,
                finished_at=now,
            )
        )

    engine.retry_spec(spec.id)
    pending = engine.inspect_pending_work()
    assert len(pending) == 1
    assert pending[0]["action"] == "converge"
    runs = engine.tick(spec_id=spec.id)
    assert len(runs) == 1
    assert runs[0].phase == RunPhase.MERGED
    # Never re-ran initial coding from scratch!
    assert len(runner.coding_calls) == 0


def test_spec_review_gate_projects_in_sqlite_without_dirtying_spec_md_on_disk(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    cfg = load_config(temp_repo)
    engine, spec_store, _, _ = _make_engine(temp_repo, runtime_store, cfg=cfg)
    spec = spec_store.create_spec(
        kind=SpecKind.FEAT,
        slug="no-dirty-spec",
        title="Never dirty spec.md for review gate",
        target_branch="main",
        allowed_paths=["app/"],
        spec_review=True,
    )
    spec_path = spec_store.resolve_spec_path(spec)
    # Manually set status: ready with spec_approved: false on disk (like git-pushed spec)
    raw = spec_path.read_text(encoding="utf-8").replace("status: draft", "status: ready")
    spec_path.write_text(raw, encoding="utf-8")
    before_bytes = spec_path.read_bytes()

    selected, _ = engine.select_dispatchable_specs(max_slots=2)
    assert selected == []
    assert spec_path.read_bytes() == before_bytes
    from forgecruise.projections import build_spec_views

    views = build_spec_views(runtime_store, spec_store.list_specs(include_archived=True))
    v = next(item for item in views if item.id == spec.id)
    assert v.status == SpecStatus.REVIEW_REQUIRED
    assert v.active_gate == NeedsHumanGate.SPEC_REVIEW_REQUIRED


def test_remote_fc_state_active_claim_blocks_path_overlap_conflict(
    tmp_path: Path, git_repo_factory: Any
) -> None:
    bare = tmp_path / "bare.git"
    _git(tmp_path, "init", "--bare", "-b", "main", str(bare))
    repo = git_repo_factory(tmp_path / "repo")
    _git(repo, "remote", "add", "origin", str(bare))
    _git(repo, "push", "-u", "origin", "main")
    cfg = _init_fc_repo(repo, handoff_mode=HandoffMode.GIT_STATE)
    channel = GitStateChannel(repo, single_repo=True)

    with RuntimeStore(runtime_db_path(repo)) as store:
        engine, spec_store, _, _ = _make_engine(repo, store, cfg=cfg, handoff_channel=channel)
        s1 = spec_store.create_spec(
            kind=SpecKind.FIX,
            slug="remote-a",
            title="Active remote claim",
            target_branch="main",
            allowed_paths=["app/shared.py"],
        )
        s2 = spec_store.create_spec(
            kind=SpecKind.FIX,
            slug="remote-b",
            title="Overlapping local candidate",
            target_branch="main",
            allowed_paths=["app/shared.py"],
        )
        spec_store.mark_ready(s1.id)
        spec_store.mark_ready(s2.id)
        channel.publish_envelope(
            HandoffEnvelope(
                project_id=cfg.project_name,
                spec_id=s1.id,
                spec_sha=compute_spec_sha(s1),
                executor_host="other-host",
                stage=HandoffStage.CONVERGE,
                state=HandoffState.CONVERGING,
                branch_name=f"fc/{s1.id}-{s1.slug}",
            )
        )
        selected, deferred = engine.select_dispatchable_specs(max_slots=2)
        assert [s.id for s in selected] == []
        assert any(sid == s2.id and "overlap" in reason.lower() for sid, reason in deferred)


# ---------------------------------------------------------------------------
# (e) depends_on enforcement on Converge, poll_approved_prs, and approve_pr
# ---------------------------------------------------------------------------


def test_depends_on_enforced_across_converge_poll_and_approve_pr(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    cfg = load_config(temp_repo)
    engine, spec_store, _, host = _make_engine(temp_repo, runtime_store, cfg=cfg)
    dep = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="dep-first",
        title="Dependency spec",
        target_branch="main",
        allowed_paths=["app/dep.py"],
    )
    child = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="dep-child",
        title="Dependent child spec",
        target_branch="main",
        allowed_paths=["app/child.py"],
        depends_on=[dep.id],
    )
    spec_store.mark_ready(dep.id)
    spec_store.mark_ready(child.id)

    # Set up an awaiting_pr_approval run + approved PR for child while dep is NOT merged
    branch = f"fc/{child.id}-{child.slug}"
    _create_branch(temp_repo, branch, "main")
    sha = _commit_on_branch(temp_repo, branch, "app/child.py", "C = 1\n", "child work")
    pr = host.ensure_pull_request(
        spec=child, branch_name=branch, target_branch="main", head_sha=sha, body="child"
    )
    host.approve_pull_request(pr_number=pr.number, approver="alice")
    runtime_store.create_run(
        RunRecord(
            id=runtime_store.next_run_id(),
            spec_id=child.id,
            phase=RunPhase.NEEDS_HUMAN,
            needs_human_gate=NeedsHumanGate.AWAITING_PR_APPROVAL,
            branch_name=branch,
            target_branch="main",
            pr_number=pr.number,
            pr_url=pr.url,
            head_sha=sha,
        )
    )

    pending_child = runtime_store.get_latest_run_for_spec(child.id)
    assert pending_child is not None
    runtime_store.record_verification(
        pending_child.id,
        engine.runtime.verification_fingerprint(spec_store.get_spec(child.id), sha),
    )
    # Converge pickup, poll_approved_prs, and approve_pr must ALL refuse while dep is unmerged
    assert [p["spec_id"] for p in engine.inspect_pending_work(spec_id=child.id)] == []
    assert engine.poll_approved_prs(spec_id=child.id) == []
    blocked = engine.approve_pr(child.id, approver="alice")
    assert blocked.phase == RunPhase.NEEDS_HUMAN
    assert blocked.needs_human_gate == NeedsHumanGate.AWAITING_PR_APPROVAL
    assert dep.id in blocked.status_reason

    # Now merge dep -> approve_pr(child) succeeds!
    engine.tick(spec_id=dep.id)
    assert engine.approve_pr(dep.id, approver="alice").phase == RunPhase.MERGED
    merged_child = engine.approve_pr(child.id, approver="alice")
    assert merged_child.phase == RunPhase.MERGED


# ---------------------------------------------------------------------------
# (f) RunReconciler, ConvergenceLoop, WorkflowEngine guards, & EngineFactory
# ---------------------------------------------------------------------------


def test_reconciler_respects_active_lease_handles_pre_pr_phases_and_protects_handoff_state(
    tmp_path: Path, git_repo_factory: Any
) -> None:
    bare = tmp_path / "bare.git"
    _git(tmp_path, "init", "--bare", "-b", "main", str(bare))
    repo = git_repo_factory(tmp_path / "repo")
    _git(repo, "remote", "add", "origin", str(bare))
    _git(repo, "push", "-u", "origin", "main")
    cfg = _init_fc_repo(repo, handoff_mode=HandoffMode.GIT_STATE)
    channel = GitStateChannel(repo, single_repo=True)

    with RuntimeStore(runtime_db_path(repo)) as store:
        engine, spec_store, _, host = _make_engine(repo, store, cfg=cfg, handoff_channel=channel)
        s_live = spec_store.create_spec(
            kind=SpecKind.FIX, slug="live", title="Live lease", allowed_paths=["app/"]
        )
        s_pre = spec_store.create_spec(
            kind=SpecKind.FIX, slug="pre-pr", title="Pre-PR crash", allowed_paths=["app/"]
        )
        s_prot = spec_store.create_spec(
            kind=SpecKind.FIX, slug="prot", title="Protected envelope", allowed_paths=["app/"]
        )
        spec_store.mark_ready(s_live.id)
        spec_store.mark_ready(s_pre.id)
        spec_store.mark_ready(s_prot.id)

        future_lease = (datetime.now(UTC) + timedelta(minutes=10)).isoformat()
        live_run = store.create_run(
            RunRecord(
                id=store.next_run_id(),
                spec_id=s_live.id,
                phase=RunPhase.CODING,
                branch_name="fc/live",
                target_branch="main",
                lease_expires_at=future_lease,
            )
        )
        pre_run = store.create_run(
            RunRecord(
                id=store.next_run_id(),
                spec_id=s_pre.id,
                phase=RunPhase.VERIFYING,
                branch_name="fc/pre-pr",
                target_branch="main",
            )
        )
        # Protected READY_FOR_CONVERGE envelope must NOT be overwritten with NEEDS_HUMAN
        b_prot = f"fc/{s_prot.id}-{s_prot.slug}"
        _create_branch(repo, b_prot, "main")
        sha_prot = _commit_on_branch(repo, b_prot, "app/p.py", "P = 1\n", "p")
        pr_prot = host.ensure_pull_request(
            spec=s_prot, branch_name=b_prot, target_branch="main", head_sha=sha_prot, body="p"
        )
        channel.publish_envelope(
            HandoffEnvelope(
                project_id=cfg.project_name,
                spec_id=s_prot.id,
                spec_sha=compute_spec_sha(s_prot),
                executor_host="host-a",
                stage=HandoffStage.HANDOFF,
                state=HandoffState.READY_FOR_CONVERGE,
                branch_name=b_prot,
                pr_number=pr_prot.number,
                head_sha=sha_prot,
            )
        )
        prot_run = store.create_run(
            RunRecord(
                id=store.next_run_id(),
                spec_id=s_prot.id,
                phase=RunPhase.VERIFYING,
                stage=RunStage.CONVERGE,
                branch_name=b_prot,
                target_branch="main",
                pr_number=pr_prot.number,
                head_sha=sha_prot,
            )
        )
        # Deleted spec with externally merged PR must not crash reconciler
        _create_branch(repo, "fc/deleted-spec", "main")
        del_sha = _commit_on_branch(repo, "fc/deleted-spec", "app/d.py", "D = 1\n", "d")
        s_del = spec_store.create_spec(
            kind=SpecKind.FIX, slug="del", title="Deleted spec", allowed_paths=["app/"]
        )
        pr_del = host.ensure_pull_request(
            spec=s_del,
            branch_name="fc/deleted-spec",
            target_branch="main",
            head_sha=del_sha,
            body="d",
        )
        host.merge_pull_request(
            pr_number=pr_del.number,
            target_branch="main",
            commit_title="fix: external merge",
        )
        _git(repo, "push", "origin", "main")
        spec_store.resolve_spec_path(s_del).unlink()
        del_run = store.create_run(
            RunRecord(
                id=store.next_run_id(),
                spec_id=s_del.id,
                phase=RunPhase.VERIFYING,
                branch_name="fc/deleted-spec",
                target_branch="main",
                pr_number=pr_del.number,
                head_sha=del_sha,
            )
        )

        recovered = engine.reconcile_interrupted_runs()
        rec_ids = {r.id for r in recovered}
        assert live_run.id not in rec_ids
        assert pre_run.id in rec_ids
        assert store.get_run(pre_run.id).phase == RunPhase.ABORTED  # type: ignore[union-attr]
        assert prot_run.id in rec_ids
        assert del_run.id in rec_ids
        assert store.get_run(del_run.id).phase == RunPhase.MERGED  # type: ignore[union-attr]
        env_prot = channel.get_envelope(None, s_prot.id, pull_first=False)
        assert env_prot is not None and env_prot.state == HandoffState.READY_FOR_CONVERGE


def test_convergence_finding_deltas_no_post_verify_commit_model_effort_and_runner_precedence(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    _create_branch(temp_repo, "feat/conv-reg")
    cfg = load_config(temp_repo).model_copy(
        update={
            "coding_model": "cfg-coding",
            "review_model": "cfg-review",
            "review_effort": ReasoningEffort.MEDIUM,
        }
    )
    coding_runner = MockRunner(
        {
            "FIX-001": MockScenario(
                initial_files={"app/conv.py": "VAL = 1\n"},
                autofix_files_by_round={1: {"app/conv.py": "VAL = 2\n"}},
            )
        }
    )
    review_runner = MockRunner(
        {
            "FIX-001": MockScenario(
                findings_by_round={
                    0: [
                        MockFindingSpec(
                            severity=FindingSeverity.BLOCKER,
                            file_path="app/conv.py",
                            line=1,
                            title="Must return 2",
                            detail="Fix value.",
                        )
                    ],
                    1: [],
                }
            )
        }
    )
    converge_runner = MockRunner()

    commit_after_verify: list[bool] = []

    class _OrderCheckSandbox(GitWorktreeSandbox):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.saw_verify = False

        def run_verify(self, worktree_path: Path, verify_cmd: str) -> Any:
            self.saw_verify = True
            return super().run_verify(worktree_path, verify_cmd)

        def commit_all(self, worktree_path: Path, message: str) -> str:
            if self.saw_verify:
                commit_after_verify.append(True)
            return super().commit_all(worktree_path, message)

    sandbox = _OrderCheckSandbox(temp_repo, protected_paths=cfg.protected_paths)
    engine, spec_store, _, _ = _make_engine(
        temp_repo,
        runtime_store,
        cfg=cfg,
        runner=coding_runner,
        review_runner=review_runner,
        converge_runner=converge_runner,
        sandbox=sandbox,
    )
    # review_runner must NEVER be overridden by converge_runner
    assert engine.converge_review_runner is review_runner

    spec = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="conv-reg",
        title="Verify deltas, model/effort, and no post-verify commit",
        target_branch="feat/conv-reg",
        allowed_paths=["app/"],
        coding_model="spec-coding-m",
        coding_effort=ReasoningEffort.HIGH,
        review_model="spec-review-m",
        review_effort=ReasoningEffort.LOW,
    )
    spec_store.mark_ready(spec.id)

    profile = engine._resolve_review_profile(stage="dispatch", spec=spec)
    assert "spec-review-m" in profile and "low" in profile

    runs = engine.tick(spec_id=spec.id)
    assert len(runs) == 1 and runs[0].phase == RunPhase.MERGED
    assert commit_after_verify == []

    # Spec overrides propagated into CodingRequest & ReviewRequest
    assert coding_runner.coding_calls[0][0].model == "spec-coding-m"
    assert coding_runner.coding_calls[0][0].effort == ReasoningEffort.HIGH
    assert review_runner.review_calls[0].model == "spec-review-m"
    assert review_runner.review_calls[0].effort == ReasoningEffort.LOW

    # FindingDelta annotated before persistence (round 0 finding marked FIXED after round 1!)
    persisted = runtime_store.list_findings(runs[0].id)
    assert len(persisted) == 1
    assert persisted[0].delta == FindingDelta.FIXED


def test_ci_head_sha_poll_guards_against_stale_checks_and_retry_abort_terminal_guards(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    _create_branch(temp_repo, "feat/ci-lag")
    cfg = load_config(temp_repo)

    class _LaggingPrHost(LocalGitAdapter):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.get_calls = 0

        def get_pull_request(
            self, *, branch_name: str | None = None, pr_number: int | None = None
        ) -> PullRequestInfo | None:
            pr = super().get_pull_request(branch_name=branch_name, pr_number=pr_number)
            if pr is None:
                return None
            self.get_calls += 1
            # Return stale head_sha with FAILED checks on first poll to prove stale CI is ignored
            return pr.model_copy(
                update={
                    "head_sha": "0000000000000000000000000000000000000000",
                    "checks_status": CheckStatus.FAILED,
                    "checks_summary": "stale failure from previous commit",
                }
            )

    host = _LaggingPrHost(temp_repo, runtime_store)
    engine, spec_store, _, _ = _make_engine(temp_repo, runtime_store, cfg=cfg, host=host)
    spec = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="ci-lag",
        title="Guard against stale head_sha CI checks",
        target_branch="feat/ci-lag",
        allowed_paths=["app/"],
    )
    spec_store.mark_ready(spec.id)

    # With stale head_sha, must NOT prematurely merge or trip false CI failure; waits at gate
    runs = engine.tick(spec_id=spec.id)
    assert len(runs) == 1
    assert runs[0].phase == RunPhase.NEEDS_HUMAN
    assert runs[0].needs_human_gate == NeedsHumanGate.AWAITING_PR_APPROVAL

    # retry_spec / abort_spec reject DRAFT, CLOSED, MERGED, and archived specs
    draft = spec_store.create_spec(kind=SpecKind.FIX, slug="draft-only", title="Draft")
    with pytest.raises(ValueError, match="terminal/draft"):
        engine.retry_spec(draft.id)
    with pytest.raises(ValueError, match="terminal/draft"):
        engine.abort_spec(draft.id)


def test_tick_contains_unexpected_worker_exception_and_engine_factory_wires_di(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    cfg = load_config(temp_repo).model_copy(
        update={
            "runner": RunnerKind.MOCK,
            "review_runner": RunnerKind.MOCK,
            "converge_runner": RunnerKind.MOCK,
            "review_policy": load_config(temp_repo).review_policy.model_copy(
                update={"skeptic_verifier_runner": RunnerKind.MOCK}
            ),
            "host": HostKind.LOCAL,
            "max_concurrent_verify": 2,
            "max_concurrent_agent_calls": 3,
        }
    )
    save_config(temp_repo, cfg)
    ctx = resolve_workspace(temp_repo, explicit_path=True)
    locks = GitRepoLocks()
    v_sem = threading.Semaphore(2)
    a_sem = threading.Semaphore(3)
    sb = build_sandbox(ctx, repo_locks=locks, verify_semaphore=v_sem)
    assert getattr(sb, "repo_locks", None) is locks
    assert getattr(sb, "verify_semaphore", None) is v_sem
    assert isinstance(build_runner(RunnerKind.MOCK), MockRunner)
    assert isinstance(build_host(ctx, runtime_store, repo_locks=locks), LocalGitAdapter)

    spec_store = FilesystemSpecStore(ctx.specs_root, repo_root=ctx.control_root)
    built = build_engine(
        ctx,
        spec_store=spec_store,
        store=runtime_store,
        repo_locks=locks,
        verify_semaphore=v_sem,
        agent_call_semaphore=a_sem,
    )
    assert isinstance(built, WorkflowEngine)
    assert built.repo_locks is locks
    assert built._agent_call_semaphore is a_sem
    assert built.skeptic_verifier_runner is not None
    assert isinstance(EngineFactory().build_engine(ctx, store=runtime_store), WorkflowEngine)

    # Unexpected worker exception inside tick() is caught cleanly (no zombie transient run)
    class _ExplodingRunner(MockRunner):
        def run_coding(self, request: CodingRequest, worktree_path: Path) -> CodingResult:
            raise RuntimeError("unexpected boom in worker")

        def run_review(self, request: ReviewRequest) -> ReviewResult:
            raise GitHostError("unexpected")

    boom_engine, _, _, _ = _make_engine(
        temp_repo, runtime_store, cfg=cfg, runner=_ExplodingRunner()
    )
    s = spec_store.create_spec(
        kind=SpecKind.FIX, slug="worker-boom", title="Worker crash", allowed_paths=["app/"]
    )
    spec_store.mark_ready(s.id)
    res = boom_engine.tick(spec_id=s.id)
    assert len(res) == 1
    assert res[0].phase == RunPhase.NEEDS_HUMAN
    assert res[0].needs_human_gate == NeedsHumanGate.CIRCUIT_BREAKER_TRIPPED
    assert "unexpected boom in worker" in res[0].status_reason
    assert boom_engine.runtime.list_active_runs() == []


# ---------------------------------------------------------------------------
# Auto-Fix Round 1 Regressions (Findings 1–11)
# ---------------------------------------------------------------------------


def test_target_git_ops_remote_fetch_push_preserve_credentials_and_bypass_offline_sandbox(
    tmp_path: Path, git_repo_factory: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Finding 1: remote fetch/push must not delegate to credential-stripped sandbox._run_git."""
    bare = tmp_path / "bare-net.git"
    _git(tmp_path, "init", "--bare", "-b", "main", str(bare))
    repo = git_repo_factory(tmp_path / "repo-net")
    _git(repo, "remote", "add", "origin", str(bare))
    _git(repo, "push", "-u", "origin", "main")
    _create_branch(repo, "feat/net-push")

    cfg = _init_fc_repo(repo)
    with RuntimeStore(runtime_db_path(repo)) as store:
        engine, _, sandbox, _ = _make_engine(repo, store, cfg=cfg)

        sandbox_calls: list[list[str]] = []
        orig_sandbox_git = sandbox._run_git

        def _spy_sandbox_git(args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            sandbox_calls.append(list(args))
            return orig_sandbox_git(args, **kwargs)

        monkeypatch.setattr(sandbox, "_run_git", _spy_sandbox_git)
        monkeypatch.setenv("SSH_AUTH_SOCK", "/tmp/test-ssh-agent.sock")
        monkeypatch.delenv("GIT_CONFIG_GLOBAL", raising=False)
        monkeypatch.delenv("GIT_CONFIG_NOSYSTEM", raising=False)

        remote_envs: list[dict[str, str]] = []
        orig_subproc_run = subprocess.run

        def _spy_subproc_run(cmd: Any, *args: Any, **kwargs: Any) -> Any:
            if isinstance(cmd, list) and any(tok in cmd for tok in ("fetch", "push")):
                remote_envs.append(dict(kwargs.get("env") or {}))
            return orig_subproc_run(cmd, *args, **kwargs)

        monkeypatch.setattr("forgecruise.engine._git_ops.subprocess.run", _spy_subproc_run)

        engine.runtime.fetch_target_origin()
        engine.runtime.push_target_branch_to_origin(repo, "feat/net-push", force=False)

        assert not any(c and c[0] in {"fetch", "push"} for c in sandbox_calls)
        assert len(remote_envs) == 2
        for env in remote_envs:
            assert env.get("SSH_AUTH_SOCK") == "/tmp/test-ssh-agent.sock"
            assert env.get("GIT_CONFIG_GLOBAL") != "/dev/null"
            assert env.get("GIT_CONFIG_NOSYSTEM") != "1"


def test_stale_cached_plan_never_bypasses_needs_human_or_overrides_worker_role(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    """Findings 2 & 8: stale WorkPlanner cache must not claim over NEEDS_HUMAN or override role."""
    _create_branch(temp_repo, "feat/cache-guard")
    cfg = _init_fc_repo(temp_repo)
    engine, spec_store, _, host = _make_engine(temp_repo, runtime_store, cfg=cfg)
    spec = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="cache-guard",
        title="Guard cached plan freshness",
        target_branch="feat/cache-guard",
        allowed_paths=["app/"],
    )
    spec_store.mark_ready(spec.id)

    # 1. Select under DISPATCH -> caches stage=DISPATCH; resolve under CONVERGE must return CONVERGE
    sel, _ = engine.select_dispatchable_specs(max_slots=1, worker_role=WorkerRole.DISPATCH)
    assert [s.id for s in sel] == [spec.id]
    assert (
        engine._resolve_claim_stage(spec, effective_role=WorkerRole.CONVERGE) == RunStage.CONVERGE
    )

    # 2. Simulate paused PR + manual push -> planner caches allow_resumable_needs_human=True
    branch = f"fc/{spec.id}-{spec.slug}"
    _create_branch(temp_repo, branch, base="feat/cache-guard")
    sha1 = _commit_on_branch(temp_repo, branch, "app/a.py", "A = 1\n", "fix: commit 1")
    pr = host.ensure_pull_request(
        spec=spec,
        branch_name=branch,
        target_branch="feat/cache-guard",
        head_sha=sha1,
        body="test",
    )
    run1 = RunRecord(
        id=runtime_store.next_run_id(),
        spec_id=spec.id,
        phase=RunPhase.NEEDS_HUMAN,
        stage=RunStage.CONVERGE,
        branch_name=branch,
        target_branch="feat/cache-guard",
        head_sha=sha1,
        pr_number=pr.number,
        pr_url=pr.url,
        needs_human_gate=NeedsHumanGate.CIRCUIT_BREAKER_TRIPPED,
    )
    runtime_store.create_run(run1)
    sha2 = _commit_on_branch(temp_repo, branch, "app/a.py", "A = 2\n", "fix: manual push")
    host.ensure_pull_request(
        spec=spec,
        branch_name=branch,
        target_branch="feat/cache-guard",
        head_sha=sha2,
        body="test",
    )
    sel_resume, _ = engine.select_dispatchable_specs(max_slots=1, worker_role=WorkerRole.CONVERGE)
    assert [s.id for s in sel_resume] == [spec.id]

    # Now a newer run pauses in NEEDS_HUMAN on sha2 without invalidating cache externally
    run2 = RunRecord(
        id=runtime_store.next_run_id(),
        spec_id=spec.id,
        phase=RunPhase.NEEDS_HUMAN,
        stage=RunStage.CONVERGE,
        branch_name=branch,
        target_branch="feat/cache-guard",
        head_sha=sha2,
        pr_number=pr.number,
        pr_url=pr.url,
        needs_human_gate=NeedsHumanGate.CIRCUIT_BREAKER_TRIPPED,
    )
    runtime_store.create_run(run2)
    # Claiming without explicit plan must NOT trust stale cached allow_resumable_needs_human=True
    assert engine.claim_spec_run(spec, stage=RunStage.CONVERGE) is None


def test_verified_pr_resume_reachable_for_converge_role_and_respects_profile_mismatch(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    """Findings 3 & 4: CONVERGE resumes verified PRs and re-runs checks on profile mismatch."""
    _create_branch(temp_repo, "feat/resume-prof")
    cfg = _init_fc_repo(
        temp_repo,
        dispatch_verify_cmd="true",
        converge_verify_cmd="python3 -c 'import sys; sys.exit(0)'",
    )
    review_calls: list[str] = []

    class _TrackingReviewRunner(MockRunner):
        def __init__(self, tag: str) -> None:
            super().__init__()
            self.tag = tag

        def run_review(self, request: ReviewRequest) -> ReviewResult:
            review_calls.append(self.tag)
            return super().run_review(request)

    dispatch_rev = _TrackingReviewRunner("dispatch")
    converge_rev = _TrackingReviewRunner("converge")
    engine, spec_store, _, host = _make_engine(
        temp_repo, runtime_store, cfg=cfg, review_runner=dispatch_rev
    )
    engine.converge_review_runner = converge_rev
    engine.runtime.converge_review_runner = converge_rev

    spec = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="resume-prof",
        title="Resume PR under CONVERGE role",
        target_branch="feat/resume-prof",
        allowed_paths=["app/"],
    )
    spec_store.mark_ready(spec.id)
    branch = f"fc/{spec.id}-{spec.slug}"
    _create_branch(temp_repo, branch, base="feat/resume-prof")
    sha = _commit_on_branch(temp_repo, branch, "app/mod.py", "X = 1\n", "fix: mod")
    pr = host.ensure_pull_request(
        spec=spec, branch_name=branch, target_branch="feat/resume-prof", head_sha=sha, body="body"
    )
    aborted = RunRecord(
        id=runtime_store.next_run_id(),
        spec_id=spec.id,
        phase=RunPhase.ABORTED,
        stage=RunStage.DISPATCH,
        branch_name=branch,
        target_branch="feat/resume-prof",
        head_sha=sha,
        pr_number=pr.number,
        pr_url=pr.url,
        autofix_round=0,
    )
    runtime_store.create_run(aborted)
    now = utc_now_iso()
    for kind in (StepKind.REVIEW, StepKind.VERIFY):
        runtime_store.add_step(
            TimelineStep(
                id=f"s-{kind.value}",
                run_id=aborted.id,
                round_num=0,
                kind=kind,
                status=StepStatus.PASSED,
                summary="passed",
                started_at=now,
                finished_at=now,
            )
        )

    pending = engine.inspect_pending_work(worker_role=WorkerRole.CONVERGE)
    assert len(pending) == 1
    assert pending[0]["action"] == "converge"

    runs = engine.tick(spec_id=spec.id, worker_role=WorkerRole.CONVERGE)
    assert len(runs) == 1
    assert runs[0].phase == RunPhase.MERGED
    # Because DISPATCH and CONVERGE profiles differed, converge review runner MUST have executed
    assert "converge" in review_calls


def test_full_stage_separates_dispatch_and_converge_coding_runners_when_models_differ(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    """Finding 5: run_full_stage must not pass converge_model to dispatch runner."""
    _create_branch(temp_repo, "feat/full-models")
    cfg = _init_fc_repo(
        temp_repo,
        coding_model="dispatch-model",
        converge_model="converge-model",
        review_runner=RunnerKind.MOCK,
        converge_runner=RunnerKind.MOCK,
    )
    seen_dispatch_models: list[str | None] = []
    seen_converge_models: list[str | None] = []

    class _DispatchCodingRunner(MockRunner):
        def run_coding(self, request: CodingRequest, active_lessons: Any) -> CodingResult:
            seen_dispatch_models.append(request.model)
            return super().run_coding(request, active_lessons)

    class _ConvergeCodingRunner(MockRunner):
        def run_coding(self, request: CodingRequest, active_lessons: Any) -> CodingResult:
            seen_converge_models.append(request.model)
            return super().run_coding(request, active_lessons)

    rev_runner = MockRunner()
    engine, spec_store, _, _ = _make_engine(
        temp_repo,
        runtime_store,
        cfg=cfg,
        runner=_DispatchCodingRunner(),
        review_runner=rev_runner,
        converge_runner=_ConvergeCodingRunner(),
    )
    spec = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="full-models",
        title="Full stage coding runner alignment",
        target_branch="feat/full-models",
        allowed_paths=["app/"],
    )
    rev_runner.register_scenario(
        spec.id,
        MockScenario(
            findings_by_round={
                0: [MockFindingSpec(severity=FindingSeverity.MAJOR, title="Fix doc")]
            }
        ),
    )
    spec_store.mark_ready(spec.id)
    run = engine.execute_spec(spec)
    assert run.phase == RunPhase.MERGED
    assert seen_dispatch_models
    assert all(m == "dispatch-model" for m in seen_dispatch_models)
    assert all(m == "converge-model" for m in seen_converge_models)


def test_convergence_loop_persists_pr_number_and_url_when_initial_pr_matches_head(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    """Finding 6: converge_spec persists pr_number/pr_url even when initial_pr matches head_sha."""
    cfg = _init_fc_repo(temp_repo, protected_branches=["main"])
    engine, spec_store, _, host = _make_engine(temp_repo, runtime_store, cfg=cfg)
    spec = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="persist-pr-meta",
        title="Persist PR metadata on matched head_sha",
        target_branch="main",
        allowed_paths=["app/"],
    )
    spec_store.mark_ready(spec.id)
    branch = f"fc/{spec.id}-{spec.slug}"
    _create_branch(temp_repo, branch, base="main")
    sha = _commit_on_branch(temp_repo, branch, "app/p.py", "P = 1\n", "fix: p")
    pr = host.ensure_pull_request(
        spec=spec, branch_name=branch, target_branch="main", head_sha=sha, body="body"
    )

    # Call converge_spec without pre-populating pr= or handoff=
    paused = engine.converge_spec(spec)
    assert paused.phase == RunPhase.NEEDS_HUMAN
    assert paused.needs_human_gate == NeedsHumanGate.AWAITING_PR_APPROVAL
    assert paused.pr_number == pr.number
    assert paused.pr_url == pr.url

    # approve_pr must succeed cleanly (no ValueError about missing PR)
    merged = engine.approve_pr(spec.id, approver="reviewer")
    assert merged.phase == RunPhase.MERGED


def test_promotion_live_sha_drift_while_awaiting_approval_trips_circuit_breaker(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    """Finding 7: Promotion Spec live-SHA drift while AWAITING_PR_APPROVAL must not wedge."""
    _create_branch(temp_repo, "feat/promo-drift")
    _commit_on_branch(temp_repo, "feat/promo-drift", "app/p1.py", "P = 1\n", "feat: p1")
    cfg = _init_fc_repo(temp_repo, protected_branches=["main"])
    engine, spec_store, _, host = _make_engine(temp_repo, runtime_store, cfg=cfg)
    promo = spec_store.create_spec(
        kind=SpecKind.FEAT,
        slug="promo-drift",
        title="Promote feat/promo-drift",
        target_branch="main",
        promote_from="feat/promo-drift",
        allowed_paths=["app/"],
        spec_review=False,
    )
    spec_store.mark_ready(promo.id)

    paused = engine.execute_promotion(promo)
    assert paused.phase == RunPhase.NEEDS_HUMAN
    assert paused.needs_human_gate == NeedsHumanGate.AWAITING_PR_APPROVAL
    assert paused.pr_number is not None

    # Advance source branch inside active promotion worktree after review and approve PR on host
    assert paused.worktree_path is not None
    wt = Path(paused.worktree_path)
    (wt / "app" / "p2.py").write_text("P = 2\n", encoding="utf-8")
    _git(wt, "add", "app/p2.py")
    _git(wt, "commit", "-m", "feat: unreviewed")
    host.approve_pull_request(pr_number=paused.pr_number, approver="alice")

    # inspect_pending_work must NOT falsely report action="complete_merge"
    pending = engine.inspect_pending_work(spec_id=promo.id)
    assert not any(item["action"] == "complete_merge" for item in pending)

    # poll_approved_prs must transition to CIRCUIT_BREAKER_TRIPPED (not stay wedged)
    polled = engine.poll_approved_prs(spec_id=promo.id)
    assert len(polled) == 1
    assert polled[0].phase == RunPhase.NEEDS_HUMAN
    assert polled[0].needs_human_gate == NeedsHumanGate.CIRCUIT_BREAKER_TRIPPED


def test_select_unpromoted_members_excludes_prior_squash_heads_and_prefix_collisions(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    """Finding 9: fallback subject scan excludes prior_heads after squash & matches exact IDs."""
    _create_branch(temp_repo, "feat/long-lived")
    cfg = _init_fc_repo(temp_repo)
    engine, spec_store, _, _ = _make_engine(temp_repo, runtime_store, cfg=cfg)

    # Historical member FEAT-001 (merged without concrete local merge_sha, e.g. cross-host)
    s1 = spec_store.create_spec(
        kind=SpecKind.FEAT,
        slug="old-one",
        title="Old member",
        target_branch="feat/long-lived",
        allowed_paths=["secret_old/"],
        spec_review=False,
    )
    _commit_on_branch(
        temp_repo, "feat/long-lived", "secret_old/x.py", "X = 1\n", f"feat: old ({s1.id})"
    )
    prior_head = _git(temp_repo, "rev-parse", "feat/long-lived")
    spec_store.archive_spec(s1.id)

    # Simulate prior squash-promotion of feat/long-lived -> main (prior_head NOT ancestor of main)
    promo1 = spec_store.create_spec(
        kind=SpecKind.FEAT,
        slug="promo-one",
        title="First squash promotion",
        target_branch="main",
        promote_from="feat/long-lived",
        spec_review=False,
    )
    _commit_on_branch(temp_repo, "main", "secret_old/x.py", "X = 1\n", "squash: promo 1")
    runtime_store.create_run(
        RunRecord(
            id=runtime_store.next_run_id(),
            spec_id=promo1.id,
            phase=RunPhase.MERGED,
            stage=RunStage.CONVERGE,
            branch_name="feat/long-lived",
            target_branch="main",
            head_sha=prior_head,
            merge_sha=_git(temp_repo, "rev-parse", "main"),
        )
    )
    spec_store.archive_spec(promo1.id)

    # New member with ID prefix collision (e.g. FEAT-001 vs FEAT-0010)
    prefix_member = SpecContract(
        id=f"{s1.id}0",
        slug="new-ten",
        kind=SpecKind.FEAT,
        title="New member with overlapping prefix",
        status=SpecStatus.MERGED,
        target_branch="feat/long-lived",
        allowed_paths=["app/"],
        archived=True,
    )
    _commit_on_branch(
        temp_repo,
        "feat/long-lived",
        "app/new.py",
        "N = 1\n",
        f"feat: new ({prefix_member.id})",
    )
    promo2 = spec_store.create_spec(
        kind=SpecKind.FEAT,
        slug="promo-two",
        title="Second promotion",
        target_branch="main",
        promote_from="feat/long-lived",
        spec_review=False,
    )
    all_specs = [*spec_store.list_specs(include_archived=True), prefix_member]
    selected = engine.promotion.select_unpromoted_members(promo2, all_specs)
    assert [m.id for m in selected] == [prefix_member.id]


def test_execute_promotion_syncs_local_target_branch_in_local_git_state_mode(
    tmp_path: Path, git_repo_factory: Any
) -> None:
    """Finding 10: execute_promotion syncs local target_branch in LocalGit + git_state mode."""
    bare = tmp_path / "bare-promo-sync.git"
    _git(tmp_path, "init", "--bare", "-b", "main", str(bare))
    repo = git_repo_factory(tmp_path / "repo-promo-sync")
    _git(repo, "remote", "add", "origin", str(bare))
    _git(repo, "push", "-u", "origin", "main")
    _create_branch(repo, "feat/promo-sync")
    _commit_on_branch(repo, "feat/promo-sync", "app/promo.py", "P = 1\n", "feat: promo change")
    _git(repo, "push", "-u", "origin", "feat/promo-sync")

    # Simulate another host advancing origin/main from M0 -> M1 while local refs/heads/main stays M0
    other = tmp_path / "other-host"
    _git(tmp_path, "clone", str(bare), str(other))
    _git(other, "config", "user.name", "Other Host")
    _git(other, "config", "user.email", "other@example.com")
    (other / "app").mkdir(exist_ok=True)
    (other / "app" / "remote_main.py").write_text("R = 1\n", encoding="utf-8")
    _git(other, "add", "app/remote_main.py")
    _git(other, "commit", "-m", "feat: remote main advance M1")
    _git(other, "push", "origin", "main")
    m1_sha = _git(other, "rev-parse", "HEAD")
    assert _git(repo, "rev-parse", "refs/heads/main") != m1_sha

    cfg = _init_fc_repo(repo, handoff_mode=HandoffMode.GIT_STATE, protected_branches=[])
    channel = GitStateChannel(repo, single_repo=True)
    with RuntimeStore(runtime_db_path(repo)) as store:
        engine, spec_store, _, _ = _make_engine(repo, store, cfg=cfg, handoff_channel=channel)
        promo = spec_store.create_spec(
            kind=SpecKind.FEAT,
            slug="promo-sync",
            title="Promote with remote target advance",
            target_branch="main",
            promote_from="feat/promo-sync",
            allowed_paths=["app/"],
            spec_review=False,
        )
        spec_store.mark_ready(promo.id)
        run = engine.execute_promotion(promo)
        assert run.phase == RunPhase.MERGED, run.status_reason
        # Both local main and origin/main must include M1 and the promoted commit
        local_main = _git(repo, "rev-parse", "refs/heads/main")
        origin_main = _git(bare, "rev-parse", "refs/heads/main")
        assert local_main == origin_main
        assert (
            subprocess.run(
                ["/usr/bin/git", "merge-base", "--is-ancestor", m1_sha, origin_main],
                cwd=bare,
                check=False,
            ).returncode
            == 0
        )


def test_build_host_wires_repo_locks_for_gitlab_and_bitbucket_delegates(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    """Finding 11: build_host passes repo_locks to GitLabAdapter and BitbucketAdapter delegate."""
    from forgecruise.hosts.bitbucket import BitbucketAdapter
    from forgecruise.hosts.gitlab import GitLabAdapter

    locks = GitRepoLocks()

    cfg_gl = load_config(temp_repo).model_copy(
        update={"host": HostKind.GITLAB, "repo_url": "https://gitlab.example.com/org/repo.git"}
    )
    save_config(temp_repo, cfg_gl)
    ctx_gl = resolve_workspace(temp_repo, explicit_path=True)
    gl_host = build_host(ctx_gl, runtime_store, repo_locks=locks)
    assert isinstance(gl_host, GitLabAdapter)
    assert gl_host.repo_locks is locks

    cfg_bb = load_config(temp_repo).model_copy(
        update={"host": HostKind.BITBUCKET, "repo_url": "https://bitbucket.org/org/repo.git"}
    )
    save_config(temp_repo, cfg_bb)
    ctx_bb = resolve_workspace(temp_repo, explicit_path=True)
    bb_host = build_host(ctx_bb, runtime_store, repo_locks=locks)
    assert isinstance(bb_host, BitbucketAdapter)
    assert bb_host.repo_locks is locks
    assert bb_host.delegate.repo_locks is locks


def test_dispatch_conflict_stays_paused_without_auto_resolve_even_when_enabled(
    tmp_path: Path, git_repo_factory: Any
) -> None:
    """`dispatch`-only mode never invokes conflict resolution or publishes READY_FOR_CONVERGE."""
    bare = tmp_path / "bare-disp-conf.git"
    _git(tmp_path, "init", "--bare", "-b", "main", str(bare))
    repo = git_repo_factory(tmp_path / "repo-disp-conf")
    _git(repo, "remote", "add", "origin", str(bare))
    _git(repo, "push", "-u", "origin", "main")
    cfg = _init_fc_repo(
        repo,
        handoff_mode=HandoffMode.GIT_STATE,
        worker_role=WorkerRole.DISPATCH,
        auto_resolve_conflicts=True,
        max_conflict_resolve_rounds=2,
    )
    channel = GitStateChannel(repo, single_repo=True)
    runner = MockRunner(
        {"FIX-001": MockScenario(initial_files={"app/shared.py": "VAL = 'ours'\n"})}
    )

    with RuntimeStore(runtime_db_path(repo)) as store:

        class _ConflictHost(LocalGitAdapter):
            def ensure_pull_request(self, **kwargs: Any) -> PullRequestInfo:
                pr = super().ensure_pull_request(**kwargs)
                return pr.model_copy(update={"mergeable": False})

        host = _ConflictHost(repo, store)
        engine, spec_store, _, _ = _make_engine(
            repo, store, cfg=cfg, runner=runner, host=host, handoff_channel=channel
        )
        spec = spec_store.create_spec(
            kind=SpecKind.FIX,
            slug="dispatch-no-autoresolve",
            title="Dispatch pauses on conflict without auto-resolve",
            target_branch="main",
            allowed_paths=["app/shared.py"],
        )
        spec_store.mark_ready(spec.id)

        runs = engine.tick(spec_id=spec.id, worker_role=WorkerRole.DISPATCH)
        assert len(runs) == 1
        assert runs[0].phase == RunPhase.NEEDS_HUMAN
        assert runs[0].needs_human_gate == NeedsHumanGate.CIRCUIT_BREAKER_TRIPPED
        # Only round 0 initial coding ran; zero conflict-resolution runner calls
        assert len(runner.coding_calls) == 1
        env = channel.get_envelope(None, spec.id, pull_first=False)
        assert env is not None and env.state == HandoffState.NEEDS_HUMAN


def test_stale_head_pr_waits_boundedly_without_misusing_old_mergeable(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    """Lagging host `pr.head_sha != run.head_sha` waits boundedly and merges once caught up."""
    _create_branch(temp_repo, "feat/stale-head")
    cfg = load_config(temp_repo).model_copy(
        update={"auto_resolve_conflicts": True, "default_verify_cmd": "pytest -q"}
    )
    poll_count = 0
    lagging = True

    class _StaleHeadHost(LocalGitAdapter):
        def ensure_pull_request(self, **kwargs: Any) -> PullRequestInfo:
            pr = super().ensure_pull_request(**kwargs)
            if lagging:
                # Simulate host API lagging behind newly pushed head_sha with stale mergeable=False
                return pr.model_copy(
                    update={
                        "head_sha": "1" * 40,
                        "mergeable": False,
                        "approved": True,
                        "checks_status": CheckStatus.FAILED,
                    }
                )
            return pr

        def get_pull_request(
            self, *, branch_name: str, pr_number: int | None = None
        ) -> PullRequestInfo | None:
            nonlocal poll_count
            poll_count += 1
            pr = super().get_pull_request(branch_name=branch_name, pr_number=pr_number)
            if pr is None:
                return None
            if lagging:
                return pr.model_copy(
                    update={
                        "head_sha": "1" * 40,
                        "mergeable": False,
                        "approved": True,
                        "checks_status": CheckStatus.FAILED,
                    }
                )
            return pr

    runner = MockRunner({"FIX-001": MockScenario(initial_files={"app/stale.py": "STALE = True\n"})})
    host = _StaleHeadHost(temp_repo, runtime_store)
    engine, spec_store, _, _ = _make_engine(
        temp_repo, runtime_store, cfg=cfg, runner=runner, host=host
    )
    spec = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="stale-head-wait",
        title="Wait boundedly on lagging PR head_sha",
        target_branch="feat/stale-head",
        allowed_paths=["app/stale.py"],
    )
    spec_store.mark_ready(spec.id)

    runs = engine.tick(spec_id=spec.id)
    assert len(runs) == 1
    run = runs[0]
    # Must wait at Gate #4 for head_sha to catch up — NEVER trip Gate #3 conflict or invoke LLM!
    assert run.phase == RunPhase.NEEDS_HUMAN
    assert run.needs_human_gate == NeedsHumanGate.AWAITING_PR_APPROVAL
    assert "head_sha" in run.status_reason.lower()
    assert run.pr_approved is False
    assert len(runner.coding_calls) == 1
    assert poll_count >= 1
    # Verify step stayed PASSED and verified_runs recorded the new head_sha (not the stale SHA)
    detail = runtime_store.get_run_detail(run.id)
    assert detail is not None
    verify_steps = [s for s in detail.steps if s.kind == StepKind.VERIFY]
    assert len(verify_steps) == 1 and verify_steps[0].status == StepStatus.PASSED
    assert runtime_store.verification_matches(
        run.id, engine.runtime.verification_fingerprint(spec, run.head_sha, "converge")
    )
    assert not runtime_store.verification_matches(
        run.id, engine.runtime.verification_fingerprint(spec, "1" * 40, "converge")
    )

    # Once the host PR catches up to run.head_sha with green checks, next tick merges cleanly!
    lagging = False
    follow_up = engine.tick(spec_id=spec.id)
    assert len(follow_up) == 1
    assert follow_up[0].phase == RunPhase.MERGED


def test_planner_awaiting_pr_conflict_probe_fetches_only_when_writable(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    """`plan_awaiting_or_paused_phase1` fetches origin on writable store, not read-only queries."""
    from unittest.mock import patch

    from forgecruise.models import PullRequestState
    from forgecruise.workspace import MergeTreeProbeResult

    _create_branch(temp_repo, "feat/remote-stale")
    cfg = load_config(temp_repo).model_copy(
        update={"auto_resolve_conflicts": True, "max_conflict_resolve_rounds": 2}
    )
    engine, spec_store, _, _ = _make_engine(temp_repo, runtime_store, cfg=cfg)
    spec = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="remote-stale-probe",
        title="Fetch origin when planning conflict on awaiting PR",
        target_branch="feat/remote-stale",
        allowed_paths=["app/service.py"],
    )
    spec_store.mark_ready(spec.id)

    head_sha = subprocess.check_output(
        ["/usr/bin/git", "rev-parse", "HEAD"], cwd=temp_repo, text=True
    ).strip()
    branch = f"fc/{spec.id}-{spec.slug}"
    pr = PullRequestInfo(
        number=42,
        url="https://example.invalid/pr/42",
        branch_name=branch,
        target_branch="feat/remote-stale",
        head_sha=head_sha,
        state=PullRequestState.OPEN,
        approved=False,
        checks_status=CheckStatus.PASSED,
        mergeable=False,
    )
    run = runtime_store.create_run(
        RunRecord(
            id=runtime_store.next_run_id(),
            spec_id=spec.id,
            phase=RunPhase.NEEDS_HUMAN,
            needs_human_gate=NeedsHumanGate.AWAITING_PR_APPROVAL,
            branch_name=branch,
            target_branch="feat/remote-stale",
            pr_number=pr.number,
            head_sha=head_sha,
            base_sha=head_sha,
        )
    )

    fetch_flags: list[bool] = []

    def _fake_probe(
        _rt: Any, *, target_branch: str, head_sha: str, fetch: bool = False
    ) -> MergeTreeProbeResult:
        fetch_flags.append(fetch)
        return MergeTreeProbeResult(
            status="conflict",
            target_sha="a" * 40,
            head_sha=head_sha,
            conflict_files=("app/service.py",),
        )

    with (
        patch.object(engine.runtime.host, "get_pull_request", return_value=pr),
        patch.object(engine.runtime, "resolve_live_pr_head_sha", return_value=head_sha),
        patch("forgecruise.engine._planner_rules.probe_pinned_conflict", side_effect=_fake_probe),
    ):
        # Writable runtime store -> fetch=True
        plans, _deferred = engine.planner.select_dispatchable_plans(max_slots=1, spec_id=spec.id)
        assert len(plans) == 1
        assert plans[0].action == "converge"
        assert fetch_flags == [True]

        # Read-only runtime store -> fetch=False (side-effect-free inspection)
        fetch_flags.clear()
        orig_ro = runtime_store.read_only
        runtime_store.read_only = True
        try:
            ro_items = engine.inspect_pending_work(spec_id=spec.id)
        finally:
            runtime_store.read_only = orig_ro
        assert len(ro_items) == 1
        assert ro_items[0]["action"] == "converge"
        assert fetch_flags == [False]
    assert run.id is not None


def test_planner_non_local_host_lagging_pr_head_and_unpushed_conflict_commit(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    """Non-LocalGit host ancestor `pr.head_sha` never triggers spurious advance or manual push."""
    from forgecruise.models import PullRequestState
    from forgecruise.ports import GitHostAdapter

    def _git(*args: str) -> str:
        return subprocess.run(
            ["/usr/bin/git", "-c", "core.hooksPath=/dev/null", *args],
            cwd=temp_repo,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    _create_branch(temp_repo, "feat/nonlocal-lag")
    _git("checkout", "feat/nonlocal-lag")
    (temp_repo / "app" / "nl.py").write_text("NL = 0\n", encoding="utf-8")
    _git("add", "app/nl.py")
    _git("commit", "-m", "seed nl")
    branch = "fc/FIX-001-nonlocal-lag"
    _git("checkout", "-b", branch)
    (temp_repo / "app" / "nl.py").write_text("NL = 1\n", encoding="utf-8")
    _git("add", "app/nl.py")
    _git("commit", "-m", "h_old")
    h_old = _git("rev-parse", "HEAD")

    # Simulate external human commit branching from h_old (NOT an ancestor of h_new)
    _git("checkout", "--detach", h_old)
    (temp_repo / "app" / "nl.py").write_text("NL = 77\n", encoding="utf-8")
    _git("add", "app/nl.py")
    _git("commit", "-m", "human push")
    h_human = _git("rev-parse", "HEAD")

    # Simulate target advance + local 2-parent merge commit h_new (parent1 = h_old)
    _git("checkout", "feat/nonlocal-lag")
    (temp_repo / "app" / "other_t.py").write_text("T = 1\n", encoding="utf-8")
    _git("add", "app/other_t.py")
    _git("commit", "-m", "target advance")
    t_sha = _git("rev-parse", "HEAD")
    _git("checkout", branch)
    _git("merge", "--no-ff", "-m", "merge target", t_sha)
    h_new = _git("rev-parse", "HEAD")
    _git("checkout", "main")

    current_pr: list[PullRequestInfo] = []

    class _RemoteHostStub(GitHostAdapter):
        """Non-LocalGitAdapter host so `resolve_live_pr_head_sha` returns `pr.head_sha`."""

        def ensure_pull_request(self, **_kw: Any) -> PullRequestInfo:
            return current_pr[0]

        def get_pull_request(
            self, *, branch_name: str, pr_number: int | None = None
        ) -> PullRequestInfo | None:
            return current_pr[0] if current_pr else None

        def post_comment(self, *, pr_number: int, body: str) -> None:
            return None

        def merge_pull_request(self, *, pr_number: int, strategy: Any) -> str:
            return h_new

        def approve_pull_request(self, *, pr_number: int) -> PullRequestInfo:
            return current_pr[0]

        def get_failed_checks_log(
            self, *, pr_number: int, head_sha: str, max_bytes: int = 12288
        ) -> str:
            return ""

    cfg = load_config(temp_repo).model_copy(
        update={"auto_resolve_conflicts": True, "max_conflict_resolve_rounds": 2}
    )
    engine, spec_store, _, _ = _make_engine(
        temp_repo, runtime_store, cfg=cfg, host=_RemoteHostStub()
    )
    spec = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="nonlocal-lag",
        title="Non-LocalGit lagging PR head_sha and unpushed conflict commit",
        target_branch="feat/nonlocal-lag",
        allowed_paths=["app/nl.py"],
    )
    spec_store.mark_ready(spec.id)

    def _make_pr(head_sha: str) -> PullRequestInfo:
        return PullRequestInfo(
            number=77,
            url="https://github.example/pr/77",
            branch_name=branch,
            target_branch="feat/nonlocal-lag",
            head_sha=head_sha,
            state=PullRequestState.OPEN,
            approved=False,
            checks_status=CheckStatus.PASSED,
            mergeable=True,
        )

    # 1. Phase 1a (AWAITING_PR_APPROVAL): remote PR API lags at ancestor `h_old` while
    #    `latest.head_sha == h_new` -> MUST wait cleanly (zero spurious converge plans).
    run1 = runtime_store.create_run(
        RunRecord(
            id=runtime_store.next_run_id(),
            spec_id=spec.id,
            phase=RunPhase.NEEDS_HUMAN,
            needs_human_gate=NeedsHumanGate.AWAITING_PR_APPROVAL,
            branch_name=branch,
            target_branch="feat/nonlocal-lag",
            pr_number=77,
            head_sha=h_new,
            base_sha=t_sha,
        )
    )
    current_pr[:] = [_make_pr(h_old)]
    plans_lag, _ = engine.planner.select_dispatchable_plans(max_slots=1, spec_id=spec.id)
    assert plans_lag == []

    # Real external human push (`h_human`, NOT an ancestor of `h_new`) DOES trigger converge.
    current_pr[:] = [_make_pr(h_human)]
    plans_ext, _ = engine.planner.select_dispatchable_plans(max_slots=1, spec_id=spec.id)
    assert len(plans_ext) == 1
    assert plans_ext[0].action == "converge"
    assert plans_ext[0].head_sha == h_human

    # 2. Phase 1b (NEEDS_HUMAN: PATH_BOUNDARY_VIOLATION and CIRCUIT_BREAKER_TRIPPED) with
    #    unpushed local post-conflict `latest.head_sha == h_new` while remote PR stays at `h_old`:
    #    MUST NOT classify ancestor `h_old` as a manual push or bypass NEEDS_HUMAN!
    for gate in (NeedsHumanGate.PATH_BOUNDARY_VIOLATION, NeedsHumanGate.CIRCUIT_BREAKER_TRIPPED):
        runtime_store.update_run(
            run1.model_copy(update={"phase": RunPhase.NEEDS_HUMAN, "needs_human_gate": gate})
        )
        current_pr[:] = [_make_pr(h_old)]
        plans_paused, _ = engine.planner.select_dispatchable_plans(max_slots=1, spec_id=spec.id)
        assert plans_paused == [], f"Ancestor PR head bypassed {gate.value}"

        # Real external human push (`h_human`) DOES trigger manual-push converge.
        current_pr[:] = [_make_pr(h_human)]
        plans_manual, _ = engine.planner.select_dispatchable_plans(max_slots=1, spec_id=spec.id)
        assert len(plans_manual) == 1
        assert plans_manual[0].action == "converge"
        assert "manual push" in plans_manual[0].reason.lower()


def test_planner_local_git_lagging_pr_head_still_schedules_new_human_commit(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    """Lagging LocalGitAdapter `pr.head_sha` (ancestor of `latest.head_sha`) does not block `H3`."""
    from forgecruise.models import PullRequestState

    def _git(*args: str) -> str:
        return subprocess.run(
            ["/usr/bin/git", "-c", "core.hooksPath=/dev/null", *args],
            cwd=temp_repo,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    _create_branch(temp_repo, "feat/local-lag")
    _git("checkout", "feat/local-lag")
    (temp_repo / "app" / "ll.py").write_text("LL = 0\n", encoding="utf-8")
    _git("add", "app/ll.py")
    _git("commit", "-m", "seed ll")
    base_sha = _git("rev-parse", "HEAD")

    branch = "fc/FIX-001-local-lag"
    _git("checkout", "-b", branch)
    (temp_repo / "app" / "ll.py").write_text("LL = 1\n", encoding="utf-8")
    _git("add", "app/ll.py")
    _git("commit", "-m", "h1")
    h1 = _git("rev-parse", "HEAD")

    (temp_repo / "app" / "ll.py").write_text("LL = 2\n", encoding="utf-8")
    _git("add", "app/ll.py")
    _git("commit", "-m", "h2")
    h2 = _git("rev-parse", "HEAD")
    _git("checkout", "main")

    cfg = load_config(temp_repo).model_copy(
        update={"auto_resolve_conflicts": True, "max_conflict_resolve_rounds": 2}
    )
    engine, spec_store, _, host = _make_engine(temp_repo, runtime_store, cfg=cfg)
    spec = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="local-lag",
        title="LocalGitAdapter lagging pr.head_sha does not suppress new human push",
        target_branch="feat/local-lag",
        allowed_paths=["app/ll.py"],
    )
    spec_store.mark_ready(spec.id)

    # Create local PR pinned at ancestor `h1`, while `latest.head_sha` and branch tip are at `h2`.
    pr = host.ensure_pull_request(
        spec=spec,
        branch_name=branch,
        target_branch="feat/local-lag",
        body="initial PR at h1",
        head_sha=h1,
    )
    assert pr.head_sha == h1
    assert pr.state == PullRequestState.OPEN

    runtime_store.create_run(
        RunRecord(
            id=runtime_store.next_run_id(),
            spec_id=spec.id,
            phase=RunPhase.NEEDS_HUMAN,
            needs_human_gate=NeedsHumanGate.AWAITING_PR_APPROVAL,
            branch_name=branch,
            target_branch="feat/local-lag",
            pr_number=pr.number,
            head_sha=h2,
            base_sha=base_sha,
        )
    )

    # 1. While branch ref (`live_sha == h2`) matches `latest.head_sha` and `pr.head_sha == h1` lags,
    #    planner MUST wait cleanly rather than merging stale PR metadata.
    plans_waiting, _ = engine.planner.select_dispatchable_plans(max_slots=1, spec_id=spec.id)
    assert plans_waiting == []

    # 2. Human pushes `h3` onto the branch (`live_sha == h3`) while `local_prs.head_sha`
    #    still remains `h1` -> planner MUST schedule `converge` for `h3`.
    _git("checkout", branch)
    (temp_repo / "app" / "ll.py").write_text("LL = 3\n", encoding="utf-8")
    _git("add", "app/ll.py")
    _git("commit", "-m", "h3 human push")
    h3 = _git("rev-parse", "HEAD")
    _git("checkout", "main")

    refreshed = host.get_pull_request(branch_name=branch, pr_number=pr.number)
    assert refreshed is not None and refreshed.head_sha == h1
    assert engine.runtime.resolve_live_pr_head_sha(branch, refreshed) == h3

    plans_human, _ = engine.planner.select_dispatchable_plans(max_slots=1, spec_id=spec.id)
    assert len(plans_human) == 1
    assert plans_human[0].action == "converge"
    assert plans_human[0].head_sha == h3
