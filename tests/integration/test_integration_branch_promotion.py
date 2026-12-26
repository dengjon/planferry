"""End-to-end integration tests for integration branch provisioning and Promotion Specs."""

from __future__ import annotations

import subprocess
from pathlib import Path

from forgecruise.config import HandoffMode, ProjectConfig, load_config, specs_root_path
from forgecruise.engine import WorkflowEngine
from forgecruise.handoff import GitStateChannel
from forgecruise.hosts.local import LocalGitAdapter
from forgecruise.models import (
    BaseSyncStrategy,
    CheckStatus,
    FindingSeverity,
    HandoffStage,
    HandoffState,
    Lesson,
    LessonStatus,
    MergeStrategy,
    NeedsHumanGate,
    PullRequestInfo,
    RunPhase,
    RunRecord,
    SpecContract,
    SpecKind,
    SpecStatus,
    StepKind,
)
from forgecruise.runners.mock import MockFindingSpec, MockRunner, MockScenario
from forgecruise.specs import FilesystemSpecStore
from forgecruise.store import RuntimeStore
from forgecruise.workspace import GitWorktreeSandbox


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["/usr/bin/git", "-c", "core.hooksPath=/dev/null", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


def _commit_on_branch(repo: Path, branch: str, files: dict[str, str], message: str) -> str:
    """Create a commit directly on `branch` (restoring previous checkout afterward)."""
    prev = _git(repo, "rev-parse", "--abbrev-ref", "HEAD")
    _git(repo, "checkout", branch)
    try:
        for rel, content in files.items():
            dest = repo / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content, encoding="utf-8")
        _git(repo, "add", *files.keys())
        _git(repo, "commit", "-m", message)
        return _git(repo, "rev-parse", "HEAD")
    finally:
        _git(repo, "checkout", prev)


def _build_engine(
    repo: Path,
    store: RuntimeStore,
    *,
    config: ProjectConfig | None = None,
    runner: MockRunner | None = None,
    host: LocalGitAdapter | None = None,
    lessons: list[Lesson] | None = None,
) -> tuple[WorkflowEngine, FilesystemSpecStore, MockRunner, GitWorktreeSandbox]:
    cfg = config or load_config(repo)
    spec_store = FilesystemSpecStore(specs_root_path(repo, cfg), repo_root=repo)
    sandbox = GitWorktreeSandbox(repo, protected_paths=cfg.protected_paths)
    resolved_host = host or LocalGitAdapter(repo, store)
    resolved_runner = runner or MockRunner()
    lesson_list = list(lessons or [])
    engine = WorkflowEngine(
        repo_root=repo,
        config=cfg,
        spec_store=spec_store,
        store=store,
        sandbox=sandbox,
        runner=resolved_runner,
        host=resolved_host,
        lesson_provider=lambda _spec: list(lesson_list),
    )
    return engine, spec_store, resolved_runner, sandbox


def test_full_integration_branch_and_promotion_lifecycle_with_autofix_and_merge_commit(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    """End-to-end integration branch -> Drain Guard -> holistic review -> autofix -> merge."""
    active_lesson = Lesson(
        id="LES-001",
        title="Keep billing math pure",
        status=LessonStatus.ACTIVE,
        cue="Editing app/billing_*.py",
        guidance="Return integer cents.",
    )
    runner = MockRunner(
        {
            "FIX-001": MockScenario(
                initial_files={"app/billing_a.py": "def price_a() -> int:\n    return 10\n"}
            ),
            "FIX-002": MockScenario(
                initial_files={
                    "app/billing_b.py": (
                        "from app.billing_a import price_a\n\n"
                        "def total() -> int:\n    return price_a() + 5\n"
                    )
                }
            ),
            "PROMOTE-001": MockScenario(
                findings_by_round={
                    0: [
                        MockFindingSpec(
                            severity=FindingSeverity.MAJOR,
                            title="Add explicit docstring on billing total",
                            file_path="app/billing_b.py",
                            line=3,
                        )
                    ],
                    1: [],
                },
                autofix_files_by_round={
                    1: {
                        "app/billing_b.py": (
                            "from app.billing_a import price_a\n\n"
                            'def total() -> int:\n    """Return total cents."""\n'
                            "    return price_a() + 5\n"
                        )
                    }
                },
            ),
        }
    )
    cfg = load_config(temp_repo).model_copy(update={"max_concurrent_runs": 1})
    engine, spec_store, runner, sandbox = _build_engine(
        temp_repo, runtime_store, config=cfg, runner=runner, lessons=[active_lesson]
    )

    # Create sub-Specs and Promotion Spec upfront BEFORE `feat/billing` branch exists
    sub1 = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="billing-a",
        title="Add billing component A",
        target_branch="feat/billing",
        allowed_paths=["app/billing_a.py"],
        owner="alice",
    )
    sub2 = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="billing-b",
        title="Add billing component B",
        target_branch="feat/billing",
        depends_on=[sub1.id],
        allowed_paths=["app/billing_b.py"],
        owner="bob",
    )
    promo = spec_store.create_spec(
        kind=SpecKind.FEAT,
        slug="promote-billing",
        title="Promote billing to main",
        target_branch="main",
        promote_from="feat/billing",
    )
    assert promo.id == "PROMOTE-001"
    assert promo.spec_review is False

    spec_store.mark_ready(sub1.id)
    spec_store.mark_ready(sub2.id)
    spec_store.mark_ready(promo.id)

    # Branch does not exist yet; Branch Drain Guard holds PROMOTE-001 back
    assert not sandbox.branch_exists("feat/billing")
    assert engine.tick(spec_id=promo.id) == []

    # Tick 1: sub1 auto-provisions `feat/billing` from active Promotion Spec's target_branch `main`
    runs_1 = engine.tick()
    assert [r.spec_id for r in runs_1] == [sub1.id]
    assert runs_1[0].phase == RunPhase.MERGED
    assert sandbox.branch_exists("feat/billing")

    # Branch Drain Guard STILL holds PROMOTE-001 back because sub2 is not merged yet
    assert engine.tick(spec_id=promo.id) == []

    # Tick 2: sub2 merges into `feat/billing`
    runs_2 = engine.tick()
    assert [r.spec_id for r in runs_2] == [sub2.id]
    assert runs_2[0].phase == RunPhase.MERGED

    # Tick 3: All sub-Specs drained -> PROMOTE-001 runs holistic review + autofix -> Gate #4
    runs_3 = engine.tick()
    assert [r.spec_id for r in runs_3] == [promo.id]
    promo_run = runs_3[0]
    assert promo_run.phase == RunPhase.NEEDS_HUMAN
    assert promo_run.needs_human_gate == NeedsHumanGate.AWAITING_PR_APPROVAL
    assert promo_run.branch_name == "feat/billing"
    assert promo_run.autofix_round == 1
    assert promo_run.pr_number is not None

    # Verify holistic review had ZERO lessons injected while promotion autofix received LES-001
    promo_detail = runtime_store.get_run_detail(promo_run.id)
    assert promo_detail is not None
    review_steps = [s for s in promo_detail.steps if s.kind == StepKind.REVIEW]
    autofix_steps = [s for s in promo_detail.steps if s.kind == StepKind.AUTOFIX]
    assert len(review_steps) == 2
    assert all(step.lessons_injected == [] for step in review_steps)
    assert len(autofix_steps) == 1
    assert autofix_steps[0].lessons_injected == ["LES-001"]

    # Verify Promotion PR body includes structured 8-section report + Included Specs table
    from forgecruise.pr_report import validate_pr_body

    assert isinstance(engine.host, LocalGitAdapter)
    pr_body = engine.host.pr_store.get_local_pr_body(pr_number=promo_run.pr_number)
    assert pr_body is not None
    assert validate_pr_body(pr_body).ok is True, validate_pr_body(pr_body).errors
    assert "## Summary (ELI5)" in pr_body
    assert "## What Changed" in pr_body
    assert "### Included Specs (2)" in pr_body
    assert "FIX-001" in pr_body and "alice" in pr_body
    assert "FIX-002" in pr_body and "bob" in pr_body
    assert "**Holistic Promotion Review:** Passed" in pr_body
    assert "**Local verification:** Passed" in pr_body
    assert "`trial_merge`" in pr_body
    assert "0 Lessons injected" in pr_body
    assert "git revert -m 1 <merge_sha>" in pr_body
    assert "<!--" not in pr_body

    # Approve Promotion PR -> default `merge` strategy produces a 2-parent merge commit on `main`
    merged_promo = engine.approve_pr(promo.id, approver="lead")
    assert merged_promo.phase == RunPhase.MERGED
    assert merged_promo.merge_sha is not None
    assert spec_store.get_spec(promo.id).archived is True
    assert spec_store.get_spec(promo.id).status == SpecStatus.MERGED

    # Verify 2-parent merge commit preserving individual sub-Spec commits in `main` history
    parents = _git(temp_repo, "rev-list", "--parents", "-n", "1", merged_promo.merge_sha).split()
    assert len(parents) == 3  # commit + 2 parents
    main_log = _git(temp_repo, "log", "--format=%s", "main")
    assert "FIX-001" in main_log
    assert "FIX-002" in main_log
    assert (temp_repo / "app" / "billing_a.py").is_file()
    assert (temp_repo / "app" / "billing_b.py").is_file()


def test_promotion_aggregate_path_audit_blocks_out_of_band_edits_before_pr(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    engine, spec_store, _runner, _sandbox = _build_engine(temp_repo, runtime_store)

    sub = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="scoped-sub",
        target_branch="feat/audited",
        base_branch="main",
        allowed_paths=["app/scoped.py"],
    )
    spec_store.mark_ready(sub.id)
    assert engine.tick()[0].phase == RunPhase.MERGED

    # Out-of-band edit outside allowed_paths committed directly to `feat/audited`
    _commit_on_branch(
        temp_repo,
        "feat/audited",
        {"scripts/unauthorized.sh": "#!/bin/sh\necho oops\n"},
        "chore: sneaky out-of-band edit",
    )

    promo = spec_store.create_spec(
        kind=SpecKind.FEAT,
        slug="promote-audited",
        target_branch="main",
        promote_from="feat/audited",
    )
    spec_store.mark_ready(promo.id)

    runs = engine.tick()
    assert len(runs) == 1
    assert runs[0].phase == RunPhase.NEEDS_HUMAN
    assert runs[0].needs_human_gate == NeedsHumanGate.PATH_BOUNDARY_VIOLATION
    assert runs[0].pr_number is None  # Blocked BEFORE opening PR
    assert "scripts/unauthorized.sh" in runs[0].status_reason


def test_promotion_trial_merge_catches_main_drift_and_restores_worktree_cleanly(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    """`trial_merge` catches semantic drift on `main`, leaves branch clean, and autofix fixes it."""
    runner = MockRunner(
        {
            "FIX-001": MockScenario(
                initial_files={
                    "app/adapter.py": (
                        "from app.service import greet\n\n"
                        "def shout(name: str) -> str:\n    return greet(name).upper()\n"
                    )
                }
            ),
            "PROMOTE-001": MockScenario(
                autofix_files_by_round={
                    1: {
                        "app/adapter.py": (
                            "from app.service import greet\n\n"
                            "def shout(name: str) -> str:\n"
                            '    return greet(name, "!").upper()\n'
                        )
                    }
                }
            ),
        }
    )
    engine, spec_store, _runner, sandbox = _build_engine(temp_repo, runtime_store, runner=runner)

    sub = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="add-adapter",
        target_branch="feat/drift",
        base_branch="main",
        allowed_paths=["app/adapter.py"],
    )
    spec_store.mark_ready(sub.id)
    assert engine.tick()[0].phase == RunPhase.MERGED

    # Advance `main` with a new required arg on `greet()` + updated test (no textual conflict)
    _commit_on_branch(
        temp_repo,
        "main",
        {
            "app/service.py": (
                'def greet(name: str, suffix: str) -> str:\n    return f"hello {name}{suffix}"\n'
            ),
            "tests/test_service.py": (
                "from app.service import greet\n\n\n"
                "def test_greet() -> None:\n"
                '    assert greet("world", "!") == "hello world!"\n'
            ),
        },
        "feat: require suffix in greet()",
    )

    # First verify trial_merge directly fails AND restores worktree HEAD/branch untouched
    wt_path, _mb, before_head = sandbox.prepare_promotion_worktree(
        "CHECK-001", "feat/drift", "main"
    )
    try:
        verify_cmd = "python3 -c \"from app.adapter import shout; assert shout('x') == 'HELLO X!'\""
        res = sandbox.run_verify_with_trial_merge(wt_path, "main", verify_cmd)
        assert res.succeeded is False
        assert sandbox.get_head_sha(wt_path) == before_head
        assert _git(wt_path, "rev-parse", "--abbrev-ref", "HEAD") == "feat/drift"
    finally:
        sandbox.cleanup_worktree(wt_path)

    # Now run Promotion Spec with trial_merge: fails round 0 -> autofix adapts -> passes round 1
    promo = spec_store.create_spec(
        kind=SpecKind.FEAT,
        slug="promote-drift",
        target_branch="main",
        promote_from="feat/drift",
        base_sync_strategy=BaseSyncStrategy.TRIAL_MERGE,
        verify_cmd=(
            'pytest -q && python3 -c "from app.adapter import shout; '
            "assert shout('world') == 'HELLO WORLD!'\""
        ),
    )
    spec_store.mark_ready(promo.id)

    runs = engine.tick()
    assert len(runs) == 1
    assert runs[0].phase == RunPhase.NEEDS_HUMAN
    assert runs[0].needs_human_gate == NeedsHumanGate.AWAITING_PR_APPROVAL
    assert runs[0].autofix_round == 1

    merged = engine.approve_pr(promo.id)
    assert merged.phase == RunPhase.MERGED


def test_promotion_rebase_strategy_and_merge_base_sync(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    engine, spec_store, _runner, _sandbox = _build_engine(temp_repo, runtime_store)

    s1 = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="rebase-one",
        target_branch="feat/rebased",
        base_branch="main",
        allowed_paths=["app/r1.py"],
    )
    s2 = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="rebase-two",
        target_branch="feat/rebased",
        depends_on=[s1.id],
        allowed_paths=["app/r2.py"],
    )
    spec_store.mark_ready(s1.id)
    spec_store.mark_ready(s2.id)
    engine.tick()

    # Advance `main` cleanly on an unrelated file
    _commit_on_branch(temp_repo, "main", {"app/unrelated.py": "X = 1\n"}, "chore: advance main")

    promo = spec_store.create_spec(
        kind=SpecKind.FEAT,
        slug="promote-rebase",
        target_branch="main",
        promote_from="feat/rebased",
        merge_strategy=MergeStrategy.REBASE,
        base_sync_strategy=BaseSyncStrategy.MERGE_BASE,
    )
    spec_store.mark_ready(promo.id)

    runs = engine.tick()
    assert len(runs) == 1
    assert runs[0].needs_human_gate == NeedsHumanGate.AWAITING_PR_APPROVAL

    merged = engine.approve_pr(promo.id)
    assert merged.phase == RunPhase.MERGED
    assert merged.merge_sha is not None

    # Rebased tip on `main` has strictly 1 parent (linear history, no merge commit)
    parents = _git(temp_repo, "rev-list", "--parents", "-n", "1", merged.merge_sha).split()
    assert len(parents) == 2
    assert (temp_repo / "app" / "r1.py").is_file()
    assert (temp_repo / "app" / "r2.py").is_file()
    assert (temp_repo / "app" / "unrelated.py").is_file()


def test_promotion_merge_conflict_pauses_at_circuit_breaker_with_file_list(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    runner = MockRunner(
        {
            "FIX-001": MockScenario(
                initial_files={
                    "app/service.py": 'def greet(name: str) -> str:\n    return f"hi {name}"\n'
                }
            )
        }
    )
    engine, spec_store, _runner, _sandbox = _build_engine(temp_repo, runtime_store, runner=runner)

    sub = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="edit-greet",
        target_branch="feat/conflict",
        base_branch="main",
        allowed_paths=["app/service.py"],
        verify_cmd="true",
    )
    spec_store.mark_ready(sub.id)
    assert engine.tick()[0].phase == RunPhase.MERGED

    # Conflicting edit on `main`
    _commit_on_branch(
        temp_repo,
        "main",
        {"app/service.py": 'def greet(name: str) -> str:\n    return f"hola {name}"\n'},
        "feat: conflicting greet change on main",
    )

    promo = spec_store.create_spec(
        kind=SpecKind.FEAT,
        slug="promote-conflict",
        target_branch="main",
        promote_from="feat/conflict",
    )
    spec_store.mark_ready(promo.id)

    runs = engine.tick()
    assert len(runs) == 1
    assert runs[0].phase == RunPhase.NEEDS_HUMAN
    assert runs[0].needs_human_gate == NeedsHumanGate.CIRCUIT_BREAKER_TRIPPED
    assert "app/service.py" in runs[0].status_reason


def test_safe_retry_abort_recovery_and_cross_branch_guards(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    engine, spec_store, _runner, sandbox = _build_engine(temp_repo, runtime_store)

    # 1. Missing protected branch is NOT auto-provisioned
    prot_spec = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="missing-release",
        target_branch="release/9.9",
        base_branch="main",
    )
    spec_store.mark_ready(prot_spec.id)
    prot_run = engine.tick(spec_id=prot_spec.id)[0]
    assert prot_run.phase == RunPhase.NEEDS_HUMAN
    assert not sandbox.branch_exists("release/9.9")

    # 2. Cross-branch depends_on checks is_ancestor(dep_merge_sha, target_branch)
    _git(temp_repo, "branch", "feat/stale", "main")
    dep_main = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="main-dep",
        target_branch="main",
        allowed_paths=["app/"],
    )
    spec_store.mark_ready(dep_main.id)
    paused_dep = engine.tick(spec_id=dep_main.id)[0]
    assert paused_dep.needs_human_gate == NeedsHumanGate.AWAITING_PR_APPROVAL
    engine.approve_pr(dep_main.id)

    stale_child = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="stale-child",
        target_branch="feat/stale",
        base_branch="main",
        depends_on=[dep_main.id],
    )
    spec_store.mark_ready(stale_child.id)
    stale_run = engine.tick(spec_id=stale_child.id)[0]
    assert stale_run.phase == RunPhase.NEEDS_HUMAN
    assert "does not contain merged dependency" in stale_run.status_reason

    # 3. Safe retry, abort, and pre-PR crash recovery NEVER delete or reset promote_from
    _git(temp_repo, "branch", "feat/preserve", "main")
    expected_tip = _commit_on_branch(
        temp_repo,
        "feat/preserve",
        {"app/keep.py": "KEEP = True\n"},
        "feat: precious integration commit",
    )
    promo = spec_store.create_spec(
        kind=SpecKind.FEAT,
        slug="promote-preserve",
        target_branch="main",
        promote_from="feat/preserve",
    )
    spec_store.set_status(promo.id, SpecStatus.ACTIVE)
    runtime_store.create_run(
        RunRecord(
            id=runtime_store.next_run_id(),
            spec_id=promo.id,
            phase=RunPhase.VERIFYING,
            branch_name="feat/preserve",
            target_branch="main",
            pr_number=None,
        )
    )
    recovered = engine.reconcile_interrupted_runs()
    assert any(r.spec_id == promo.id and r.phase == RunPhase.ABORTED for r in recovered)
    assert spec_store.get_spec(promo.id).status == SpecStatus.READY
    assert _git(temp_repo, "rev-parse", "refs/heads/feat/preserve") == expected_tip

    # Execute -> pauses at Gate #4 -> retry_spec and abort_spec keep `feat/preserve` intact
    paused_promo = engine.tick(spec_id=promo.id)[0]
    assert paused_promo.needs_human_gate == NeedsHumanGate.AWAITING_PR_APPROVAL
    engine.retry_spec(promo.id)
    assert spec_store.get_spec(promo.id).status == SpecStatus.READY
    assert _git(temp_repo, "rev-parse", "refs/heads/feat/preserve") == expected_tip

    engine.abort_spec(promo.id)
    assert spec_store.get_spec(promo.id).status == SpecStatus.CLOSED
    assert _git(temp_repo, "rev-parse", "refs/heads/feat/preserve") == expected_tip


def test_remote_authoritative_resolve_target_sha_and_require_checks_on_unprotected(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    # 1. _resolve_target_sha prefers refs/remotes/origin/<branch> over diverged local branch
    sandbox = GitWorktreeSandbox(temp_repo, protected_paths=[])
    local_sha = _git(temp_repo, "rev-parse", "refs/heads/main")
    remote_sha = _commit_on_branch(
        temp_repo,
        "main",
        {"app/remote_only.py": "REMOTE = 1\n"},
        "feat: remote rebased commit",
    )
    # Move local main back and point refs/remotes/origin/main at remote_sha (diverged/rebased)
    _git(temp_repo, "update-ref", "refs/remotes/origin/main", remote_sha)
    _git(temp_repo, "reset", "--hard", local_sha)
    diverged_local = _commit_on_branch(
        temp_repo,
        "main",
        {"app/local_stale.py": "STALE = 1\n"},
        "chore: stale local commit",
    )
    assert diverged_local != remote_sha
    assert sandbox._resolve_target_sha("main") == remote_sha  # noqa: SLF001

    # Clean up fake remote ref so LocalGitAdapter works purely on local refs below
    _git(temp_repo, "update-ref", "-d", "refs/remotes/origin/main")

    # 2. require_checks_on_unprotected=True waits while checks are PENDING, then merges on PASSED
    class PendingThenPassedHost(LocalGitAdapter):
        def __init__(self, repo_root: Path, store: RuntimeStore) -> None:
            super().__init__(repo_root, store)
            self.checks_status = CheckStatus.PENDING

        def ensure_pull_request(
            self,
            *,
            spec: SpecContract,
            branch_name: str,
            target_branch: str,
            head_sha: str,
            body: str,
            force_push: bool = True,
            refresh_number: int | None = None,
        ) -> PullRequestInfo:
            pr = super().ensure_pull_request(
                spec=spec,
                branch_name=branch_name,
                target_branch=target_branch,
                head_sha=head_sha,
                body=body,
                force_push=force_push,
                refresh_number=refresh_number,
            )
            return pr.model_copy(update={"checks_status": self.checks_status})

        def get_pull_request(
            self, *, branch_name: str, pr_number: int | None = None
        ) -> PullRequestInfo | None:
            pr = super().get_pull_request(branch_name=branch_name, pr_number=pr_number)
            if pr is None:
                return None
            return pr.model_copy(update={"checks_status": self.checks_status})

    host = PendingThenPassedHost(temp_repo, runtime_store)
    cfg = load_config(temp_repo).model_copy(update={"require_checks_on_unprotected": True})
    engine, spec_store, _runner, _sb = _build_engine(
        temp_repo, runtime_store, config=cfg, host=host
    )
    spec = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="wait-checks",
        target_branch="feat/gated-ci",
        base_branch="main",
        allowed_paths=["app/"],
    )
    spec_store.mark_ready(spec.id)

    # First tick pauses while checks are PENDING on unprotected branch
    paused = engine.tick(spec_id=spec.id)[0]
    assert paused.phase == RunPhase.NEEDS_HUMAN
    assert paused.needs_human_gate == NeedsHumanGate.AWAITING_PR_APPROVAL

    # Once checks turn PASSED, tick() auto-merges WITHOUT requiring human PR approval
    host.checks_status = CheckStatus.PASSED
    resumed = engine.tick(spec_id=spec.id)[0]
    assert resumed.phase == RunPhase.MERGED


def test_pre_pr_promotion_recovery_does_not_match_prior_merged_pr_on_reused_branch(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    """Interrupted pre-PR Promotion on a reused branch resets to ready instead of false-merging."""
    engine, spec_store, runner, _sb = _build_engine(temp_repo, runtime_store)
    dev_branch = "feat/reused-train"

    s1 = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="wave-one",
        target_branch=dev_branch,
        base_branch="main",
        allowed_paths=["app/"],
    )
    spec_store.mark_ready(s1.id)
    runner.scenarios[s1.id] = MockScenario(initial_files={"app/w1.py": "W1 = 1\n"})
    assert engine.tick(spec_id=s1.id)[0].phase == RunPhase.MERGED

    p1 = spec_store.create_spec(
        kind=SpecKind.FEAT,
        slug="promote-wave-one",
        promote_from=dev_branch,
        target_branch="main",
        depends_on=[s1.id],
        integration_review=False,
    )
    spec_store.mark_ready(p1.id)
    assert engine.tick(spec_id=p1.id)[0].needs_human_gate == NeedsHumanGate.AWAITING_PR_APPROVAL
    assert engine.approve_pr(p1.id).phase == RunPhase.MERGED

    # Second wave on the same integration branch: simulate crash during VERIFYING before PR opens
    s2 = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="wave-two",
        target_branch=dev_branch,
        base_branch="main",
        depends_on=[s1.id],
        allowed_paths=["app/"],
    )
    spec_store.mark_ready(s2.id)
    runner.scenarios[s2.id] = MockScenario(initial_files={"app/w2.py": "W2 = 2\n"})
    assert engine.tick(spec_id=s2.id)[0].phase == RunPhase.MERGED

    p2 = spec_store.create_spec(
        kind=SpecKind.FEAT,
        slug="promote-wave-two",
        promote_from=dev_branch,
        target_branch="main",
        depends_on=[s2.id],
        integration_review=False,
    )
    spec_store.mark_ready(p2.id)
    crashed_run = RunRecord(
        id=runtime_store.next_run_id(),
        spec_id=p2.id,
        phase=RunPhase.VERIFYING,
        branch_name=dev_branch,
        target_branch="main",
        pr_number=None,
    )
    runtime_store.create_run(crashed_run)

    recovered = engine.reconcile_interrupted_runs()
    assert len(recovered) == 1
    assert recovered[0].id == crashed_run.id
    assert recovered[0].phase == RunPhase.ABORTED
    refreshed_p2 = spec_store.get_spec(p2.id)
    assert refreshed_p2.status == SpecStatus.READY
    assert refreshed_p2.archived is False

    # Subsequent tick actually promotes wave two through Gate #4 and merges cleanly
    p2_run = engine.tick(spec_id=p2.id)[0]
    assert p2_run.needs_human_gate == NeedsHumanGate.AWAITING_PR_APPROVAL
    assert engine.approve_pr(p2.id).phase == RunPhase.MERGED
    assert (temp_repo / "app" / "w2.py").is_file()


def test_promotion_final_blocker_audit_catches_cross_module_blocker_zero_provisional_comment(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    """E2E Promotion catches cross-module blocker in FINAL_BLOCKER_AUDIT with atomic PR comment."""
    from forgecruise.models import FinalAuditStatus, ReviewMode

    active_lesson = Lesson(
        id="LES-009",
        title="Validate cross-module auth boundary",
        status=LessonStatus.ACTIVE,
        cue="Editing app/auth_*.py",
        guidance="Require non-empty token before granting access.",
    )

    class _RecordingHost(LocalGitAdapter):
        def __init__(self, repo_root: Path, store: RuntimeStore) -> None:
            super().__init__(repo_root, store)
            self.comments: list[tuple[int, str]] = []

        def post_comment(self, *, pr_number: int, body: str) -> None:
            self.comments.append((pr_number, body))
            super().post_comment(pr_number=pr_number, body=body)

    runner = MockRunner(
        {
            "FIX-001": MockScenario(
                initial_files={
                    "app/auth_core.py": (
                        "def verify_token(tok: str) -> bool:\n    return tok != 'bad'\n"
                    )
                }
            ),
            "FIX-002": MockScenario(
                initial_files={
                    "app/auth_api.py": (
                        "from app.auth_core import verify_token\n\n"
                        "def can_access(tok: str) -> bool:\n    return verify_token(tok)\n"
                    )
                }
            ),
            "PROMOTE-001": MockScenario(
                # Round 0 holistic unified discovery catches cross-module empty-token bug;
                # Auto-Fix round 1 fixes it cleanly and Round 1 scoped follow-up closes it.
                findings_by_round={
                    0: [
                        MockFindingSpec(
                            severity=FindingSeverity.BLOCKER,
                            category="security",
                            file_path="app/auth_core.py",
                            line=2,
                            title="Empty token bypasses cross-module auth check",
                            detail="can_access('') passes verify_token('') because '' != 'bad'.",
                            evidence_trace=(
                                "app/auth_api.py:4 -> app/auth_core.py:2 -> "
                                "verify_token('') is True"
                            ),
                        )
                    ],
                    1: [],
                },
                autofix_files_by_round={
                    1: {
                        "app/auth_core.py": (
                            "def verify_token(tok: str) -> bool:\n"
                            "    return bool(tok) and tok != 'bad'\n"
                        )
                    }
                },
            ),
        }
    )
    host = _RecordingHost(temp_repo, runtime_store)
    cfg = load_config(temp_repo).model_copy(update={"max_concurrent_runs": 1})
    engine, spec_store, runner, _sandbox = _build_engine(
        temp_repo, runtime_store, config=cfg, runner=runner, host=host, lessons=[active_lesson]
    )

    s1 = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="auth-core",
        title="Add auth core",
        target_branch="feat/auth-stack",
        allowed_paths=["app/auth_core.py"],
    )
    s2 = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="auth-api",
        title="Add auth API caller",
        target_branch="feat/auth-stack",
        depends_on=[s1.id],
        allowed_paths=["app/auth_api.py"],
    )
    promo = spec_store.create_spec(
        kind=SpecKind.FEAT,
        slug="promote-auth",
        title="Promote auth stack to main",
        target_branch="main",
        promote_from="feat/auth-stack",
    )
    for item in (s1, s2, promo):
        spec_store.mark_ready(item.id)

    assert engine.tick()[0].phase == RunPhase.MERGED
    assert engine.tick()[0].phase == RunPhase.MERGED

    host.comments.clear()
    runner.review_calls.clear()
    promo_runs = engine.tick()
    assert len(promo_runs) == 1
    promo_run = promo_runs[0]
    assert promo_run.phase == RunPhase.NEEDS_HUMAN
    assert promo_run.needs_human_gate == NeedsHumanGate.AWAITING_PR_APPROVAL
    assert promo_run.autofix_round == 1

    # Unified Round 0 baseline DISCOVERY -> Auto-Fix -> Round 1 scoped follow-up DISCOVERY
    assert [(c.review_mode, c.scoped_followup) for c in runner.review_calls] == [
        (ReviewMode.DISCOVERY, False),
        (ReviewMode.DISCOVERY, True),
    ]
    # Zero provisional clean PR comment in Round 0 before reporting the blocker!
    r0_comments = [body for _pr, body in host.comments if "[Round 0 " in body]
    assert len(r0_comments) == 1
    assert "passed" not in r0_comments[0].lower()

    # Strict 0-Lessons Epistemic Reviewer Isolation on all review steps; Auto-Fix gets LES-009
    detail = runtime_store.get_run_detail(promo_run.id)
    assert detail is not None
    review_steps = [s for s in detail.steps if s.kind == StepKind.REVIEW]
    autofix_steps = [s for s in detail.steps if s.kind == StepKind.AUTOFIX]
    assert len(review_steps) == 2
    assert all(step.lessons_injected == [] for step in review_steps)
    assert len(autofix_steps) == 1
    assert autofix_steps[0].lessons_injected == ["LES-009"]

    # Retired FINAL_BLOCKER_AUDIT writes zero CAS transitions
    audit_state = runtime_store.get_review_audit_state(promo_run.id)
    assert audit_state.final_audit_status == FinalAuditStatus.NOT_REQUIRED

    merged = engine.approve_pr(promo.id, approver="lead")
    assert merged.phase == RunPhase.MERGED
    assert "bool(tok)" in (temp_repo / "app" / "auth_core.py").read_text(encoding="utf-8")


def test_trial_merge_exhausted_transient_failure_pauses_directly_in_both_drift_modes(
    tmp_path: Path, temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    """Exhausted transient trial-merge verify pauses directly for allow_drift_autofix=True/False."""
    bare_origin = tmp_path / "bare-origin-tm.git"
    _git(tmp_path, "init", "--bare", "-b", "main", str(bare_origin))
    _git(temp_repo, "remote", "add", "origin", str(bare_origin))
    _git(temp_repo, "push", "-u", "origin", "main")
    _git(temp_repo, "branch", "feat/drift-target")
    _git(temp_repo, "push", "-u", "origin", "feat/drift-target")

    cfg = load_config(temp_repo).model_copy(
        update={
            "handoff_mode": HandoffMode.GIT_STATE,
            "verify_transient_retries": 1,
            "default_verify_cmd": "pytest -q",
        }
    )
    channel = GitStateChannel(temp_repo, single_repo=True)
    spec_store = FilesystemSpecStore(specs_root_path(temp_repo, cfg), repo_root=temp_repo)
    sandbox = GitWorktreeSandbox(
        temp_repo,
        protected_paths=cfg.protected_paths,
        verify_transient_retries=1,
        verify_retry_backoff_sec=0.02,
    )
    host = LocalGitAdapter(temp_repo, runtime_store)
    runner = MockRunner()
    engine = WorkflowEngine(
        repo_root=temp_repo,
        config=cfg,
        spec_store=spec_store,
        store=runtime_store,
        sandbox=sandbox,
        runner=runner,
        host=host,
        handoff_channel=channel,
    )

    for idx, (allow_drift_autofix, reason_code, stage) in enumerate(
        [
            (True, "ERR_SSL_BAD_RECORD_TYPE", HandoffStage.CONVERGE),
            (False, "ECONNRESET", HandoffStage.CONVERGE),
        ],
        start=1,
    ):
        spec = spec_store.create_spec(
            kind=SpecKind.FIX,
            slug=f"tm-transient-{idx}",
            title=f"Trial merge transient {idx}",
            target_branch="feat/drift-target",
            allowed_paths=[f"app/tm_{idx}.py"],
        )
        spec_store.mark_ready(spec.id)

        branch_name = f"fc/{spec.id}-{spec.slug}"
        wt, base_sha = sandbox.prepare_worktree(spec.id, branch_name, "feat/drift-target")
        (wt / "app" / f"tm_{idx}.py").write_text(f"VAL = {idx}\n", encoding="utf-8")
        head_sha = sandbox.commit_all(wt, f"fix: add tm_{idx}")
        pr = host.ensure_pull_request(
            spec=spec,
            branch_name=branch_name,
            target_branch="feat/drift-target",
            head_sha=head_sha,
            body="test PR",
        )
        run = runtime_store.create_run(
            RunRecord(
                id=runtime_store.next_run_id(),
                spec_id=spec.id,
                phase=RunPhase.VERIFYING,
                branch_name=branch_name,
                target_branch="feat/drift-target",
                worktree_path=str(wt),
                base_sha=base_sha,
                head_sha=head_sha,
                pr_number=pr.number,
                pr_url=pr.url,
                pr_approved=True,
                max_autofix_rounds=2,
            )
        )
        runtime_store.record_verification(
            run.id, engine.runtime.verification_fingerprint(spec, head_sha, "converge")
        )

        # Advance feat/drift-target so MergeQueue triggers trial-merge verification
        _commit_on_branch(
            temp_repo,
            "feat/drift-target",
            {f"app/unrelated_{idx}.py": f"DRIFT = {idx}\n"},
            f"chore: advance target branch {idx}",
        )
        _git(temp_repo, "push", "origin", "feat/drift-target")

        counter_file = tmp_path / f"tm_mode_{idx}_count.txt"
        verify_script = tmp_path / f"tm_mode_{idx}_verify.py"
        verify_script.write_text(
            (
                "import pathlib, sys\n"
                f"p = pathlib.Path({str(counter_file)!r})\n"
                "n = int(p.read_text()) + 1 if p.exists() else 1\n"
                "p.write_text(str(n))\n"
                f'sys.stderr.write("npm error code {reason_code}\\n")\n'
                'sys.stderr.write("npm error request to https://registry.npmjs.org/a failed\\n")\n'
                "sys.exit(1)\n"
            ),
            encoding="utf-8",
        )
        verify_cmd = f"python3 {verify_script}"

        outcome = engine.merge_queue.land(
            spec,
            run,
            pr,
            worktree_path=wt,
            base_sha=base_sha,
            verify_cmd=verify_cmd,
            allow_drift_autofix=allow_drift_autofix,
            round_num=0,
            handoff_stage=stage,
        )

        assert outcome.merged is False
        assert outcome.drift_verify_failure is None
        assert outcome.run.phase == RunPhase.NEEDS_HUMAN
        assert outcome.run.needs_human_gate == NeedsHumanGate.CIRCUIT_BREAKER_TRIPPED
        assert int(counter_file.read_text()) == 2
        assert reason_code in outcome.run.status_reason
        assert "attempts=2/2" in outcome.run.status_reason

        detail = runtime_store.get_run_detail(outcome.run.id)
        assert detail is not None
        verify_steps = [s for s in detail.steps if s.kind == StepKind.VERIFY]
        assert len(verify_steps) == 1
        assert reason_code in verify_steps[0].summary
        assert "attempts=2/2" in verify_steps[0].summary
        assert reason_code in verify_steps[0].output_excerpt
        assert "attempts=2/2" in verify_steps[0].output_excerpt

        envelope = channel.get_envelope(cfg.project_name, spec.id)
        assert envelope is not None
        assert envelope.stage == stage
        assert envelope.state == HandoffState.NEEDS_HUMAN
        assert envelope.gate == NeedsHumanGate.CIRCUIT_BREAKER_TRIPPED
        assert reason_code in envelope.reason
        assert "attempts=2/2" in envelope.reason
        assert reason_code in envelope.error_excerpt
        assert "attempts=2/2" in envelope.error_excerpt

        sandbox.cleanup_worktree(wt)


def test_promotion_and_promote_prefix_always_skip_auto_conflict_resolution(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    """Semantic promotions (`promote_from`) and `PROMOTE-*` specs never auto-resolve conflicts."""
    _git(temp_repo, "branch", "feat/promo-conf")
    _commit_on_branch(
        temp_repo, "feat/promo-conf", {"app/promo_shared.py": "V = 'integration'\n"}, "feat: int"
    )
    _commit_on_branch(
        temp_repo, "main", {"app/promo_shared.py": "V = 'main'\n"}, "feat: main conflict"
    )

    cfg = load_config(temp_repo).model_copy(
        update={
            "auto_resolve_conflicts": True,
            "max_conflict_resolve_rounds": 3,
            "protected_branches": [],
        }
    )
    runner = MockRunner()
    engine, spec_store, _, _ = _build_engine(temp_repo, runtime_store, config=cfg, runner=runner)

    promo = spec_store.create_spec(
        kind=SpecKind.FEAT,
        slug="promo-conf",
        title="Promote conflicting integration branch",
        target_branch="main",
        promote_from="feat/promo-conf",
        allowed_paths=["app/promo_shared.py"],
        wait_for_branch_specs=False,
    )
    spec_store.mark_ready(promo.id)

    runs = engine.tick(spec_id=promo.id)
    assert len(runs) == 1
    assert runs[0].phase == RunPhase.NEEDS_HUMAN
    assert runs[0].needs_human_gate == NeedsHumanGate.CIRCUIT_BREAKER_TRIPPED
    assert "merge conflicts" in runs[0].status_reason.lower()
    assert runner.coding_calls == []


def test_regular_spec_conflict_resolution_non_force_push_review_before_push_and_approval_reset(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    """Regular spec resolves conflict via 2-parent merge, verify+review before non-force push."""
    from forgecruise.models import (
        CodingRequest,
        CodingResult,
        ReviewMode,
        ReviewRequest,
        ReviewResult,
    )

    _commit_on_branch(temp_repo, "main", {"app/conflict_mod.py": "VAL = 0\n"}, "chore: seed")

    timeline: list[str] = []
    push_force_flags: list[bool] = []
    review_requests: list[ReviewRequest] = []
    lesson = Lesson(
        id="LES-009",
        title="Preserve target invariants",
        status=LessonStatus.ACTIVE,
        cue="Resolving merge conflicts",
        guidance="Keep both sides intact.",
    )
    injected_conflict = False

    class _ConflictAndVerifyRunner(MockRunner):
        def run_coding(
            self,
            request: CodingRequest,
            lessons: list[Lesson],
            *,
            stop_event: object = None,
        ) -> CodingResult:
            _ = stop_event
            if request.is_autofix and "merge conflict" in request.verify_failure_output.lower():
                timeline.append("conflict_resolve_llm")
                # Lessons ARE injected into conflict resolution coding runs
                assert any(item.id == "LES-009" for item in lessons)
                (request.worktree_path / "app" / "conflict_mod.py").write_text(
                    "VAL = 3  # combined ours + theirs\n", encoding="utf-8"
                )
                return CodingResult(summary="Resolved merge conflict", duration_ms=15)
            return super().run_coding(request, lessons)

        def run_review(self, request: ReviewRequest, *, stop_event: object = None) -> ReviewResult:
            _ = stop_event
            review_requests.append(request)
            timeline.append(f"review:{request.review_mode.value}")
            return super().run_review(request)

    class _TrackingHost(LocalGitAdapter):
        def ensure_pull_request(self, **kwargs):  # type: ignore[no-untyped-def]
            if kwargs.get("refresh_number") is None:
                push_force_flags.append(bool(kwargs.get("force_push", True)))
                timeline.append(f"push:force={kwargs.get('force_push', True)}")
            return super().ensure_pull_request(**kwargs)

    cfg = load_config(temp_repo).model_copy(
        update={
            "auto_resolve_conflicts": True,
            "max_conflict_resolve_rounds": 2,
            "protected_branches": ["main"],
            "default_verify_cmd": "pytest -q",
        }
    )
    runner = _ConflictAndVerifyRunner(
        {
            "FIX-001": MockScenario(
                initial_files={"app/conflict_mod.py": "VAL = 1  # spec\n"},
            )
        }
    )
    host = _TrackingHost(temp_repo, runtime_store)

    class _OrderedSandbox(GitWorktreeSandbox):
        def run_verify(self, worktree_path: Path, verify_cmd: str, *, stop_event: object = None):  # type: ignore[no-untyped-def]
            timeline.append("verify")
            return super().run_verify(worktree_path, verify_cmd)

    sandbox = _OrderedSandbox(temp_repo, protected_paths=cfg.protected_paths)
    spec_store = FilesystemSpecStore(specs_root_path(temp_repo, cfg), repo_root=temp_repo)
    engine = WorkflowEngine(
        repo_root=temp_repo,
        config=cfg,
        spec_store=spec_store,
        store=runtime_store,
        sandbox=sandbox,
        runner=runner,
        host=host,
        lesson_provider=lambda _spec: [lesson],
    )

    spec = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="protected-conflict",
        title="Resolve protected branch conflict safely",
        target_branch="main",
        allowed_paths=["app/conflict_mod.py"],
    )
    spec_store.mark_ready(spec.id)

    # Tick 1: reaches Gate #4 (awaiting approval on protected `main`)
    runs1 = engine.tick(spec_id=spec.id)
    assert len(runs1) == 1
    assert runs1[0].phase == RunPhase.NEEDS_HUMAN
    assert runs1[0].needs_human_gate == NeedsHumanGate.AWAITING_PR_APPROVAL
    old_head = runs1[0].head_sha
    assert old_head is not None and runs1[0].pr_number is not None
    # Approve old PR, then advance main with a conflicting edit BEFORE landing!
    host.approve_pull_request(pr_number=runs1[0].pr_number, approver="alice")
    target_t = _commit_on_branch(
        temp_repo, "main", {"app/conflict_mod.py": "VAL = 2  # main advance\n"}, "feat: main drift"
    )
    assert not injected_conflict
    timeline.clear()
    push_force_flags.clear()
    review_requests.clear()

    # Tick 2: planner sees conflicted open PR on AWAITING_PR_APPROVAL -> routes to Converge!
    # Converge resolves conflict, runs review (T->candidate FULL + old H->candidate DELTA) AND
    # local verify BEFORE ordinary non-force push (`force_push=False`), clears `pr_approved`,
    # and pauses at Gate #4 awaiting fresh human approval!
    runs2 = engine.tick(spec_id=spec.id)
    assert len(runs2) == 1
    run2 = runs2[0]
    assert run2.phase == RunPhase.NEEDS_HUMAN
    assert run2.needs_human_gate == NeedsHumanGate.AWAITING_PR_APPROVAL
    assert run2.pr_approved is False
    assert run2.head_sha is not None and run2.head_sha != old_head

    # Confirm 2-parent merge commit with exact parents [old_head, target_t]
    parents = _git(temp_repo, "rev-list", "--parents", "-n", "1", run2.head_sha).split()[1:]
    assert parents == [old_head, target_t]

    # Confirm force_push=False and review + verify BOTH ran BEFORE push!
    assert push_force_flags == [False]
    push_idx = timeline.index("push:force=False")
    assert timeline.index("conflict_resolve_llm") < push_idx
    assert timeline.index("verify") < push_idx
    assert any(timeline.index(ev) < push_idx for ev in timeline if ev.startswith("review:"))
    # Full T -> candidate review covered the conflict resolution
    assert any(
        req.review_mode == ReviewMode.DISCOVERY
        and not req.scoped_followup
        and req.base_sha == target_t
        for req in review_requests
    )

    # Fresh human approval now lands cleanly!
    merged = engine.approve_pr(spec.id, approver="bob")
    assert merged.phase == RunPhase.MERGED
    assert "VAL = 3" in _git(temp_repo, "show", "main:app/conflict_mod.py")


def test_host_broken_status_never_triggers_llm_and_unknown_true_resolves_local_conflict(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    """Clean local probe + host `mergeable=False` skips LLM; host `True` + conflict resolves."""
    from forgecruise.models import CodingRequest, CodingResult

    _git(temp_repo, "branch", "feat/host-bool")
    _commit_on_branch(temp_repo, "feat/host-bool", {"app/hb.py": "HB = 0\n"}, "chore: seed")

    # Part 1: Host reports `mergeable=False` (GitLab broken_status) while local probe is clean.
    class _BrokenStatusHost(LocalGitAdapter):
        def ensure_pull_request(self, **kwargs):  # type: ignore[no-untyped-def]
            pr = super().ensure_pull_request(**kwargs)
            return pr.model_copy(update={"mergeable": False})

        def get_pull_request(self, **kwargs):  # type: ignore[no-untyped-def]
            pr = super().get_pull_request(**kwargs)
            return pr.model_copy(update={"mergeable": False}) if pr is not None else None

    cfg = load_config(temp_repo).model_copy(
        update={"auto_resolve_conflicts": True, "max_conflict_resolve_rounds": 2}
    )
    runner1 = MockRunner({"FIX-001": MockScenario(initial_files={"app/hb.py": "HB = 1\n"})})
    host1 = _BrokenStatusHost(temp_repo, runtime_store)
    engine1, spec_store, _, _ = _build_engine(
        temp_repo, runtime_store, config=cfg, runner=runner1, host=host1
    )
    s1 = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="broken-status-no-llm",
        title="Clean local probe preserves host mergeability gate",
        target_branch="feat/host-bool",
        allowed_paths=["app/hb.py"],
    )
    spec_store.mark_ready(s1.id)

    runs1 = engine1.tick(spec_id=s1.id)
    assert len(runs1) == 1
    assert runs1[0].phase == RunPhase.NEEDS_HUMAN
    assert runs1[0].needs_human_gate == NeedsHumanGate.CIRCUIT_BREAKER_TRIPPED
    assert "preserving host mergeability gate" in runs1[0].status_reason.lower()
    # Only initial coding ran; conflict-resolution LLM was NEVER triggered!
    assert len(runner1.coding_calls) == 1

    # Part 2: Host reports `mergeable=True` (GitHub UNKNOWN) while target has a real conflict.
    class _UnknownTrueHost(LocalGitAdapter):
        def __init__(self, *args: object, **kwargs: object) -> None:
            super().__init__(*args, **kwargs)  # type: ignore[arg-type]
            self._drifted = False

        def ensure_pull_request(self, **kwargs):  # type: ignore[no-untyped-def]
            pr = super().ensure_pull_request(**kwargs)
            if not self._drifted and kwargs.get("refresh_number") is None:
                self._drifted = True
                _commit_on_branch(
                    temp_repo, "feat/host-bool", {"app/hb.py": "HB = 99\n"}, "feat: drift"
                )
            return pr.model_copy(update={"mergeable": True})

        def get_pull_request(self, **kwargs):  # type: ignore[no-untyped-def]
            pr = super().get_pull_request(**kwargs)
            return pr.model_copy(update={"mergeable": True}) if pr is not None else None

    class _ResolveRunner(MockRunner):
        def run_coding(
            self, request: CodingRequest, lessons: list[Lesson], **_kw: object
        ) -> CodingResult:
            if request.is_autofix:
                (request.worktree_path / "app" / "hb.py").write_text(
                    "HB = 101  # resolved\n", encoding="utf-8"
                )
                return CodingResult(summary="Resolved", duration_ms=10)
            return super().run_coding(request, lessons)

    runner2 = _ResolveRunner({"FIX-002": MockScenario(initial_files={"app/hb.py": "HB = 2\n"})})
    host2 = _UnknownTrueHost(temp_repo, runtime_store)
    engine2, _, _, _ = _build_engine(
        temp_repo, runtime_store, config=cfg, runner=runner2, host=host2
    )
    s2 = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="unknown-true-resolves",
        title="Local probe detects conflict despite host mergeable=True",
        target_branch="feat/host-bool",
        allowed_paths=["app/hb.py"],
    )
    spec_store.mark_ready(s2.id)

    runs2 = engine2.tick(spec_id=s2.id)
    assert len(runs2) == 1
    assert runs2[0].phase == RunPhase.MERGED
    assert "HB = 101" in _git(temp_repo, "show", "feat/host-bool:app/hb.py")


def test_promotion_missing_prior_evidence_defers_boundary_resume_and_midflight_loss_pauses_cb(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    """Missing prior evidence holds boundary resume without consuming grant and pauses via CB."""
    from forgecruise.engine.planner import RESUME_AFTER_BOUNDARY_APPROVAL
    from forgecruise.models import ControlIntentStatus

    class _RecordingHost(LocalGitAdapter):
        def __init__(self, repo_root: Path, store: RuntimeStore) -> None:
            super().__init__(repo_root, store)
            self.pr_spec_ids: list[str] = []

        def ensure_pull_request(self, **kwargs):  # type: ignore[no-untyped-def]
            self.pr_spec_ids.append(kwargs["spec"].id)
            return super().ensure_pull_request(**kwargs)

    runner = MockRunner(
        {
            "FIX-001": MockScenario(initial_files={"app/w1.py": "W1 = 1\n"}),
            "FIX-002": MockScenario(initial_files={"app/w2.py": "W2 = 2\n"}),
            "FIX-003": MockScenario(initial_files={"app/u3.py": "U3 = 3\n"}),
        }
    )
    cfg = load_config(temp_repo).model_copy(update={"max_concurrent_runs": 2})
    host = _RecordingHost(temp_repo, runtime_store)
    engine, spec_store, _, _ = _build_engine(
        temp_repo, runtime_store, config=cfg, runner=runner, host=host
    )

    # Wave 1: FIX-001 -> feat/reused-promo -> PROMOTE-001 -> main (merged & archived)
    s1 = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="reused-w1",
        target_branch="feat/reused-promo",
        base_branch="main",
        allowed_paths=["app/w1.py"],
    )
    spec_store.mark_ready(s1.id)
    assert engine.tick(spec_id=s1.id)[0].phase == RunPhase.MERGED

    p1 = spec_store.create_spec(
        kind=SpecKind.FEAT,
        slug="reused-promo-1",
        target_branch="main",
        promote_from="feat/reused-promo",
        integration_review=False,
    )
    spec_store.mark_ready(p1.id)
    assert engine.tick(spec_id=p1.id)[0].needs_human_gate == NeedsHumanGate.AWAITING_PR_APPROVAL
    p1_merged = engine.approve_pr(p1.id, approver="lead")
    assert p1_merged.phase == RunPhase.MERGED

    # Wave 2: FIX-002 + out-of-band edit so PROMOTE-002 pauses at waivable Gate #2
    s2 = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="reused-w2",
        target_branch="feat/reused-promo",
        base_branch="main",
        allowed_paths=["app/w2.py"],
    )
    spec_store.mark_ready(s2.id)
    assert engine.tick(spec_id=s2.id)[0].phase == RunPhase.MERGED
    _commit_on_branch(
        temp_repo,
        "feat/reused-promo",
        {"scripts/extra_wave2.sh": "#!/bin/sh\necho wave2\n"},
        "chore: out-of-band wave 2 script",
    )

    p2 = spec_store.create_spec(
        kind=SpecKind.FEAT,
        slug="reused-promo-2",
        target_branch="main",
        promote_from="feat/reused-promo",
        integration_review=False,
    )
    spec_store.mark_ready(p2.id)
    host.pr_spec_ids.clear()
    paused_p2 = engine.tick(spec_id=p2.id)[0]
    assert paused_p2.phase == RunPhase.NEEDS_HUMAN
    assert paused_p2.needs_human_gate == NeedsHumanGate.PATH_BOUNDARY_VIOLATION
    assert paused_p2.head_sha is not None
    assert paused_p2.pr_number is None

    # Queue approve-boundary intent for PROMOTE-002 and create an unrelated ready Spec FIX-003.
    intent = engine.request_boundary_approval(
        p2.id, run_id=paused_p2.id, expected_sha=paused_p2.head_sha
    )
    assert intent.status == ControlIntentStatus.PENDING

    _git(temp_repo, "branch", "feat/unrelated", "main")
    unrelated = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="unrelated-ok",
        target_branch="feat/unrelated",
        base_branch="main",
        allowed_paths=["app/u3.py"],
    )
    spec_store.mark_ready(unrelated.id)

    # Simulate missing local RunPhase.MERGED evidence for prior Promotion PROMOTE-001.
    with runtime_store._write_tx():  # noqa: SLF001
        runtime_store._conn.execute(  # noqa: SLF001
            "DELETE FROM runs WHERE id = ?", (p1_merged.id,)
        )

    # 1. Tick dispatches unrelated FIX-003, defers PROMOTE-002 visibly, and NEVER consumes grant!
    tick_runs = engine.tick()
    assert [r.spec_id for r in tick_runs] == [unrelated.id]
    assert tick_runs[0].phase == RunPhase.MERGED
    assert p2.id not in host.pr_spec_ids

    kept_intent = runtime_store.get_intent(intent.id)
    assert kept_intent is not None
    assert kept_intent.status == ControlIntentStatus.PENDING
    still_paused = runtime_store.get_run(paused_p2.id)
    assert still_paused is not None
    assert still_paused.phase == RunPhase.NEEDS_HUMAN
    assert still_paused.boundary_approval is None

    deferred_events = [
        ev
        for ev in runtime_store.list_events()
        if ev.event_type == "scheduler.deferred" and ev.spec_id == p2.id
    ]
    assert len(deferred_events) == 1
    assert p1.id in deferred_events[0].message
    assert "feat/reused-promo -> main" in deferred_events[0].message
    assert "reconcile" in deferred_events[0].message.lower()

    # 2. Loss of local evidence between planning/claim and execution pauses via pause_cb, zero PR.
    runtime_store.create_run(p1_merged)
    plans, deferred = engine.planner.select_dispatchable_plans(max_slots=1, spec_id=p2.id)
    assert deferred == []
    assert len(plans) == 1
    assert plans[0].action == RESUME_AFTER_BOUNDARY_APPROVAL
    claimed = engine.claim_spec_run(plans[0].spec, plan=plans[0])
    assert claimed is not None
    claimed_run, _lessons = claimed

    # Delete PROMOTE-001 merged row during the TOCTOU window after claim and before execution!
    with runtime_store._write_tx():  # noqa: SLF001
        runtime_store._conn.execute(  # noqa: SLF001
            "DELETE FROM runs WHERE id = ?", (p1_merged.id,)
        )
    paused_cb = engine.run_claimed_spec(plans[0].spec, claimed_run, plan=plans[0])
    assert paused_cb.phase == RunPhase.NEEDS_HUMAN
    assert paused_cb.needs_human_gate == NeedsHumanGate.CIRCUIT_BREAKER_TRIPPED
    assert p1.id in paused_cb.status_reason
    assert "feat/reused-promo -> main" in paused_cb.status_reason
    assert "reconcile" in paused_cb.status_reason.lower()
    assert paused_cb.pr_number is None
    assert p2.id not in host.pr_spec_ids

    # 3. Also verify ordinary Promotion TOCTOU loss between planning/claim and execution!
    runtime_store.create_run(p1_merged)
    engine.retry_spec(p2.id)
    ord_plans, ord_deferred = engine.planner.select_dispatchable_plans(max_slots=1, spec_id=p2.id)
    assert ord_deferred == []
    assert len(ord_plans) == 1
    assert ord_plans[0].action == "promotion"
    ord_claimed = engine.claim_spec_run(ord_plans[0].spec, plan=ord_plans[0])
    assert ord_claimed is not None
    ord_run, _ = ord_claimed
    with runtime_store._write_tx():  # noqa: SLF001
        runtime_store._conn.execute(  # noqa: SLF001
            "DELETE FROM runs WHERE id = ?", (p1_merged.id,)
        )
    ord_paused_cb = engine.run_claimed_spec(ord_plans[0].spec, ord_run, plan=ord_plans[0])
    assert ord_paused_cb.phase == RunPhase.NEEDS_HUMAN
    assert ord_paused_cb.needs_human_gate == NeedsHumanGate.CIRCUIT_BREAKER_TRIPPED
    assert p1.id in ord_paused_cb.status_reason
    assert "feat/reused-promo -> main" in ord_paused_cb.status_reason
    assert "reconcile" in ord_paused_cb.status_reason.lower()
    assert ord_paused_cb.pr_number is None
    assert p2.id not in host.pr_spec_ids

    # 4. Restore PROMOTE-001 local merged evidence -> retry, re-approve boundary, and land cleanly.
    runtime_store.create_run(p1_merged)
    engine.retry_spec(p2.id)
    paused_retry = engine.tick(spec_id=p2.id)[0]
    assert paused_retry.needs_human_gate == NeedsHumanGate.PATH_BOUNDARY_VIOLATION
    assert paused_retry.head_sha is not None
    engine.request_boundary_approval(
        p2.id, run_id=paused_retry.id, expected_sha=paused_retry.head_sha
    )
    resumed_runs = engine.tick(spec_id=p2.id)
    assert len(resumed_runs) == 1
    assert resumed_runs[0].needs_human_gate == NeedsHumanGate.AWAITING_PR_APPROVAL
    merged_p2 = engine.approve_pr(p2.id, approver="lead")
    assert merged_p2.phase == RunPhase.MERGED
    assert (temp_repo / "app" / "w2.py").is_file()
    assert (temp_repo / "scripts" / "extra_wave2.sh").is_file()
