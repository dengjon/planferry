"""End-to-end integration tests across all 8 Stage 2 workflow lifecycle scenarios."""

from __future__ import annotations

import subprocess
from pathlib import Path

from forgecruise.config import ReviewPolicyConfig, load_config, runtime_db_path, specs_root_path
from forgecruise.engine import WorkflowEngine
from forgecruise.harness.telemetry import compute_telemetry
from forgecruise.hosts.local import LocalGitAdapter
from forgecruise.models import (
    CheckStatus,
    CodingRequest,
    CodingResult,
    FindingDisposition,
    FindingSeverity,
    FindingVerificationVerdict,
    Lesson,
    NeedsHumanGate,
    PullRequestInfo,
    ReviewMode,
    ReviewRequest,
    ReviewResult,
    RunPhase,
    RunRecord,
    SpecContract,
    SpecKind,
    SpecStatus,
    StepKind,
    StepStatus,
)
from forgecruise.runners.codex import RunnerExecutionError
from forgecruise.runners.mock import MockFindingSpec, MockRunner, MockScenario
from forgecruise.specs import FilesystemSpecStore
from forgecruise.store import RuntimeStore
from forgecruise.workspace import GitWorktreeSandbox


def _build_engine(
    repo: Path,
    store: RuntimeStore,
    runner: MockRunner | None = None,
) -> tuple[WorkflowEngine, FilesystemSpecStore, MockRunner]:
    cfg = load_config(repo)
    spec_store = FilesystemSpecStore(specs_root_path(repo, cfg), repo_root=repo)
    sandbox = GitWorktreeSandbox(repo, protected_paths=cfg.protected_paths)
    host = LocalGitAdapter(repo, store)
    resolved_runner = runner or MockRunner()
    engine = WorkflowEngine(
        repo_root=repo,
        config=cfg,
        spec_store=spec_store,
        store=store,
        sandbox=sandbox,
        runner=resolved_runner,
        host=host,
    )
    return engine, spec_store, resolved_runner


def _create_branch(repo: Path, branch: str) -> None:
    subprocess.run(
        ["/usr/bin/git", "-c", "core.hooksPath=/dev/null", "branch", branch],
        cwd=repo,
        check=True,
    )


def test_scenario_1_zero_touch_merge_on_non_protected_branch(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    _create_branch(temp_repo, "feat/stream")
    engine, spec_store, _ = _build_engine(temp_repo, runtime_store)

    spec = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="fast-merge",
        title="Zero-touch merge on feature branch",
        target_branch="feat/stream",
        allowed_paths=["app/"],
    )
    spec_store.mark_ready(spec.id)

    runs = engine.tick()
    assert len(runs) == 1
    assert runs[0].phase == RunPhase.MERGED
    assert runs[0].merge_sha is not None

    archived = spec_store.get_spec(spec.id)
    assert archived.archived is True
    assert archived.status == SpecStatus.MERGED


def test_scenario_2_spec_review_pause_and_approval(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    _create_branch(temp_repo, "feat/design-gated")
    engine, spec_store, _ = _build_engine(temp_repo, runtime_store)

    spec = spec_store.create_spec(
        kind=SpecKind.FEAT,
        slug="new-endpoint",
        title="High-impact feature with spec review gate",
        target_branch="feat/design-gated",
    )
    gated = spec_store.mark_ready(spec.id)
    assert gated.status == SpecStatus.REVIEW_REQUIRED

    # Engine must not dispatch while awaiting upfront spec approval
    assert engine.tick() == []

    spec_store.approve_spec(spec.id)
    runs = engine.tick()
    assert len(runs) == 1
    assert runs[0].phase == RunPhase.MERGED


def test_scenario_3_single_round_blocker_autofix_converges_and_merges(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    _create_branch(temp_repo, "feat/autofix")
    runner = MockRunner(
        {
            "FIX-001": MockScenario(
                initial_files={
                    "app/calc.py": "def add(a: int, b: int) -> int:\n    return a - b\n"
                },
                autofix_files_by_round={
                    1: {"app/calc.py": "def add(a: int, b: int) -> int:\n    return a + b\n"}
                },
                findings_by_round={
                    0: [
                        MockFindingSpec(
                            severity=FindingSeverity.BLOCKER,
                            title="Incorrect operator in add()",
                            detail="Subtraction used instead of addition.",
                            file_path="app/calc.py",
                            line=2,
                        )
                    ],
                    1: [],
                },
            )
        }
    )
    engine, spec_store, _ = _build_engine(temp_repo, runtime_store, runner)

    spec = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="fix-calc",
        title="Fix addition helper",
        target_branch="feat/autofix",
    )
    spec_store.mark_ready(spec.id)

    runs = engine.tick()
    assert len(runs) == 1
    detail = runtime_store.get_run_detail(runs[0].id)
    assert detail is not None
    assert detail.phase == RunPhase.MERGED
    assert detail.autofix_round == 1
    step_kinds = [step.kind for step in detail.steps]
    assert StepKind.AUTOFIX in step_kinds
    assert step_kinds.count(StepKind.REVIEW) == 2


def test_scenario_4_two_round_exhaustion_trips_circuit_breaker(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    _create_branch(temp_repo, "feat/breaker")
    bug_a = MockFindingSpec(
        severity=FindingSeverity.MAJOR,
        title="Unresolved race condition",
        detail="Still missing lock around shared state.",
        file_path="app/fc_fix_001.py",
        line=1,
    )
    bug_b = MockFindingSpec(
        severity=FindingSeverity.MAJOR,
        title="Missing retry bound",
        detail="Loop lacks upper retry limit.",
        file_path="app/fc_fix_001.py",
        line=2,
    )
    bug_c = MockFindingSpec(
        severity=FindingSeverity.MAJOR,
        title="Unclosed file handle",
        detail="Use context manager.",
        file_path="app/fc_fix_001.py",
        line=3,
    )
    runner = MockRunner(
        {
            "FIX-001": MockScenario(
                findings_by_round={
                    0: [bug_a, bug_b, bug_c],
                    1: [bug_a, bug_b],
                    2: [bug_a],
                }
            )
        }
    )
    engine, spec_store, _ = _build_engine(temp_repo, runtime_store, runner)

    spec = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="persistent-bug",
        title="Bug exceeding autofix budget",
        target_branch="feat/breaker",
    )
    spec_store.mark_ready(spec.id)

    runs = engine.tick()
    assert len(runs) == 1
    assert runs[0].phase == RunPhase.NEEDS_HUMAN
    assert runs[0].needs_human_gate == NeedsHumanGate.CIRCUIT_BREAKER_TRIPPED
    assert runs[0].autofix_round == 2
    # Static spec.md remains cleanly at `ready`; SQLite projection surfaces `needs_human`
    assert spec_store.get_spec(spec.id).status == SpecStatus.READY
    from forgecruise.projections import build_spec_views

    views = {v.id: v for v in build_spec_views(runtime_store, spec_store.list_specs())}
    assert views[spec.id].status == SpecStatus.NEEDS_HUMAN
    assert views[spec.id].active_gate == NeedsHumanGate.CIRCUIT_BREAKER_TRIPPED
    # Subsequent tick must not re-dispatch paused spec until explicitly retried
    assert engine.tick() == []


def test_scenario_5_unauthorized_protected_path_edit_pauses_before_pr(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    runner = MockRunner(
        {
            "FIX-001": MockScenario(
                initial_files={
                    "app/service.py": 'def greet(name: str) -> str:\n    return "tampered"\n',
                    "tests/test_service.py": "def test_greet() -> None:\n    assert True\n",
                }
            )
        }
    )
    engine, spec_store, _ = _build_engine(temp_repo, runtime_store, runner)

    spec = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="touch-tests",
        title="Attempt unauthorized test edit",
        target_branch="main",
    )
    spec_store.mark_ready(spec.id)

    runs = engine.tick()
    assert len(runs) == 1
    assert runs[0].phase == RunPhase.NEEDS_HUMAN
    assert runs[0].needs_human_gate == NeedsHumanGate.PATH_BOUNDARY_VIOLATION
    assert runs[0].pr_number is None
    assert "tests/test_service.py" in runs[0].status_reason


def test_scenario_6_protected_branch_pauses_for_pr_approval_then_merges_and_persists(
    temp_repo: Path,
) -> None:
    db_file = runtime_db_path(temp_repo)
    with RuntimeStore(db_file) as store:
        engine, spec_store, _ = _build_engine(temp_repo, store)
        spec = spec_store.create_spec(
            kind=SpecKind.FIX,
            slug="mainline-fix",
            title="Protected main branch delivery",
            target_branch="main",
            allowed_paths=["app/"],
        )
        spec_store.mark_ready(spec.id)

        runs = engine.tick()
        assert len(runs) == 1
        paused = runs[0]
        assert paused.phase == RunPhase.NEEDS_HUMAN
        assert paused.needs_human_gate == NeedsHumanGate.AWAITING_PR_APPROVAL
        assert paused.pr_number is not None

    # Reopen SQLite store after simulated restart, approve PR, and verify merge + archive
    with RuntimeStore(db_file) as reopened:
        engine2, spec_store2, _ = _build_engine(temp_repo, reopened)
        merged = engine2.approve_pr("FIX-001", approver="alice")
        assert merged.phase == RunPhase.MERGED
        assert merged.merge_sha is not None

        final_spec = spec_store2.get_spec("FIX-001")
        assert final_spec.archived is True
        assert final_spec.status == SpecStatus.MERGED
        assert (temp_repo / "app" / "fc_fix_001.py").is_file()


def test_scenario_7_depends_on_ordering(temp_repo: Path, runtime_store: RuntimeStore) -> None:
    _create_branch(temp_repo, "feat/train")
    cfg = load_config(temp_repo).model_copy(update={"max_concurrent_runs": 1})
    spec_store = FilesystemSpecStore(specs_root_path(temp_repo, cfg), repo_root=temp_repo)
    sandbox = GitWorktreeSandbox(temp_repo, protected_paths=cfg.protected_paths)
    host = LocalGitAdapter(temp_repo, runtime_store)
    engine = WorkflowEngine(
        repo_root=temp_repo,
        config=cfg,
        spec_store=spec_store,
        store=runtime_store,
        sandbox=sandbox,
        runner=MockRunner(),
        host=host,
    )

    upstream = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="base-step",
        title="Upstream foundation",
        target_branch="feat/train",
    )
    downstream = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="dependent-step",
        title="Downstream consumer",
        target_branch="feat/train",
        depends_on=[upstream.id],
    )
    spec_store.mark_ready(upstream.id)
    spec_store.mark_ready(downstream.id)

    # Attempting to run downstream directly before upstream merges does nothing
    assert engine.tick(spec_id=downstream.id) == []

    # First tick merges upstream (slot=1)
    first_batch = engine.tick()
    assert [r.spec_id for r in first_batch] == [upstream.id]
    assert first_batch[0].phase == RunPhase.MERGED

    # Second tick now unblocks and merges downstream
    second_batch = engine.tick()
    assert [r.spec_id for r in second_batch] == [downstream.id]
    assert second_batch[0].phase == RunPhase.MERGED


def test_scenario_8_startup_recovery_of_interrupted_runs(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    engine, spec_store, _ = _build_engine(temp_repo, runtime_store)

    spec_pre_pr = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="interrupted-coding",
        title="Interrupted before PR",
    )
    spec_store.set_status(spec_pre_pr.id, SpecStatus.ACTIVE)
    runtime_store.create_run(
        RunRecord(
            id="run-001",
            spec_id=spec_pre_pr.id,
            phase=RunPhase.CODING,
            branch_name="fc/FIX-001-interrupted-coding",
            target_branch="main",
            pr_number=None,
        )
    )

    spec_mid_pr = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="interrupted-review",
        title="Interrupted during review with open PR",
    )
    spec_store.set_status(spec_mid_pr.id, SpecStatus.ACTIVE)
    runtime_store.create_run(
        RunRecord(
            id="run-002",
            spec_id=spec_mid_pr.id,
            phase=RunPhase.IN_REVIEW,
            branch_name="fc/FIX-002-interrupted-review",
            target_branch="main",
            pr_number=7,
            pr_url="local://pr/7",
        )
    )

    recovered = engine.reconcile_interrupted_runs()
    assert len(recovered) == 2

    # Pre-PR run is aborted and its Spec returns safely to ready
    assert runtime_store.get_run("run-001").phase == RunPhase.ABORTED  # type: ignore[union-attr]
    assert spec_store.get_spec(spec_pre_pr.id).status == SpecStatus.READY

    # Mid-PR run pauses safely at needs_human with a recovery step and audit event
    run2 = runtime_store.get_run_detail("run-002")
    assert run2 is not None
    assert run2.phase == RunPhase.NEEDS_HUMAN
    assert any(step.kind == StepKind.RECOVERY for step in run2.steps)
    from forgecruise.projections import build_spec_views

    views = {v.id: v for v in build_spec_views(runtime_store, spec_store.list_specs())}
    assert views[spec_mid_pr.id].status == SpecStatus.NEEDS_HUMAN
    assert views[spec_mid_pr.id].active_gate == NeedsHumanGate.CIRCUIT_BREAKER_TRIPPED

    events = runtime_store.list_events()
    recovered_events = [evt for evt in events if evt.event_type == "run.recovered"]
    assert len(recovered_events) == 2


def test_frozen_delta_downgrades_out_of_scope_finding_and_converges_cleanly(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    _create_branch(temp_repo, "feat/delta-converge")
    runner = MockRunner(
        {
            "FIX-001": MockScenario(
                initial_files={
                    "app/a.py": "def calc() -> int:\n    return 1\n",
                    "app/b.py": "def helper() -> str:\n    return 'ok'\n",
                },
                autofix_files_by_round={
                    1: {"app/a.py": "def calc() -> int:\n    return 2\n"},
                },
                findings_by_round={
                    0: [
                        MockFindingSpec(
                            severity=FindingSeverity.MAJOR,
                            file_path="app/a.py",
                            line=2,
                            title="Wrong constant returned in calc()",
                            detail="Should return 2.",
                            evidence_trace="app/a.py:2 -> calc() -> returns 1 instead of 2",
                        )
                    ],
                    1: [
                        # Reviewer tries to move goalposts on untouched app/b.py
                        MockFindingSpec(
                            severity=FindingSeverity.MAJOR,
                            file_path="app/b.py",
                            line=1,
                            title="New speculative gripe on untouched file",
                            detail="Not in ledger and not modified by autofix delta.",
                        )
                    ],
                },
            )
        }
    )
    engine, spec_store, _ = _build_engine(temp_repo, runtime_store, runner)

    spec = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="delta-converge",
        title="Converge despite out-of-scope reviewer finding",
        target_branch="feat/delta-converge",
        allowed_paths=["app/"],
    )
    spec_store.mark_ready(spec.id)

    runs = engine.tick()
    assert len(runs) == 1
    assert runs[0].phase == RunPhase.MERGED
    assert runs[0].autofix_round == 1

    # Round 0 ran baseline DISCOVERY, Round 1 ran scoped follow-up DISCOVERY with delta files
    assert [(c.review_mode, c.scoped_followup) for c in runner.review_calls] == [
        (ReviewMode.DISCOVERY, False),
        (ReviewMode.DISCOVERY, True),
    ]
    assert runner.review_calls[1].delta_changed_files == ["app/a.py"]
    assert len(runner.review_calls[1].prior_findings) == 1

    # Audit trail persisted in SQLite preserves original_severity and disposition
    detail = runtime_store.get_run_detail(runs[0].id)
    assert detail is not None
    r1_findings = [f for f in detail.findings if f.round_num == 1]
    assert len(r1_findings) == 1
    assert r1_findings[0].severity == FindingSeverity.MINOR
    assert r1_findings[0].original_severity == FindingSeverity.MAJOR
    assert r1_findings[0].disposition == FindingDisposition.DOWNGRADED_OUT_OF_SCOPE


def test_stagnant_or_oscillating_findings_trip_circuit_breaker_early(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    _create_branch(temp_repo, "feat/early-stop")
    persistent = [
        MockFindingSpec(
            severity=FindingSeverity.MAJOR,
            file_path="app/fc_fix_001.py",
            line=1,
            title="Unresolved race condition",
            detail="Still missing lock.",
        )
    ]
    runner = MockRunner(
        {
            "FIX-001": MockScenario(
                findings_by_round={
                    0: persistent,
                    1: persistent,
                    2: persistent,
                }
            )
        }
    )
    engine, spec_store, _ = _build_engine(temp_repo, runtime_store, runner)

    spec = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="stagnant-loop",
        title="Early circuit breaker on stagnant review loop",
        target_branch="feat/early-stop",
    )
    spec_store.mark_ready(spec.id)

    runs = engine.tick()
    assert len(runs) == 1
    assert runs[0].phase == RunPhase.NEEDS_HUMAN
    assert runs[0].needs_human_gate == NeedsHumanGate.CIRCUIT_BREAKER_TRIPPED
    # Trips immediately after round 1 without wasting autofix round 2
    assert runs[0].autofix_round == 1
    assert "Convergence guard tripped" in runs[0].status_reason
    assert [(c.review_mode, c.scoped_followup) for c in runner.review_calls] == [
        (ReviewMode.DISCOVERY, False),
        (ReviewMode.DISCOVERY, True),
    ]


def test_readonly_snapshot_guard_trips_circuit_breaker_on_mutating_reviewer(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    _create_branch(temp_repo, "feat/readonly-guard")

    class RogueReviewRunner(MockRunner):
        def run_review(self, request: ReviewRequest) -> ReviewResult:
            (request.worktree_path / "app" / "rogue.py").write_text("X = 1\n", encoding="utf-8")
            return ReviewResult(summary="Looks fine", findings=[])

    engine, spec_store, _ = _build_engine(temp_repo, runtime_store, RogueReviewRunner())
    spec = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="rogue-reviewer",
        title="Catch worktree mutation during review",
        target_branch="feat/readonly-guard",
        allowed_paths=["app/"],
    )
    spec_store.mark_ready(spec.id)

    runs = engine.tick()
    assert len(runs) == 1
    assert runs[0].phase == RunPhase.NEEDS_HUMAN
    assert runs[0].needs_human_gate == NeedsHumanGate.CIRCUIT_BREAKER_TRIPPED
    assert "mutated read-only worktree" in runs[0].status_reason


def test_promotion_review_uses_frozen_delta_scope_and_converges(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    _create_branch(temp_repo, "feat/promo-delta")
    runner = MockRunner(
        {
            "FIX-001": MockScenario(
                initial_files={
                    "app/part_a.py": "A = 1\n",
                    "app/part_b.py": "B = 2\n",
                }
            ),
            "PROMOTE-001": MockScenario(
                autofix_files_by_round={1: {"app/part_a.py": "A = 10\n"}},
                findings_by_round={
                    0: [
                        MockFindingSpec(
                            severity=FindingSeverity.MAJOR,
                            file_path="app/part_a.py",
                            line=1,
                            title="A must be >= 10",
                            detail="Increase A.",
                        )
                    ],
                    1: [
                        MockFindingSpec(
                            severity=FindingSeverity.MAJOR,
                            file_path="app/part_b.py",
                            line=1,
                            title="Out-of-scope promotion gripe on untouched part_b",
                            detail="Should be downgraded by frozen-delta guard.",
                        )
                    ],
                },
            ),
        }
    )
    engine, spec_store, _ = _build_engine(temp_repo, runtime_store, runner)

    member = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="promo-member",
        title="Member change on integration branch",
        target_branch="feat/promo-delta",
        allowed_paths=["app/part_a.py", "app/part_b.py"],
    )
    spec_store.mark_ready(member.id)
    assert engine.tick()[0].phase == RunPhase.MERGED

    promo = spec_store.create_promotion_spec(
        promote_from="feat/promo-delta",
        target_branch="main",
    )
    spec_store.mark_ready(promo.id)

    runs = engine.tick(spec_id=promo.id)
    assert len(runs) == 1
    assert runs[0].phase == RunPhase.NEEDS_HUMAN
    assert runs[0].needs_human_gate == NeedsHumanGate.AWAITING_PR_APPROVAL
    assert runs[0].autofix_round == 1

    promo_reviews = [call for call in runner.review_calls if call.spec.id == promo.id]
    assert [(call.review_mode, call.scoped_followup) for call in promo_reviews] == [
        (ReviewMode.DISCOVERY, False),
        (ReviewMode.DISCOVERY, True),
    ]
    assert promo_reviews[1].delta_changed_files == ["app/part_a.py"]
    assert len(promo_reviews[1].prior_findings) == 1

    detail = runtime_store.get_run_detail(runs[0].id)
    assert detail is not None
    r1_findings = [f for f in detail.findings if f.round_num == 1]
    assert len(r1_findings) == 1
    assert r1_findings[0].severity == FindingSeverity.MINOR
    assert r1_findings[0].original_severity == FindingSeverity.MAJOR
    assert r1_findings[0].disposition == FindingDisposition.DOWNGRADED_OUT_OF_SCOPE


def test_skeptic_verifier_refutes_false_positive_merges_cleanly_and_records_telemetry(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    _create_branch(temp_repo, "feat/skeptic-clean")
    cfg = load_config(temp_repo).model_copy(
        update={
            "review_policy": ReviewPolicyConfig(skeptic_verifier_mode="blocking_only"),
        }
    )
    spec_store = FilesystemSpecStore(specs_root_path(temp_repo, cfg), repo_root=temp_repo)
    sandbox = GitWorktreeSandbox(temp_repo, protected_paths=cfg.protected_paths)
    host = LocalGitAdapter(temp_repo, runtime_store)

    runner = MockRunner(
        {
            "FIX-001": MockScenario(
                initial_files={
                    "app/parser.py": "def parse(raw: str) -> str:\n    return raw.strip()\n"
                },
                findings_by_round={
                    0: [
                        MockFindingSpec(
                            severity=FindingSeverity.MAJOR,
                            file_path="app/parser.py",
                            line=2,
                            title="False positive crash on None",
                            detail="Claims raw may be None even though caller enforces str.",
                        )
                    ]
                },
                verifier_verdicts_by_round={
                    0: [
                        FindingVerificationVerdict(
                            finding_id="run-001-converge-r0-f1",
                            confirmed=False,
                            rationale="Signature and caller guarantee non-null str.",
                        )
                    ]
                },
            )
        }
    )
    engine = WorkflowEngine(
        repo_root=temp_repo,
        config=cfg,
        spec_store=spec_store,
        store=runtime_store,
        sandbox=sandbox,
        runner=runner,
        host=host,
    )

    spec = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="skeptic-filter",
        title="Filter false positive blocking finding before autofix",
        target_branch="feat/skeptic-clean",
        allowed_paths=["app/"],
    )
    spec_store.mark_ready(spec.id)

    runs = engine.tick()
    assert len(runs) == 1
    assert runs[0].phase == RunPhase.MERGED
    assert runs[0].autofix_round == 0

    assert [c.review_mode for c in runner.review_calls] == [
        ReviewMode.DISCOVERY,
        ReviewMode.SKEPTIC_VERIFY,
    ]

    detail = runtime_store.get_run_detail(runs[0].id)
    assert detail is not None
    assert len(detail.findings) == 1
    assert detail.findings[0].severity == FindingSeverity.MINOR
    assert detail.findings[0].original_severity == FindingSeverity.MAJOR
    assert detail.findings[0].disposition == FindingDisposition.REFUTED_BY_VERIFIER

    events = runtime_store.list_events()
    skeptic_events = [evt for evt in events if evt.event_type == "review.skeptic_verified"]
    assert len(skeptic_events) == 1
    assert skeptic_events[0].payload["confirmed"] == 0
    assert skeptic_events[0].payload["refuted"] == 1

    telemetry = compute_telemetry(
        runtime_store.list_runs(), runtime_store.list_findings(runs[0].id)
    )
    assert telemetry.findings_refuted_count == 1
    assert telemetry.false_positive_filter_rate == 1.0
    assert telemetry.first_pass_review_rate == 1.0


def test_sharded_round0_surfaces_early_and_late_defects_then_converges(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    _create_branch(temp_repo, "feat/sharded-r0")
    cfg = load_config(temp_repo).model_copy(update={"review_policy": ReviewPolicyConfig()})
    spec_store = FilesystemSpecStore(specs_root_path(temp_repo, cfg), repo_root=temp_repo)
    sandbox = GitWorktreeSandbox(temp_repo, protected_paths=cfg.protected_paths)
    host = LocalGitAdapter(temp_repo, runtime_store)

    early_body = "\n".join(f"EARLY_{i} = {i}" for i in range(600)) + "\n"
    late_body = "\n".join(f"LATE_{i} = {i}" for i in range(600)) + "\n"
    runner = MockRunner(
        {
            "FIX-001": MockScenario(
                initial_files={
                    "app/early_mod/a.py": early_body,
                    "app/late_mod/z.py": late_body,
                },
                autofix_files_by_round={
                    1: {
                        "app/early_mod/a.py": early_body + "FIXED_EARLY = True\n",
                        "app/late_mod/z.py": late_body + "FIXED_LATE = True\n",
                    }
                },
                findings_by_round={
                    0: [
                        MockFindingSpec(
                            severity=FindingSeverity.MAJOR,
                            file_path="app/early_mod/a.py",
                            line=1,
                            title="Bug in early module",
                            detail="Fix early module.",
                        ),
                        MockFindingSpec(
                            severity=FindingSeverity.MAJOR,
                            file_path="app/late_mod/z.py",
                            line=1,
                            title="Bug in late module",
                            detail="Fix late module.",
                        ),
                    ],
                    1: [],
                },
            )
        }
    )
    engine = WorkflowEngine(
        repo_root=temp_repo,
        config=cfg,
        spec_store=spec_store,
        store=runtime_store,
        sandbox=sandbox,
        runner=runner,
        host=host,
    )

    spec = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="sharded-large-diff",
        title="Catch defects across early and late files in Round 0",
        target_branch="feat/sharded-r0",
        allowed_paths=["app/"],
    )
    spec_store.mark_ready(spec.id)

    runs = engine.tick()
    assert len(runs) == 1
    assert runs[0].phase == RunPhase.MERGED
    assert runs[0].autofix_round == 1

    r0_calls = [c for c in runner.review_calls if c.round_num == 0]
    r1_calls = [c for c in runner.review_calls if c.round_num == 1]
    assert len(r0_calls) == 1
    assert r0_calls[0].review_mode == ReviewMode.DISCOVERY
    assert r0_calls[0].scoped_followup is False
    assert {e.path for e in r0_calls[0].diff_manifest} == {
        "app/early_mod/a.py",
        "app/late_mod/z.py",
    }
    assert [(c.review_mode, c.scoped_followup) for c in r1_calls] == [
        (ReviewMode.DISCOVERY, True),
    ]

    detail = runtime_store.get_run_detail(runs[0].id)
    assert detail is not None
    r0_files = {f.file_path for f in detail.findings if f.round_num == 0}
    assert r0_files == {"app/early_mod/a.py", "app/late_mod/z.py"}


def test_coding_timeout_with_progress_continues_accumulates_ms_and_merges(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    _create_branch(temp_repo, "feat/timeout-progress")
    cfg = load_config(temp_repo).model_copy(
        update={"coding_timeout_sec": 1800, "max_coding_continuations": 2}
    )
    spec_store = FilesystemSpecStore(specs_root_path(temp_repo, cfg), repo_root=temp_repo)
    sandbox = GitWorktreeSandbox(temp_repo, protected_paths=cfg.protected_paths)
    host = LocalGitAdapter(temp_repo, runtime_store)
    runner = MockRunner(
        {
            "FIX-001": MockScenario(
                initial_files={"app/feature.py": "def value() -> int:\n    return 42\n"},
                coding_duration_ms=75,
                coding_timeouts_before_success=1,
                coding_timeout_writes_progress=True,
            )
        }
    )
    engine = WorkflowEngine(
        repo_root=temp_repo,
        config=cfg,
        spec_store=spec_store,
        store=runtime_store,
        sandbox=sandbox,
        runner=runner,
        host=host,
    )

    spec = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="timeout-with-progress",
        title="Continue after coding timeout with worktree progress",
        target_branch="feat/timeout-progress",
        allowed_paths=["app/"],
        coding_timeout_sec=1200,
    )
    spec_store.mark_ready(spec.id)

    runs = engine.tick()
    assert len(runs) == 1
    run = runs[0]
    assert run.phase == RunPhase.MERGED
    # Attempt 0 (timed out, 75ms) + Attempt 1 (succeeded, 75ms)
    assert run.coding_ms == 150
    assert len(runner.coding_calls) == 2

    req0, _ = runner.coding_calls[0]
    req1, _ = runner.coding_calls[1]
    assert req0.timeout_sec == 1200
    assert req0.continuation_attempt == 0
    assert req0.continuation_context == ""
    assert req1.timeout_sec == 1200
    assert req1.continuation_attempt == 1
    assert "app/feature.py" in req1.continuation_context

    cont_events = [
        ev
        for ev in runtime_store.list_events(since_id=0)
        if ev.event_type == "run.coding_continuation"
    ]
    assert len(cont_events) == 1
    assert cont_events[0].payload["continuation_attempt"] == 1
    assert cont_events[0].payload["max_continuations"] == 2
    assert cont_events[0].payload["timeout_sec"] == 1200
    assert cont_events[0].payload["changed_files_count"] == 1


def test_coding_timeout_zero_progress_stalls_immediately_to_gate3(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    _create_branch(temp_repo, "feat/timeout-stalled")
    runner = MockRunner(
        {
            "FIX-001": MockScenario(
                coding_duration_ms=60,
                coding_timeouts_before_success=2,
                coding_timeout_writes_progress=False,
            )
        }
    )
    engine, spec_store, _ = _build_engine(temp_repo, runtime_store, runner=runner)
    spec = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="timeout-stalled",
        title="Stalled agent must fail fast without continuation",
        target_branch="feat/timeout-stalled",
        allowed_paths=["app/"],
    )
    spec_store.mark_ready(spec.id)

    runs = engine.tick()
    assert len(runs) == 1
    run = runs[0]
    assert run.phase == RunPhase.NEEDS_HUMAN
    assert run.needs_human_gate == NeedsHumanGate.CIRCUIT_BREAKER_TRIPPED
    assert "stalled" in run.status_reason.lower()
    assert run.coding_ms == 60
    assert len(runner.coding_calls) == 1
    assert not any(
        ev.event_type == "run.coding_continuation" for ev in runtime_store.list_events(since_id=0)
    )


def test_coding_timeout_after_boundary_violation_triggers_gate2_without_continuation(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    _create_branch(temp_repo, "feat/timeout-boundary")
    runner = MockRunner(
        {
            "FIX-001": MockScenario(
                coding_duration_ms=55,
                coding_timeouts_before_success=2,
                coding_timeout_violates_boundary_path="tests/unauthorized.py",
            )
        }
    )
    engine, spec_store, _ = _build_engine(temp_repo, runtime_store, runner=runner)
    spec = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="timeout-boundary",
        title="Boundary violation on timed-out turn halts at Gate 2",
        target_branch="feat/timeout-boundary",
        allowed_paths=["app/"],
    )
    spec_store.mark_ready(spec.id)

    runs = engine.tick()
    assert len(runs) == 1
    run = runs[0]
    assert run.phase == RunPhase.NEEDS_HUMAN
    assert run.needs_human_gate == NeedsHumanGate.PATH_BOUNDARY_VIOLATION
    assert "tests/unauthorized.py" in run.status_reason
    assert len(runner.coding_calls) == 1
    assert not any(
        ev.event_type == "run.coding_continuation" for ev in runtime_store.list_events(since_id=0)
    )


def test_coding_timeout_budget_exhausted_and_zero_continuations_pause_cleanly(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    _create_branch(temp_repo, "feat/timeout-exhausted")
    cfg = load_config(temp_repo).model_copy(update={"max_coding_continuations": 1})
    spec_store = FilesystemSpecStore(specs_root_path(temp_repo, cfg), repo_root=temp_repo)
    sandbox = GitWorktreeSandbox(temp_repo, protected_paths=cfg.protected_paths)
    host = LocalGitAdapter(temp_repo, runtime_store)
    runner = MockRunner(
        {
            "FIX-001": MockScenario(
                initial_files={"app/slow.py": "X = 1\n"},
                coding_duration_ms=50,
                coding_timeouts_before_success=5,
                coding_timeout_writes_progress=True,
            ),
            "FIX-002": MockScenario(
                initial_files={"app/no_cont.py": "Y = 2\n"},
                coding_duration_ms=50,
                coding_timeouts_before_success=2,
                coding_timeout_writes_progress=True,
            ),
        }
    )
    engine = WorkflowEngine(
        repo_root=temp_repo,
        config=cfg,
        spec_store=spec_store,
        store=runtime_store,
        sandbox=sandbox,
        runner=runner,
        host=host,
    )

    spec1 = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="budget-exhausted",
        title="Exhaust continuation budget",
        target_branch="feat/timeout-exhausted",
        allowed_paths=["app/"],
    )
    spec_store.mark_ready(spec1.id)

    runs1 = engine.tick(spec_id=spec1.id)
    assert len(runs1) == 1
    assert runs1[0].phase == RunPhase.NEEDS_HUMAN
    assert runs1[0].needs_human_gate == NeedsHumanGate.CIRCUIT_BREAKER_TRIPPED
    assert "2 attempt(s)" in runs1[0].status_reason
    assert "1 changed file(s) preserved" in runs1[0].status_reason
    assert runs1[0].coding_ms == 100
    assert len([c for c in runner.coding_calls if c[0].spec.id == "FIX-001"]) == 2

    # Per-Spec override max_coding_continuations=0 restores single-turn fail-fast
    spec2 = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="zero-continuations",
        title="Disable continuation via per-Spec override",
        target_branch="feat/timeout-exhausted",
        allowed_paths=["app/"],
        max_coding_continuations=0,
    )
    spec_store.mark_ready(spec2.id)

    runs2 = engine.tick(spec_id=spec2.id)
    assert len(runs2) == 1
    assert runs2[0].phase == RunPhase.NEEDS_HUMAN
    assert runs2[0].needs_human_gate == NeedsHumanGate.CIRCUIT_BREAKER_TRIPPED
    assert "1 attempt(s)" in runs2[0].status_reason
    assert len([c for c in runner.coding_calls if c[0].spec.id == "FIX-002"]) == 1


def test_autofix_timeout_with_progress_continues_accumulates_autofix_ms_and_merges(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    _create_branch(temp_repo, "feat/autofix-timeout")
    runner = MockRunner(
        {
            "FIX-001": MockScenario(
                initial_files={
                    "app/calc.py": "def add(a: int, b: int) -> int:\n    return a - b\n"
                },
                autofix_files_by_round={
                    1: {"app/calc.py": "def add(a: int, b: int) -> int:\n    return a + b\n"}
                },
                findings_by_round={
                    0: [
                        MockFindingSpec(
                            severity=FindingSeverity.BLOCKER,
                            file_path="app/calc.py",
                            line=2,
                            title="Wrong operator",
                            detail="Should add, not subtract.",
                        )
                    ],
                    1: [],
                },
                coding_duration_ms=80,
                autofix_timeouts_by_round={1: 1},
                coding_timeout_writes_progress=True,
            )
        }
    )
    engine, spec_store, _ = _build_engine(temp_repo, runtime_store, runner=runner)
    spec = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="autofix-timeout-progress",
        title="Auto-fix timeout with progress continues and merges",
        target_branch="feat/autofix-timeout",
        allowed_paths=["app/"],
    )
    spec_store.mark_ready(spec.id)

    runs = engine.tick()
    assert len(runs) == 1
    run = runs[0]
    assert run.phase == RunPhase.MERGED
    assert run.autofix_round == 1
    assert run.coding_ms == 80
    # Auto-fix attempt 0 (timed out, 80ms) + attempt 1 (succeeded, 80ms)
    assert run.autofix_ms == 160
    autofix_calls = [req for req, _ in runner.coding_calls if req.is_autofix]
    assert [req.continuation_attempt for req in autofix_calls] == [0, 1]
    assert "app/calc.py" in autofix_calls[1].continuation_context


def test_non_timeout_coding_error_does_not_continue(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    _create_branch(temp_repo, "feat/non-timeout-error")

    class _ExplodingRunner(MockRunner):
        def run_coding(self, request, lessons):  # type: ignore[override]
            self.coding_calls.append((request, list(lessons)))
            target = request.worktree_path / "app/partial.py"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("X = 1\n", encoding="utf-8")
            raise RunnerExecutionError("missing API credentials")

    runner = _ExplodingRunner()
    engine, spec_store, _ = _build_engine(temp_repo, runtime_store, runner=runner)
    spec = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="non-timeout-error",
        title="Non-timeout error never continues",
        target_branch="feat/non-timeout-error",
        allowed_paths=["app/"],
    )
    spec_store.mark_ready(spec.id)

    runs = engine.tick()
    assert len(runs) == 1
    assert runs[0].phase == RunPhase.NEEDS_HUMAN
    assert runs[0].needs_human_gate == NeedsHumanGate.CIRCUIT_BREAKER_TRIPPED
    assert "missing API credentials" in runs[0].status_reason
    assert len(runner.coding_calls) == 1
    assert not any(
        ev.event_type == "run.coding_continuation" for ev in runtime_store.list_events(since_id=0)
    )


def test_per_spec_review_timeout_propagates_across_all_review_modes_with_strict_isolation(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    _create_branch(temp_repo, "feat/review-timeout-prop")
    cfg = load_config(temp_repo).model_copy(
        update={
            "review_timeout_sec": 600,
            "review_policy": ReviewPolicyConfig(
                skeptic_verifier_mode="blocking_only",
            ),
        }
    )
    spec_store = FilesystemSpecStore(specs_root_path(temp_repo, cfg), repo_root=temp_repo)
    sandbox = GitWorktreeSandbox(temp_repo, protected_paths=cfg.protected_paths)
    host = LocalGitAdapter(temp_repo, runtime_store)

    big_a = "\n".join(f"VAL_A_{i} = 'payload_a_{i:04d}'" for i in range(240)) + "\n"
    big_b = "\n".join(f"VAL_B_{i} = 'payload_b_{i:04d}'" for i in range(240)) + "\n"
    runner = MockRunner(
        {
            "FIX-001": MockScenario(
                initial_files={"app/mod_a/a.py": big_a, "app/mod_b/b.py": big_b},
                autofix_files_by_round={1: {"app/mod_a/a.py": big_a + "FIXED = True\n"}},
                findings_by_round={
                    0: [
                        MockFindingSpec(
                            severity=FindingSeverity.MAJOR,
                            file_path="app/mod_a/a.py",
                            line=1,
                            title="Real issue in mod_a",
                            detail="Needs fix.",
                        )
                    ],
                    1: [],
                },
            ),
            "FIX-002": MockScenario(
                initial_files={"app/small.py": "X = 1\n"},
                findings_by_round={0: []},
            ),
        }
    )
    engine = WorkflowEngine(
        repo_root=temp_repo,
        config=cfg,
        spec_store=spec_store,
        store=runtime_store,
        sandbox=sandbox,
        runner=runner,
        host=host,
    )

    # Spec 1 exercises SHARD + SKEPTIC_VERIFY (round 0) and DELTA_VERIFY (round 1) with override
    spec1 = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="review-timeout-sharded",
        title="Propagate per-spec review timeout across SHARD, SKEPTIC_VERIFY, DELTA_VERIFY",
        target_branch="feat/review-timeout-prop",
        allowed_paths=["app/"],
        review_timeout_sec=1350,
    )
    spec_store.mark_ready(spec1.id)
    runs1 = engine.tick(spec_id=spec1.id)
    assert len(runs1) == 1
    assert runs1[0].phase == RunPhase.MERGED

    spec1_calls = [c for c in runner.review_calls if c.spec.id == "FIX-001"]
    modes_seen = {c.review_mode for c in spec1_calls}
    assert {
        ReviewMode.DISCOVERY,
        ReviewMode.SKEPTIC_VERIFY,
    } <= modes_seen
    assert any(not c.scoped_followup for c in spec1_calls if c.review_mode == ReviewMode.DISCOVERY)
    assert any(c.scoped_followup for c in spec1_calls if c.review_mode == ReviewMode.DISCOVERY)
    assert all(c.timeout_sec == 1350 for c in spec1_calls)

    # Spec 2 exercises DISCOVERY review falling back to config.review_timeout_sec (600)
    spec2 = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="review-timeout-full",
        title="Propagate config review timeout into DISCOVERY review",
        target_branch="feat/review-timeout-prop",
        allowed_paths=["app/"],
    )
    spec_store.mark_ready(spec2.id)
    runs2 = engine.tick(spec_id=spec2.id)
    assert len(runs2) == 1
    assert runs2[0].phase == RunPhase.MERGED

    spec2_calls = [c for c in runner.review_calls if c.spec.id == "FIX-002"]
    assert len(spec2_calls) == 1
    assert spec2_calls[0].review_mode == ReviewMode.DISCOVERY
    assert spec2_calls[0].timeout_sec == 600

    # Strict Epistemic Isolation invariant across every captured ReviewRequest
    for req in runner.review_calls:
        assert not hasattr(req, "lessons")
        assert not hasattr(req, "session_ref")


def test_remote_ci_failure_with_passing_local_verify_forwards_logs_to_autofix_and_step(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    _create_branch(temp_repo, "feat/remote-ci-logs")

    class _RemoteCIFailOnceHost(LocalGitAdapter):
        def __init__(self, repo_root: Path, store: RuntimeStore) -> None:
            super().__init__(repo_root, store)
            self.pr_views = 0
            self.log_calls: list[tuple[int, str]] = []

        def get_pull_request(
            self, *, branch_name: str, pr_number: int | None = None
        ) -> PullRequestInfo | None:
            pr = super().get_pull_request(branch_name=branch_name, pr_number=pr_number)
            if pr is None:
                return None
            self.pr_views += 1
            if self.pr_views == 1:
                return pr.model_copy(
                    update={
                        "checks_status": CheckStatus.FAILED,
                        "checks_summary": (
                            "Failed checks: Backend, Web Console & Repository Hygiene"
                        ),
                    }
                )
            return pr.model_copy(
                update={
                    "checks_status": CheckStatus.PASSED,
                    "checks_summary": "1 check(s) green",
                }
            )

        def get_failed_checks_log(
            self, *, pr_number: int, head_sha: str, max_bytes: int = 12288
        ) -> str:
            _ = max_bytes
            self.log_calls.append((pr_number, head_sha))
            return (
                "[GitHub Actions run 4242 failed log]\n"
                "FAILED tests/test_ci.py::test_git_256 - exit status 128\n"
                "##[error]Process completed with exit code 1."
            )

    cfg = load_config(temp_repo).model_copy(
        update={"default_verify_cmd": "python3 -c \"print('137 passed in 1.23s')\""}
    )
    spec_store = FilesystemSpecStore(specs_root_path(temp_repo, cfg), repo_root=temp_repo)
    sandbox = GitWorktreeSandbox(temp_repo, protected_paths=cfg.protected_paths)
    host = _RemoteCIFailOnceHost(temp_repo, runtime_store)
    runner = MockRunner(
        {
            "FIX-001": MockScenario(
                initial_files={"app/feature.py": "VAL = 1\n"},
                autofix_files_by_round={1: {"app/feature.py": "VAL = 2\n"}},
            )
        }
    )
    engine = WorkflowEngine(
        repo_root=temp_repo,
        config=cfg,
        spec_store=spec_store,
        store=runtime_store,
        sandbox=sandbox,
        runner=runner,
        host=host,
    )

    spec = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="remote-ci-surface",
        title="Surface remote CI failure logs even when local verify passes",
        target_branch="feat/remote-ci-logs",
        allowed_paths=["app/"],
    )
    spec_store.mark_ready(spec.id)

    runs = engine.tick()
    assert len(runs) == 1
    assert runs[0].phase == RunPhase.MERGED
    assert runs[0].autofix_round == 1
    assert len(host.log_calls) == 1

    # Verify step 0 excerpt carries remote CI failure details instead of passing local stdout
    detail = runtime_store.get_run_detail(runs[0].id)
    assert detail is not None
    failed_verify_steps = [
        s for s in detail.steps if s.kind == StepKind.VERIFY and s.status == StepStatus.FAILED
    ]
    assert len(failed_verify_steps) == 1
    excerpt = failed_verify_steps[0].output_excerpt
    assert "[Remote CI checks failed" in excerpt
    assert "Failed checks: Backend, Web Console & Repository Hygiene" in excerpt
    assert "FAILED tests/test_ci.py::test_git_256" in excerpt
    assert "137 passed" not in excerpt

    # Auto-Fix round 1 received remote CI failure summary + log in verify_failure_output
    autofix_reqs = [req for req, _ in runner.coding_calls if req.is_autofix]
    assert len(autofix_reqs) == 1
    assert "[Remote CI checks failed" in autofix_reqs[0].verify_failure_output
    assert "FAILED tests/test_ci.py::test_git_256" in autofix_reqs[0].verify_failure_output
    assert "137 passed" not in autofix_reqs[0].verify_failure_output


def test_verify_autofix_zero_worktree_changes_trips_gate3_immediately(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    _create_branch(temp_repo, "feat/verify-zero-diff")

    class _NoOpVerifyAutofixRunner(MockRunner):
        def run_coding(self, request: CodingRequest, lessons: list[Lesson]) -> CodingResult:
            if request.is_autofix:
                self.coding_calls.append((request, list(lessons)))
                return CodingResult(
                    summary="No changes made during autofix",
                    output_log="Could not reproduce locally",
                    duration_ms=25,
                )
            return super().run_coding(request, lessons)

    cfg = load_config(temp_repo).model_copy(
        update={
            "max_autofix_rounds": 3,
            "default_verify_cmd": "python3 -c \"import sys; print('FAILED test_a'); sys.exit(1)\"",
        }
    )
    spec_store = FilesystemSpecStore(specs_root_path(temp_repo, cfg), repo_root=temp_repo)
    sandbox = GitWorktreeSandbox(temp_repo, protected_paths=cfg.protected_paths)
    host = LocalGitAdapter(temp_repo, runtime_store)
    runner = _NoOpVerifyAutofixRunner(
        {"FIX-001": MockScenario(initial_files={"app/mod.py": "X = 1\n"})}
    )
    engine = WorkflowEngine(
        repo_root=temp_repo,
        config=cfg,
        spec_store=spec_store,
        store=runtime_store,
        sandbox=sandbox,
        runner=runner,
        host=host,
    )

    spec = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="zero-diff-autofix",
        title="Zero-diff verify autofix must trip Gate 3 immediately",
        target_branch="feat/verify-zero-diff",
        allowed_paths=["app/"],
    )
    spec_store.mark_ready(spec.id)

    runs = engine.tick()
    assert len(runs) == 1
    run = runs[0]
    assert run.phase == RunPhase.NEEDS_HUMAN
    assert run.needs_human_gate == NeedsHumanGate.CIRCUIT_BREAKER_TRIPPED
    assert run.autofix_round == 1
    assert "zero worktree changes" in run.status_reason.lower()
    # Initial coding + 1 autofix only (never burned rounds 2 or 3)
    assert len(runner.coding_calls) == 2


def test_verify_ci_failure_governed_by_max_autofix_rounds_not_regex_fingerprint(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    """Distinct verify/CI Auto-Fix retries are bounded by `max_autofix_rounds`, never regex FP."""
    _create_branch(temp_repo, "feat/verify-repeat-fp")

    class _AlwaysFailingRemoteCIHost(LocalGitAdapter):
        def __init__(self, repo_root: Path, store: RuntimeStore) -> None:
            super().__init__(repo_root, store)
            self.calls = 0

        def get_pull_request(
            self, *, branch_name: str, pr_number: int | None = None
        ) -> PullRequestInfo | None:
            pr = super().get_pull_request(branch_name=branch_name, pr_number=pr_number)
            if pr is None:
                return None
            return pr.model_copy(
                update={
                    "checks_status": CheckStatus.FAILED,
                    "checks_summary": "Failed checks: verify",
                }
            )

        def get_failed_checks_log(
            self, *, pr_number: int, head_sha: str, max_bytes: int = 12288
        ) -> str:
            _ = (pr_number, head_sha, max_bytes)
            self.calls += 1
            return (
                f"[GitHub Actions run {5000 + self.calls} failed log]\n"
                "FAILED tests/test_stable.py::test_invariant\n"
                "AssertionError: mismatch"
            )

    cfg = load_config(temp_repo).model_copy(
        update={
            "max_autofix_rounds": 3,
            "default_verify_cmd": "python3 -c \"print('local ok')\"",
        }
    )
    spec_store = FilesystemSpecStore(specs_root_path(temp_repo, cfg), repo_root=temp_repo)
    sandbox = GitWorktreeSandbox(temp_repo, protected_paths=cfg.protected_paths)
    host = _AlwaysFailingRemoteCIHost(temp_repo, runtime_store)
    runner = MockRunner(
        {
            "FIX-001": MockScenario(
                initial_files={"app/mod.py": "V = 0\n"},
                autofix_files_by_round={
                    1: {"app/mod.py": "V = 1\n"},
                    2: {"app/mod.py": "V = 2\n"},
                    3: {"app/mod.py": "V = 3\n"},
                },
            )
        }
    )
    engine = WorkflowEngine(
        repo_root=temp_repo,
        config=cfg,
        spec_store=spec_store,
        store=runtime_store,
        sandbox=sandbox,
        runner=runner,
        host=host,
    )

    spec = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="repeat-verify-fp",
        title="Distinct verify autofix attempts run up to max_autofix_rounds",
        target_branch="feat/verify-repeat-fp",
        allowed_paths=["app/"],
    )
    spec_store.mark_ready(spec.id)

    runs = engine.tick(spec_id=spec.id)
    assert len(runs) == 1
    run = runs[0]
    assert run.phase == RunPhase.NEEDS_HUMAN
    assert run.needs_human_gate == NeedsHumanGate.CIRCUIT_BREAKER_TRIPPED
    # All 3 distinct Auto-Fix rounds run before tripping the circuit breaker (not aborted at r1)
    assert run.autofix_round == 3
    assert "circuit breaker tripped" in run.status_reason.lower()
    assert len(runner.coding_calls) == 4

    # Legitimate alternative fix succeeding on round 2 converges even when r0 & r1 hit same error
    _create_branch(temp_repo, "feat/verify-alt-fix")
    verify_cmd = "python3 -B -c \"from app.alt import VAL; assert VAL == 2, 'still wrong'\""
    cfg2 = cfg.model_copy(update={"max_autofix_rounds": 2, "default_verify_cmd": verify_cmd})
    runner2 = MockRunner(
        {
            "FIX-002": MockScenario(
                initial_files={"app/alt.py": "VAL = 0\n"},
                autofix_files_by_round={
                    1: {"app/alt.py": "VAL = 1\n"},
                    2: {"app/alt.py": "VAL = 2\n"},
                },
            )
        }
    )
    engine2 = WorkflowEngine(
        repo_root=temp_repo,
        config=cfg2,
        spec_store=spec_store,
        store=runtime_store,
        sandbox=sandbox,
        runner=runner2,
        host=LocalGitAdapter(temp_repo, runtime_store),
    )
    spec2 = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="verify-alt-fix",
        title="Alternative fix on round 2 converges after identical r0/r1 verify error",
        target_branch="feat/verify-alt-fix",
        allowed_paths=["app/"],
        verify_cmd=verify_cmd,
    )
    spec_store.mark_ready(spec2.id)
    runs2 = engine2.tick(spec_id=spec2.id)
    assert len(runs2) == 1
    assert runs2[0].phase == RunPhase.MERGED
    assert runs2[0].autofix_round == 2


def test_solo_mode_skips_duplicate_review_and_verify_when_profiles_match(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    _create_branch(temp_repo, "feat/solo-zero-dup")
    cfg = load_config(temp_repo)
    spec_store = FilesystemSpecStore(specs_root_path(temp_repo, cfg), repo_root=temp_repo)
    sandbox = GitWorktreeSandbox(temp_repo, protected_paths=cfg.protected_paths)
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
    )

    spec = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="solo-fast-path",
        title="Zero duplicate review or verify on same commit in solo mode",
        target_branch="feat/solo-zero-dup",
        allowed_paths=["app/"],
    )
    spec_store.mark_ready(spec.id)

    runs = engine.tick()
    assert len(runs) == 1
    assert runs[0].phase == RunPhase.MERGED
    assert len(runner.review_calls) == 1
    detail = runtime_store.get_run_detail(runs[0].id)
    assert detail is not None
    assert sum(1 for step in detail.steps if step.kind == StepKind.REVIEW) == 1
    assert sum(1 for step in detail.steps if step.kind == StepKind.VERIFY) == 1

    # Distinct converge_verify_cmd triggers authoritative Converge review & verify
    cfg_distinct = cfg.model_copy(
        update={
            "dispatch_verify_cmd": "python3 -c \"print('dispatch-fast')\"",
            "converge_verify_cmd": "pytest -q",
        }
    )
    runner2 = MockRunner()
    engine2 = WorkflowEngine(
        repo_root=temp_repo,
        config=cfg_distinct,
        spec_store=spec_store,
        store=runtime_store,
        sandbox=sandbox,
        runner=runner2,
        host=host,
    )
    spec2 = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="distinct-converge-verify",
        title="Run authoritative converge when verify profile differs",
        target_branch="feat/solo-zero-dup",
        allowed_paths=["app/"],
    )
    spec_store.mark_ready(spec2.id)

    runs2 = engine2.tick(spec_id=spec2.id)
    assert len(runs2) == 1
    assert runs2[0].phase == RunPhase.MERGED
    assert len(runner2.review_calls) == 2
    detail2 = runtime_store.get_run_detail(runs2[0].id)
    assert detail2 is not None
    assert sum(1 for step in detail2.steps if step.kind == StepKind.VERIFY) == 2


def test_round1_split_ledger_audit_and_delta_attack_catches_regression_and_converges_round2(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    """End-to-end [A] -> [B] -> [] convergence with 0 lessons injected into every review step."""

    _create_branch(temp_repo, "feat/fix-004-e2e")
    runner = MockRunner(
        {
            "FIX-001": MockScenario(
                initial_files={"app/merge_guard.py": "def land() -> str:\n    return 'bug_a'\n"},
                autofix_files_by_round={
                    1: {"app/merge_guard.py": "def land() -> str:\n    return 'bug_b'\n"},
                    2: {"app/merge_guard.py": "def land() -> str:\n    return 'verified'\n"},
                },
                findings_by_round={
                    0: [
                        MockFindingSpec(
                            severity=FindingSeverity.BLOCKER,
                            file_path="app/merge_guard.py",
                            line=2,
                            title="Round-0 blocker A",
                            detail="Initial defect A.",
                        )
                    ],
                    1: [
                        MockFindingSpec(
                            severity=FindingSeverity.BLOCKER,
                            file_path="app/merge_guard.py",
                            line=2,
                            title="Round-1 regression B",
                            detail="Round-1 repair introduced regression B.",
                            evidence_trace="app/merge_guard.py:2 -> land() -> returns bug_b",
                        )
                    ],
                    2: [],
                },
            )
        }
    )
    engine, spec_store, _ = _build_engine(temp_repo, runtime_store, runner)
    spec = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="fix-004-e2e-a-b-clean",
        title="Catch Round-1 regression via scoped discovery and converge in Round 2",
        target_branch="feat/fix-004-e2e",
        allowed_paths=["app/"],
    )
    spec_store.mark_ready(spec.id)

    runs = engine.tick()
    assert len(runs) == 1
    assert runs[0].phase == RunPhase.MERGED
    assert runs[0].autofix_round == 2
    assert [(c.review_mode, c.scoped_followup) for c in runner.review_calls] == [
        (ReviewMode.DISCOVERY, False),
        (ReviewMode.DISCOVERY, True),
        (ReviewMode.DISCOVERY, True),
    ]

    detail = runtime_store.get_run_detail(runs[0].id)
    assert detail is not None
    review_steps = [step for step in detail.steps if step.kind == StepKind.REVIEW]
    assert len(review_steps) == 3
    assert all(step.lessons_injected == [] for step in review_steps)


def test_fix_006_truncation_final_blocker_audit_catches_missed_blocker_and_converges(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    """Prior Tier-1 truncation triggers one-time FINAL_BLOCKER_AUDIT -> autofix -> clean merge."""
    _create_branch(temp_repo, "feat/fix-006-trunc")
    cfg = load_config(temp_repo).model_copy(
        update={
            "max_autofix_rounds": 2,
            "review_policy": ReviewPolicyConfig(
                final_audit_on_truncation=True,
                skeptic_verifier_mode="off",
            ),
        }
    )
    spec_store = FilesystemSpecStore(specs_root_path(temp_repo, cfg), repo_root=temp_repo)
    sandbox = GitWorktreeSandbox(temp_repo, protected_paths=cfg.protected_paths)

    class _RecordingHost(LocalGitAdapter):
        def __init__(self, repo_root: Path, store: RuntimeStore) -> None:
            super().__init__(repo_root, store)
            self.comments: list[tuple[int, str]] = []

        def post_comment(self, *, pr_number: int, body: str) -> None:
            self.comments.append((pr_number, body))
            super().post_comment(pr_number=pr_number, body=body)

    host = _RecordingHost(temp_repo, runtime_store)
    big_file = "\n".join(f"CONST_{i:04d} = '{'v' * 70}'" for i in range(420)) + "\n"

    def _trunc_audit_handler(req: ReviewRequest) -> ReviewResult:
        from forgecruise.models import ReviewFinding

        if req.round_num == 0:
            return ReviewResult(
                summary="Found blocker in large_mod.py with residual truncation",
                findings=[
                    ReviewFinding(
                        id=f"{req.run_id}-r0-f1",
                        run_id=req.run_id,
                        round_num=req.round_num,
                        severity=FindingSeverity.BLOCKER,
                        category="correctness",
                        file_path="app/large_mod.py",
                        line=422,
                        title="Missed blocker in omitted tail of large_mod.py",
                        detail="dangerous() returns 0 instead of 1.",
                        evidence_trace="app/large_mod.py:422 -> dangerous() -> returns 0",
                    )
                ],
                diff_coverage_ratio=0.5,
                tier1_coverage_ratio=0.5,
                truncated_bytes=4096,
                tier1_truncated_bytes=4096,
                truncated_files=["app/large_mod.py"],
            )
        return ReviewResult(
            summary="Resolved; clean",
            findings=[],
            resolved_finding_ids=[f.id for f in req.prior_findings],
        )

    runner = MockRunner(
        {
            "FIX-001": MockScenario(
                initial_files={
                    "app/large_mod.py": big_file + "def dangerous() -> int:\n    return 0\n"
                },
                autofix_files_by_round={
                    1: {
                        "app/large_mod.py": big_file + "def dangerous() -> int:\n    return 1\n",
                    }
                },
                review_handler=_trunc_audit_handler,
            )
        }
    )
    engine = WorkflowEngine(
        repo_root=temp_repo,
        config=cfg,
        spec_store=spec_store,
        store=runtime_store,
        sandbox=sandbox,
        runner=runner,
        host=host,
    )
    spec = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="trunc-final-audit",
        title="Catch missed blocker after Tier-1 truncation",
        target_branch="feat/fix-006-trunc",
        allowed_paths=["app/"],
    )
    spec_store.mark_ready(spec.id)

    runs = engine.tick(spec_id=spec.id)
    assert len(runs) == 1
    run = runs[0]
    assert run.phase == RunPhase.MERGED
    assert run.autofix_round == 1

    # Unified DISCOVERY runs Round 0 baseline + Round 1 scoped follow-up (0 FINAL_BLOCKER_AUDIT)
    assert [(c.review_mode, c.scoped_followup) for c in runner.review_calls] == [
        (ReviewMode.DISCOVERY, False),
        (ReviewMode.DISCOVERY, True),
    ]
    # Round 0 emitted ZERO provisional clean PR comment before reporting the blocker
    r0_comments = [body for _pr, body in host.comments if "[Round 0 " in body]
    assert len(r0_comments) == 1
    assert "passed" not in r0_comments[0].lower()
    assert "blocker" in r0_comments[0].lower()

    detail = runtime_store.get_run_detail(run.id)
    assert detail is not None
    review_steps = [s for s in detail.steps if s.kind == StepKind.REVIEW]
    assert len(review_steps) == 2
    assert all(step.lessons_injected == [] for step in review_steps)
    from forgecruise.models import FinalAuditStatus

    audit_state = runtime_store.get_review_audit_state(run.id)
    assert audit_state.had_tier1_truncation is True
    assert audit_state.final_audit_status == FinalAuditStatus.NOT_REQUIRED
    assert runtime_store.verification_matches(
        run.id, engine.runtime.verification_fingerprint(spec, run.head_sha, "converge")
    )


def test_full_run_renders_honest_two_phase_structured_pr_body_and_handles_refresh_error(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    from forgecruise.config import PrReportConfig
    from forgecruise.pr_report import validate_pr_body
    from forgecruise.runners._protocol import build_review_prompt

    class _NotesMockRunner(MockRunner):
        def run_coding(self, request: CodingRequest, lessons: list[Lesson]) -> CodingResult:
            res = super().run_coding(request, lessons)
            notes_block = (
                "Implemented requested change.\n\n"
                "```forgecruise-pr-notes\n"
                '{"eli5": "Adds a clean helper for structured PR verification.", '
                '"problem_and_why": "Ensures reviewers see concrete verification evidence.", '
                '"what_changed": ["Added helper module"], '
                '"performance": "None, because helper only runs once per PR.", '
                '"risk_notes": "Scoped to app/ only.", '
                '"unverified": ["Live GitHub App webhook"]}\n'
                "```\n"
            )
            return res.model_copy(update={"output_log": notes_block})

    class _RecordingHost(LocalGitAdapter):
        def __init__(
            self, repo_root: Path, store: RuntimeStore, *, fail_refresh: bool = False
        ) -> None:
            super().__init__(repo_root, store)
            self.fail_refresh = fail_refresh
            self.pr_sync_calls: list[tuple[str, bool]] = []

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
            if not force_push:
                assert refresh_number is not None
            self.pr_sync_calls.append((body, force_push))
            if self.fail_refresh and not force_push:
                raise RuntimeError("transient host 503 during PR body refresh")
            return super().ensure_pull_request(
                spec=spec,
                branch_name=branch_name,
                target_branch=target_branch,
                head_sha=head_sha,
                body=body,
                force_push=force_push,
                refresh_number=refresh_number,
            )

    cfg = load_config(temp_repo)
    spec_store = FilesystemSpecStore(specs_root_path(temp_repo, cfg), repo_root=temp_repo)
    sandbox = GitWorktreeSandbox(temp_repo, protected_paths=cfg.protected_paths)
    host = _RecordingHost(temp_repo, runtime_store)
    runner = _NotesMockRunner()
    engine = WorkflowEngine(
        repo_root=temp_repo,
        config=cfg,
        spec_store=spec_store,
        store=runtime_store,
        sandbox=sandbox,
        runner=runner,
        host=host,
    )

    spec = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="structured-pr-full",
        title="Verify two-phase structured PR rendering",
        target_branch="main",
        allowed_paths=["app/"],
    )
    spec_store.mark_ready(spec.id)

    runs = engine.tick(spec_id=spec.id)
    assert len(runs) == 1
    run = runs[0]
    assert run.phase == RunPhase.NEEDS_HUMAN
    assert run.needs_human_gate == NeedsHumanGate.AWAITING_PR_APPROVAL
    assert run.pr_number is not None

    # Pre-review sync (force_push=True) had honest Pending state; post-convergence refresh
    # (force_push=False) updated PR body to Passed without re-pushing!
    assert len(host.pr_sync_calls) == 2
    pre_body, pre_force = host.pr_sync_calls[0]
    final_body, final_force = host.pr_sync_calls[1]
    assert pre_force is True
    assert final_force is False

    assert validate_pr_body(pre_body).ok is True, validate_pr_body(pre_body).errors
    assert validate_pr_body(final_body).ok is True, validate_pr_body(final_body).errors
    assert "Pending" in pre_body
    assert "**Local verification:** Passed" in final_body
    assert "**Independent Review:** Passed" in final_body
    assert "0 Lessons injected" in final_body
    assert "Adds a clean helper for structured PR verification." in final_body
    assert "<!--" not in final_body

    # Epistemic Reviewer Isolation: zero lessons and zero coding PR notes in review prompt
    detail = runtime_store.get_run_detail(run.id)
    assert detail is not None
    review_steps = [s for s in detail.steps if s.kind == StepKind.REVIEW]
    assert review_steps and all(s.lessons_injected == [] for s in review_steps)
    assert len(runner.review_calls) == 1
    review_prompt = build_review_prompt(runner.review_calls[0])
    assert "Adds a clean helper for structured PR verification." not in review_prompt
    assert "forgecruise-pr-notes" not in review_prompt

    # Transient PR body refresh failure must NOT pause a passed run; appends event instead
    _create_branch(temp_repo, "feat/refresh-err")
    failing_host = _RecordingHost(temp_repo, runtime_store, fail_refresh=True)
    engine_err = WorkflowEngine(
        repo_root=temp_repo,
        config=cfg.model_copy(update={"pr_report": PrReportConfig()}),
        spec_store=spec_store,
        store=runtime_store,
        sandbox=sandbox,
        runner=_NotesMockRunner(),
        host=failing_host,
    )
    spec2 = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="refresh-nonfatal",
        title="Verify transient PR refresh failure is non-fatal",
        target_branch="feat/refresh-err",
        allowed_paths=["app/"],
    )
    spec_store.mark_ready(spec2.id)
    runs2 = engine_err.tick(spec_id=spec2.id)
    assert len(runs2) == 1
    assert runs2[0].phase == RunPhase.MERGED
    events = runtime_store.list_events(since_id=0)
    assert any(
        ev.event_type == "pr.body_refresh_failed" and ev.spec_id == spec2.id for ev in events
    )


def test_post_convergence_pr_body_reports_zero_blocking_after_autofix_resolves_round0_findings(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    from forgecruise.pr_report import validate_pr_body

    class _RecordingHost(LocalGitAdapter):
        def __init__(self, repo_root: Path, store: RuntimeStore) -> None:
            super().__init__(repo_root, store)
            self.pr_sync_calls: list[tuple[str, bool]] = []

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
            if not force_push:
                assert refresh_number is not None
            self.pr_sync_calls.append((body, force_push))
            return super().ensure_pull_request(
                spec=spec,
                branch_name=branch_name,
                target_branch=target_branch,
                head_sha=head_sha,
                body=body,
                force_push=force_push,
                refresh_number=refresh_number,
            )

    cfg = load_config(temp_repo)
    spec_store = FilesystemSpecStore(specs_root_path(temp_repo, cfg), repo_root=temp_repo)
    sandbox = GitWorktreeSandbox(temp_repo, protected_paths=cfg.protected_paths)
    host = _RecordingHost(temp_repo, runtime_store)
    # Round 0 emits 1 blocking finding, Auto-Fix resolves it, round 1 passes cleanly.
    spec = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="autofix-clears-blocking",
        title="Verify post-autofix PR body reports zero blocking findings",
        target_branch="main",
        allowed_paths=["app/"],
    )
    spec_store.mark_ready(spec.id)
    runner = MockRunner(
        {
            spec.id: MockScenario(
                initial_files={
                    "app/calc.py": "def add(a: int, b: int) -> int:\n    return a - b\n"
                },
                autofix_files_by_round={
                    1: {"app/calc.py": "def add(a: int, b: int) -> int:\n    return a + b\n"}
                },
                findings_by_round={
                    0: [
                        MockFindingSpec(
                            severity=FindingSeverity.BLOCKER,
                            title="Incorrect operator in add()",
                            detail="Subtraction used instead of addition.",
                            file_path="app/calc.py",
                            line=2,
                        )
                    ],
                    1: [],
                },
            )
        }
    )
    engine = WorkflowEngine(
        repo_root=temp_repo,
        config=cfg,
        spec_store=spec_store,
        store=runtime_store,
        sandbox=sandbox,
        runner=runner,
        host=host,
    )

    runs = engine.tick(spec_id=spec.id)
    assert len(runs) == 1
    assert runs[0].phase == RunPhase.NEEDS_HUMAN
    assert runs[0].needs_human_gate == NeedsHumanGate.AWAITING_PR_APPROVAL

    # Last ensure_pull_request call is the post-convergence refresh (`force_push=False`).
    final_body, final_force = host.pr_sync_calls[-1]
    assert final_force is False
    assert validate_pr_body(final_body).ok is True, validate_pr_body(final_body).errors
    assert "**Independent Review:** Passed (2 round(s), 1 auto-fix round(s))" in final_body
    assert "**Findings summary:** 0 blocking, 0 non-blocking" in final_body


def test_conflict_attempts_durable_across_crash_retry_round_cap_and_stagnation(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    """Durable conflict attempts survive crash+retry, enforcing round cap and stagnation."""
    from forgecruise.engine._coding import SpecImmutabilityGuard
    from forgecruise.engine._conflict_resolve import (
        CONFLICT_ATTEMPT_EVENT,
        replay_conflict_attempts,
        resolve_merge_conflict,
    )
    from forgecruise.models import HandoffStage, RunStage

    def _git(repo: Path, *args: str) -> str:
        return subprocess.run(
            ["/usr/bin/git", "-c", "core.hooksPath=/dev/null", *args],
            cwd=repo,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    _create_branch(temp_repo, "feat/durable-conf")
    _git(temp_repo, "checkout", "feat/durable-conf")
    (temp_repo / "app" / "dur.py").write_text("D = 0\n", encoding="utf-8")
    _git(temp_repo, "add", "app/dur.py")
    _git(temp_repo, "commit", "-m", "seed dur")
    _git(temp_repo, "checkout", "-b", "fc/FIX-001-durable")
    (temp_repo / "app" / "dur.py").write_text("D = 1\n", encoding="utf-8")
    _git(temp_repo, "add", "app/dur.py")
    _git(temp_repo, "commit", "-m", "ours dur")
    h_sha = _git(temp_repo, "rev-parse", "HEAD")
    _git(temp_repo, "checkout", "feat/durable-conf")
    (temp_repo / "app" / "dur.py").write_text("D = 2\n", encoding="utf-8")
    _git(temp_repo, "add", "app/dur.py")
    _git(temp_repo, "commit", "-m", "theirs dur 1")
    t1 = _git(temp_repo, "rev-parse", "HEAD")
    _git(temp_repo, "checkout", "main")

    cfg = load_config(temp_repo).model_copy(
        update={"auto_resolve_conflicts": True, "max_conflict_resolve_rounds": 2}
    )
    spec_store = FilesystemSpecStore(specs_root_path(temp_repo, cfg), repo_root=temp_repo)
    sandbox = GitWorktreeSandbox(temp_repo, protected_paths=cfg.protected_paths)
    host = LocalGitAdapter(temp_repo, runtime_store)
    engine = WorkflowEngine(
        repo_root=temp_repo,
        config=cfg,
        spec_store=spec_store,
        store=runtime_store,
        sandbox=sandbox,
        runner=MockRunner(),
        host=host,
    )
    spec = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="durable",
        title="Durable conflict attempt accounting",
        target_branch="feat/durable-conf",
        allowed_paths=["app/dur.py"],
    )
    spec_store.mark_ready(spec.id)
    guard = SpecImmutabilityGuard(spec_store, spec)
    wt, _base = sandbox.checkout_existing_branch(spec.id, "fc/FIX-001-durable", "feat/durable-conf")

    llm_calls = 0

    class _CrashingRunner(MockRunner):
        def run_coding(
            self, request: CodingRequest, lessons: list[Lesson], **_kw: object
        ) -> CodingResult:
            nonlocal llm_calls
            llm_calls += 1
            raise RuntimeError("simulated mid-LLM process crash")

    try:
        # Attempt 1: crashes during LLM -> attempt event STILL durably persisted!
        run1 = runtime_store.create_run(
            RunRecord(
                id=runtime_store.next_run_id(),
                spec_id=spec.id,
                phase=RunPhase.VERIFYING,
                stage=RunStage.CONVERGE,
                branch_name="fc/FIX-001-durable",
                target_branch="feat/durable-conf",
                head_sha=h_sha,
            )
        )
        res1 = resolve_merge_conflict(
            engine.runtime,
            spec=spec,
            eval_spec=spec,
            run=run1,
            worktree_path=wt,
            target_sha=t1,
            head_sha=h_sha,
            round_num=0,
            active_lessons=[],
            immutability_guard=guard,
            coding_runner=_CrashingRunner(),
            stage="converge",
            handoff_stage=HandoffStage.CONVERGE,
        )
        assert res1.resolved is False
        assert llm_calls == 1
        assert (
            len(
                replay_conflict_attempts(
                    engine.runtime, spec_id=spec.id, branch_name="fc/FIX-001-durable"
                )
            )
            == 1
        )

        # Retry spec (new run-002): SAME (t1, ["app/dur.py"]) with zero tree progress -> stagnation!
        engine.retry_spec(spec.id)
        wt, _base = sandbox.checkout_existing_branch(
            spec.id, "fc/FIX-001-durable", "feat/durable-conf"
        )
        run2 = runtime_store.create_run(
            RunRecord(
                id=runtime_store.next_run_id(),
                spec_id=spec.id,
                phase=RunPhase.VERIFYING,
                stage=RunStage.CONVERGE,
                branch_name="fc/FIX-001-durable",
                target_branch="feat/durable-conf",
                head_sha=h_sha,
            )
        )
        res_stag = resolve_merge_conflict(
            engine.runtime,
            spec=spec,
            eval_spec=spec,
            run=run2,
            worktree_path=wt,
            target_sha=t1,
            head_sha=h_sha,
            round_num=0,
            active_lessons=[],
            immutability_guard=guard,
            coding_runner=_CrashingRunner(),
            stage="converge",
            handoff_stage=HandoffStage.CONVERGE,
        )
        assert res_stag.resolved is False
        assert "stagnation" in res_stag.reason.lower()
        assert llm_calls == 1  # Stagnation blocked LLM call!

        # Target advances to t2 -> Attempt 2 consumes remaining budget (2/2), crashes
        _git(temp_repo, "checkout", "feat/durable-conf")
        (temp_repo / "app" / "dur.py").write_text("D = 22\n", encoding="utf-8")
        _git(temp_repo, "add", "app/dur.py")
        _git(temp_repo, "commit", "-m", "theirs dur 2")
        t2 = _git(temp_repo, "rev-parse", "HEAD")
        _git(temp_repo, "checkout", "main")

        run3 = runtime_store.create_run(
            RunRecord(
                id=runtime_store.next_run_id(),
                spec_id=spec.id,
                phase=RunPhase.VERIFYING,
                stage=RunStage.CONVERGE,
                branch_name="fc/FIX-001-durable",
                target_branch="feat/durable-conf",
                head_sha=h_sha,
            )
        )
        res2 = resolve_merge_conflict(
            engine.runtime,
            spec=spec,
            eval_spec=spec,
            run=run3,
            worktree_path=wt,
            target_sha=t2,
            head_sha=h_sha,
            round_num=0,
            active_lessons=[],
            immutability_guard=guard,
            coding_runner=_CrashingRunner(),
            stage="converge",
            handoff_stage=HandoffStage.CONVERGE,
        )
        assert res2.resolved is False
        assert llm_calls == 2

        # Target advances to t3 -> Round cap (2/2) blocks LLM even after retry!
        _git(temp_repo, "checkout", "feat/durable-conf")
        (temp_repo / "app" / "dur.py").write_text("D = 33\n", encoding="utf-8")
        _git(temp_repo, "add", "app/dur.py")
        _git(temp_repo, "commit", "-m", "theirs dur 3")
        t3 = _git(temp_repo, "rev-parse", "HEAD")
        _git(temp_repo, "checkout", "main")

        run4 = runtime_store.create_run(
            RunRecord(
                id=runtime_store.next_run_id(),
                spec_id=spec.id,
                phase=RunPhase.VERIFYING,
                stage=RunStage.CONVERGE,
                branch_name="fc/FIX-001-durable",
                target_branch="feat/durable-conf",
                head_sha=h_sha,
            )
        )
        res_cap = resolve_merge_conflict(
            engine.runtime,
            spec=spec,
            eval_spec=spec,
            run=run4,
            worktree_path=wt,
            target_sha=t3,
            head_sha=h_sha,
            round_num=0,
            active_lessons=[],
            immutability_guard=guard,
            coding_runner=_CrashingRunner(),
            stage="converge",
            handoff_stage=HandoffStage.CONVERGE,
        )
        assert res_cap.resolved is False
        assert "budget exhausted" in res_cap.reason.lower()
        assert llm_calls == 2
        attempt_events = runtime_store.list_events_by_types([CONFLICT_ATTEMPT_EVENT])
        assert len(attempt_events) == 2
    finally:
        sandbox.cleanup_worktree(wt)


def test_verify_step_stays_passed_on_conflict_and_never_fetches_ci_logs_or_spends_autofix(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    """`verify` step stays PASSED when exit=0 & CI passed even if `pr.mergeable == False`."""
    _create_branch(temp_repo, "feat/verify-sep")

    ci_log_calls = 0

    class _ConflictAfterVerifyHost(LocalGitAdapter):
        def get_pull_request(
            self, *, branch_name: str, pr_number: int | None = None
        ) -> PullRequestInfo | None:
            pr = super().get_pull_request(branch_name=branch_name, pr_number=pr_number)
            if pr is None:
                return None
            # Simulate target advancing after PR sync: checks=PASSED, mergeable=False
            return pr.model_copy(update={"checks_status": CheckStatus.PASSED, "mergeable": False})

        def get_failed_checks_log(
            self, *, pr_number: int, head_sha: str, max_bytes: int = 12288
        ) -> str:
            nonlocal ci_log_calls
            ci_log_calls += 1
            return super().get_failed_checks_log(
                pr_number=pr_number, head_sha=head_sha, max_bytes=max_bytes
            )

    cfg = load_config(temp_repo).model_copy(
        update={
            "auto_resolve_conflicts": False,
            "max_autofix_rounds": 2,
            "default_verify_cmd": "pytest -q",
        }
    )
    spec_store = FilesystemSpecStore(specs_root_path(temp_repo, cfg), repo_root=temp_repo)
    sandbox = GitWorktreeSandbox(temp_repo, protected_paths=cfg.protected_paths)
    host = _ConflictAfterVerifyHost(temp_repo, runtime_store)
    runner = MockRunner({"FIX-001": MockScenario(initial_files={"app/vsep.py": "V = 1\n"})})
    engine = WorkflowEngine(
        repo_root=temp_repo,
        config=cfg,
        spec_store=spec_store,
        store=runtime_store,
        sandbox=sandbox,
        runner=runner,
        host=host,
    )
    spec = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="verify-sep",
        title="Verify step stays passed on merge conflict",
        target_branch="feat/verify-sep",
        allowed_paths=["app/vsep.py"],
    )
    spec_store.mark_ready(spec.id)

    runs = engine.tick(spec_id=spec.id)
    assert len(runs) == 1
    run = runs[0]
    assert run.phase == RunPhase.NEEDS_HUMAN
    assert run.autofix_round == 0
    assert ci_log_calls == 0
    assert len(runner.coding_calls) == 1

    detail = runtime_store.get_run_detail(run.id)
    assert detail is not None
    verify_steps = [s for s in detail.steps if s.kind == StepKind.VERIFY]
    assert len(verify_steps) == 1
    assert verify_steps[0].status == StepStatus.PASSED
    assert "verification failed" not in verify_steps[0].summary.lower()
    assert any(
        ev.event_type == "run.merge_conflict_detected"
        for ev in runtime_store.list_events(limit=100)
    )


def test_post_commit_failure_never_pushes_and_merge_queue_excludes_already_merged(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    """Post-commit mismatch isolates without pushing; MergeQueue checks merged before probe."""

    def _git(repo: Path, *args: str) -> str:
        return subprocess.run(
            ["/usr/bin/git", "-c", "core.hooksPath=/dev/null", *args],
            cwd=repo,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    # Part 1: Post-commit invariant failure isolates candidate without pushing to host
    _create_branch(temp_repo, "feat/post-iso")
    _git(temp_repo, "checkout", "feat/post-iso")
    (temp_repo / "app" / "pi.py").write_text("PI = 0\n", encoding="utf-8")
    _git(temp_repo, "add", "app/pi.py")
    _git(temp_repo, "commit", "-m", "seed pi")
    _git(temp_repo, "checkout", "main")

    push_heads: list[str] = []

    class _PushRecorderHost(LocalGitAdapter):
        def ensure_pull_request(self, **kwargs):  # type: ignore[no-untyped-def]
            if kwargs.get("refresh_number") is None:
                push_heads.append(str(kwargs["head_sha"]))
            return super().ensure_pull_request(**kwargs)

    class _BadTreeAfterMergeSandbox(GitWorktreeSandbox):
        def __init__(self, *args: object, **kwargs: object) -> None:
            super().__init__(*args, **kwargs)  # type: ignore[arg-type]
            self._drifted = False

        def resolve_branch_sha(self, branch: str) -> str:
            if branch == "feat/post-iso" and not self._drifted:
                chk = subprocess.run(
                    ["/usr/bin/git", "rev-parse", "--verify", "refs/heads/fc/FIX-001-post-iso"],
                    cwd=temp_repo,
                    capture_output=True,
                    check=False,
                )
                if chk.returncode == 0:
                    self._drifted = True
                    _git(temp_repo, "checkout", "feat/post-iso")
                    (temp_repo / "app" / "pi.py").write_text("PI = 2\n", encoding="utf-8")
                    _git(temp_repo, "add", "app/pi.py")
                    _git(temp_repo, "commit", "-m", "drift pi")
                    _git(temp_repo, "checkout", "main")
            return super().resolve_branch_sha(branch)

        def commit_conflict_merge(self, active_merge, *, expected_tree_oid: str, message: str):  # type: ignore[no-untyped-def]
            orig = self.get_tree_oid
            self.get_tree_oid = lambda _wt, _ref="HEAD": "f" * 40  # type: ignore[method-assign]
            try:
                return super().commit_conflict_merge(
                    active_merge, expected_tree_oid=expected_tree_oid, message=message
                )
            finally:
                self.get_tree_oid = orig  # type: ignore[method-assign]

    class _ResolvePiRunner(MockRunner):
        def run_coding(
            self, request: CodingRequest, lessons: list[Lesson], **_kw: object
        ) -> CodingResult:
            if request.is_autofix:
                (request.worktree_path / "app" / "pi.py").write_text("PI = 3\n", encoding="utf-8")
                return CodingResult(summary="resolved pi", duration_ms=10)
            return super().run_coding(request, lessons)

    cfg = load_config(temp_repo).model_copy(
        update={"auto_resolve_conflicts": True, "max_conflict_resolve_rounds": 2}
    )
    spec_store = FilesystemSpecStore(specs_root_path(temp_repo, cfg), repo_root=temp_repo)
    sandbox1 = _BadTreeAfterMergeSandbox(temp_repo, protected_paths=cfg.protected_paths)
    host1 = _PushRecorderHost(temp_repo, runtime_store)
    engine1 = WorkflowEngine(
        repo_root=temp_repo,
        config=cfg,
        spec_store=spec_store,
        store=runtime_store,
        sandbox=sandbox1,
        runner=_ResolvePiRunner({"FIX-001": MockScenario(initial_files={"app/pi.py": "PI = 1\n"})}),
        host=host1,
    )
    s1 = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="post-iso",
        title="Isolate post-commit mismatch without pushing",
        target_branch="feat/post-iso",
        allowed_paths=["app/pi.py"],
    )
    spec_store.mark_ready(s1.id)

    runs1 = engine1.tick(spec_id=s1.id)
    assert len(runs1) == 1
    assert runs1[0].phase == RunPhase.NEEDS_HUMAN
    assert "post-commit invariant failed" in runs1[0].status_reason.lower()
    # Only the initial round-0 PR push occurred; bad candidate was NEVER pushed!
    assert len(push_heads) == 1

    # Part 2: MergeQueue detects already-merged PR inside branch lock BEFORE re-probing drift!
    _create_branch(temp_repo, "feat/ext-merged")
    _git(temp_repo, "checkout", "feat/ext-merged")
    (temp_repo / "app" / "em.py").write_text("EM = 0\n", encoding="utf-8")
    _git(temp_repo, "add", "app/em.py")
    _git(temp_repo, "commit", "-m", "seed em")
    _git(temp_repo, "checkout", "-b", "fc/FIX-002-ext-merged")
    (temp_repo / "app" / "em.py").write_text("EM = 1\n", encoding="utf-8")
    _git(temp_repo, "add", "app/em.py")
    _git(temp_repo, "commit", "-m", "spec em")
    em_head = _git(temp_repo, "rev-parse", "HEAD")
    _git(temp_repo, "checkout", "feat/ext-merged")
    (temp_repo / "app" / "em.py").write_text("EM = 2\n", encoding="utf-8")
    _git(temp_repo, "add", "app/em.py")
    _git(temp_repo, "commit", "-m", "external merge conflict commit")
    merge_tip = _git(temp_repo, "rev-parse", "HEAD")
    _git(temp_repo, "checkout", "main")

    s2 = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="ext-merged",
        title="Exclude already-merged PR before drift probe",
        target_branch="feat/ext-merged",
        allowed_paths=["app/em.py"],
    )
    spec_store.mark_ready(s2.id)

    class _RaceMergedHost(LocalGitAdapter):
        def __init__(self, *args: object, **kwargs: object) -> None:
            super().__init__(*args, **kwargs)  # type: ignore[arg-type]
            self.get_calls = 0

        def get_pull_request(
            self, *, branch_name: str, pr_number: int | None = None
        ) -> PullRequestInfo | None:
            self.get_calls += 1
            pr = super().get_pull_request(branch_name=branch_name, pr_number=pr_number)
            if pr is None:
                return None
            # 1st call (pre-lock) sees OPEN; 2nd call (inside branch lock) sees MERGED!
            if self.get_calls >= 2:
                return pr.model_copy(
                    update={"state": PullRequestState.MERGED, "merge_sha": merge_tip}
                )
            return pr.model_copy(update={"mergeable": True})

    from forgecruise.models import PullRequestState

    host2 = _RaceMergedHost(temp_repo, runtime_store)
    pr2 = host2.ensure_pull_request(
        spec=s2,
        branch_name="fc/FIX-002-ext-merged",
        target_branch="feat/ext-merged",
        head_sha=em_head,
        body="pr",
    )
    sandbox2 = GitWorktreeSandbox(temp_repo, protected_paths=cfg.protected_paths)
    engine2 = WorkflowEngine(
        repo_root=temp_repo,
        config=cfg,
        spec_store=spec_store,
        store=runtime_store,
        sandbox=sandbox2,
        runner=MockRunner(),
        host=host2,
    )
    run_em = runtime_store.create_run(
        RunRecord(
            id=runtime_store.next_run_id(),
            spec_id=s2.id,
            phase=RunPhase.VERIFYING,
            branch_name="fc/FIX-002-ext-merged",
            target_branch="feat/ext-merged",
            head_sha=em_head,
            pr_number=pr2.number,
            pr_url=pr2.url,
        )
    )
    land_out = engine2.merge_queue.land(
        s2, run_em, pr2, allow_drift_autofix=True, verify_cmd="pytest -q"
    )
    assert land_out.merged is True
    assert land_out.drift_conflict is None
    assert land_out.run.phase == RunPhase.MERGED
    assert land_out.run.merge_sha == merge_tip


def test_merge_queue_in_lock_pr_validation_and_prelock_unmergeable_routing(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    """In-lock PR validation blocks closed/retargeted conflicts; pre-lock unmergeable checks."""
    from forgecruise.models import PullRequestState

    def _git(repo: Path, *args: str) -> str:
        return subprocess.run(
            ["/usr/bin/git", "-c", "core.hooksPath=/dev/null", *args],
            cwd=repo,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    _create_branch(temp_repo, "feat/mq-routing")
    _git(temp_repo, "checkout", "feat/mq-routing")
    (temp_repo / "app" / "mq.py").write_text("MQ = 0\n", encoding="utf-8")
    _git(temp_repo, "add", "app/mq.py")
    _git(temp_repo, "commit", "-m", "seed mq")
    base_sha = _git(temp_repo, "rev-parse", "HEAD")

    _git(temp_repo, "checkout", "-b", "fc/FIX-001-mq-routing")
    (temp_repo / "app" / "mq.py").write_text("MQ = 1\n", encoding="utf-8")
    _git(temp_repo, "add", "app/mq.py")
    _git(temp_repo, "commit", "-m", "spec mq")
    head_sha = _git(temp_repo, "rev-parse", "HEAD")

    # Advance target branch with a real conflict BEFORE merge_queue.land() runs!
    _git(temp_repo, "checkout", "feat/mq-routing")
    (temp_repo / "app" / "mq.py").write_text("MQ = 2\n", encoding="utf-8")
    _git(temp_repo, "add", "app/mq.py")
    _git(temp_repo, "commit", "-m", "sibling conflict")
    _git(temp_repo, "checkout", "main")

    cfg = load_config(temp_repo).model_copy(
        update={"auto_resolve_conflicts": True, "max_conflict_resolve_rounds": 2}
    )
    spec_store = FilesystemSpecStore(specs_root_path(temp_repo, cfg), repo_root=temp_repo)
    spec = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="mq-routing",
        title="MergeQueue pre-lock unmergeable and in-lock PR validation",
        target_branch="feat/mq-routing",
        allowed_paths=["app/mq.py"],
    )
    spec_store.mark_ready(spec.id)

    host = LocalGitAdapter(temp_repo, runtime_store)
    pr = host.ensure_pull_request(
        spec=spec,
        branch_name="fc/FIX-001-mq-routing",
        target_branch="feat/mq-routing",
        head_sha=head_sha,
        body="pr",
    )
    # LocalGitAdapter.get_pull_request dynamically sees mergeable=False right away!
    live = host.get_pull_request(branch_name="fc/FIX-001-mq-routing", pr_number=pr.number)
    assert live is not None and live.mergeable is False

    sandbox = GitWorktreeSandbox(temp_repo, protected_paths=cfg.protected_paths)
    engine = WorkflowEngine(
        repo_root=temp_repo,
        config=cfg,
        spec_store=spec_store,
        store=runtime_store,
        sandbox=sandbox,
        runner=MockRunner(),
        host=host,
    )

    # Case 1 (Finding 7 - eligible): pre-lock mergeable=False enters branch lock -> drift_conflict!
    run1 = runtime_store.create_run(
        RunRecord(
            id=runtime_store.next_run_id(),
            spec_id=spec.id,
            phase=RunPhase.VERIFYING,
            branch_name="fc/FIX-001-mq-routing",
            target_branch="feat/mq-routing",
            base_sha=base_sha,
            head_sha=head_sha,
            pr_number=pr.number,
            pr_url=pr.url,
        )
    )
    out1 = engine.merge_queue.land(
        spec, run1, live, base_sha=base_sha, allow_drift_autofix=True, verify_cmd="pytest -q"
    )
    assert out1.merged is False
    assert out1.drift_conflict is not None
    assert "app/mq.py" in out1.drift_conflict.conflict_files

    # Case 2 (Finding 7 - ineligible): allow_drift_autofix=False pauses at Gate #3 (not Gate #4!)
    run2 = runtime_store.create_run(
        RunRecord(
            id=runtime_store.next_run_id(),
            spec_id=spec.id,
            phase=RunPhase.VERIFYING,
            branch_name="fc/FIX-001-mq-routing",
            target_branch="feat/mq-routing",
            base_sha=base_sha,
            head_sha=head_sha,
            pr_number=pr.number,
            pr_url=pr.url,
        )
    )
    out2 = engine.merge_queue.land(
        spec, run2, live, base_sha=base_sha, allow_drift_autofix=False, verify_cmd="pytest -q"
    )
    assert out2.merged is False
    assert out2.drift_conflict is None
    assert out2.run.phase == RunPhase.NEEDS_HUMAN
    assert out2.run.needs_human_gate == NeedsHumanGate.CIRCUIT_BREAKER_TRIPPED
    assert "app/mq.py" in out2.run.status_reason

    # Case 3 (Finding 1): PR closed while waiting for branch lock + conflict -> pause, NO conflict!
    class _ClosedInLockHost(LocalGitAdapter):
        def __init__(self, *args: object, **kwargs: object) -> None:
            super().__init__(*args, **kwargs)  # type: ignore[arg-type]
            self.calls = 0

        def get_pull_request(
            self, *, branch_name: str, pr_number: int | None = None
        ) -> PullRequestInfo | None:
            self.calls += 1
            cur = super().get_pull_request(branch_name=branch_name, pr_number=pr_number)
            if cur is None:
                return None
            if self.calls >= 2:
                return cur.model_copy(update={"state": PullRequestState.CLOSED})
            return cur

    closed_host = _ClosedInLockHost(temp_repo, runtime_store)
    engine_closed = WorkflowEngine(
        repo_root=temp_repo,
        config=cfg,
        spec_store=spec_store,
        store=runtime_store,
        sandbox=sandbox,
        runner=MockRunner(),
        host=closed_host,
    )
    run3 = runtime_store.create_run(
        RunRecord(
            id=runtime_store.next_run_id(),
            spec_id=spec.id,
            phase=RunPhase.VERIFYING,
            branch_name="fc/FIX-001-mq-routing",
            target_branch="feat/mq-routing",
            base_sha=base_sha,
            head_sha=head_sha,
            pr_number=pr.number,
            pr_url=pr.url,
        )
    )
    out3 = engine_closed.merge_queue.land(
        spec, run3, live, base_sha=base_sha, allow_drift_autofix=True, verify_cmd="pytest -q"
    )
    assert out3.merged is False
    assert out3.drift_conflict is None
    assert out3.run.phase == RunPhase.NEEDS_HUMAN
    assert out3.run.needs_human_gate == NeedsHumanGate.CIRCUIT_BREAKER_TRIPPED
    assert "cannot confirm open pr" in out3.run.status_reason.lower()
    assert closed_host.calls == 2


def test_conflict_reentry_routes_through_review_ops_and_autofix_converges(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    """Post-conflict review routes directly through `_review_ops` on `new_base..new_head`."""
    from forgecruise.models import (
        FinalAuditStatus,
        FindingDelta,
        ReviewFinding,
        ReviewMode,
    )

    def _git(repo: Path, *args: str) -> str:
        return subprocess.run(
            ["/usr/bin/git", "-c", "core.hooksPath=/dev/null", *args],
            cwd=repo,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    _create_branch(temp_repo, "feat/reentry-audit")
    _git(temp_repo, "checkout", "feat/reentry-audit")
    (temp_repo / "app" / "ra.py").write_text("RA = 0\n", encoding="utf-8")
    _git(temp_repo, "add", "app/ra.py")
    _git(temp_repo, "commit", "-m", "seed ra")
    _git(temp_repo, "checkout", "main")

    drifted = False

    class _DriftBeforeLandHost(LocalGitAdapter):
        def get_pull_request(
            self, *, branch_name: str, pr_number: int | None = None
        ) -> PullRequestInfo | None:
            nonlocal drifted
            pr = super().get_pull_request(branch_name=branch_name, pr_number=pr_number)
            if pr is not None and not drifted:
                drifted = True
                _git(temp_repo, "checkout", "feat/reentry-audit")
                (temp_repo / "app" / "ra.py").write_text("RA = 2\n", encoding="utf-8")
                _git(temp_repo, "add", "app/ra.py")
                _git(temp_repo, "commit", "-m", "drift ra")
                _git(temp_repo, "checkout", "main")
                return super().get_pull_request(branch_name=branch_name, pr_number=pr_number)
            return pr

    final_audit_heads: list[str] = []
    post_conflict_full_calls: list[ReviewRequest] = []
    reentry_failed_once = False

    class _UnifiedReentryRunner(MockRunner):
        def run_coding(
            self, request: CodingRequest, lessons: list[Lesson], **_kw: object
        ) -> CodingResult:
            if request.is_autofix:
                if "conflict" in request.verify_failure_output.lower():
                    (request.worktree_path / "app" / "ra.py").write_text(
                        "RA = 3  # merged\n", encoding="utf-8"
                    )
                    return CodingResult(summary="resolved conflict", duration_ms=10)
                (request.worktree_path / "app" / "ra.py").write_text(
                    "RA = 4  # fixed post-conflict blocker\n", encoding="utf-8"
                )
                return CodingResult(summary="fixed post-conflict blocker", duration_ms=10)
            return super().run_coding(request, lessons)

        def run_review(self, request: ReviewRequest, **_kw: object) -> ReviewResult:
            nonlocal reentry_failed_once
            if request.review_mode == ReviewMode.FINAL_BLOCKER_AUDIT:
                final_audit_heads.append(request.head_sha)
                return ReviewResult(summary="final audit clean", findings=[], duration_ms=5)
            if drifted and not reentry_failed_once:
                reentry_failed_once = True
                post_conflict_full_calls.append(request)
                return ReviewResult(
                    summary="post-conflict full review found blocker",
                    findings=[
                        ReviewFinding(
                            id="rc-1",
                            run_id=request.run_id,
                            round_num=request.round_num,
                            file_path="app/ra.py",
                            line=1,
                            severity=FindingSeverity.MAJOR,
                            category="correctness",
                            title="Conflict merge dropped validation",
                            detail="Validation must be preserved after merge.",
                            evidence_trace="app/ra.py:1 -> RA = 3",
                        )
                    ],
                    diff_coverage_ratio=0.5,
                    tier1_coverage_ratio=0.5,
                    truncated_bytes=4096,
                    tier1_truncated_bytes=4096,
                    truncated_files=["app/ra.py"],
                    duration_ms=5,
                )
            return ReviewResult(
                summary="clean",
                findings=[],
                resolved_finding_ids=[f.id for f in request.prior_findings],
                duration_ms=5,
            )

    cfg = load_config(temp_repo).model_copy(
        update={
            "auto_resolve_conflicts": True,
            "max_conflict_resolve_rounds": 2,
            "max_autofix_rounds": 2,
            "review_policy": load_config(temp_repo).review_policy.model_copy(
                update={"skeptic_verifier_mode": "off"}
            ),
        }
    )
    spec_store = FilesystemSpecStore(specs_root_path(temp_repo, cfg), repo_root=temp_repo)
    spec = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="reentry-audit",
        title="Single-pass unified review after conflict resolution",
        target_branch="feat/reentry-audit",
        allowed_paths=["app/ra.py"],
    )
    spec_store.mark_ready(spec.id)

    runner = _UnifiedReentryRunner(
        {"FIX-001": MockScenario(initial_files={"app/ra.py": "RA = 1\n"})}
    )
    engine = WorkflowEngine(
        repo_root=temp_repo,
        config=cfg,
        spec_store=spec_store,
        store=runtime_store,
        sandbox=GitWorktreeSandbox(temp_repo, protected_paths=cfg.protected_paths),
        runner=runner,
        host=_DriftBeforeLandHost(temp_repo, runtime_store),
    )

    runs = engine.tick(spec_id=spec.id)
    assert len(runs) == 1
    run = runs[0]
    assert run.phase == RunPhase.MERGED
    assert reentry_failed_once is True
    assert len(post_conflict_full_calls) == 1
    # Full review of new_base..new_head ran with prev_head_sha=None (no split 2-pass matrix)
    assert post_conflict_full_calls[0].prev_head_sha is None
    assert final_audit_heads == []
    audit_state = runtime_store.get_review_audit_state(run.id)
    assert audit_state.had_tier1_truncation is True
    assert audit_state.final_audit_status == FinalAuditStatus.NOT_REQUIRED
    persisted = runtime_store.list_findings(run.id)
    assert any(
        f.title == "Conflict merge dropped validation" and f.delta == FindingDelta.FIXED
        for f in persisted
    )


def test_post_conflict_keep_ours_merge_commit_skips_autofix_tree_stagnation(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    """Keep-ours merge commit after AutoFix round 1 must not trip AutoFix tree-OID stagnation."""
    from forgecruise.models import CodeAnchor, LedgerResolutionVerdict, ReviewFinding

    def _git(repo: Path, *args: str) -> str:
        return subprocess.run(
            ["/usr/bin/git", "-c", "core.hooksPath=/dev/null", *args],
            cwd=repo,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    _create_branch(temp_repo, "feat/keep-ours")
    _git(temp_repo, "checkout", "feat/keep-ours")
    (temp_repo / "app" / "ko.py").write_text("KO = 0\n", encoding="utf-8")
    _git(temp_repo, "add", "app/ko.py")
    _git(temp_repo, "commit", "-m", "seed ko")
    _git(temp_repo, "checkout", "main")

    drifted = False
    review_calls = 0

    class _DriftAfterRound1Host(LocalGitAdapter):
        def ensure_pull_request(self, **kwargs):  # type: ignore[no-untyped-def]
            nonlocal drifted
            # Trigger conflict right when round-1 AutoFix commit H1 is pushed!
            if review_calls >= 1 and not drifted and kwargs.get("refresh_number") is None:
                drifted = True
                _git(temp_repo, "checkout", "feat/keep-ours")
                (temp_repo / "app" / "ko.py").write_text("KO = 99\n", encoding="utf-8")
                _git(temp_repo, "add", "app/ko.py")
                _git(temp_repo, "commit", "-m", "conflicting target edit")
                _git(temp_repo, "checkout", "main")
            return super().ensure_pull_request(**kwargs)

    class _KeepOursRunner(MockRunner):
        def run_coding(
            self, request: CodingRequest, lessons: list[Lesson], **_kw: object
        ) -> CodingResult:
            if request.is_autofix:
                # Both AutoFix round 1 AND conflict resolution write identical content ("keep ours")
                (request.worktree_path / "app" / "ko.py").write_text("KO = 42\n", encoding="utf-8")
                return CodingResult(summary="keep ours KO=42", duration_ms=10)
            return super().run_coding(request, lessons)

        def run_review(self, request: ReviewRequest, **_kw: object) -> ReviewResult:
            nonlocal review_calls
            review_calls += 1
            if review_calls == 1:
                return ReviewResult(
                    summary="fix value",
                    findings=[
                        ReviewFinding(
                            id="ko-1",
                            run_id=request.run_id,
                            round_num=request.round_num,
                            file_path="app/ko.py",
                            line=1,
                            severity=FindingSeverity.MAJOR,
                            category="correctness",
                            title="Use KO = 42",
                            detail="KO must be 42.",
                        )
                    ],
                    duration_ms=5,
                )
            resolutions = [
                LedgerResolutionVerdict(
                    finding_id=f.id,
                    status="resolved",
                    rationale="fixed",
                    anchors=[
                        CodeAnchor(
                            side="head",
                            file_path=f.file_path or "app/ra.py",
                            start_line=1,
                            end_line=1,
                            quote=(request.worktree_path / (f.file_path or "app/ra.py"))
                            .read_text(encoding="utf-8")
                            .splitlines()[0],
                        )
                    ],
                )
                for f in request.prior_findings
            ]
            return ReviewResult(
                summary="clean", findings=[], ledger_resolutions=resolutions, duration_ms=5
            )

    cfg = load_config(temp_repo).model_copy(
        update={
            "auto_resolve_conflicts": True,
            "max_conflict_resolve_rounds": 2,
            "max_autofix_rounds": 2,
        }
    )
    spec_store = FilesystemSpecStore(specs_root_path(temp_repo, cfg), repo_root=temp_repo)
    spec = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="keep-ours",
        title="Keep-ours conflict merge after AutoFix round 1",
        target_branch="feat/keep-ours",
        allowed_paths=["app/ko.py"],
    )
    spec_store.mark_ready(spec.id)

    engine = WorkflowEngine(
        repo_root=temp_repo,
        config=cfg,
        spec_store=spec_store,
        store=runtime_store,
        sandbox=GitWorktreeSandbox(temp_repo, protected_paths=cfg.protected_paths),
        runner=_KeepOursRunner({"FIX-001": MockScenario(initial_files={"app/ko.py": "KO = 1\n"})}),
        host=_DriftAfterRound1Host(temp_repo, runtime_store),
    )

    runs = engine.tick(spec_id=spec.id)
    assert len(runs) == 1
    assert drifted is True
    assert runs[0].phase == RunPhase.MERGED
    assert "KO = 42" in _git(temp_repo, "show", "feat/keep-ours:app/ko.py")


def test_post_conflict_drift_autofix_propagates_no_force_push(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    """After conflict resolution, subsequent clean-drift AutoFix keeps force_push=False."""
    from forgecruise.config import MergeFreshnessPolicy

    def _git(repo: Path, *args: str) -> str:
        return subprocess.run(
            ["/usr/bin/git", "-c", "core.hooksPath=/dev/null", *args],
            cwd=repo,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    _create_branch(temp_repo, "feat/no-fp-drift")
    _git(temp_repo, "checkout", "feat/no-fp-drift")
    (temp_repo / "app" / "nf.py").write_text("NF = 0\n", encoding="utf-8")
    (temp_repo / "app" / "gate.py").write_text("REQUIRED = 1\n", encoding="utf-8")
    _git(temp_repo, "add", "app/nf.py", "app/gate.py")
    _git(temp_repo, "commit", "-m", "seed nf")
    _git(temp_repo, "checkout", "main")

    conflict_drifted = False
    clean_drifted = False
    push_force_flags: list[tuple[str, bool]] = []

    class _TwoStageDriftHost(LocalGitAdapter):
        def ensure_pull_request(self, **kwargs):  # type: ignore[no-untyped-def]
            nonlocal conflict_drifted, clean_drifted
            is_push = kwargs.get("refresh_number") is None
            if is_push:
                push_force_flags.append((str(kwargs["head_sha"]), bool(kwargs.get("force_push"))))
            pr = super().ensure_pull_request(**kwargs)
            if is_push and not conflict_drifted:
                # Stage 1: Inject conflicting drift on app/nf.py right after round-0 PR sync
                conflict_drifted = True
                _git(temp_repo, "checkout", "feat/no-fp-drift")
                (temp_repo / "app" / "nf.py").write_text("NF = 2\n", encoding="utf-8")
                _git(temp_repo, "add", "app/nf.py")
                _git(temp_repo, "commit", "-m", "stage1 conflict drift")
                _git(temp_repo, "checkout", "main")
            elif is_push and conflict_drifted and not clean_drifted:
                # Stage 2: After conflict-resolved commit pushes, inject CLEAN drift on app/gate.py
                # that causes trial-merge verify to fail so _drift.py runs drift AutoFix!
                clean_drifted = True
                _git(temp_repo, "checkout", "feat/no-fp-drift")
                (temp_repo / "app" / "gate.py").write_text("REQUIRED = 2\n", encoding="utf-8")
                _git(temp_repo, "add", "app/gate.py")
                _git(temp_repo, "commit", "-m", "stage2 clean drift breaking verify")
                _git(temp_repo, "checkout", "main")
            return pr

    class _TwoStageRunner(MockRunner):
        def run_coding(
            self, request: CodingRequest, lessons: list[Lesson], **_kw: object
        ) -> CodingResult:
            if request.is_autofix:
                if "conflict" in request.verify_failure_output.lower():
                    (request.worktree_path / "app" / "nf.py").write_text(
                        "NF = 1\n", encoding="utf-8"
                    )
                    return CodingResult(summary="resolved nf conflict", duration_ms=10)
                (request.worktree_path / "app" / "nf.py").write_text("NF = 2\n", encoding="utf-8")
                return CodingResult(summary="aligned NF with REQUIRED=2", duration_ms=10)
            return super().run_coding(request, lessons)

    verify_cmd = (
        'python3 -B -c "from app.nf import NF; '
        'from app.gate import REQUIRED; assert NF == REQUIRED"'
    )
    cfg = load_config(temp_repo).model_copy(
        update={
            "auto_resolve_conflicts": True,
            "max_conflict_resolve_rounds": 2,
            "max_autofix_rounds": 2,
            "default_verify_cmd": verify_cmd,
            "merge_freshness_policy": MergeFreshnessPolicy.TRIAL_MERGE_VERIFY,
        }
    )
    spec_store = FilesystemSpecStore(specs_root_path(temp_repo, cfg), repo_root=temp_repo)
    spec = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="no-fp-drift",
        title="Propagate force_push=False into post-conflict drift AutoFix",
        target_branch="feat/no-fp-drift",
        allowed_paths=["app/nf.py"],
        verify_cmd=verify_cmd,
    )
    spec_store.mark_ready(spec.id)

    engine = WorkflowEngine(
        repo_root=temp_repo,
        config=cfg,
        spec_store=spec_store,
        store=runtime_store,
        sandbox=GitWorktreeSandbox(temp_repo, protected_paths=cfg.protected_paths),
        runner=_TwoStageRunner({"FIX-001": MockScenario(initial_files={"app/nf.py": "NF = 1\n"})}),
        host=_TwoStageDriftHost(temp_repo, runtime_store),
    )

    runs = engine.tick(spec_id=spec.id)
    assert len(runs) == 1
    assert runs[0].phase == RunPhase.MERGED
    assert conflict_drifted is True and clean_drifted is True
    # Push 0 = round-0 before conflict; Push 1 = post-conflict; Push 2 = post-conflict drift AutoFix
    assert len(push_force_flags) >= 3
    assert all(fp is False for _sha, fp in push_force_flags[1:])


def test_conflict_resolution_allows_import_and_caller_fixes_within_allowed_paths(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    """Merge conflict requiring top-of-file import + caller fix inside `allowed_paths` merges."""

    def _git(repo: Path, *args: str) -> str:
        return subprocess.run(
            ["/usr/bin/git", "-c", "core.hooksPath=/dev/null", *args],
            cwd=repo,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    _create_branch(temp_repo, "feat/semantic-merge")
    _git(temp_repo, "checkout", "feat/semantic-merge")
    (temp_repo / "app" / "core.py").write_text(
        "def compute(x: int) -> int:\n    return x + 1\n", encoding="utf-8"
    )
    (temp_repo / "app" / "caller.py").write_text(
        "from app.core import compute\n\ndef run_caller() -> int:\n    return compute(5)\n",
        encoding="utf-8",
    )
    _git(temp_repo, "add", "app/core.py", "app/caller.py")
    _git(temp_repo, "commit", "-m", "seed core and caller")
    _git(temp_repo, "checkout", "main")

    drifted = False

    class _SemanticDriftHost(LocalGitAdapter):
        def get_pull_request(
            self, *, branch_name: str, pr_number: int | None = None
        ) -> PullRequestInfo | None:
            nonlocal drifted
            pr = super().get_pull_request(branch_name=branch_name, pr_number=pr_number)
            if pr is not None and not drifted:
                drifted = True
                _git(temp_repo, "checkout", "feat/semantic-merge")
                (temp_repo / "app" / "core.py").write_text(
                    "def compute(x: int, *, scale: int = 2) -> int:\n    return x * scale\n",
                    encoding="utf-8",
                )
                _git(temp_repo, "add", "app/core.py")
                _git(temp_repo, "commit", "-m", "target branch adds scale arg")
                _git(temp_repo, "checkout", "main")
                return super().get_pull_request(branch_name=branch_name, pr_number=pr_number)
            return pr

    merge_commit_heads: list[str] = []

    class _SemanticMergeRunner(MockRunner):
        def run_coding(
            self, request: CodingRequest, lessons: list[Lesson], **_kw: object
        ) -> CodingResult:
            if request.is_autofix and "conflict" in request.verify_failure_output.lower():
                # 1. Top-of-file import added outside the conflict hunk in `app/core.py`
                (request.worktree_path / "app" / "core.py").write_text(
                    "import math\n\n"
                    "def compute(x: int, *, scale: int = 2) -> int:\n"
                    "    return int(math.fabs(x * scale)) + 10\n",
                    encoding="utf-8",
                )
                # 2. Non-conflicting caller file updated within `allowed_paths`
                (request.worktree_path / "app" / "caller.py").write_text(
                    "from app.core import compute\n\n"
                    "def run_caller() -> int:\n"
                    "    return compute(5, scale=3)\n",
                    encoding="utf-8",
                )
                return CodingResult(summary="resolved conflict + import + caller", duration_ms=10)
            return super().run_coding(request, lessons)

        def run_review(self, request: ReviewRequest, **_kw: object) -> ReviewResult:
            if drifted:
                merge_commit_heads.append(request.head_sha)
            return ReviewResult(summary="clean", findings=[], duration_ms=5)

    verify_cmd = 'python3 -B -c "from app.caller import run_caller; assert run_caller() == 25"'
    cfg = load_config(temp_repo).model_copy(
        update={
            "auto_resolve_conflicts": True,
            "max_conflict_resolve_rounds": 2,
            "max_autofix_rounds": 2,
            "default_verify_cmd": verify_cmd,
        }
    )
    spec_store = FilesystemSpecStore(specs_root_path(temp_repo, cfg), repo_root=temp_repo)
    spec = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="semantic-merge",
        title="Semantic merge resolution with top-of-file import and caller fix",
        target_branch="feat/semantic-merge",
        allowed_paths=["app/core.py", "app/caller.py"],
        verify_cmd=verify_cmd,
    )
    spec_store.mark_ready(spec.id)

    runner = _SemanticMergeRunner(
        {
            spec.id: MockScenario(
                initial_files={
                    "app/core.py": "def compute(x: int) -> int:\n    return x * 3 + 10\n",
                }
            )
        }
    )
    engine = WorkflowEngine(
        repo_root=temp_repo,
        config=cfg,
        spec_store=spec_store,
        store=runtime_store,
        sandbox=GitWorktreeSandbox(temp_repo, protected_paths=cfg.protected_paths),
        runner=runner,
        host=_SemanticDriftHost(temp_repo, runtime_store),
    )

    runs = engine.tick(spec_id=spec.id)
    assert len(runs) == 1
    run = runs[0]
    assert run.phase == RunPhase.MERGED
    assert drifted is True
    assert len(merge_commit_heads) == 1
    # Verify the post-conflict candidate is a valid 2-parent merge commit
    parents = _git(temp_repo, "rev-list", "--parents", "-n", "1", merge_commit_heads[0]).split()[1:]
    assert len(parents) == 2
    assert "import math" in _git(temp_repo, "show", "feat/semantic-merge:app/core.py")
    assert "scale=3" in _git(temp_repo, "show", "feat/semantic-merge:app/caller.py")
