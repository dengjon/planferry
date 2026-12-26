"""Unit tests for frozen-scope delta review, issue ledger, convergence guard, and sandbox hooks."""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest
from forgecruise.config import ReviewPolicyConfig, load_config
from forgecruise.models import (
    CodingRequest,
    FindingDisposition,
    FindingSeverity,
    Lesson,
    LessonStatus,
    ReviewFinding,
    ReviewMode,
    ReviewRequest,
    ReviewResult,
    ReviewScopePolicy,
    SpecContract,
    SpecKind,
    SpecStatus,
)
from forgecruise.review import (
    ReadOnlyReviewViolationError,
    ReviewOrchestrator,
    build_issue_ledger,
    enforce_frozen_delta_scope,
    evaluate_convergence_progress,
    extract_diff_slice_for_findings,
    normalize_finding_fingerprint,
)
from forgecruise.runners._protocol import build_coding_prompt, build_review_prompt
from forgecruise.runners.mock import MockFindingSpec, MockRunner, MockScenario
from forgecruise.workspace import GitWorktreeSandbox


def _make_finding(
    *,
    fid: str = "run-001-r0-f1",
    round_num: int = 0,
    severity: FindingSeverity = FindingSeverity.MAJOR,
    category: str = "correctness",
    file_path: str | None = "app/service.py",
    line: int | None = 10,
    title: str = "Missing null guard",
    detail: str = "Raises AttributeError when input is None.",
    evidence_trace: str = "",
    spec_clause: str | None = None,
    origin_finding_id: str | None = None,
) -> ReviewFinding:
    return ReviewFinding(
        id=fid,
        run_id="run-001",
        round_num=round_num,
        severity=severity,
        category=category,
        file_path=file_path,
        line=line,
        title=title,
        detail=detail,
        evidence_trace=evidence_trace,
        spec_clause=spec_clause,
        origin_finding_id=origin_finding_id,
    )


def _sample_spec() -> SpecContract:
    return SpecContract(
        id="FEAT-013",
        slug="convergent-review",
        title="Convergent review engine",
        kind=SpecKind.FEAT,
        status=SpecStatus.ACTIVE,
        target_branch="main",
        allowed_paths=["app/"],
        body_markdown="## Goal\nDeliver convergent review.\n",
    )


def test_normalize_finding_fingerprint_and_build_issue_ledger() -> None:
    f1 = _make_finding(
        fid="run-001-r0-f1",
        file_path="./app\\service.py",
        category="Correctness",
        title="Missing null-guard in parser!",
    )
    f2 = _make_finding(
        fid="run-001-r1-f1",
        round_num=1,
        file_path="app/service.py",
        category="correctness",
        title="Parser in guard null missing",
    )
    assert normalize_finding_fingerprint(f1) == normalize_finding_fingerprint(f2)

    # Case-sensitive paths MUST NOT collide (Foo.py vs foo.py)
    f_upper = _make_finding(fid="run-001-r0-fu", file_path="app/Foo.py", title="Same title")
    f_lower = _make_finding(fid="run-001-r0-fl", file_path="app/foo.py", title="Same title")
    assert normalize_finding_fingerprint(f_upper) != normalize_finding_fingerprint(f_lower)

    minor = _make_finding(
        fid="run-001-r0-f2",
        round_num=0,
        severity=FindingSeverity.MINOR,
        title="Style note",
    )
    blocker = _make_finding(
        fid="run-001-r0-f3",
        round_num=0,
        severity=FindingSeverity.BLOCKER,
        title="Race condition",
    )
    ledger = build_issue_ledger([f1, minor, blocker])
    assert [item.id for item in ledger] == ["run-001-r0-f1", "run-001-r0-f3"]

    # When multi-round findings are passed, extracts blocking findings from latest round only
    mixed_ledger = build_issue_ledger([f1, blocker, f2])
    assert [item.id for item in mixed_ledger] == ["run-001-r1-f1"]
    assert build_issue_ledger([]) == []


def test_enforce_frozen_delta_scope_keeps_ledger_and_delta_but_downgrades_untouched_files() -> None:
    ledger = [
        _make_finding(
            fid="run-001-r0-f1",
            round_num=0,
            severity=FindingSeverity.BLOCKER,
            file_path="app/a.py",
            title="Unhandled division by zero",
        ),
        _make_finding(
            fid="run-001-r0-f2",
            round_num=0,
            severity=FindingSeverity.MAJOR,
            file_path="app/b.py",
            title="Missing lock acquisition",
        ),
    ]

    round1_findings = [
        # 1. Matched explicitly by origin_finding_id -> stays blocking
        _make_finding(
            fid="run-001-r1-f1",
            round_num=1,
            severity=FindingSeverity.BLOCKER,
            file_path="app/a.py",
            title="Still divides by zero",
            origin_finding_id="run-001-r0-f1",
        ),
        # 2. Unattributed finding on untouched file without origin_finding_id -> downgraded OOS
        _make_finding(
            fid="run-001-r1-f2",
            round_num=1,
            severity=FindingSeverity.MAJOR,
            file_path="./app/b.py",
            title="Lock acquisition missing",
            origin_finding_id=None,
        ),
        # 3. Regression in a file modified by the Auto-Fix delta -> stays blocking
        _make_finding(
            fid="run-001-r1-f3",
            round_num=1,
            severity=FindingSeverity.MAJOR,
            file_path="app/delta_touched.py",
            title="New TypeError introduced by autofix",
        ),
        # 4. Out-of-scope blocking finding on an untouched file -> deterministically downgraded
        _make_finding(
            fid="run-001-r1-f4",
            round_num=1,
            severity=FindingSeverity.BLOCKER,
            file_path="app/untouched.py",
            title="Speculative issue on untouched file",
        ),
        # 5. Fileless blocking finding when ledger has no fileless item -> downgraded
        _make_finding(
            fid="run-001-r1-f5",
            round_num=1,
            severity=FindingSeverity.MAJOR,
            file_path=None,
            line=None,
            title="General architectural gripe",
        ),
        # 6. Already minor finding -> kept as-is with active disposition
        _make_finding(
            fid="run-001-r1-f6",
            round_num=1,
            severity=FindingSeverity.MINOR,
            file_path="app/untouched.py",
            title="Minor naming suggestion",
        ),
    ]

    filtered = enforce_frozen_delta_scope(
        round1_findings,
        ledger=ledger,
        delta_changed_files=["app/delta_touched.py"],
    )

    by_id = {item.id: item for item in filtered}
    assert by_id["run-001-r1-f1"].severity == FindingSeverity.BLOCKER
    assert by_id["run-001-r1-f1"].disposition == FindingDisposition.ACTIVE

    assert by_id["run-001-r1-f2"].severity == FindingSeverity.MINOR
    assert by_id["run-001-r1-f2"].original_severity == FindingSeverity.MAJOR
    assert by_id["run-001-r1-f2"].disposition == FindingDisposition.DOWNGRADED_OUT_OF_SCOPE

    assert by_id["run-001-r1-f3"].severity == FindingSeverity.MAJOR
    assert by_id["run-001-r1-f3"].disposition == FindingDisposition.ACTIVE

    assert by_id["run-001-r1-f4"].severity == FindingSeverity.MINOR
    assert by_id["run-001-r1-f4"].original_severity == FindingSeverity.BLOCKER
    assert by_id["run-001-r1-f4"].disposition == FindingDisposition.DOWNGRADED_OUT_OF_SCOPE
    assert "app/untouched.py" in by_id["run-001-r1-f4"].disposition_reason

    assert by_id["run-001-r1-f5"].severity == FindingSeverity.MINOR
    assert by_id["run-001-r1-f5"].original_severity == FindingSeverity.MAJOR
    assert by_id["run-001-r1-f5"].disposition == FindingDisposition.DOWNGRADED_OUT_OF_SCOPE

    assert by_id["run-001-r1-f6"].severity == FindingSeverity.MINOR
    assert by_id["run-001-r1-f6"].original_severity is None
    assert by_id["run-001-r1-f6"].disposition == FindingDisposition.ACTIVE

    # Fileless finding stays blocking when explicitly attributed to a fileless prior ledger ID
    fileless_ledger = [
        _make_finding(
            fid="run-001-r0-fileless",
            round_num=0,
            severity=FindingSeverity.MAJOR,
            file_path=None,
            line=None,
            title="Missing migration step",
        )
    ]
    kept_fileless = enforce_frozen_delta_scope(
        [
            _make_finding(
                fid="run-001-r1-fileless",
                round_num=1,
                severity=FindingSeverity.MAJOR,
                file_path=None,
                line=None,
                title="Still missing migration step",
                origin_finding_id="run-001-r0-fileless",
            )
        ],
        ledger=fileless_ledger,
        delta_changed_files=[],
    )
    assert kept_fileless[0].severity == FindingSeverity.MAJOR
    assert kept_fileless[0].disposition == FindingDisposition.ACTIVE


def test_enforce_frozen_delta_scope_evidence_trace_requirement() -> None:
    ledger = [
        _make_finding(
            fid="run-001-r0-f1",
            round_num=0,
            severity=FindingSeverity.MAJOR,
            file_path="app/a.py",
            line=5,
            title="Bug A",
        )
    ]
    findings = [
        # Lacks both evidence_trace and file_path:line -> downgraded when required
        _make_finding(
            fid="run-001-r1-f1",
            round_num=1,
            severity=FindingSeverity.MAJOR,
            file_path="app/a.py",
            line=None,
            title="Bug A",
            origin_finding_id="run-001-r0-f1",
            evidence_trace="",
        ),
        # Has explicit file_path + line -> kept blocking
        _make_finding(
            fid="run-001-r1-f2",
            round_num=1,
            severity=FindingSeverity.MAJOR,
            file_path="app/delta.py",
            line=14,
            title="Regression with line",
            evidence_trace="",
        ),
        # Has non-empty evidence_trace even without line -> kept blocking
        _make_finding(
            fid="run-001-r1-f3",
            round_num=1,
            severity=FindingSeverity.BLOCKER,
            file_path="app/delta.py",
            line=None,
            title="Regression with trace",
            evidence_trace="app/delta.py:fn -> passes None -> raises TypeError",
        ),
    ]
    filtered = enforce_frozen_delta_scope(
        findings,
        ledger=ledger,
        delta_changed_files=["app/delta.py"],
        require_evidence_trace=True,
    )
    by_id = {item.id: item for item in filtered}
    assert by_id["run-001-r1-f1"].severity == FindingSeverity.MINOR
    assert by_id["run-001-r1-f1"].original_severity == FindingSeverity.MAJOR
    assert by_id["run-001-r1-f1"].disposition == FindingDisposition.ACTIVE
    assert "evidence" in by_id["run-001-r1-f1"].disposition_reason.lower()
    assert by_id["run-001-r1-f2"].severity == FindingSeverity.MAJOR
    assert by_id["run-001-r1-f3"].severity == FindingSeverity.BLOCKER


def test_evaluate_convergence_progress_stagnation_and_oscillation() -> None:
    # Single round or clean pass always converges
    assert evaluate_convergence_progress([2], [{"a", "b"}]) == (True, "")
    assert evaluate_convergence_progress([2, 0], [{"a", "b"}, set()]) == (True, "")

    # Strictly decreasing distinct subsets converge
    assert evaluate_convergence_progress([3, 2, 1], [{"a", "b", "c"}, {"a", "b"}, {"a"}]) == (
        True,
        "",
    )

    # Identical non-empty fingerprint set repeats -> immediate trip
    ok_repeat, reason_repeat = evaluate_convergence_progress([1, 1], [{"a"}, {"a"}])
    assert ok_repeat is False
    assert "identical blocking finding set" in reason_repeat

    # Legitimate {A, B} -> {B, C} progress is warning-only (never trips false stagnation pause!)
    ok_ab_bc, warn_ab_bc = evaluate_convergence_progress([2, 2], [{"a", "b"}, {"b", "c"}])
    assert ok_ab_bc is True
    assert "Warning:" in warn_ab_bc

    ok_inc, warn_inc = evaluate_convergence_progress([1, 2], [{"a"}, {"a", "b"}])
    assert ok_inc is True
    assert "1 -> 2" in warn_inc

    # Genuine closure + newly grounded delta defect ([A] -> [B]) advances within budget
    ok_ab, warn_ab = evaluate_convergence_progress(
        [1, 1], [{"a"}, {"b"}], round_prior_ledger_closed=[False, True]
    )
    assert ok_ab is True
    assert "Warning:" in warn_ab

    # [A] -> [B] -> [A] finding oscillation trips immediately
    ok_aba, reason_aba = evaluate_convergence_progress(
        [1, 1, 1],
        [{"a"}, {"b"}, {"a"}],
        round_prior_ledger_closed=[False, True, True],
    )
    assert ok_aba is False
    assert "identical blocking finding set" in reason_aba

    # Ping-pong oscillation: finding absent in round r-1 reappears in round r even when count drops
    ok_osc, reason_osc = evaluate_convergence_progress(
        [3, 2, 1], [{"a", "b", "c"}, {"b", "c"}, {"a"}]
    )
    assert ok_osc is False
    assert "ping-pong oscillation" in reason_osc

    # Clean round followed by new regression after verify autofix is not stagnant
    assert evaluate_convergence_progress([0, 1], [set(), {"new_bug"}]) == (True, "")


def test_sandbox_diff_between_and_worktree_snapshot_immutability(temp_repo: Path) -> None:
    cfg = load_config(temp_repo)
    sandbox = GitWorktreeSandbox(temp_repo, protected_paths=cfg.protected_paths)
    wt_path, base_sha = sandbox.prepare_worktree("FEAT-013", "fc/FEAT-013-test", "main")
    try:
        (wt_path / "app" / "one.py").write_text("X = 1\n", encoding="utf-8")
        (wt_path / "app" / "two.py").write_text("Y = 2\n", encoding="utf-8")
        sha1 = sandbox.commit_all(wt_path, "feat: round 0")

        (wt_path / "app" / "one.py").write_text("X = 10\n", encoding="utf-8")
        (wt_path / ".github" / "workflows").mkdir(parents=True, exist_ok=True)
        (wt_path / ".github" / "workflows" / "ci.yml").write_text("name: ci\n", encoding="utf-8")
        (wt_path / ".gitignore").write_text("*.pyc\n", encoding="utf-8")
        sha2 = sandbox.commit_all(wt_path, "fix: round 1")

        delta_diff, delta_files = sandbox.get_diff_between(wt_path, sha1, sha2)
        assert delta_files == [".github/workflows/ci.yml", ".gitignore", "app/one.py"]
        assert "-X = 1" in delta_diff
        assert "+X = 10" in delta_diff
        assert "app/two.py" not in delta_diff

        # Snapshot is deterministic across unchanged reads
        snap_a = sandbox.snapshot_worktree_state(wt_path)
        snap_b = sandbox.snapshot_worktree_state(wt_path)
        assert snap_a == snap_b
        assert len(snap_a) == 64

        # Modifying a tracked file changes snapshot
        (wt_path / "app" / "two.py").write_text("Y = 99\n", encoding="utf-8")
        snap_modified = sandbox.snapshot_worktree_state(wt_path)
        assert snap_modified != snap_a

        # Restoring tracked file restores exact snapshot
        (wt_path / "app" / "two.py").write_text("Y = 2\n", encoding="utf-8")
        assert sandbox.snapshot_worktree_state(wt_path) == snap_a

        # Creating an untracked file changes snapshot
        rogue = wt_path / "app" / "rogue.tmp"
        rogue.write_text("tamper\n", encoding="utf-8")
        assert sandbox.snapshot_worktree_state(wt_path) != snap_a
        rogue.unlink()
        assert sandbox.snapshot_worktree_state(wt_path) == snap_a
    finally:
        sandbox.cleanup_worktree(wt_path)


def test_review_orchestrator_delta_verify_full_policy_and_readonly_guard(
    temp_repo: Path,
) -> None:
    # Epistemic isolation: execute_review never accepts lessons
    assert "lessons" not in inspect.signature(ReviewOrchestrator.execute_review).parameters

    cfg = load_config(temp_repo)
    sandbox = GitWorktreeSandbox(temp_repo, protected_paths=cfg.protected_paths)
    spec = _sample_spec()
    wt_path, base_sha = sandbox.prepare_worktree(spec.id, "fc/FEAT-013-orch", "main")
    try:
        (wt_path / "app" / "fix_target.py").write_text("VAL = 1\n", encoding="utf-8")
        (wt_path / "app" / "untouched.py").write_text("OK = True\n", encoding="utf-8")
        sha_r0 = sandbox.commit_all(wt_path, "feat: initial")
        full_diff_r0 = sandbox.get_diff(wt_path, base_sha)

        runner = MockRunner(
            {
                spec.id: MockScenario(
                    findings_by_round={
                        0: [
                            MockFindingSpec(
                                severity=FindingSeverity.MAJOR,
                                file_path="app/fix_target.py",
                                line=1,
                                title="VAL must be positive > 1",
                                detail="Set VAL to 2.",
                            )
                        ],
                        1: [
                            MockFindingSpec(
                                severity=FindingSeverity.MAJOR,
                                file_path="app/untouched.py",
                                line=1,
                                title="Moving goalpost on untouched file",
                                detail="Should be deterministically downgraded.",
                            )
                        ],
                    }
                )
            }
        )
        orchestrator = ReviewOrchestrator(
            sandbox=sandbox,
            runner=runner,
            policy=ReviewPolicyConfig(scope_policy=ReviewScopePolicy.FROZEN_DELTA),
        )

        # Round 0 -> unified DISCOVERY (full scope)
        res_r0 = orchestrator.execute_review(
            run_id="run-001",
            spec=spec,
            worktree_path=wt_path,
            base_sha=base_sha,
            head_sha=sha_r0,
            round_num=0,
            diff_text=full_diff_r0,
            changed_files=["app/fix_target.py", "app/untouched.py"],
        )
        assert res_r0.passed is False
        assert runner.review_calls[0].review_mode == ReviewMode.DISCOVERY
        assert runner.review_calls[0].scoped_followup is False
        assert runner.review_calls[0].prior_findings == []

        # Auto-Fix modifies only app/fix_target.py
        (wt_path / "app" / "fix_target.py").write_text("VAL = 2\n", encoding="utf-8")
        sha_r1 = sandbox.commit_all(wt_path, "fix: update VAL")
        full_diff_r1 = sandbox.get_diff(wt_path, base_sha)

        # Round 1 -> single unified scoped DISCOVERY downgrades untouched-file major -> passes!
        res_r1 = orchestrator.execute_review(
            run_id="run-001",
            spec=spec,
            worktree_path=wt_path,
            base_sha=base_sha,
            head_sha=sha_r1,
            round_num=1,
            diff_text=full_diff_r1,
            changed_files=["app/fix_target.py", "app/untouched.py"],
            prev_head_sha=sha_r0,
            prior_findings=build_issue_ledger(res_r0.findings),
        )
        assert res_r1.passed is True
        assert len(runner.review_calls) == 2
        assert runner.review_calls[1].review_mode == ReviewMode.DISCOVERY
        assert runner.review_calls[1].scoped_followup is True
        assert runner.review_calls[1].prev_head_sha == sha_r0
        assert runner.review_calls[1].delta_changed_files == ["app/fix_target.py"]
        assert "-VAL = 1" in runner.review_calls[1].delta_diff_text
        assert len(runner.review_calls[1].prior_findings) == 1
        assert res_r1.findings[0].severity == FindingSeverity.MINOR
        assert res_r1.findings[0].original_severity == FindingSeverity.MAJOR
        assert res_r1.findings[0].disposition == FindingDisposition.DOWNGRADED_OUT_OF_SCOPE

        # With scope_policy=FULL, Round 1 stays full-scope and does NOT downgrade untouched-file
        res_r1_full = orchestrator.execute_review(
            run_id="run-001",
            spec=spec,
            worktree_path=wt_path,
            base_sha=base_sha,
            head_sha=sha_r1,
            round_num=1,
            diff_text=full_diff_r1,
            changed_files=["app/fix_target.py", "app/untouched.py"],
            prev_head_sha=sha_r0,
            prior_findings=build_issue_ledger(res_r0.findings),
            policy=ReviewPolicyConfig(scope_policy=ReviewScopePolicy.FULL),
        )
        assert res_r1_full.passed is False
        assert runner.review_calls[2].review_mode == ReviewMode.DISCOVERY
        assert runner.review_calls[2].scoped_followup is False

        # Read-only snapshot guard trips if a rogue reviewer writes into the worktree
        class MutatingReviewRunner(MockRunner):
            def run_review(self, request: ReviewRequest) -> ReviewResult:
                (request.worktree_path / "app" / "rogue_edit.py").write_text(
                    "TAMPERED = True\n", encoding="utf-8"
                )
                return ReviewResult(summary="Clean", findings=[])

        rogue_orch = ReviewOrchestrator(sandbox=sandbox, runner=MutatingReviewRunner())
        with pytest.raises(ReadOnlyReviewViolationError, match="mutated read-only worktree"):
            rogue_orch.execute_review(
                run_id="run-002",
                spec=spec,
                worktree_path=wt_path,
                base_sha=base_sha,
                head_sha=sha_r1,
                round_num=0,
                diff_text=full_diff_r1,
                changed_files=["app/fix_target.py"],
            )
    finally:
        sandbox.cleanup_worktree(wt_path)


def test_review_orchestrator_delta_verify_keeps_dotfile_regression_blocking(
    temp_repo: Path,
) -> None:
    cfg = load_config(temp_repo)
    sandbox = GitWorktreeSandbox(temp_repo, protected_paths=cfg.protected_paths)
    spec = _sample_spec()
    wt_path, base_sha = sandbox.prepare_worktree(spec.id, "fc/FEAT-013-dotfile", "main")
    try:
        (wt_path / "app" / "fix_target.py").write_text("VAL = 1\n", encoding="utf-8")
        sha_r0 = sandbox.commit_all(wt_path, "feat: initial")

        (wt_path / ".github" / "workflows").mkdir(parents=True, exist_ok=True)
        (wt_path / ".github" / "workflows" / "ci.yml").write_text(
            "name: broken\n", encoding="utf-8"
        )
        sha_r1 = sandbox.commit_all(wt_path, "fix: touch workflow dotfile")
        full_diff_r1 = sandbox.get_diff(wt_path, base_sha)

        runner = MockRunner(
            {
                spec.id: MockScenario(
                    findings_by_round={
                        1: [
                            MockFindingSpec(
                                severity=FindingSeverity.MAJOR,
                                file_path=".github/workflows/ci.yml",
                                line=1,
                                title="Broken workflow trigger",
                                detail="Workflow lacks on: trigger.",
                            )
                        ],
                    }
                )
            }
        )
        orchestrator = ReviewOrchestrator(
            sandbox=sandbox,
            runner=runner,
            policy=ReviewPolicyConfig(scope_policy=ReviewScopePolicy.FROZEN_DELTA),
        )
        res_r1 = orchestrator.execute_review(
            run_id="run-dotfile",
            spec=spec,
            worktree_path=wt_path,
            base_sha=base_sha,
            head_sha=sha_r1,
            round_num=1,
            diff_text=full_diff_r1,
            changed_files=["app/fix_target.py", ".github/workflows/ci.yml"],
            prev_head_sha=sha_r0,
            prior_findings=[
                _make_finding(
                    fid="run-dotfile-r0-f1",
                    round_num=0,
                    severity=FindingSeverity.MAJOR,
                    file_path="app/fix_target.py",
                    title="Initial issue",
                )
            ],
        )
        assert res_r1.passed is False
        assert runner.review_calls[0].delta_changed_files == [".github/workflows/ci.yml"]
        assert res_r1.findings[0].severity == FindingSeverity.MAJOR
        assert res_r1.findings[0].disposition == FindingDisposition.ACTIVE
    finally:
        sandbox.cleanup_worktree(wt_path)


def test_delta_attack_coverage_accounting_recovery_and_fail_closed_gate(
    temp_repo: Path,
) -> None:
    from forgecruise.models import ReviewCompletionStatus, ReviewResult

    cfg = load_config(temp_repo)
    sandbox = GitWorktreeSandbox(temp_repo, protected_paths=cfg.protected_paths)
    spec = _sample_spec()
    wt_path, base_sha = sandbox.prepare_worktree(spec.id, "fc/FEAT-013-delta-cov", "main")
    try:
        (wt_path / "app" / "core.py").write_text("X = 1\n", encoding="utf-8")
        sha_r0 = sandbox.commit_all(wt_path, "feat: initial")

        # Round 1 creates a >512 KiB Tier-1 delta inspected via pinned refs (zero sharding)
        big_delta_body = "\n".join(f"DELTA_LINE_{i:05d} = '{'z' * 80}'" for i in range(6000)) + "\n"
        (wt_path / "app" / "core.py").write_text(big_delta_body, encoding="utf-8")
        sha_r1 = sandbox.commit_all(wt_path, "fix: large delta refactor")
        full_diff_r1 = sandbox.get_diff(wt_path, base_sha)
        assert len(full_diff_r1.encode("utf-8")) > 512 * 1024

        # 1. Oversized delta completes in a single pinned-ref DELTA_ATTACK call with manifest
        runner_ok = MockRunner()
        orch_ok = ReviewOrchestrator(
            sandbox=sandbox,
            runner=runner_ok,
            policy=ReviewPolicyConfig(scope_policy=ReviewScopePolicy.FROZEN_DELTA),
        )
        res_ok = orch_ok.execute_review(
            run_id="run-delta-ok",
            spec=spec,
            worktree_path=wt_path,
            base_sha=base_sha,
            head_sha=sha_r1,
            round_num=1,
            diff_text=full_diff_r1,
            changed_files=["app/core.py"],
            prev_head_sha=sha_r0,
            prior_findings=[],
        )
        assert res_ok.completion_status == ReviewCompletionStatus.COMPLETE
        assert res_ok.passed is True
        assert res_ok.tier1_truncated_bytes == 0
        assert res_ok.truncated_files == []
        assert len(runner_ok.review_calls) == 1
        delta_req = runner_ok.review_calls[0]
        assert delta_req.review_mode == ReviewMode.DISCOVERY
        assert delta_req.scoped_followup is True
        assert delta_req.prev_head_sha == sha_r0
        assert delta_req.head_sha == sha_r1
        assert delta_req.prior_findings == []
        assert [e.path for e in delta_req.delta_diff_manifest] == ["app/core.py"]
        assert delta_req.delta_diff_manifest[0].added_lines == 6000

        # 2. Runner-declared incomplete inspection fails closed with INCOMPLETE
        def _incomplete_handler(_req: ReviewRequest) -> ReviewResult:
            return ReviewResult(
                summary="Could not inspect app/core.py completely",
                findings=[],
                completion_status=ReviewCompletionStatus.INCOMPLETE,
                incomplete_reason="Unable to inspect full delta for app/core.py",
            )

        runner_fail = MockRunner({spec.id: MockScenario(review_handler=_incomplete_handler)})
        orch_fail = ReviewOrchestrator(
            sandbox=sandbox,
            runner=runner_fail,
            policy=ReviewPolicyConfig(scope_policy=ReviewScopePolicy.FROZEN_DELTA),
        )
        res_fail = orch_fail.execute_review(
            run_id="run-delta-fail",
            spec=spec,
            worktree_path=wt_path,
            base_sha=base_sha,
            head_sha=sha_r1,
            round_num=1,
            diff_text=full_diff_r1,
            changed_files=["app/core.py"],
            prev_head_sha=sha_r0,
            prior_findings=[],
        )
        assert res_fail.findings == []
        assert res_fail.completion_status == ReviewCompletionStatus.INCOMPLETE
        assert res_fail.passed is False
        assert res_fail.incomplete_reason is not None
        assert "Unable to inspect full delta" in res_fail.incomplete_reason
    finally:
        sandbox.cleanup_worktree(wt_path)


def test_two_round_carried_finding_disposition_reason_reaches_autofix_and_ledger_audit_prompts(
    temp_repo: Path,
) -> None:
    cfg = load_config(temp_repo)
    sandbox = GitWorktreeSandbox(temp_repo, protected_paths=cfg.protected_paths)
    spec = _sample_spec()
    wt_path, base_sha = sandbox.prepare_worktree(spec.id, "fc/FEAT-013-carry-reason", "main")
    counterexample = "COUNTEREXAMPLE_R1: parse('   ') still raises KeyError at app/fix_target.py:1"
    lesson = Lesson(
        id="LES-901",
        title="Coding-only lesson must never leak to review",
        status=LessonStatus.ACTIVE,
        applies_to_kinds=[SpecKind.FEAT],
        path_globs=["app/**"],
        cue="Editing app/fix_target.py",
        guidance="Normalize whitespace before lookup.",
    )
    try:
        (wt_path / "app" / "fix_target.py").write_text("VAL = 1\n", encoding="utf-8")
        sha_r0 = sandbox.commit_all(wt_path, "feat: initial")
        full_diff_r0 = sandbox.get_diff(wt_path, base_sha)

        def _handler(req: ReviewRequest) -> ReviewResult:
            if req.round_num == 0:
                return ReviewResult(
                    summary="Initial blocker found.",
                    findings=[
                        ReviewFinding(
                            id="run-carry-r0-f1",
                            run_id=req.run_id,
                            round_num=0,
                            severity=FindingSeverity.BLOCKER,
                            category="correctness",
                            file_path="app/fix_target.py",
                            line=1,
                            title="Missing empty-input guard",
                            detail="Empty or whitespace input raises KeyError.",
                            evidence_trace="app/fix_target.py:1 -> parse('') -> KeyError",
                            spec_clause="## Goal: Deliver convergent review.",
                        )
                    ],
                )
            if req.round_num == 1:
                return ReviewResult(
                    summary="Prior item still open.",
                    resolved_finding_ids=[],
                    findings=[
                        item.model_copy(
                            update={
                                "round_num": 1,
                                "origin_finding_id": item.id,
                                "disposition_reason": counterexample,
                            }
                        )
                        for item in req.prior_findings
                    ],
                )
            return ReviewResult(
                summary="Resolved on round 2.",
                resolved_finding_ids=[item.id for item in req.prior_findings],
                findings=[],
            )

        runner = MockRunner({spec.id: MockScenario(review_handler=_handler)})
        orchestrator = ReviewOrchestrator(
            sandbox=sandbox,
            runner=runner,
            policy=ReviewPolicyConfig(scope_policy=ReviewScopePolicy.FROZEN_DELTA),
        )

        # Round 0: initial blocking finding
        res_r0 = orchestrator.execute_review(
            run_id="run-carry",
            spec=spec,
            worktree_path=wt_path,
            base_sha=base_sha,
            head_sha=sha_r0,
            round_num=0,
            diff_text=full_diff_r0,
            changed_files=["app/fix_target.py"],
        )
        assert res_r0.passed is False
        ledger_r0 = build_issue_ledger(res_r0.findings)

        # Round 1: incomplete fix -> LEDGER_AUDIT retains finding with distinctive counterexample
        (wt_path / "app" / "fix_target.py").write_text("VAL = 2\n", encoding="utf-8")
        sha_r1 = sandbox.commit_all(wt_path, "fix: round 1 partial guard")
        full_diff_r1 = sandbox.get_diff(wt_path, base_sha)

        res_r1 = orchestrator.execute_review(
            run_id="run-carry",
            spec=spec,
            worktree_path=wt_path,
            base_sha=base_sha,
            head_sha=sha_r1,
            round_num=1,
            diff_text=full_diff_r1,
            changed_files=["app/fix_target.py"],
            prev_head_sha=sha_r0,
            prior_findings=ledger_r0,
        )
        assert res_r1.passed is False
        ledger_r1 = build_issue_ledger(res_r1.findings)
        assert len(ledger_r1) == 1
        assert ledger_r1[0].origin_finding_id == "run-carry-r0-f1"
        assert counterexample in ledger_r1[0].disposition_reason

        # Auto-Fix Round 2 prompt receives carried id, origin_finding_id, trace, clause, and reason
        autofix_prompt = build_coding_prompt(
            CodingRequest(
                run_id="run-carry",
                spec=spec,
                worktree_path=wt_path,
                base_sha=base_sha,
                head_sha=sha_r1,
                round_num=2,
                is_autofix=True,
                prior_findings=ledger_r1,
            ),
            [lesson],
        )
        assert f"finding_id=`{ledger_r1[0].id}`" in autofix_prompt
        assert "origin_finding_id=`run-carry-r0-f1`" in autofix_prompt
        assert "app/fix_target.py:1 -> parse('') -> KeyError" in autofix_prompt
        assert "## Goal: Deliver convergent review." in autofix_prompt
        assert counterexample in autofix_prompt
        assert "LES-901" in autofix_prompt
        assert "smallest coherent local patch" in autofix_prompt

        # Round 2 LEDGER_AUDIT receives bounded disposition_reason without leaking Lessons/coding
        (wt_path / "app" / "fix_target.py").write_text("VAL = 3\n", encoding="utf-8")
        sha_r2 = sandbox.commit_all(wt_path, "fix: round 2 whitespace guard")
        full_diff_r2 = sandbox.get_diff(wt_path, base_sha)

        orchestrator.execute_review(
            run_id="run-carry",
            spec=spec,
            worktree_path=wt_path,
            base_sha=base_sha,
            head_sha=sha_r2,
            round_num=2,
            diff_text=full_diff_r2,
            changed_files=["app/fix_target.py"],
            prev_head_sha=sha_r1,
            prior_findings=ledger_r1,
        )
        round2_reqs = [
            req
            for req in runner.review_calls
            if req.round_num == 2 and req.review_mode == ReviewMode.DISCOVERY
        ]
        assert len(round2_reqs) == 1
        assert round2_reqs[0].scoped_followup is True
        audit_prompt_r2 = build_review_prompt(round2_reqs[0])
        assert counterexample in audit_prompt_r2
        assert "Latest disposition reason:" in audit_prompt_r2
        assert "LES-901" not in audit_prompt_r2
        assert "Active Engineering Lessons" not in audit_prompt_r2
        assert "Auto-Fix Closing Instructions" not in audit_prompt_r2
        assert "smallest coherent local patch" not in audit_prompt_r2
        assert "forgecruise-pr-notes" not in audit_prompt_r2
    finally:
        sandbox.cleanup_worktree(wt_path)


@pytest.mark.parametrize("other_change", [True, False])
def test_toolless_judge_labels_cumulative_only_candidate(
    tmp_path: Path, other_change: bool
) -> None:
    earlier = "diff --git a/app/a.py b/app/a.py\n@@ -1 +1 @@\n-old\n+earlier\n"
    delta = "diff --git a/app/b.py b/app/b.py\n@@ -1 +1 @@\n-old\n+latest\n" if other_change else ""
    candidate = _make_finding(file_path="app/a.py", line=1)
    prev, head = "2" * 40, "3" * 40
    evidence, files = extract_diff_slice_for_findings(
        earlier + delta, [candidate], prev_head_sha=prev, head_sha=head, delta_diff_text=delta
    )
    request = ReviewRequest(
        run_id="run-001",
        spec=_sample_spec(),
        worktree_path=tmp_path,
        base_sha="1" * 40,
        prev_head_sha=prev,
        head_sha=head,
        round_num=1,
        diff_text=evidence,
        changed_files=files,
        review_mode=ReviewMode.SKEPTIC_VERIFY,
        prior_findings=[candidate],
    )
    prompt = build_review_prompt(request, allow_shell_inspection=False)
    assert files == ["app/a.py"]
    assert "+latest" not in prompt
    marker = f'# No incremental changes ({prev[:8]}..{head[:8]}): "app/a.py"'
    assert (
        prompt.index(marker)
        < prompt.index("# Cumulative Base-to-Head Diff")
        < prompt.index(earlier)
    )
    assert "# Incremental Delta Diff" not in prompt


def test_delta_attack_and_incremental_skeptic_causal_attribution_calibration(
    temp_repo: Path,
) -> None:
    """DELTA_ATTACK and incremental SKEPTIC_VERIFY prioritize prev->head causality cleanly."""
    import json

    from forgecruise.models import FindingVerificationVerdict
    from forgecruise.runners._protocol import (
        CODEX_SKEPTIC_VERIFY_JSON_SCHEMA,
        SKEPTIC_VERIFY_JSON_SCHEMA,
    )

    cfg = load_config(temp_repo)
    sandbox = GitWorktreeSandbox(temp_repo, protected_paths=cfg.protected_paths)
    spec = _sample_spec()
    wt_path, base_sha = sandbox.prepare_worktree(spec.id, "fc/FIX-016-causal-cal", "main")
    try:
        (wt_path / "app" / "service.py").write_text(
            "def parse(val: str) -> str:\n    return val.strip()\n",
            encoding="utf-8",
        )
        sha_r0 = sandbox.commit_all(wt_path, "feat: round 0")

        (wt_path / "app" / "service.py").write_text(
            "def parse(val: str) -> str:\n    return val\n",
            encoding="utf-8",
        )
        sha_r1 = sandbox.commit_all(wt_path, "fix: round 1 removes strip")
        full_diff_r1 = sandbox.get_diff(wt_path, base_sha)

        primary_calls: list[ReviewRequest] = []
        skeptic_calls: list[ReviewRequest] = []

        class _RecordingRunner:
            def __init__(self, runner_kind: str, model: str, handler: object) -> None:
                self.runner_kind = runner_kind
                self.model = model
                self._handler = handler

            def run_review(self, request: ReviewRequest) -> ReviewResult:
                assert callable(self._handler)
                return self._handler(request)

        def _primary_handler(req: ReviewRequest) -> ReviewResult:
            primary_calls.append(req)
            if req.review_mode == ReviewMode.DISCOVERY and req.scoped_followup:
                return ReviewResult(
                    summary="Potential delta regression",
                    resolved_finding_ids=[],
                    findings=[
                        _make_finding(
                            fid="r1-cand",
                            round_num=1,
                            severity=FindingSeverity.MAJOR,
                            file_path="app/service.py",
                            line=2,
                            title="Removed whitespace strip in parse()",
                            detail="Round 1 removed .strip() from parse(), breaking callers.",
                            evidence_trace="app/service.py:2 -> parse(' x ') returns ' x '",
                        )
                    ],
                )
            return ReviewResult(summary="clean", findings=[])

        def _skeptic_handler(req: ReviewRequest) -> ReviewResult:
            skeptic_calls.append(req)
            return ReviewResult(
                summary="Confirmed incremental regression",
                findings=[],
                verdicts=[
                    FindingVerificationVerdict(
                        finding_id=f.id,
                        confirmed=True,
                        rationale="Verified via prev_head_sha..head_sha that .strip() was removed.",
                    )
                    for f in req.prior_findings
                ],
            )

        primary = _RecordingRunner("codex", "gpt-6.3-astra", _primary_handler)
        skeptic = _RecordingRunner("antigravity", "Gemini Neon", _skeptic_handler)
        orchestrator = ReviewOrchestrator(
            sandbox=sandbox,
            runner=primary,  # type: ignore[arg-type]
            skeptic_verifier_runner=skeptic,  # type: ignore[arg-type]
            policy=ReviewPolicyConfig(
                scope_policy=ReviewScopePolicy.FROZEN_DELTA,
                skeptic_verifier_mode="auto",
            ),
        )
        res = orchestrator.execute_review(
            run_id="run-fix016",
            spec=spec,
            worktree_path=wt_path,
            base_sha=base_sha,
            head_sha=sha_r1,
            round_num=1,
            diff_text=full_diff_r1,
            changed_files=["app/service.py"],
            prev_head_sha=sha_r0,
            prior_findings=[],
        )
        assert res.passed is False
        assert [req.review_mode for req in primary_calls] == [ReviewMode.DISCOVERY]
        assert primary_calls[0].scoped_followup is True
        assert len(skeptic_calls) == 1

        # DELTA_ATTACK enforces prev->head causal attribution and excludes untouched defects
        attack_prompt = build_review_prompt(primary_calls[0])
        assert "Explicit Prev-to-Head Causal Attribution" in attack_prompt
        assert "introduced or worsened between `prev_head_sha` and `head_sha`" in attack_prompt
        assert "pre-existing unchanged defects" in attack_prompt
        assert "Active Engineering Lessons" not in attack_prompt

        # Non-council incremental SKEPTIC_VERIFY leads with Incremental Delta Diff first
        sk_req = skeptic_calls[0]
        assert sk_req.review_mode == ReviewMode.SKEPTIC_VERIFY
        assert sk_req.prev_head_sha == sha_r0
        assert "# Incremental Delta Diff" in sk_req.diff_text
        assert "# Cumulative Base-to-Head Diff" in sk_req.diff_text
        assert sk_req.diff_text.index("# Incremental Delta Diff") < sk_req.diff_text.index(
            "# Cumulative Base-to-Head Diff"
        )

        # Shell-enabled & tool-less incremental prompts both deliver prev->head causal priority
        sk_shell = build_review_prompt(sk_req, allow_shell_inspection=True)
        assert sk_shell.index(f"{sha_r0} {sha_r1} -- <path>") < sk_shell.index(
            f"{base_sha} {sha_r1} -- <path>"
        )
        assert "pre-existing unchanged defect in a touched file" in sk_shell
        assert "NEVER auto-dismissing a proven severe security, boundary, or data-loss defect" in (
            sk_shell
        )

        sk_toolless = build_review_prompt(sk_req, allow_shell_inspection=False)
        assert "git diff " not in sk_toolless
        assert f"Incremental Causal Priority (`{sha_r0}..{sha_r1}`)" in sk_toolless
        assert "# Incremental Delta Diff" in sk_toolless
        assert "# Cumulative Base-to-Head Diff" in sk_toolless

        # Existing verdict JSON schemas remain unchanged (no new schema fields added)
        for raw_schema in (SKEPTIC_VERIFY_JSON_SCHEMA, CODEX_SKEPTIC_VERIFY_JSON_SCHEMA):
            schema = json.loads(raw_schema)
            verdict_props = set(schema["properties"]["verdicts"]["items"]["properties"].keys())
            assert verdict_props == {"finding_id", "confirmed", "adjusted_severity", "rationale"}
    finally:
        sandbox.cleanup_worktree(wt_path)


def test_run_review_worktree_legacy_mode_forwarding_without_stale_shard_field(
    tmp_path: Path,
) -> None:
    """`run_review_worktree` forwards legacy modes without injecting `shard_large_diffs`."""
    from types import SimpleNamespace

    from forgecruise.engine._controls import run_review_worktree
    from forgecruise.models import PathBoundaryCheck

    base_sha = "1" * 40
    head_sha = "2" * 40
    prev_sha = "3" * 40
    spec = _sample_spec()
    captured: list[dict[str, object]] = []

    class _StubSandbox:
        def resolve_base_sha(self, _wt: Path, _target: str) -> str:
            return base_sha

        def get_head_sha(self, _wt: Path) -> str:
            return head_sha

        def get_diff(self, _wt: Path, _base: str) -> str:
            return "diff --git a/app/service.py b/app/service.py\n"

        def check_path_boundaries(
            self, _wt: Path, _base: str, _spec: SpecContract
        ) -> PathBoundaryCheck:
            return PathBoundaryCheck(passed=True, changed_files=["app/service.py"])

    class _StubConvergence:
        def run_convergent_review(self, **kwargs: object) -> ReviewResult:
            captured.append(kwargs)
            return ReviewResult(summary="clean", findings=[])

    def _make_runtime(scope: ReviewScopePolicy) -> SimpleNamespace:
        return SimpleNamespace(
            sandbox=_StubSandbox(),
            config=SimpleNamespace(review_policy=ReviewPolicyConfig(scope_policy=scope)),
        )

    # 1. FULL forces ReviewScopePolicy.FULL and forwards ReviewMode.FULL cleanly
    run_review_worktree(
        _make_runtime(ReviewScopePolicy.FROZEN_DELTA),  # type: ignore[arg-type]
        _StubConvergence(),  # type: ignore[arg-type]
        spec,
        tmp_path,
        round_num=2,
        prev_head_sha=prev_sha,
        review_mode=ReviewMode.FULL,
    )
    full_call = captured[-1]
    full_pol = full_call["policy"]
    assert isinstance(full_pol, ReviewPolicyConfig)
    assert full_pol.scope_policy == ReviewScopePolicy.FULL
    assert full_call["review_mode"] == ReviewMode.FULL
    assert full_call["round_num"] == 2
    assert not hasattr(full_pol, "shard_large_diffs")
    assert "shard_large_diffs" not in full_pol.__dict__
    assert "shard_large_diffs" not in full_pol.model_dump()

    # 2. DELTA_VERIFY sets FROZEN_DELTA and promotes round 0 -> 1 when prev_head_sha is set
    run_review_worktree(
        _make_runtime(ReviewScopePolicy.FULL),  # type: ignore[arg-type]
        _StubConvergence(),  # type: ignore[arg-type]
        spec,
        tmp_path,
        round_num=0,
        prev_head_sha=prev_sha,
        review_mode=ReviewMode.DELTA_VERIFY,
    )
    delta_call = captured[-1]
    delta_pol = delta_call["policy"]
    assert isinstance(delta_pol, ReviewPolicyConfig)
    assert delta_pol.scope_policy == ReviewScopePolicy.FROZEN_DELTA
    assert delta_call["review_mode"] == ReviewMode.DELTA_VERIFY
    assert delta_call["round_num"] == 1
    assert not hasattr(delta_pol, "shard_large_diffs")
    assert "shard_large_diffs" not in delta_pol.__dict__
    assert "shard_large_diffs" not in delta_pol.model_dump()

    # Without prev_head_sha, DELTA_VERIFY keeps round_num=0
    run_review_worktree(
        _make_runtime(ReviewScopePolicy.FULL),  # type: ignore[arg-type]
        _StubConvergence(),  # type: ignore[arg-type]
        spec,
        tmp_path,
        round_num=0,
        prev_head_sha=None,
        review_mode=ReviewMode.DELTA_VERIFY,
    )
    assert captured[-1]["round_num"] == 0
    assert captured[-1]["review_mode"] == ReviewMode.DELTA_VERIFY

    # 3. Legacy SHARD input is forwarded without mutating policy or injecting shard_large_diffs
    run_review_worktree(
        _make_runtime(ReviewScopePolicy.FROZEN_DELTA),  # type: ignore[arg-type]
        _StubConvergence(),  # type: ignore[arg-type]
        spec,
        tmp_path,
        round_num=0,
        review_mode=ReviewMode.SHARD,
    )
    shard_call = captured[-1]
    shard_pol = shard_call["policy"]
    assert isinstance(shard_pol, ReviewPolicyConfig)
    assert shard_pol.scope_policy == ReviewScopePolicy.FROZEN_DELTA
    assert shard_call["review_mode"] == ReviewMode.SHARD
    assert shard_call["round_num"] == 0
    assert not hasattr(shard_pol, "shard_large_diffs")
    assert "shard_large_diffs" not in shard_pol.__dict__
    assert "shard_large_diffs" not in shard_pol.model_dump()
