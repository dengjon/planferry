"""Comprehensive unit & integration tests for unified multi-seat Council review (FEAT-057)."""

from __future__ import annotations

import json
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from forgecruise.ade.orca import OrcaAgentRunner
from forgecruise.config import (
    ConfigError,
    CouncilMemberConfig,
    CouncilPolicyConfig,
    HostKind,
    LocalOverridesConfig,
    ProjectConfig,
    ReviewPolicyConfig,
    RunnerKind,
    deep_merge_config_dicts,
    load_config,
)
from forgecruise.council import (
    SEAT_CATALOG,
    CouncilExecutionPlan,
    CouncilTriggerReason,
    CouncilVerdict,
    PromotionMatchSource,
    ResolvedCouncilMember,
    build_engine_seat_spec,
    detect_promotion_pr,
    execute_council_seats,
    resolve_council_execution_plan,
    resolve_pr_council_trigger,
    resolve_spec_council_trigger,
)
from forgecruise.engine import WorkflowEngine
from forgecruise.engine._convergence_ops import build_post_convergence_pr_context
from forgecruise.engine._planner_rules import has_verified_open_pr_for_resume
from forgecruise.engine._review_ops import persist_annotated_findings
from forgecruise.engine.convergence import ConvergenceConfig
from forgecruise.hosts.local import LocalGitAdapter
from forgecruise.models import (
    CheckStatus,
    CodingRequest,
    CodingResult,
    FindingDisposition,
    FindingSeverity,
    FindingVerificationVerdict,
    HandoffStage,
    Lesson,
    NeedsHumanGate,
    PullRequestInfo,
    PullRequestState,
    ReasoningEffort,
    ReviewCompletionStatus,
    ReviewFinding,
    ReviewMode,
    ReviewRequest,
    ReviewResult,
    ReviewScopePolicy,
    RunPhase,
    RunRecord,
    RunStage,
    SpecContract,
    SpecKind,
    SpecStatus,
    StepKind,
    StepStatus,
)
from forgecruise.review import ReadOnlyReviewViolationError
from forgecruise.runners._protocol import TransientRunnerError
from forgecruise.runners.antigravity import AntigravityRunner
from forgecruise.runners.codex import CodexRunner
from forgecruise.runners.mock import MockRunner
from forgecruise.specs import FilesystemSpecStore
from forgecruise.store import RuntimeStore
from forgecruise.workspace import GitWorktreeSandbox
from pydantic import ValidationError


def _run_events(store: RuntimeStore, run_id: str) -> list[Any]:
    return [ev for ev in store.list_events() if ev.run_id == run_id]


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-c", "core.hooksPath=/dev/null", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


def _init_repo(tmp_path: Path, *, branches: tuple[str, ...] = ()) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir(parents=True)
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Test User")
    _git(repo, "config", "user.email", "test@example.com")
    (repo / "app").mkdir(parents=True, exist_ok=True)
    (repo / "app" / "core.py").write_text("VALUE = 1\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "initial commit")
    for branch in branches:
        _git(repo, "branch", branch)
    return repo


def _make_engine(
    repo: Path,
    *,
    config: ProjectConfig | None = None,
    runner: Any | None = None,
    review_runner: Any | None = None,
    converge_runner: Any | None = None,
    converge_review_runner: Any | None = None,
    skeptic_verifier_runner: Any | None = None,
    council_member_runners: list[Any] | None = None,
    host: Any | None = None,
    agent_call_semaphore: threading.Semaphore | None = None,
) -> tuple[WorkflowEngine, FilesystemSpecStore, RuntimeStore, GitWorktreeSandbox, Any]:
    cfg = config or ProjectConfig(
        host=HostKind.LOCAL,
        default_verify_cmd="true",
        protected_branches=["main", "master", "release/*"],
    )
    spec_store = FilesystemSpecStore(repo / "specs", repo_root=repo)
    store = RuntimeStore(repo / ".forgecruise" / "state" / "runtime.db")
    sandbox = GitWorktreeSandbox(
        repo,
        protected_paths=cfg.protected_paths,
        worktrees_root=repo / ".forgecruise" / "state" / "worktrees",
        state_dir=repo / ".forgecruise" / "state",
    )
    eff_runner = runner or MockRunner()
    eff_host = host or LocalGitAdapter(repo, store)
    engine = WorkflowEngine(
        repo_root=repo,
        config=cfg,
        spec_store=spec_store,
        store=store,
        sandbox=sandbox,
        runner=eff_runner,
        host=eff_host,
        review_runner=review_runner,
        converge_runner=converge_runner,
        converge_review_runner=converge_review_runner,
        skeptic_verifier_runner=skeptic_verifier_runner,
        council_member_runners=council_member_runners,
        agent_call_semaphore=agent_call_semaphore,
    )
    return engine, spec_store, store, sandbox, eff_host


def _ready_spec(
    spec_store: FilesystemSpecStore,
    *,
    spec_id: str = "FEAT-100",
    slug: str = "council-test",
    target_branch: str = "main",
    allowed_paths: list[str] | None = None,
    review_model: str | None = None,
    review_effort: ReasoningEffort | None = None,
) -> SpecContract:
    created = spec_store.create_spec(
        kind=SpecKind.FEAT,
        slug=slug,
        title=f"Spec {spec_id}",
        spec_id=spec_id,
        target_branch=target_branch,
        spec_review=False,
        allowed_paths=allowed_paths if allowed_paths is not None else ["app/"],
        verify_cmd="true",
        review_model=review_model,
        review_effort=review_effort,
    )
    return spec_store.save_spec(created.model_copy(update={"status": SpecStatus.READY}))


def _fake_agy_proc(argv: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
    envelope = {
        "event": "result",
        "result": {
            "status": "SUCCESS",
            "response": json.dumps({"summary": "agy clean", "findings": []}),
            "structured_output": {"summary": "agy clean", "findings": []},
        },
    }
    return subprocess.CompletedProcess(
        args=argv, returncode=0, stdout=json.dumps(envelope) + "\n", stderr=""
    )


def _fake_codex_proc(argv: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
    events = (
        {"type": "thread.started", "thread_id": "t-council"},
        {"type": "turn.started"},
        {
            "type": "item.completed",
            "item": {
                "type": "agent_message",
                "text": json.dumps({"summary": "codex clean", "findings": []}),
            },
        },
        {"type": "turn.completed"},
    )
    stdout = "\n".join(json.dumps(ev) for ev in events) + "\n"
    return subprocess.CompletedProcess(args=argv, returncode=0, stdout=stdout, stderr="")


class _RecordingReviewRunner:
    """Thread-safe recording runner supporting scripted findings, failures, and delays."""

    def __init__(
        self,
        *,
        name: str = "recorder",
        findings_fn: Any | None = None,
        on_review: Any | None = None,
        mutate_worktree_on_seat: str | None = None,
    ) -> None:
        self.name = name
        self.findings_fn = findings_fn
        self.on_review = on_review
        self.mutate_worktree_on_seat = mutate_worktree_on_seat
        self.coding_calls: list[tuple[CodingRequest, list[Lesson]]] = []
        self.review_calls: list[ReviewRequest] = []
        self._lock = threading.Lock()

    def run_coding(
        self,
        request: CodingRequest,
        lessons: list[Lesson],
        *,
        stop_event: threading.Event | None = None,
    ) -> CodingResult:
        _ = stop_event
        with self._lock:
            self.coding_calls.append((request, list(lessons)))
        target = request.worktree_path / "app" / f"change_r{request.round_num}.py"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(f"ROUND = {request.round_num}\n", encoding="utf-8")
        return CodingResult(summary=f"coded round {request.round_num}", duration_ms=10)

    def run_review(
        self,
        request: ReviewRequest,
        *,
        stop_event: threading.Event | None = None,
    ) -> ReviewResult:
        with self._lock:
            self.review_calls.append(request)
        if self.mutate_worktree_on_seat and self.mutate_worktree_on_seat in request.run_id:
            (request.worktree_path / "mutated.tmp").write_text("oops\n", encoding="utf-8")
        if self.on_review is not None:
            res = self.on_review(request, stop_event)
            if isinstance(res, ReviewResult):
                return res
        if self.findings_fn is not None:
            findings = self.findings_fn(request)
            return ReviewResult(summary=f"{self.name} done", findings=findings, duration_ms=15)
        return ReviewResult(summary=f"{self.name} clean", findings=[], duration_ms=15)


# ======================================================================
# 1. Config & Heterogeneous Model Matrix
# ======================================================================


def test_council_policy_defaults_bounds_and_validation() -> None:
    cfg = ProjectConfig()
    council = cfg.review_policy.council
    assert council.mode == "auto"
    assert council.seats == 3
    assert council.max_parallel_seats == 3
    assert council.on_protected_branches is True
    assert council.on_promotion is True
    assert council.auto_detect_peer_runner is True
    assert council.members == []

    # Bounds
    for bad_seats in (0, 6):
        with pytest.raises(ValidationError):
            CouncilPolicyConfig(seats=bad_seats)
    for bad_par in (0, 6):
        with pytest.raises(ValidationError):
            CouncilPolicyConfig(max_parallel_seats=bad_par)

    # Reject orca and mock in CouncilMemberConfig
    for bad_runner in ("orca", "mock", RunnerKind.ORCA, RunnerKind.MOCK):
        with pytest.raises(ValidationError):
            CouncilMemberConfig.model_validate({"runner": bad_runner})

    # Reject empty/whitespace/control-char models; trim valid models
    for bad_model in ("", "   ", "model\nname", "bad\x00model", "bad\x7fmodel"):
        with pytest.raises(ValidationError):
            CouncilMemberConfig(runner=RunnerKind.ANTIGRAVITY, model=bad_model)

    trimmed = CouncilMemberConfig.model_validate(
        {"runner": "Antigravity", "model": "  Gemini Neon  ", "effort": "HIGH"}
    )
    assert trimmed.runner == RunnerKind.ANTIGRAVITY
    assert trimmed.model == "Gemini Neon"
    assert trimmed.effort == ReasoningEffort.HIGH

    # Same-CLI multi-model entries allowed when len(members) <= seats
    multi_same = CouncilPolicyConfig(
        seats=3,
        members=[
            CouncilMemberConfig(runner=RunnerKind.ANTIGRAVITY, model="Gemini Neon"),
            CouncilMemberConfig(runner=RunnerKind.ANTIGRAVITY, model="Gemini Carbon"),
        ],
    )
    assert len(multi_same.members) == 2

    # Reject len(members) > seats
    with pytest.raises(ValidationError):
        CouncilPolicyConfig(
            seats=1,
            members=[
                CouncilMemberConfig(runner=RunnerKind.ANTIGRAVITY, model="Gemini Neon"),
                CouncilMemberConfig(runner=RunnerKind.CODEX, model="astra-6.3"),
            ],
        )


def test_council_config_layering_null_empty_members_and_non_mapping_errors(tmp_path: Path) -> None:
    base = {
        "review_policy": {
            "council": {
                "mode": "blocking",
                "seats": 4,
                "members": [
                    {"runner": "antigravity", "model": "Gemini Neon", "effort": "high"},
                    {"runner": "codex", "model": "astra-6.3", "effort": "medium"},
                ],
            }
        }
    }
    # Explicit members: [] restores automatic selection while keeping seats=4
    merged_empty = deep_merge_config_dicts(base, {"review_policy": {"council": {"members": []}}})
    cfg_empty = ProjectConfig.model_validate(merged_empty)
    assert cfg_empty.review_policy.council.seats == 4
    assert cfg_empty.review_policy.council.members == []

    # Explicit council: null resets to default CouncilPolicyConfig()
    merged_null = deep_merge_config_dicts(base, {"review_policy": {"council": None}})
    cfg_null = ProjectConfig.model_validate(merged_null)
    assert cfg_null.review_policy.council == CouncilPolicyConfig()

    # Non-mapping council raises ConfigError cleanly
    with pytest.raises(ConfigError):
        deep_merge_config_dicts(base, {"review_policy": {"council": "blocking"}})
    with pytest.raises(ConfigError):
        ProjectConfig.model_validate({"review_policy": {"council": True}})

    # local.yaml partial overlay with 4 members works cleanly with config.yaml seats=4
    cfg_dir = tmp_path / ".forgecruise"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / "config.yaml").write_text(
        "review_policy:\n  council:\n    mode: blocking\n    seats: 4\n",
        encoding="utf-8",
    )
    (cfg_dir / "local.yaml").write_text(
        "review_policy:\n  council:\n    members:\n"
        "      - runner: antigravity\n        model: Gemini Neon\n"
        "      - runner: codex\n        model: astra-6.3\n"
        "      - runner: antigravity\n        model: Gemini Carbon\n"
        "      - runner: codex\n        model: o3\n",
        encoding="utf-8",
    )
    loaded = load_config(tmp_path)
    assert loaded.review_policy.council.seats == 4
    assert len(loaded.review_policy.council.members) == 4
    # Direct LocalOverridesConfig check rejects bad council types
    with pytest.raises(ConfigError):
        LocalOverridesConfig.model_validate({"review_policy": {"council": 123}})


def test_heterogeneous_real_runners_argv_and_zero_cross_cli_leakage(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    captured_argvs: list[list[str]] = []
    lock = threading.Lock()

    def _capture_agy(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        with lock:
            captured_argvs.append(list(argv))
        return _fake_agy_proc(argv, **kwargs)

    def _capture_codex(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        with lock:
            captured_argvs.append(list(argv))
        return _fake_codex_proc(argv, **kwargs)

    agy_runner = AntigravityRunner(
        agy_bin="/usr/bin/agy",
        model="Gemini Neon",
        effort=ReasoningEffort.HIGH,
        runner_fn=_capture_agy,
    )
    codex_runner = CodexRunner(
        codex_bin="/usr/bin/codex",
        model="astra-6.3",
        effort=ReasoningEffort.MEDIUM,
        runner_fn=_capture_codex,
    )

    cfg = ProjectConfig(
        host=HostKind.LOCAL,
        default_verify_cmd="true",
        review_model="SHOULD-NOT-LEAK-CONFIG",
        review_effort=ReasoningEffort.XHIGH,
        review_policy=ReviewPolicyConfig(
            skeptic_verifier_mode="off",
            council=CouncilPolicyConfig(
                mode="auto",
                seats=2,
                members=[
                    CouncilMemberConfig(
                        runner=RunnerKind.ANTIGRAVITY,
                        model="Gemini Neon",
                        effort=ReasoningEffort.HIGH,
                    ),
                    CouncilMemberConfig(
                        runner=RunnerKind.CODEX,
                        model="astra-6.3",
                        effort=ReasoningEffort.MEDIUM,
                    ),
                ],
            ),
        ),
    )
    engine, spec_store, store, _sandbox, _host = _make_engine(
        repo,
        config=cfg,
        council_member_runners=[agy_runner, codex_runner],
    )
    spec = _ready_spec(
        spec_store,
        target_branch="main",
        review_model="SHOULD-NOT-LEAK-SPEC",
        review_effort=ReasoningEffort.MAX,
    )
    run = engine.execute_spec(spec)
    assert run.phase == RunPhase.NEEDS_HUMAN
    assert run.needs_human_gate == NeedsHumanGate.AWAITING_PR_APPROVAL
    assert len(captured_argvs) == 2

    agy_calls = [argv for argv in captured_argvs if argv[0] == "/usr/bin/agy"]
    codex_calls = [argv for argv in captured_argvs if argv[0] == "/usr/bin/codex"]
    assert len(agy_calls) == 1
    assert len(codex_calls) == 1
    assert "--model" in agy_calls[0]
    assert agy_calls[0][agy_calls[0].index("--model") + 1] == "Gemini Neon"
    assert agy_calls[0][agy_calls[0].index("--effort") + 1] == "high"
    assert "astra-6.3" not in agy_calls[0]
    assert "SHOULD-NOT-LEAK-SPEC" not in agy_calls[0]
    assert "SHOULD-NOT-LEAK-CONFIG" not in agy_calls[0]

    assert "-m" in codex_calls[0]
    assert codex_calls[0][codex_calls[0].index("-m") + 1] == "astra-6.3"
    assert "model_reasoning_effort=medium" in codex_calls[0]
    assert "Gemini Neon" not in codex_calls[0]
    assert "SHOULD-NOT-LEAK-SPEC" not in codex_calls[0]
    assert "SHOULD-NOT-LEAK-CONFIG" not in codex_calls[0]


def test_missing_explicit_member_fails_honestly_vs_auto_peer_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_repo(tmp_path)
    spec = SpecContract(
        id="FEAT-101",
        slug="peer-test",
        title="Peer test",
        kind=SpecKind.FEAT,
        status=SpecStatus.READY,
        target_branch="main",
        allowed_paths=["app/"],
    )

    # 1. Auto mode on MockRunner with empty members -> off and NEVER probes PATH
    probed: list[str] = []

    def _spy_which(name: str) -> str | None:
        probed.append(name)
        return f"/usr/bin/{name}"

    mock_plan = resolve_council_execution_plan(
        config=ProjectConfig(),
        spec=spec,
        stage="converge",
        primary_runner=MockRunner(),
        which_fn=_spy_which,
    )
    assert not mock_plan.is_active
    assert probed == []

    # 2. Empty members with CodexRunner + auto_detect_peer_runner=True:
    #    peer available -> [codex(primary), antigravity(model=None, effort=None)]
    codex_primary = CodexRunner(
        codex_bin="/usr/bin/codex", model="astra-6.3", effort=ReasoningEffort.HIGH
    )
    plan_with_peer = resolve_council_execution_plan(
        config=ProjectConfig(),
        spec=spec,
        stage="converge",
        primary_runner=codex_primary,
        primary_model="astra-6.3",
        primary_effort=ReasoningEffort.HIGH,
        which_fn=lambda name: "/usr/bin/agy" if name == "agy" else None,
    )
    assert plan_with_peer.is_active
    assert plan_with_peer.effective_mode == "blocking"
    assert len(plan_with_peer.members) == 2
    assert plan_with_peer.members[0].runner_kind == "codex"
    assert plan_with_peer.members[0].model == "astra-6.3"
    assert plan_with_peer.members[1].runner_kind == "antigravity"
    assert plan_with_peer.members[1].model is None
    assert plan_with_peer.members[1].effort is None
    assert plan_with_peer.members[1].source == "auto_peer"

    # Peer unavailable -> graceful fallback to [primary]
    plan_no_peer = resolve_council_execution_plan(
        config=ProjectConfig(),
        spec=spec,
        stage="converge",
        primary_runner=codex_primary,
        which_fn=lambda _name: None,
    )
    assert plan_no_peer.is_active
    assert len(plan_no_peer.members) == 1
    assert plan_no_peer.members[0].runner_kind == "codex"

    # 3a. Missing configured member CLI fails closed under unavailable_seat_policy=fail_closed
    monkeypatch.setattr("shutil.which", lambda _name: None)
    agy_ok = AntigravityRunner(agy_bin="/usr/bin/agy", runner_fn=_fake_agy_proc)
    missing_codex = CodexRunner(codex_bin="nonexistent-codex-bin")
    cfg = ProjectConfig(
        host=HostKind.LOCAL,
        default_verify_cmd="true",
        review_policy=ReviewPolicyConfig(
            skeptic_verifier_mode="off",
            council=CouncilPolicyConfig(
                mode="blocking",
                seats=2,
                unavailable_seat_policy="fail_closed",
                members=[
                    CouncilMemberConfig(runner=RunnerKind.ANTIGRAVITY, model="Gemini Neon"),
                    CouncilMemberConfig(runner=RunnerKind.CODEX, model="astra-6.3"),
                ],
            ),
        ),
    )
    engine, spec_store, store, _sandbox, _host = _make_engine(
        repo,
        config=cfg,
        council_member_runners=[agy_ok, missing_codex],
    )
    ready = _ready_spec(spec_store, spec_id="FEAT-102", target_branch="main")
    run = engine.execute_spec(ready)
    assert run.phase == RunPhase.NEEDS_HUMAN
    assert run.needs_human_gate == NeedsHumanGate.CIRCUIT_BREAKER_TRIPPED
    council_events = [
        ev for ev in _run_events(store, run.id) if ev.event_type == "review.council_completed"
    ]
    assert len(council_events) == 1
    assert council_events[0].payload["verdict"] == CouncilVerdict.INCOMPLETE.value

    # 3b. Companion: default unavailable_seat_policy="peer_runner" completes 3/3 via Antigravity
    cfg_peer = ProjectConfig(
        host=HostKind.LOCAL,
        default_verify_cmd="true",
        review_policy=ReviewPolicyConfig(
            skeptic_verifier_mode="off",
            council=CouncilPolicyConfig(
                mode="blocking",
                seats=3,
                members=[
                    CouncilMemberConfig(runner=RunnerKind.ANTIGRAVITY, model="Gemini Neon"),
                    CouncilMemberConfig(runner=RunnerKind.CODEX, model="astra-6.3"),
                ],
            ),
        ),
    )
    eng_peer, ss_peer, st_peer, _sb_peer, _h_peer = _make_engine(
        repo,
        config=cfg_peer,
        council_member_runners=[agy_ok, missing_codex],
    )
    ready_peer = _ready_spec(ss_peer, spec_id="FEAT-103", slug="peer-rescue", target_branch="main")
    run_peer = eng_peer.execute_spec(ready_peer)
    assert run_peer.phase == RunPhase.NEEDS_HUMAN
    assert run_peer.needs_human_gate == NeedsHumanGate.AWAITING_PR_APPROVAL
    peer_events = [
        ev
        for ev in _run_events(st_peer, run_peer.id)
        if ev.event_type == "review.council_completed"
    ]
    assert len(peer_events) == 1
    assert peer_events[0].payload["verdict"] == CouncilVerdict.READY_TO_MERGE.value
    assert peer_events[0].payload["succeeded_seats"] == 3
    assert peer_events[0].payload["reassigned_seats"] == 1
    assert peer_events[0].payload["degraded_homogeneity"] is True


def test_orca_and_mismatched_council_runners_rejected_unconditionally(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    cfg = ProjectConfig(
        host=HostKind.LOCAL,
        default_verify_cmd="true",
        review_policy=ReviewPolicyConfig(
            council=CouncilPolicyConfig(
                mode="blocking",
                seats=2,
                members=[
                    CouncilMemberConfig(runner=RunnerKind.ANTIGRAVITY),
                    CouncilMemberConfig(runner=RunnerKind.CODEX),
                ],
            )
        ),
    )
    with pytest.raises(ValueError, match="Orca"):
        _make_engine(repo, config=cfg, council_member_runners=[OrcaAgentRunner(), CodexRunner()])

    with pytest.raises(ValueError, match="configured as 'antigravity'"):
        _make_engine(repo, config=cfg, council_member_runners=[CodexRunner(), CodexRunner()])


# ======================================================================
# 2. Trigger & Entrypoint Matrix
# ======================================================================


def test_dispatch_runs_zero_council_and_single_pass_full_runs_one_council(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    rec = _RecordingReviewRunner()
    cfg = ProjectConfig(
        host=HostKind.LOCAL,
        default_verify_cmd="true",
        review_policy=ReviewPolicyConfig(
            skeptic_verifier_mode="off",
            council=CouncilPolicyConfig(mode="blocking", seats=3),
        ),
    )
    engine, spec_store, store, _sandbox, _host = _make_engine(
        repo, config=cfg, runner=rec, review_runner=rec
    )

    # Dispatch stage -> 0 Council runs (only 1 ordinary review call)
    s_disp = _ready_spec(spec_store, spec_id="FEAT-110", slug="disp-test", target_branch="main")
    r_disp = engine.dispatch_spec(s_disp)
    assert r_disp.phase == RunPhase.HANDED_OFF
    assert len(rec.review_calls) == 1
    assert not any(
        ev.event_type == "review.council_completed" for ev in _run_events(store, r_disp.id)
    )

    # Single-pass run_full_stage -> exactly 1 Council run (3 seats)
    rec.review_calls.clear()
    s_full = _ready_spec(spec_store, spec_id="FEAT-111", slug="full-test", target_branch="main")
    r_full = engine.execute_spec(s_full)
    assert r_full.phase == RunPhase.NEEDS_HUMAN
    assert r_full.needs_human_gate == NeedsHumanGate.AWAITING_PR_APPROVAL
    assert len(rec.review_calls) == 3
    council_evs = [
        ev for ev in _run_events(store, r_full.id) if ev.event_type == "review.council_completed"
    ]
    assert len(council_evs) == 1
    assert council_evs[0].payload["trigger"] == CouncilTriggerReason.PROTECTED_BRANCH.value


def test_two_pass_run_full_stage_after_dispatch_autofix_still_runs_full_council(
    tmp_path: Path,
) -> None:
    repo = _init_repo(tmp_path)
    dispatch_seen: list[ReviewRequest] = []
    converge_seen: list[ReviewRequest] = []

    def _dispatch_review(req: ReviewRequest, _stop: Any) -> ReviewResult:
        dispatch_seen.append(req)
        if req.round_num == 0:
            return ReviewResult(
                summary="disp round 0 found issue",
                findings=[
                    ReviewFinding(
                        id="d-r0-f1",
                        run_id=req.run_id,
                        round_num=0,
                        severity=FindingSeverity.MAJOR,
                        category="correctness",
                        file_path="app/change_r0.py",
                        line=1,
                        title="Needs dispatch fix",
                        detail="Fix in dispatch round 1.",
                        evidence_trace="app/change_r0.py:1",
                    )
                ],
                duration_ms=10,
            )
        return ReviewResult(
            summary="disp clean",
            findings=[],
            resolved_finding_ids=[item.id for item in req.prior_findings],
            duration_ms=10,
        )

    def _converge_findings(req: ReviewRequest) -> list[ReviewFinding]:
        converge_seen.append(req)
        return []

    dispatch_runner = _RecordingReviewRunner(name="disp", on_review=_dispatch_review)
    converge_runner = _RecordingReviewRunner(name="conv", findings_fn=_converge_findings)

    # Distinct dispatch_verify_cmd vs converge_verify_cmd forces two-pass run_full_stage!
    cfg = ProjectConfig(
        host=HostKind.LOCAL,
        dispatch_verify_cmd="true",
        converge_verify_cmd="python3 -c 'pass'",
        review_policy=ReviewPolicyConfig(
            skeptic_verifier_mode="off",
            council=CouncilPolicyConfig(mode="blocking", seats=3),
        ),
    )
    engine, spec_store, store, _sandbox, _host = _make_engine(
        repo,
        config=cfg,
        runner=dispatch_runner,
        review_runner=dispatch_runner,
        converge_runner=converge_runner,
        converge_review_runner=converge_runner,
    )
    spec = _ready_spec(spec_store, spec_id="FEAT-112", slug="two-pass", target_branch="main")
    run = engine.execute_spec(spec)
    assert run.phase == RunPhase.NEEDS_HUMAN
    assert run.needs_human_gate == NeedsHumanGate.AWAITING_PR_APPROVAL
    # Dispatch ran round 0 baseline DISCOVERY + round 1 scoped follow-up DISCOVERY;
    # converge starts at round_num=1 with prev_head_sha=None and still runs full Council.
    assert [(req.review_mode, req.scoped_followup) for req in dispatch_seen] == [
        (ReviewMode.DISCOVERY, False),
        (ReviewMode.DISCOVERY, True),
    ]
    assert len(converge_seen) == 3
    assert all(
        req.round_num == 1 and req.review_mode == ReviewMode.DISCOVERY for req in converge_seen
    )
    council_evs = [
        ev for ev in _run_events(store, run.id) if ev.event_type == "review.council_completed"
    ]
    assert len(council_evs) == 1
    assert council_evs[0].payload["round"] == 1


def test_promotion_non_protected_protected_dedupe_and_flags(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path, branches=("test/basic_func_v0.0.1", "feat/wave1"))
    _git(repo, "checkout", "feat/wave1")
    (repo / "app" / "wave1.py").write_text("WAVE = 1\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "feat: wave1 work")
    _git(repo, "checkout", "main")

    # 1. Promotion targeting non-protected `test/basic_func_v0.0.1` triggers Council (`promotion`)
    rec = _RecordingReviewRunner()
    cfg = ProjectConfig(
        host=HostKind.LOCAL,
        default_verify_cmd="true",
        protected_branches=["main"],
        review_policy=ReviewPolicyConfig(
            skeptic_verifier_mode="off",
            council=CouncilPolicyConfig(mode="blocking", seats=3),
        ),
    )
    engine, spec_store, store, _sandbox, _host = _make_engine(
        repo, config=cfg, runner=rec, review_runner=rec
    )
    promo_non_prot = spec_store.create_promotion_spec(
        promote_from="feat/wave1",
        target_branch="test/basic_func_v0.0.1",
        spec_id="PROMOTE-001",
        wait_for_branch_specs=False,
    )
    promo_non_prot = spec_store.save_spec(
        promo_non_prot.model_copy(update={"status": SpecStatus.READY})
    )
    assert resolve_spec_council_trigger(cfg, promo_non_prot) == CouncilTriggerReason.PROMOTION
    run1 = engine.execute_promotion(promo_non_prot)
    assert run1.phase == RunPhase.MERGED
    assert len([c for c in rec.review_calls if c.review_mode == ReviewMode.DISCOVERY]) == 3
    assert (
        len([c for c in rec.review_calls if c.review_mode == ReviewMode.FINAL_BLOCKER_AUDIT]) == 0
    )
    evs1 = [ev for ev in _run_events(store, run1.id) if ev.event_type == "review.council_completed"]
    assert len(evs1) == 1
    assert evs1[0].payload["trigger"] == CouncilTriggerReason.PROMOTION.value

    # 2. PROTECTED_PROMOTION double trigger (feat/wave2 -> main) executes Council ONCE
    _git(repo, "checkout", "-b", "feat/wave2", "main")
    (repo / "app" / "wave2.py").write_text("WAVE = 2\n", encoding="utf-8")
    _git(repo, "add", "app/wave2.py")
    _git(repo, "commit", "-m", "feat: wave2 work")
    _git(repo, "checkout", "main")

    rec.review_calls.clear()
    promo_prot = spec_store.create_promotion_spec(
        promote_from="feat/wave2",
        target_branch="main",
        spec_id="PROMOTE-002",
        wait_for_branch_specs=False,
    )
    promo_prot = spec_store.save_spec(promo_prot.model_copy(update={"status": SpecStatus.READY}))
    assert resolve_spec_council_trigger(cfg, promo_prot) == CouncilTriggerReason.PROTECTED_PROMOTION
    run2 = engine.execute_promotion(promo_prot)
    assert run2.phase == RunPhase.NEEDS_HUMAN
    assert run2.needs_human_gate == NeedsHumanGate.AWAITING_PR_APPROVAL
    assert len([c for c in rec.review_calls if c.review_mode == ReviewMode.DISCOVERY]) == 3
    assert (
        len([c for c in rec.review_calls if c.review_mode == ReviewMode.FINAL_BLOCKER_AUDIT]) == 0
    )
    evs2 = [ev for ev in _run_events(store, run2.id) if ev.event_type == "review.council_completed"]
    assert len(evs2) == 1
    assert evs2[0].payload["trigger"] == CouncilTriggerReason.PROTECTED_PROMOTION.value

    # 2b. Companion: Promotion with council.mode="off" or "advisory" runs DISCOVERY (0 FINAL_AUDIT)
    for idx, non_block_mode in enumerate(("off", "advisory"), start=1):
        bname_nb = f"feat/wave_nb_{idx}"
        _git(repo, "checkout", "-b", bname_nb, "main")
        (repo / "app" / f"wave_nb_{idx}.py").write_text(f"WAVE_NB = {idx}\n", encoding="utf-8")
        _git(repo, "add", f"app/wave_nb_{idx}.py")
        _git(repo, "commit", "-m", f"feat: wave_nb_{idx}")
        _git(repo, "checkout", "main")

        rec_nb = _RecordingReviewRunner()
        cfg_nb = cfg.model_copy(
            update={
                "review_policy": ReviewPolicyConfig(
                    skeptic_verifier_mode="off",
                    council=CouncilPolicyConfig(mode=non_block_mode, seats=2),
                )
            }
        )
        eng_nb, ss_nb, _st_nb, _sb_nb, _h_nb = _make_engine(
            repo, config=cfg_nb, runner=rec_nb, review_runner=rec_nb
        )
        p_nb = ss_nb.create_promotion_spec(
            promote_from=bname_nb,
            target_branch="main",
            spec_id=f"PROMOTE-00{idx + 2}",
            wait_for_branch_specs=False,
        )
        p_nb = ss_nb.save_spec(p_nb.model_copy(update={"status": SpecStatus.READY}))
        r_nb = eng_nb.execute_promotion(p_nb)
        assert r_nb.phase == RunPhase.NEEDS_HUMAN
        assert r_nb.needs_human_gate == NeedsHumanGate.AWAITING_PR_APPROVAL
        assert (
            len([c for c in rec_nb.review_calls if c.review_mode == ReviewMode.FINAL_BLOCKER_AUDIT])
            == 0
        )
        assert len([c for c in rec_nb.review_calls if c.review_mode == ReviewMode.DISCOVERY]) >= 1

    # 3. integration_review=False skips BOTH blocking & advisory Council
    for idx, mode in enumerate(("blocking", "advisory"), start=3):
        bname = f"feat/wave{idx}"
        _git(repo, "checkout", "-b", bname, "main")
        (repo / "app" / f"wave{idx}.py").write_text(f"WAVE = {idx}\n", encoding="utf-8")
        _git(repo, "add", f"app/wave{idx}.py")
        _git(repo, "commit", "-m", f"feat: wave{idx} work")
        _git(repo, "checkout", "main")

        rec_skip = _RecordingReviewRunner()
        cfg_skip = cfg.model_copy(
            update={
                "review_policy": ReviewPolicyConfig(
                    skeptic_verifier_mode="off",
                    council=CouncilPolicyConfig(mode=mode, seats=3),
                )
            }
        )
        eng_skip, ss_skip, st_skip, _sb, _h = _make_engine(
            repo, config=cfg_skip, runner=rec_skip, review_runner=rec_skip
        )
        p_skip = ss_skip.create_promotion_spec(
            promote_from=bname,
            target_branch="main",
            spec_id=f"PROMOTE-01{idx}",
            integration_review=False,
            wait_for_branch_specs=False,
        )
        p_skip = ss_skip.save_spec(p_skip.model_copy(update={"status": SpecStatus.READY}))
        r_skip = eng_skip.execute_promotion(p_skip)
        assert r_skip.phase == RunPhase.NEEDS_HUMAN
        assert r_skip.needs_human_gate == NeedsHumanGate.AWAITING_PR_APPROVAL
        assert len(rec_skip.review_calls) == 0
        assert not any(
            ev.event_type == "review.council_completed" for ev in _run_events(st_skip, r_skip.id)
        )

    # 4. promotion_autofix=False pauses immediately on blocking Council findings without autofix
    _git(repo, "checkout", "-b", "feat/wave5", "main")
    (repo / "app" / "wave5.py").write_text("WAVE = 5\n", encoding="utf-8")
    _git(repo, "add", "app/wave5.py")
    _git(repo, "commit", "-m", "feat: wave5 work")
    _git(repo, "checkout", "main")

    def _blocking_finding(req: ReviewRequest) -> list[ReviewFinding]:
        if "correctness" in req.run_id:
            return [
                ReviewFinding(
                    id="f1",
                    run_id=req.run_id,
                    round_num=0,
                    severity=FindingSeverity.BLOCKER,
                    category="correctness",
                    file_path="app/wave5.py",
                    line=1,
                    title="Promotion regression",
                    detail="Breaks API.",
                    evidence_trace="app/wave5.py:1",
                )
            ]
        return []

    rec_no_af = _RecordingReviewRunner(findings_fn=_blocking_finding)
    cfg_no_af = cfg.model_copy(update={"promotion_autofix": False})
    eng_no_af, ss_no_af, _st, _sb, _h = _make_engine(
        repo, config=cfg_no_af, runner=rec_no_af, review_runner=rec_no_af
    )
    p_no_af = ss_no_af.create_promotion_spec(
        promote_from="feat/wave5",
        target_branch="main",
        spec_id="PROMOTE-020",
        wait_for_branch_specs=False,
    )
    p_no_af = ss_no_af.save_spec(p_no_af.model_copy(update={"status": SpecStatus.READY}))
    r_no_af = eng_no_af.execute_promotion(p_no_af)
    assert r_no_af.phase == RunPhase.NEEDS_HUMAN
    assert r_no_af.needs_human_gate == NeedsHumanGate.CIRCUIT_BREAKER_TRIPPED
    assert len(rec_no_af.coding_calls) == 0


def test_verification_fingerprint_invalidation_and_dispatch_converge_profile_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_repo(tmp_path)
    cfg = ProjectConfig(
        host=HostKind.LOCAL,
        default_verify_cmd="true",
        protected_branches=["main"],
        review_policy=ReviewPolicyConfig(
            council=CouncilPolicyConfig(
                mode="blocking",
                seats=2,
                members=[
                    CouncilMemberConfig(runner=RunnerKind.ANTIGRAVITY, model="Gemini Neon"),
                    CouncilMemberConfig(runner=RunnerKind.CODEX, model="astra-6.3"),
                ],
            )
        ),
    )
    engine, spec_store, _store, _sandbox, _host = _make_engine(repo, config=cfg)
    spec = _ready_spec(spec_store, spec_id="FEAT-120", target_branch="main")

    # resolve_review_profile remains equal between dispatch & converge (single-pass intact!)
    assert engine.runtime.resolve_review_profile(
        stage="dispatch", spec=spec
    ) == engine.runtime.resolve_review_profile(stage="converge", spec=spec)

    # verification_fingerprint differs between dispatch (no Council) and converge (Council active)
    fp_dispatch = engine.runtime.verification_fingerprint(spec, "a" * 40, stage="dispatch")
    fp_converge = engine.runtime.verification_fingerprint(spec, "a" * 40, stage="converge")
    assert fp_dispatch != fp_converge

    # Changing protected_branches invalidates fingerprint
    engine.runtime.config = cfg.model_copy(update={"protected_branches": ["release/*"]})
    fp_unprot = engine.runtime.verification_fingerprint(spec, "a" * 40, stage="converge")
    assert fp_unprot != fp_converge

    # Swapping member order invalidates fingerprint
    swapped_cfg = cfg.model_copy(
        update={
            "review_policy": ReviewPolicyConfig(
                council=CouncilPolicyConfig(
                    mode="blocking",
                    seats=2,
                    members=[
                        CouncilMemberConfig(runner=RunnerKind.CODEX, model="astra-6.3"),
                        CouncilMemberConfig(runner=RunnerKind.ANTIGRAVITY, model="Gemini Neon"),
                    ],
                )
            )
        }
    )
    engine.runtime.config = swapped_cfg
    fp_swapped = engine.runtime.verification_fingerprint(spec, "a" * 40, stage="converge")
    assert fp_swapped != fp_converge

    # Peer runner capability availability changes invalidate fingerprint when members is empty
    from forgecruise.detect import RunnerCapabilities, clear_runner_capability_cache

    clear_runner_capability_cache()
    codex_runner = CodexRunner(codex_bin="/usr/bin/codex")
    cfg_auto = ProjectConfig(
        host=HostKind.LOCAL,
        protected_branches=["main"],
        review_policy=ReviewPolicyConfig(council=CouncilPolicyConfig(mode="blocking", seats=2)),
    )
    eng_peer, _ss, _st, _sb, _h = _make_engine(
        repo, config=cfg_auto, runner=codex_runner, review_runner=codex_runner
    )
    monkeypatch.setattr(
        "forgecruise.council.probe_runner_capabilities",
        lambda kind, **_kw: RunnerCapabilities(
            runner=str(kind),
            binary=None,
            available=False,
            supports_readonly_review=False,
            review_flags=[],
        ),
    )
    fp_no_peer = eng_peer.runtime.verification_fingerprint(spec, "a" * 40, stage="converge")
    monkeypatch.setattr(
        "forgecruise.council.probe_runner_capabilities",
        lambda kind, **_kw: RunnerCapabilities(
            runner=str(kind),
            binary="/usr/bin/agy",
            available=True,
            supports_readonly_review=True,
            review_flags=["--sandbox"],
            requires_explicit_consent=True,
        ),
    )
    fp_with_peer = eng_peer.runtime.verification_fingerprint(spec, "a" * 40, stage="converge")
    assert fp_no_peer != fp_with_peer

    # Changing unavailable_seat_policy invalidates fingerprint
    eng_peer.runtime.config = cfg_auto.model_copy(
        update={
            "review_policy": ReviewPolicyConfig(
                council=CouncilPolicyConfig(
                    mode="blocking",
                    seats=2,
                    unavailable_seat_policy="fail_closed",
                )
            )
        }
    )
    fp_fail_closed = eng_peer.runtime.verification_fingerprint(spec, "a" * 40, stage="converge")
    assert fp_fail_closed != fp_with_peer


def test_valid_resume_skips_council_and_ci_failure_recovery_runs_full_council(
    tmp_path: Path,
) -> None:
    repo = _init_repo(tmp_path)
    rec = _RecordingReviewRunner()
    cfg = ProjectConfig(
        host=HostKind.LOCAL,
        default_verify_cmd="true",
        protected_branches=["main"],
        review_policy=ReviewPolicyConfig(
            skeptic_verifier_mode="off",
            council=CouncilPolicyConfig(mode="blocking", seats=3),
        ),
    )

    class _CiFlippingHost(LocalGitAdapter):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.fail_sha: str | None = None

        def get_pull_request(
            self, *, branch_name: str, pr_number: int | None = None
        ) -> PullRequestInfo | None:
            pr = super().get_pull_request(branch_name=branch_name, pr_number=pr_number)
            if pr is None:
                return None
            if self.fail_sha and pr.head_sha == self.fail_sha:
                return pr.model_copy(
                    update={"checks_status": CheckStatus.FAILED, "checks_summary": "CI flake"}
                )
            return pr

    spec_store = FilesystemSpecStore(repo / "specs", repo_root=repo)
    store = RuntimeStore(repo / ".forgecruise" / "state" / "runtime.db")
    host = _CiFlippingHost(repo, store)
    sandbox = GitWorktreeSandbox(
        repo,
        protected_paths=cfg.protected_paths,
        worktrees_root=repo / ".forgecruise" / "state" / "worktrees",
        state_dir=repo / ".forgecruise" / "state",
    )
    engine = WorkflowEngine(
        repo_root=repo,
        config=cfg,
        spec_store=spec_store,
        store=store,
        sandbox=sandbox,
        runner=rec,
        review_runner=rec,
        host=host,
    )
    spec = _ready_spec(spec_store, spec_id="FEAT-121", target_branch="main")

    # Initial execute -> passes Council and awaits PR approval
    first_run = engine.execute_spec(spec)
    assert first_run.phase == RunPhase.NEEDS_HUMAN
    assert len(rec.review_calls) == 3
    verified_sha = first_run.head_sha
    assert verified_sha is not None

    # 1. Valid resume (`resume_verified_head_sha=verified_sha`) skips Council cleanly
    rec.review_calls.clear()
    existing_pr = host.get_pull_request(
        branch_name=first_run.branch_name, pr_number=first_run.pr_number
    )
    resumed = engine.converge_spec(spec, pr=existing_pr, resume_verified_head_sha=verified_sha)
    assert resumed.phase == RunPhase.NEEDS_HUMAN
    assert len(rec.review_calls) == 0

    # 2. Skipped-check recovery where remote CI fails -> autofix -> FULL Council.
    rec.review_calls.clear()
    host.fail_sha = verified_sha
    recovered = engine.converge_spec(spec, pr=existing_pr, resume_verified_head_sha=verified_sha)
    assert recovered.phase == RunPhase.NEEDS_HUMAN
    assert recovered.needs_human_gate == NeedsHumanGate.AWAITING_PR_APPROVAL
    assert len(rec.review_calls) == 3
    assert all(req.review_mode == ReviewMode.DISCOVERY for req in rec.review_calls)


def test_drift_autofix_uses_delta_verify_and_external_merge_skips_advisory(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    rec = _RecordingReviewRunner()
    cfg = ProjectConfig(
        host=HostKind.LOCAL,
        default_verify_cmd="true",
        protected_branches=["main"],
        review_policy=ReviewPolicyConfig(
            skeptic_verifier_mode="off",
            council=CouncilPolicyConfig(mode="blocking", seats=3),
        ),
    )
    engine, spec_store, store, sandbox, host = _make_engine(
        repo, config=cfg, runner=rec, review_runner=rec
    )
    spec = _ready_spec(spec_store, spec_id="FEAT-122", target_branch="main")
    wt, base_sha = sandbox.prepare_worktree(spec.id, "fc/FEAT-122-drift", "main")
    (wt / "app" / "x.py").write_text("X = 1\n", encoding="utf-8")
    prev_head = sandbox.commit_all(wt, "feat: initial")
    (wt / "app" / "x.py").write_text("X = 2\n", encoding="utf-8")
    cur_head = sandbox.commit_all(wt, "fix: drift")
    run = store.create_run(
        RunRecord(
            id=store.next_run_id(),
            spec_id=spec.id,
            phase=RunPhase.CODING,
            stage=RunStage.CONVERGE,
            branch_name="fc/FEAT-122-drift",
            target_branch="main",
            worktree_path=str(wt),
            base_sha=base_sha,
            head_sha=cur_head,
        )
    )
    from forgecruise.engine._coding import SpecImmutabilityGuard

    conv_cfg = ConvergenceConfig(
        stage="converge",
        handoff_stage=HandoffStage.CONVERGE,
        max_autofix_rounds=2,
        verify_cmd="true",
        coding_runner=rec,
        review_runner=rec,
        commit_round0=False,
    )
    out = engine.convergence.run(
        spec=spec,
        run=run,
        worktree_path=wt,
        base_sha=base_sha,
        cfg=conv_cfg,
        active_lessons=[],
        immutability_guard=SpecImmutabilityGuard(spec_store, spec),
        initial_round=1,
        initial_prev_head_sha=prev_head,
    )
    assert out.passed
    # Drift re-entry on protected branch with Blocking Council runs 3 full Council seats
    # and zero ordinary DELTA_ATTACK / LEDGER_AUDIT calls.
    assert len(rec.review_calls) == 3
    assert all(call.review_mode == ReviewMode.DISCOVERY for call in rec.review_calls)
    assert not any(
        call.review_mode in {ReviewMode.DELTA_ATTACK, ReviewMode.LEDGER_AUDIT}
        for call in rec.review_calls
    )

    # External merge skips Advisory Council
    class _ExternallyMergedHost(LocalGitAdapter):
        def get_pull_request(
            self, *, branch_name: str, pr_number: int | None = None
        ) -> PullRequestInfo | None:
            pr = super().get_pull_request(branch_name=branch_name, pr_number=pr_number)
            if pr is None:
                return None
            return pr.model_copy(
                update={"state": PullRequestState.MERGED, "merge_sha": pr.head_sha}
            )

    rec_adv = _RecordingReviewRunner()
    cfg_adv = cfg.model_copy(
        update={
            "review_policy": ReviewPolicyConfig(
                skeptic_verifier_mode="off",
                council=CouncilPolicyConfig(mode="advisory", seats=3),
            )
        }
    )
    st_adv = RuntimeStore(repo / ".forgecruise" / "state" / "adv_ext.db")
    h_adv = _ExternallyMergedHost(repo, st_adv)
    eng_adv = WorkflowEngine(
        repo_root=repo,
        config=cfg_adv,
        spec_store=spec_store,
        store=st_adv,
        sandbox=sandbox,
        runner=rec_adv,
        review_runner=rec_adv,
        host=h_adv,
    )
    s_ext = _ready_spec(spec_store, spec_id="FEAT-123", slug="ext-merge", target_branch="main")
    r_ext = eng_adv.execute_spec(s_ext)
    assert r_ext.phase == RunPhase.MERGED
    # Only the ordinary round-0 primary review ran; Advisory Council was skipped on external_merge
    assert len(rec_adv.review_calls) == 1
    assert not any(
        ev.event_type == "review.council_completed" for ev in _run_events(st_adv, r_ext.id)
    )


# ======================================================================
# 3. Convergence, Concurrency & Failure Matrix
# ======================================================================


def test_round0_council_autofix_round1_delta_and_full_scope_multi_round(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    primary_calls: list[ReviewRequest] = []
    seat_calls: list[tuple[str, ReviewRequest]] = []

    def _primary_review(req: ReviewRequest, _stop: Any) -> ReviewResult:
        primary_calls.append(req)
        return ReviewResult(
            summary="delta clean",
            findings=[],
            resolved_finding_ids=[item.id for item in req.prior_findings],
            duration_ms=10,
        )

    def _seat_a_review(req: ReviewRequest, _stop: Any) -> ReviewResult:
        seat_calls.append(("seat_a", req))
        if req.round_num == 0:
            return ReviewResult(
                summary="found bug",
                findings=[
                    ReviewFinding(
                        id="sa-f1",
                        run_id=req.run_id,
                        round_num=0,
                        severity=FindingSeverity.MAJOR,
                        category="correctness",
                        file_path="app/change_r0.py",
                        line=1,
                        title="Needs fix on round 0",
                        detail="Fix round 0.",
                        evidence_trace="app/change_r0.py:1",
                    )
                ],
                duration_ms=10,
            )
        return ReviewResult(summary="seat_a clean", findings=[], duration_ms=10)

    def _seat_b_review(req: ReviewRequest, _stop: Any) -> ReviewResult:
        seat_calls.append(("seat_b", req))
        return ReviewResult(summary="seat_b clean", findings=[], duration_ms=10)

    primary = _RecordingReviewRunner(name="primary", on_review=_primary_review)
    seat_a = _RecordingReviewRunner(name="seat_a", on_review=_seat_a_review)
    seat_b = _RecordingReviewRunner(name="seat_b", on_review=_seat_b_review)

    cfg = ProjectConfig(
        host=HostKind.LOCAL,
        default_verify_cmd="true",
        review_model="primary-model",
        review_effort=ReasoningEffort.LOW,
        review_policy=ReviewPolicyConfig(
            scope_policy=ReviewScopePolicy.FROZEN_DELTA,
            skeptic_verifier_mode="off",
            council=CouncilPolicyConfig(
                mode="blocking",
                seats=2,
                members=[
                    CouncilMemberConfig(
                        runner=RunnerKind.ANTIGRAVITY,
                        model="Gemini Neon",
                        effort=ReasoningEffort.HIGH,
                    ),
                    CouncilMemberConfig(
                        runner=RunnerKind.CODEX,
                        model="astra-6.3",
                        effort=ReasoningEffort.MEDIUM,
                    ),
                ],
            ),
        ),
    )
    posted_comments: list[str] = []

    class _CommentHost(LocalGitAdapter):
        def post_comment(self, *, pr_number: int, body: str) -> None:
            posted_comments.append(body)
            super().post_comment(pr_number=pr_number, body=body)

    st_unified = RuntimeStore(repo / ".forgecruise" / "state" / "unified_r1.db")
    host_unified = _CommentHost(repo, st_unified)
    ss_unified = FilesystemSpecStore(repo / "specs", repo_root=repo)
    sb_unified = GitWorktreeSandbox(
        repo,
        protected_paths=cfg.protected_paths,
        worktrees_root=repo / ".forgecruise" / "state" / "worktrees",
        state_dir=repo / ".forgecruise" / "state",
    )
    engine = WorkflowEngine(
        repo_root=repo,
        config=cfg,
        spec_store=ss_unified,
        store=st_unified,
        sandbox=sb_unified,
        runner=primary,
        review_runner=primary,
        council_member_runners=[seat_a, seat_b],
        host=host_unified,
    )
    spec = _ready_spec(ss_unified, spec_id="FEAT-130", target_branch="main")
    run = engine.execute_spec(spec)
    assert run.phase == RunPhase.NEEDS_HUMAN
    assert run.needs_human_gate == NeedsHumanGate.AWAITING_PR_APPROVAL
    # FEAT-060 + REFACTOR-010: Under active Blocking Council + FROZEN_DELTA, Round 0 runs full
    # baseline Council (2 seats) and Round 1 runs unified scoped follow-up DISCOVERY!
    assert len(seat_calls) == 2
    assert all(req.review_mode == ReviewMode.DISCOVERY for _name, req in seat_calls)
    assert [(req.review_mode, req.scoped_followup) for req in primary_calls] == [
        (ReviewMode.DISCOVERY, True),
    ]
    council_evs = [
        ev for ev in _run_events(st_unified, run.id) if ev.event_type == "review.council_completed"
    ]
    assert [ev.payload["round"] for ev in council_evs] == [0]
    delta_evs = [
        ev
        for ev in _run_events(st_unified, run.id)
        if ev.event_type == "review.frozen_delta_completed"
    ]
    assert [ev.payload["round"] for ev in delta_evs] == [1]
    assert len(posted_comments) == 2
    assert "ForgeCruise Council Review (Blocking" in posted_comments[0]
    assert "`full_council`" in posted_comments[0]
    assert "ForgeCruise Frozen-Delta Review (Round 1)" in posted_comments[1]
    assert "`frozen_delta`" in posted_comments[1]
    assert "ForgeCruise Council Review" not in posted_comments[1]
    assert "| Seat |" not in posted_comments[1]

    # Companion check: non-protected / council.mode="off" still runs LEDGER_AUDIT + DELTA_ATTACK!
    primary_calls.clear()
    seat_calls.clear()
    off_round0_called = False

    def _primary_off_review(req: ReviewRequest, stop: Any) -> ReviewResult:
        nonlocal off_round0_called
        if req.round_num == 0 and not off_round0_called:
            off_round0_called = True
            primary_calls.append(req)
            return ReviewResult(
                summary="round 0 bug",
                findings=[
                    ReviewFinding(
                        id="off-f1",
                        run_id=req.run_id,
                        round_num=0,
                        severity=FindingSeverity.MAJOR,
                        category="correctness",
                        file_path="app/change_r0.py",
                        line=1,
                        title="Needs fix on round 0",
                        detail="Fix round 0.",
                        evidence_trace="app/change_r0.py:1",
                    )
                ],
                duration_ms=10,
            )
        return _primary_review(req, stop)

    primary_off = _RecordingReviewRunner(name="primary_off", on_review=_primary_off_review)
    cfg_off = cfg.model_copy(
        update={
            "review_policy": cfg.review_policy.model_copy(
                update={"council": CouncilPolicyConfig(mode="off")}
            )
        }
    )
    eng_off, ss_off, _st_off, _sb_off, _h_off = _make_engine(
        repo,
        config=cfg_off,
        runner=primary_off,
        review_runner=primary_off,
    )
    spec_off = _ready_spec(ss_off, spec_id="FEAT-132", slug="council-off", target_branch="main")
    run_off = eng_off.execute_spec(spec_off)
    assert run_off.phase == RunPhase.NEEDS_HUMAN
    assert [(req.review_mode, req.scoped_followup) for req in primary_calls] == [
        (ReviewMode.DISCOVERY, False),
        (ReviewMode.DISCOVERY, True),
    ]
    assert all(req.model == "primary-model" for req in primary_calls)
    assert all(req.effort == ReasoningEffort.LOW for req in primary_calls)

    # ReviewScopePolicy.FULL: Round 1 ALSO runs Council (4 seat calls total, 0 delta calls).
    primary_calls.clear()
    seat_calls.clear()
    cfg_full = cfg.model_copy(
        update={
            "review_policy": cfg.review_policy.model_copy(
                update={"scope_policy": ReviewScopePolicy.FULL}
            )
        }
    )
    eng_full, ss_full, _st, _sb, _h = _make_engine(
        repo,
        config=cfg_full,
        runner=primary,
        review_runner=primary,
        council_member_runners=[seat_a, seat_b],
    )
    spec_full = _ready_spec(ss_full, spec_id="FEAT-131", slug="full-scope", target_branch="main")
    run_full = eng_full.execute_spec(spec_full)
    assert run_full.phase == RunPhase.NEEDS_HUMAN
    assert len(seat_calls) == 4
    assert len(primary_calls) == 0


def test_evidence_downgrade_and_skeptic_verifier_refute_and_failsafe_after_council(
    tmp_path: Path,
) -> None:
    repo = _init_repo(tmp_path)

    def _council_findings(req: ReviewRequest) -> list[ReviewFinding]:
        if "correctness" in req.run_id:
            return [
                # No evidence_trace and no line -> downgraded by enforce_evidence_requirement
                ReviewFinding(
                    id="f-no-ev",
                    run_id=req.run_id,
                    round_num=0,
                    severity=FindingSeverity.MAJOR,
                    category="correctness",
                    file_path="app/change_r0.py",
                    line=None,
                    title="Speculative finding",
                    detail="No trace.",
                    evidence_trace="",
                ),
                # Has evidence -> sent to Skeptic Verifier
                ReviewFinding(
                    id="f-ev",
                    run_id=req.run_id,
                    round_num=0,
                    severity=FindingSeverity.MAJOR,
                    category="correctness",
                    file_path="app/change_r0.py",
                    line=1,
                    title="Real candidate",
                    detail="Check me.",
                    evidence_trace="app/change_r0.py:1 -> issue",
                ),
            ]
        return []

    class _RefutingSkeptic:
        def run_coding(self, *args: Any, **kwargs: Any) -> CodingResult:
            raise AssertionError("not used")

        def run_review(self, request: ReviewRequest, **_kwargs: Any) -> ReviewResult:
            assert request.review_mode == ReviewMode.SKEPTIC_VERIFY
            verdicts = [
                FindingVerificationVerdict(
                    finding_id=f.id,
                    confirmed=False,
                    rationale="False positive verified against source.",
                )
                for f in request.prior_findings
            ]
            return ReviewResult(summary="refuted", findings=[], verdicts=verdicts, duration_ms=5)

    class _CrashingSkeptic:
        def run_coding(self, *args: Any, **kwargs: Any) -> CodingResult:
            raise AssertionError("not used")

        def run_review(self, request: ReviewRequest, **_kwargs: Any) -> ReviewResult:
            raise RuntimeError("skeptic crashed")

    # 1. Evidence downgrade + Skeptic refutation -> Council passes cleanly!
    rec = _RecordingReviewRunner(findings_fn=_council_findings)
    cfg = ProjectConfig(
        host=HostKind.LOCAL,
        default_verify_cmd="true",
        review_policy=ReviewPolicyConfig(
            require_evidence_trace=True,
            skeptic_verifier_mode="blocking_only",
            council=CouncilPolicyConfig(mode="blocking", seats=2),
        ),
    )
    eng1, ss1, st1, _sb1, _h1 = _make_engine(
        repo,
        config=cfg,
        runner=rec,
        review_runner=rec,
        skeptic_verifier_runner=_RefutingSkeptic(),
    )
    s1 = _ready_spec(ss1, spec_id="FEAT-135", slug="skeptic-refute", target_branch="main")
    r1 = eng1.execute_spec(s1)
    assert r1.phase == RunPhase.NEEDS_HUMAN
    assert r1.needs_human_gate == NeedsHumanGate.AWAITING_PR_APPROVAL
    events1 = _run_events(st1, r1.id)
    assert any(ev.event_type == "review.skeptic_verified" for ev in events1)
    council_ev = next(ev for ev in events1 if ev.event_type == "review.council_completed")
    assert council_ev.payload["verdict"] == CouncilVerdict.READY_TO_MERGE.value
    findings1 = st1.list_findings(r1.id)
    assert any(f.disposition == FindingDisposition.REFUTED_BY_VERIFIER for f in findings1)

    # 2. Skeptic crash -> fail-safe preserves blocking finding -> trips circuit breaker.
    cfg_fail = cfg.model_copy(update={"max_autofix_rounds": 0})
    eng2, ss2, st2, _sb2, _h2 = _make_engine(
        repo,
        config=cfg_fail,
        runner=rec,
        review_runner=rec,
        skeptic_verifier_runner=_CrashingSkeptic(),
    )
    s2 = _ready_spec(ss2, spec_id="FEAT-136", slug="skeptic-crash", target_branch="main")
    r2 = eng2.execute_spec(s2)
    assert r2.phase == RunPhase.NEEDS_HUMAN
    assert r2.needs_human_gate == NeedsHumanGate.CIRCUIT_BREAKER_TRIPPED
    council_ev2 = next(
        ev for ev in _run_events(st2, r2.id) if ev.event_type == "review.council_completed"
    )
    assert council_ev2.payload["verdict"] == CouncilVerdict.DO_NOT_MERGE_RECOMMENDED.value


@pytest.mark.parametrize("fail_all", [False, True])
def test_blocking_council_partial_and_all_seat_failure_redacts_and_trips_cb(
    tmp_path: Path, fail_all: bool
) -> None:
    repo = _init_repo(tmp_path)
    secret_tok = "ghp_" + ("z" * 24)

    def _on_review(req: ReviewRequest, _stop: Any) -> ReviewResult:
        if fail_all or "security_invariants" in req.run_id:
            raise RuntimeError(f"seat crashed with leaked token {secret_tok}")
        return ReviewResult(summary="ok", findings=[], duration_ms=10)

    rec = _RecordingReviewRunner(on_review=_on_review)
    cfg = ProjectConfig(
        host=HostKind.LOCAL,
        default_verify_cmd="true",
        review_policy=ReviewPolicyConfig(
            skeptic_verifier_mode="off",
            council=CouncilPolicyConfig(mode="blocking", seats=3),
        ),
    )
    posted_comments: list[str] = []

    class _CommentCapturingHost(LocalGitAdapter):
        def post_comment(self, *, pr_number: int, body: str) -> None:
            posted_comments.append(body)
            super().post_comment(pr_number=pr_number, body=body)

    st = RuntimeStore(repo / ".forgecruise" / "state" / "cb.db")
    host = _CommentCapturingHost(repo, st)
    ss = FilesystemSpecStore(repo / "specs", repo_root=repo)
    sb = GitWorktreeSandbox(
        repo,
        protected_paths=cfg.protected_paths,
        worktrees_root=repo / ".forgecruise" / "state" / "worktrees",
        state_dir=repo / ".forgecruise" / "state",
    )
    engine = WorkflowEngine(
        repo_root=repo,
        config=cfg,
        spec_store=ss,
        store=st,
        sandbox=sb,
        runner=rec,
        review_runner=rec,
        host=host,
    )
    spec = _ready_spec(ss, spec_id=f"FEAT-14{'1' if fail_all else '0'}", target_branch="main")
    run = engine.execute_spec(spec)
    assert run.phase == RunPhase.NEEDS_HUMAN
    assert run.needs_human_gate == NeedsHumanGate.CIRCUIT_BREAKER_TRIPPED
    # Never auto-fixed from partial results
    assert len(rec.coding_calls) == 1
    assert secret_tok not in (run.status_reason or "")
    council_evs = [
        ev for ev in _run_events(st, run.id) if ev.event_type == "review.council_completed"
    ]
    assert len(council_evs) == 1
    assert council_evs[0].payload["verdict"] == CouncilVerdict.INCOMPLETE.value
    assert secret_tok not in council_evs[0].message
    assert secret_tok not in json.dumps(council_evs[0].payload)
    # Exactly 1 unified redacted Council PR comment posted
    assert len(posted_comments) == 1
    assert secret_tok not in posted_comments[0]
    assert "[REDACTED]" in posted_comments[0]
    assert CouncilVerdict.INCOMPLETE.value in posted_comments[0]


def test_semaphore_no_deadlock_transient_retry_release_and_immediate_cancellation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_repo(tmp_path)
    monkeypatch.setattr("forgecruise.review._REVIEW_RETRY_DELAYS", (0.05, 0.05))

    # 1. max_concurrent_agent_calls=1 with 3 seats + TransientRunnerError backoff releasing slot
    active_count = 0
    max_active = 0
    attempts: dict[str, int] = {}
    lock = threading.Lock()

    def _transient_then_ok(req: ReviewRequest, _stop: Any) -> ReviewResult:
        nonlocal active_count, max_active
        with lock:
            active_count += 1
            max_active = max(max_active, active_count)
            attempts[req.run_id] = attempts.get(req.run_id, 0) + 1
            attempt = attempts[req.run_id]
        try:
            if "correctness" in req.run_id and attempt == 1:
                raise TransientRunnerError("rate limited")
            time.sleep(0.02)
            return ReviewResult(summary="ok", findings=[], duration_ms=20)
        finally:
            with lock:
                active_count -= 1

    rec = _RecordingReviewRunner(on_review=_transient_then_ok)
    cfg = ProjectConfig(
        host=HostKind.LOCAL,
        default_verify_cmd="true",
        max_concurrent_agent_calls=1,
        review_policy=ReviewPolicyConfig(
            skeptic_verifier_mode="off",
            council=CouncilPolicyConfig(mode="blocking", seats=3, max_parallel_seats=3),
        ),
    )
    engine, spec_store, _store, _sandbox, _host = _make_engine(
        repo, config=cfg, runner=rec, review_runner=rec
    )
    spec = _ready_spec(spec_store, spec_id="FEAT-150", target_branch="main")
    run = engine.execute_spec(spec)
    assert run.phase == RunPhase.NEEDS_HUMAN
    assert run.needs_human_gate == NeedsHumanGate.AWAITING_PR_APPROVAL
    assert max_active == 1

    # 2. Immediate cancellation on stop_event does NOT degrade to INCOMPLETE or deadlock
    stop_event = threading.Event()
    started = threading.Event()

    def _blocking_until_stop(req: ReviewRequest, stop: Any) -> ReviewResult:
        started.set()
        while stop is not None and not stop.is_set():
            time.sleep(0.01)
        raise RuntimeError("cancelled inside seat")

    rec_cancel = _RecordingReviewRunner(on_review=_blocking_until_stop)
    eng_c, ss_c, st_c, sb_c, _h_c = _make_engine(
        repo, config=cfg, runner=rec_cancel, review_runner=rec_cancel
    )
    spec_c = _ready_spec(ss_c, spec_id="FEAT-151", slug="cancel-test", target_branch="main")
    wt, base_sha = sb_c.prepare_worktree(spec_c.id, "fc/FEAT-151-cancel", "main")
    (wt / "app" / "c.py").write_text("C = 1\n", encoding="utf-8")
    head_sha = sb_c.commit_all(wt, "feat: cancel test")

    def _trigger_cancel() -> None:
        started.wait(timeout=3.0)
        stop_event.set()

    canceller = threading.Thread(target=_trigger_cancel, daemon=True)
    canceller.start()
    plan = eng_c.runtime.resolve_council_plan(spec_c, stage="converge", review_runner=rec_cancel)
    orch = eng_c.runtime.get_review_orchestrator(rec_cancel)
    with pytest.raises(RuntimeError, match="cancelled"):
        orch.execute_review(
            run_id="run-cancel",
            spec=spec_c,
            worktree_path=wt,
            base_sha=base_sha,
            head_sha=head_sha,
            round_num=0,
            diff_text=sb_c.get_diff(wt, base_sha),
            changed_files=["app/c.py"],
            stage="converge",
            council_plan=plan,
            stop_event=stop_event,
        )
    canceller.join(timeout=3.0)
    # Must NOT raise CouncilIncompleteError
    assert not any(
        ev.event_type == "review.council_completed" for ev in _run_events(st_c, "run-cancel")
    )


def test_read_only_worktree_mutation_overrides_ordinary_seat_errors(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)

    def _error_after_mutate(req: ReviewRequest, _stop: Any) -> ReviewResult:
        if "security_invariants" in req.run_id:
            raise RuntimeError("ordinary seat failure")
        return ReviewResult(summary="ok", findings=[], duration_ms=5)

    rec = _RecordingReviewRunner(
        on_review=_error_after_mutate, mutate_worktree_on_seat="correctness"
    )
    cfg = ProjectConfig(
        host=HostKind.LOCAL,
        default_verify_cmd="true",
        review_policy=ReviewPolicyConfig(
            skeptic_verifier_mode="off",
            council=CouncilPolicyConfig(mode="blocking", seats=2),
        ),
    )
    engine, spec_store, _store, sandbox, _host = _make_engine(
        repo, config=cfg, runner=rec, review_runner=rec
    )
    spec = _ready_spec(spec_store, spec_id="FEAT-155", target_branch="main")
    wt, base_sha = sandbox.prepare_worktree(spec.id, "fc/FEAT-155-ro", "main")
    (wt / "app" / "ro.py").write_text("RO = 1\n", encoding="utf-8")
    head_sha = sandbox.commit_all(wt, "feat: ro")
    plan = engine.runtime.resolve_council_plan(spec, stage="converge", review_runner=rec)
    orch = engine.runtime.get_review_orchestrator(rec)

    with pytest.raises(ReadOnlyReviewViolationError):
        orch.execute_review(
            run_id="run-ro",
            spec=spec,
            worktree_path=wt,
            base_sha=base_sha,
            head_sha=head_sha,
            round_num=0,
            diff_text=sandbox.get_diff(wt, base_sha),
            changed_files=["app/ro.py"],
            stage="converge",
            council_plan=plan,
        )


def test_advisory_council_isolation_lagging_pr_comment_and_fail_closed_guards(
    tmp_path: Path,
) -> None:
    repo = _init_repo(tmp_path)
    posted_comments: list[str] = []

    class _TrackingHost(LocalGitAdapter):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.lag_pr_head = False

        def get_pull_request(
            self, *, branch_name: str, pr_number: int | None = None
        ) -> PullRequestInfo | None:
            pr = super().get_pull_request(branch_name=branch_name, pr_number=pr_number)
            if pr is None:
                return None
            if self.lag_pr_head:
                return pr.model_copy(update={"head_sha": "0" * 40})
            return pr

        def post_comment(self, *, pr_number: int, body: str) -> None:
            posted_comments.append(body)
            super().post_comment(pr_number=pr_number, body=body)

    # 1. Advisory Council with blocking finding + partial seat failure:
    #    non-blocking, ZERO StepKind.REVIEW or review_findings writes, planner recovery intact!
    def _advisory_review(req: ReviewRequest, _stop: Any) -> ReviewResult:
        if "advisory" in req.run_id:
            if "security_invariants" in req.run_id:
                raise RuntimeError("advisory seat error")
            return ReviewResult(
                summary="advisory note",
                findings=[
                    ReviewFinding(
                        id="adv-f1",
                        run_id=req.run_id,
                        round_num=0,
                        severity=FindingSeverity.BLOCKER,
                        category="correctness",
                        file_path="app/change_r0.py",
                        line=1,
                        title="Advisory blocker should not write to DB",
                        detail="Advisory only.",
                        evidence_trace="app/change_r0.py:1",
                    )
                ],
                duration_ms=10,
            )
        # Ordinary primary review passes cleanly
        return ReviewResult(summary="primary clean", findings=[], duration_ms=10)

    rec = _RecordingReviewRunner(on_review=_advisory_review)
    cfg = ProjectConfig(
        host=HostKind.LOCAL,
        default_verify_cmd="true",
        protected_branches=["main"],
        review_policy=ReviewPolicyConfig(
            skeptic_verifier_mode="off",
            council=CouncilPolicyConfig(mode="advisory", seats=2),
        ),
    )
    st = RuntimeStore(repo / ".forgecruise" / "state" / "adv.db")
    host = _TrackingHost(repo, st)
    ss = FilesystemSpecStore(repo / "specs", repo_root=repo)
    sb = GitWorktreeSandbox(
        repo,
        protected_paths=cfg.protected_paths,
        worktrees_root=repo / ".forgecruise" / "state" / "worktrees",
        state_dir=repo / ".forgecruise" / "state",
    )
    engine = WorkflowEngine(
        repo_root=repo,
        config=cfg,
        spec_store=ss,
        store=st,
        sandbox=sb,
        runner=rec,
        review_runner=rec,
        host=host,
    )
    spec = _ready_spec(ss, spec_id="FEAT-160", slug="advisory-iso", target_branch="main")
    run = engine.execute_spec(spec)
    assert run.phase == RunPhase.NEEDS_HUMAN
    assert run.needs_human_gate == NeedsHumanGate.AWAITING_PR_APPROVAL
    # Only 1 StepKind.REVIEW (primary review), ZERO Advisory findings in blocking table!
    review_steps = [s for s in st.list_steps(run.id) if s.kind == StepKind.REVIEW]
    assert len(review_steps) == 1
    assert st.list_findings(run.id) == []
    # Emitted advisory review.council_completed + posted Advisory PR comment
    adv_evs = [ev for ev in _run_events(st, run.id) if ev.event_type == "review.council_completed"]
    assert len(adv_evs) == 1
    assert adv_evs[0].payload["mode"] == "advisory"
    assert adv_evs[0].payload["verdict"] == CouncilVerdict.INCOMPLETE.value
    assert any("ForgeCruise Council Review (Advisory" in c for c in posted_comments)

    # Planner recovery (`has_verified_open_pr_for_resume`) stays clean when run is retried/aborted!
    aborted = st.update_run(run.model_copy(update={"phase": RunPhase.ABORTED}))
    resumed_check = has_verified_open_pr_for_resume(engine.runtime, spec, aborted, {})
    assert resumed_check is not None
    assert resumed_check[2] is True

    # 2. Lagging remote PR head skips Advisory PR comment without blocking
    posted_comments.clear()
    host.lag_pr_head = True
    spec_lag = _ready_spec(ss, spec_id="FEAT-161", slug="advisory-lag", target_branch="main")
    run_lag = engine.execute_spec(spec_lag)
    assert run_lag.phase == RunPhase.NEEDS_HUMAN
    assert run_lag.needs_human_gate == NeedsHumanGate.AWAITING_PR_APPROVAL
    assert not any("ForgeCruise Council Review (Advisory" in c for c in posted_comments)
    host.lag_pr_head = False

    # 3. Advisory Council fails closed on worktree mutation (no verification recorded!)
    rec_mut = _RecordingReviewRunner(mutate_worktree_on_seat="advisory-seat-1")
    eng_mut = WorkflowEngine(
        repo_root=repo,
        config=cfg,
        spec_store=ss,
        store=st,
        sandbox=sb,
        runner=rec_mut,
        review_runner=rec_mut,
        host=host,
    )
    spec_mut = _ready_spec(ss, spec_id="FEAT-162", slug="advisory-mut", target_branch="main")
    run_mut = eng_mut.execute_spec(spec_mut)
    assert run_mut.phase == RunPhase.NEEDS_HUMAN
    assert run_mut.needs_human_gate == NeedsHumanGate.CIRCUIT_BREAKER_TRIPPED
    assert "mutated read-only worktree" in (run_mut.status_reason or "")
    assert not st.verification_matches(
        run_mut.id, eng_mut.runtime.verification_fingerprint(spec_mut, run_mut.head_sha)
    )

    # 4. Advisory Council fails closed on hard cancellation (stop_event)
    stop_ev = threading.Event()

    def _cancel_on_advisory(req: ReviewRequest, _stop: Any) -> ReviewResult:
        if "advisory" in req.run_id:
            stop_ev.set()
            raise RuntimeError("cancelled during advisory")
        return ReviewResult(summary="primary ok", findings=[], duration_ms=5)

    rec_can = _RecordingReviewRunner(on_review=_cancel_on_advisory)
    eng_can = WorkflowEngine(
        repo_root=repo,
        config=cfg,
        spec_store=ss,
        store=st,
        sandbox=sb,
        runner=rec_can,
        review_runner=rec_can,
        host=host,
    )
    spec_can = _ready_spec(ss, spec_id="FEAT-163", slug="advisory-cancel", target_branch="main")
    run_can = eng_can.execute_spec(spec_can, stop_event=stop_ev)
    assert run_can.phase == RunPhase.NEEDS_HUMAN
    assert run_can.needs_human_gate == NeedsHumanGate.CIRCUIT_BREAKER_TRIPPED
    assert not st.verification_matches(
        run_can.id, eng_can.runtime.verification_fingerprint(spec_can, run_can.head_sha)
    )


def test_two_pass_same_round_pr_report_context_isolates_stage_findings(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    engine, spec_store, store, _sandbox, _host = _make_engine(repo)
    spec = _ready_spec(spec_store, spec_id="FEAT-170", target_branch="main")
    run = store.create_run(
        RunRecord(
            id="run-two-pass-1",
            spec_id=spec.id,
            phase=RunPhase.VERIFYING,
            stage=RunStage.FULL,
            branch_name="fc/FEAT-170-test",
            target_branch="main",
            head_sha="a" * 40,
        )
    )
    engine.runtime.record_step(
        run.id, 1, StepKind.REVIEW, StepStatus.PASSED, "dispatch round 1 passed"
    )
    engine.runtime.record_step(
        run.id, 1, StepKind.REVIEW, StepStatus.PASSED, "converge round 1 passed"
    )
    engine.runtime.record_step(run.id, 1, StepKind.VERIFY, StepStatus.PASSED, "verify passed")

    # Dispatch had a major finding on round 1; Converge had 1 non-blocking nit on round 1.
    persist_annotated_findings(
        engine.runtime,
        run.id,
        1,
        [
            ReviewFinding(
                id="disp-1",
                run_id=run.id,
                round_num=1,
                severity=FindingSeverity.MAJOR,
                category="correctness",
                file_path="app/a.py",
                line=1,
                title="Dispatch-only finding",
                detail="Should not leak into converge stats.",
            )
        ],
        stage="dispatch",
    )
    persist_annotated_findings(
        engine.runtime,
        run.id,
        1,
        [
            ReviewFinding(
                id="conv-1",
                run_id=run.id,
                round_num=1,
                severity=FindingSeverity.NIT,
                category="style",
                file_path="app/a.py",
                line=2,
                title="Converge nit",
                detail="Non-blocking converge note.",
            )
        ],
        stage="converge",
    )

    ctx = build_post_convergence_pr_context(
        engine.runtime,
        spec=spec,
        run=run,
        pr=None,
        base_sha="b" * 40,
        head_sha="a" * 40,
        diff_text="",
        changed_files=["app/a.py"],
        round_num=1,
        stage="converge",
        verify_cmd="true",
        verify_mode="worktree",
        skip_review=False,
        review_label="Independent Review",
        check_remote_ci=False,
    )
    assert ctx.review_blocking_count == 0
    assert ctx.review_non_blocking_count == 1

    # Also verify converge with 0 findings at same round_num does not leak dispatch findings
    run2 = store.create_run(
        RunRecord(
            id="run-two-pass-2",
            spec_id=spec.id,
            phase=RunPhase.VERIFYING,
            stage=RunStage.FULL,
            branch_name="fc/FEAT-170-test2",
            target_branch="main",
            head_sha="a" * 40,
        )
    )
    engine.runtime.record_step(run2.id, 0, StepKind.REVIEW, StepStatus.PASSED, "converge clean")
    persist_annotated_findings(
        engine.runtime,
        run2.id,
        0,
        [
            ReviewFinding(
                id="disp-zero-1",
                run_id=run2.id,
                round_num=0,
                severity=FindingSeverity.MINOR,
                category="style",
                file_path="app/a.py",
                line=1,
                title="Dispatch minor",
                detail="Should not leak when converge had 0 findings.",
            )
        ],
        stage="dispatch",
    )
    ctx2 = build_post_convergence_pr_context(
        engine.runtime,
        spec=spec,
        run=run2,
        pr=None,
        base_sha="b" * 40,
        head_sha="a" * 40,
        diff_text="",
        changed_files=["app/a.py"],
        round_num=0,
        stage="converge",
        verify_cmd="true",
        verify_mode="worktree",
        skip_review=False,
        review_label="Independent Review",
        check_remote_ci=False,
    )
    assert ctx2.review_blocking_count == 0
    assert ctx2.review_non_blocking_count == 0


def test_seat_catalog_canonical_five_charters() -> None:
    assert [seat.seat_id for seat in SEAT_CATALOG] == [
        "correctness",
        "security_invariants",
        "tests_regression",
        "api_compatibility",
        "maintainability_scope",
    ]


@pytest.mark.parametrize(
    ("bad_status", "incomplete_reason", "summary", "expected_snippet"),
    [
        (
            ReviewCompletionStatus.INCOMPLETE,
            "Tier-1 diff truncated with leaked ghp_aaaaaaaaaaaaaaaaaaaaaaaa",
            "ignored summary",
            "Tier-1 diff truncated",
        ),
        (
            ReviewCompletionStatus.FAILED,
            None,
            "Reviewer crashed internally with ghp_bbbbbbbbbbbbbbbbbbbbbbbb",
            "Reviewer crashed internally",
        ),
    ],
)
def test_non_complete_seat_review_result_fails_closed_in_unit_and_engine(
    tmp_path: Path,
    bad_status: ReviewCompletionStatus,
    incomplete_reason: str | None,
    summary: str,
    expected_snippet: str,
) -> None:
    repo = _init_repo(tmp_path)
    plan = CouncilExecutionPlan(
        trigger=CouncilTriggerReason.PROTECTED_BRANCH,
        effective_mode="blocking",
        seats=2,
        max_parallel_seats=2,
        members=(ResolvedCouncilMember(runner_kind="mock", source="primary"),),
    )

    def _on_review(req: ReviewRequest, _stop: Any) -> ReviewResult:
        if "security_invariants" in req.run_id:
            return ReviewResult(
                summary=summary,
                findings=[],
                completion_status=bad_status,
                incomplete_reason=incomplete_reason,
                duration_ms=15,
            )
        return ReviewResult(summary="seat ok", findings=[], duration_ms=10)

    rec = _RecordingReviewRunner(on_review=_on_review)
    spec = SpecContract(
        id="FEAT-180",
        title="Non-complete seat check",
        kind=SpecKind.FEAT,
        target_branch="main",
        body_markdown="## Goal\nCheck fail-closed completion status.\n",
    )
    exec_res = execute_council_seats(
        plan=plan,
        run_id="run-non-complete",
        round_num=0,
        worktree_path=repo,
        base_sha="a" * 40,
        head_sha="b" * 40,
        diff_text="diff",
        changed_files=["app/x.py"],
        timeout_sec=60,
        build_seat_spec_fn=lambda charter, member: build_engine_seat_spec(
            spec,
            charter,
            trigger=CouncilTriggerReason.PROTECTED_BRANCH,
            member_model=member.model,
            member_effort=member.effort,
        ),
        runner_for_member_fn=lambda _idx, _member: rec,
    )
    assert exec_res.complete is False
    assert exec_res.verdict == CouncilVerdict.INCOMPLETE
    assert exec_res.merged_result.completion_status == ReviewCompletionStatus.INCOMPLETE
    assert exec_res.merged_result.incomplete_reason == exec_res.error_summary
    assert exec_res.merged_result.passed is False
    assert expected_snippet in exec_res.error_summary
    assert "ghp_" not in exec_res.error_summary
    failed_seat = next(
        s for s in exec_res.seat_results if s.charter.seat_id == "security_invariants"
    )
    assert failed_seat.status == "error"
    assert failed_seat.review_result is None
    assert failed_seat.error is not None and expected_snippet in failed_seat.error
    assert "ghp_" not in failed_seat.error

    # Full Blocking Council engine run must fail closed and trip circuit breaker (no autofix)
    rec_eng = _RecordingReviewRunner(on_review=_on_review)
    cfg = ProjectConfig(
        host=HostKind.LOCAL,
        default_verify_cmd="true",
        protected_branches=["main"],
        review_policy=ReviewPolicyConfig(
            skeptic_verifier_mode="off",
            council=CouncilPolicyConfig(mode="blocking", seats=2),
        ),
    )
    engine, spec_store, store, _sandbox, _host = _make_engine(
        repo, config=cfg, runner=rec_eng, review_runner=rec_eng
    )
    spec_eng = _ready_spec(
        spec_store,
        spec_id=f"FEAT-18{'1' if bad_status == ReviewCompletionStatus.INCOMPLETE else '2'}",
        slug=f"non-complete-{bad_status.value}",
        target_branch="main",
    )
    run = engine.execute_spec(spec_eng)
    assert run.phase == RunPhase.NEEDS_HUMAN
    assert run.needs_human_gate == NeedsHumanGate.CIRCUIT_BREAKER_TRIPPED
    assert len(rec_eng.coding_calls) == 1
    assert "ghp_" not in (run.status_reason or "")
    council_evs = [
        ev for ev in _run_events(store, run.id) if ev.event_type == "review.council_completed"
    ]
    assert len(council_evs) == 1
    assert council_evs[0].payload["verdict"] == CouncilVerdict.INCOMPLETE.value
    assert council_evs[0].payload["succeeded_seats"] == 1
    assert council_evs[0].payload["failed_seats"] == 1


def test_archived_promotion_spec_allows_explicit_cli_flag_on_recurring_branch_pair(
    tmp_path: Path,
) -> None:
    store = FilesystemSpecStore(tmp_path / "specs", repo_root=tmp_path)
    for target, sid in (("test/basic_func_v0.0.1", "PROMOTE-001"), ("main", "PROMOTE-002")):
        saved = store.save_spec(
            SpecContract(
                id=sid,
                slug=f"{sid.lower()}-wave",
                title=f"Promote wave ({sid})",
                kind=SpecKind.FEAT,
                status=SpecStatus.READY,
                promote_from="dev",
                target_branch=target,
                wait_for_branch_specs=False,
                spec_review=False,
                body_markdown="## Goal\nPromote dev wave.\n",
            )
        )
        store.archive_spec(saved.id)

    cfg = ProjectConfig(protected_branches=["main"])

    # Without --promotion, archived history still fails closed on non-protected branch
    no_flag = detect_promotion_pr(
        title="Second dev wave",
        body="## Summary (ELI5)\nRoutine wave.\n",
        head_ref_name="dev",
        base_ref_name="test/basic_func_v0.0.1",
        spec_store=store,
        explicit_promotion=False,
    )
    assert no_flag.is_promotion is False
    assert no_flag.conflict_error is not None and "archived" in no_flag.conflict_error.lower()

    # With --promotion and no title PROMOTE-* ID, non-protected branch resolves EXPLICIT_CLI cleanly
    with_flag = resolve_pr_council_trigger(
        cfg,
        title="Second dev wave",
        body="## Summary (ELI5)\nRoutine wave.\n",
        head_ref_name="dev",
        base_ref_name="test/basic_func_v0.0.1",
        spec_store=store,
        explicit_promotion=True,
    )
    assert with_flag.error is None
    assert with_flag.trigger == CouncilTriggerReason.PROMOTION
    assert with_flag.promotion.is_promotion is True
    assert with_flag.promotion.source == PromotionMatchSource.EXPLICIT_CLI
    assert with_flag.promotion.matched_spec_id is None

    # Protected target branch with archived wave + --promotion resolves PROTECTED_PROMOTION
    with_flag_prot = resolve_pr_council_trigger(
        cfg,
        title="Second dev wave to main",
        body="## Summary (ELI5)\nRoutine wave.\n",
        head_ref_name="dev",
        base_ref_name="main",
        spec_store=store,
        explicit_promotion=True,
    )
    assert with_flag_prot.error is None
    assert with_flag_prot.trigger == CouncilTriggerReason.PROTECTED_PROMOTION
    assert with_flag_prot.promotion.is_promotion is True
    assert with_flag_prot.promotion.source == PromotionMatchSource.EXPLICIT_CLI
    assert with_flag_prot.promotion.matched_spec_id is None


# ======================================================================
# 8. FIX-011 Resilient Council Seat Failover, Integrity & Skeptic Suite
# ======================================================================


def test_single_hop_peer_failover_no_fallthrough_and_reverse_direction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify strict single-hop peer binding, no fallthrough to primary/auto B, and reverse fill."""
    from forgecruise.council import BoundCouncilTarget, ResolvedCouncilMember
    from forgecruise.runners._protocol import ModelUnavailableError, RunnerUnavailableError

    spec = SpecContract(
        id="FEAT-200",
        slug="single-hop",
        title="Single hop peer test",
        kind=SpecKind.FEAT,
        status=SpecStatus.READY,
        target_branch="main",
        allowed_paths=["app/"],
    )

    # 1. A (codex) -> configured B (antigravity X) fails -> INCOMPLETE
    #    NEVER falls through to primary B (antigravity Y), auto B (None), or returns to A!
    calls: list[tuple[str, str | None, str | None]] = []

    def _fail_codex(argv: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        calls.append(("codex", argv[argv.index("-m") + 1] if "-m" in argv else None, None))
        return subprocess.CompletedProcess(
            argv,
            1,
            stdout=json.dumps(
                {
                    "type": "turn.failed",
                    "error": {
                        "message": (
                            "The 'gpt-6.3-astra' model is not supported when using Codex "
                            "with a ChatGPT account."
                        )
                    },
                }
            ),
            stderr="Model metadata for 'gpt-6.3-astra' not found",
        )

    def _fail_agy_configured(argv: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        calls.append(
            ("agy-configured", argv[argv.index("--model") + 1] if "--model" in argv else None, None)
        )
        return subprocess.CompletedProcess(argv, 1, stdout="", stderr="401 unauthorized")

    primary_b_called = False

    def _primary_agy(argv: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        nonlocal primary_b_called
        primary_b_called = True
        return _fake_agy_proc(argv)

    auto_peer_called = False

    def _auto_peer_factory(_kind: str) -> BoundCouncilTarget | None:
        nonlocal auto_peer_called
        auto_peer_called = True
        return None

    plan = CouncilExecutionPlan(
        trigger=CouncilTriggerReason.PROTECTED_BRANCH,
        effective_mode="blocking",
        seats=2,
        max_parallel_seats=1,
        unavailable_seat_policy="peer_runner",
        auto_detect_peer_runner=True,
        members=(
            ResolvedCouncilMember("codex", "gpt-6.3-astra", ReasoningEffort.HIGH, "configured"),
            ResolvedCouncilMember("antigravity", "Gemini Neon", ReasoningEffort.HIGH, "configured"),
        ),
    )
    res = execute_council_seats(
        plan=plan,
        run_id="run-no-fallthrough",
        round_num=0,
        worktree_path=tmp_path,
        base_sha="a" * 40,
        head_sha="b" * 40,
        diff_text="+x=1\n",
        changed_files=["app/a.py"],
        timeout_sec=30,
        build_seat_spec_fn=lambda ch, mem: build_engine_seat_spec(
            spec,
            ch,
            trigger=CouncilTriggerReason.PROTECTED_BRANCH,
            member_model=mem.model,
            member_effort=mem.effort,
        ),
        member_targets=(
            BoundCouncilTarget(
                "configured",
                0,
                plan.members[0],
                CodexRunner(codex_bin="/usr/bin/codex", runner_fn=_fail_codex),
                "/usr/bin/codex",
            ),
            BoundCouncilTarget(
                "configured",
                1,
                plan.members[1],
                AntigravityRunner(agy_bin="/usr/bin/agy", runner_fn=_fail_agy_configured),
                "/usr/bin/agy",
            ),
        ),
        primary_target=BoundCouncilTarget(
            "primary",
            None,
            ResolvedCouncilMember("antigravity", "Gemini Carbon", ReasoningEffort.LOW, "primary"),
            AntigravityRunner(agy_bin="/usr/bin/agy", runner_fn=_primary_agy),
            "/usr/bin/agy",
        ),
        auto_peer_factory=_auto_peer_factory,
        model_retry_delays=(0.0,),
        transient_retry_delays=(0.0, 0.0),
    )
    assert res.complete is False
    assert res.verdict == CouncilVerdict.INCOMPLETE
    assert primary_b_called is False
    assert auto_peer_called is False
    # Seat 1 tried codex twice (1 initial + 1 retry), then configured agy once (0 auth retries)
    assert calls.count(("codex", "gpt-6.3-astra", None)) == 2
    assert calls.count(("agy-configured", "Gemini Neon", None)) == 1
    assert res.seat_results[0].reassigned_from == "codex"
    assert res.seat_results[0].reassign_reason_code == "model_unavailable"

    # 2. Reverse direction (antigravity -> codex) + independent second antigravity model unaffected
    rev_argvs: list[tuple[str, list[str], str]] = []

    def _agy_model_a_fail(
        argv: list[str], *, input: str = "", **_kw: Any
    ) -> subprocess.CompletedProcess[str]:
        rev_argvs.append(("agy-a", list(argv), input))
        return subprocess.CompletedProcess(
            argv,
            0,
            stdout=json.dumps(
                {
                    "event": "result",
                    "result": {
                        "status": "ERROR",
                        "error": {"code": "model_not_found", "message": "ModelA missing"},
                    },
                }
            ),
            stderr="",
        )

    def _agy_model_b_ok(
        argv: list[str], *, input: str = "", **_kw: Any
    ) -> subprocess.CompletedProcess[str]:
        rev_argvs.append(("agy-b", list(argv), input))
        return _fake_agy_proc(argv)

    def _codex_ok(
        argv: list[str], *, input: str = "", **_kw: Any
    ) -> subprocess.CompletedProcess[str]:
        rev_argvs.append(("codex", list(argv), input))
        return _fake_codex_proc(argv)

    plan_rev = CouncilExecutionPlan(
        trigger=CouncilTriggerReason.PROTECTED_BRANCH,
        effective_mode="blocking",
        seats=3,
        max_parallel_seats=1,
        unavailable_seat_policy="peer_runner",
        members=(
            ResolvedCouncilMember("antigravity", "ModelA", ReasoningEffort.XHIGH, "configured"),
            ResolvedCouncilMember("antigravity", "ModelB", ReasoningEffort.LOW, "configured"),
            ResolvedCouncilMember("codex", None, None, "configured"),
        ),
    )
    # Inject CodexRunner with STALE constructor defaults to prove zero constructor-default leakage!
    codex_with_stale_ctor = CodexRunner(
        codex_bin="/usr/bin/codex",
        model="STALE-CTOR-MODEL",
        effort=ReasoningEffort.HIGH,
        runner_fn=_codex_ok,
    )
    res_rev = execute_council_seats(
        plan=plan_rev,
        run_id="run-rev",
        round_num=0,
        worktree_path=tmp_path,
        base_sha="a" * 40,
        head_sha="b" * 40,
        diff_text="+x=1\n",
        changed_files=["app/a.py"],
        timeout_sec=30,
        build_seat_spec_fn=lambda ch, mem: build_engine_seat_spec(
            spec,
            ch,
            trigger=CouncilTriggerReason.PROTECTED_BRANCH,
            member_model=mem.model,
            member_effort=mem.effort,
        ),
        member_targets=(
            BoundCouncilTarget(
                "configured",
                0,
                plan_rev.members[0],
                AntigravityRunner(agy_bin="/usr/bin/agy", runner_fn=_agy_model_a_fail),
                "/usr/bin/agy",
            ),
            BoundCouncilTarget(
                "configured",
                1,
                plan_rev.members[1],
                AntigravityRunner(agy_bin="/usr/bin/agy", runner_fn=_agy_model_b_ok),
                "/usr/bin/agy",
            ),
            BoundCouncilTarget(
                "configured",
                2,
                plan_rev.members[2],
                codex_with_stale_ctor,
                "/usr/bin/codex",
            ),
        ),
        model_retry_delays=(0.0,),
    )
    assert res_rev.complete is True
    assert res_rev.seat_results[0].executed_runner_name == "codex"
    assert res_rev.seat_results[0].executed_model is None
    assert res_rev.seat_results[0].executed_effort is None
    assert res_rev.seat_results[0].reassigned_from == "antigravity"
    # Seat 2 (ModelB) was NOT poisoned by ModelA's failure and retained its own preset!
    assert res_rev.seat_results[1].executed_runner_name == "antigravity"
    assert res_rev.seat_results[1].executed_model == "ModelB"
    assert res_rev.seat_results[1].reassigned_from is None
    # Verify actual Codex argv had ZERO leakage of ModelA, XHIGH, or STALE-CTOR-MODEL!
    codex_invocations = [argv for tag, argv, _ in rev_argvs if tag == "codex"]
    assert len(codex_invocations) == 2
    for c_argv in codex_invocations:
        assert "-m" not in c_argv
        assert "STALE-CTOR-MODEL" not in c_argv
        assert "ModelA" not in c_argv
        assert not any("model_reasoning_effort" in tok for tok in c_argv)

    # 3. auto_detect_peer_runner=False disables implicit discovery for rescue (including 1-seat!)
    auto_probed = False

    def _forbidden_auto(_kind: str) -> BoundCouncilTarget | None:
        nonlocal auto_probed
        auto_probed = True
        return None

    plan_no_auto = CouncilExecutionPlan(
        trigger=CouncilTriggerReason.PROTECTED_BRANCH,
        effective_mode="blocking",
        seats=1,
        max_parallel_seats=1,
        unavailable_seat_policy="peer_runner",
        auto_detect_peer_runner=False,
        members=(ResolvedCouncilMember("codex", "gpt-6.3-astra", None, "configured"),),
    )
    res_no_auto = execute_council_seats(
        plan=plan_no_auto,
        run_id="run-no-auto",
        round_num=0,
        worktree_path=tmp_path,
        base_sha="a" * 40,
        head_sha="b" * 40,
        diff_text="+x=1\n",
        changed_files=["app/a.py"],
        timeout_sec=30,
        build_seat_spec_fn=lambda ch, mem: build_engine_seat_spec(
            spec,
            ch,
            trigger=CouncilTriggerReason.PROTECTED_BRANCH,
            member_model=mem.model,
            member_effort=mem.effort,
        ),
        member_targets=(
            BoundCouncilTarget(
                "configured",
                0,
                plan_no_auto.members[0],
                CodexRunner(codex_bin="/usr/bin/codex", runner_fn=_fail_codex),
                "/usr/bin/codex",
            ),
        ),
        auto_peer_factory=_forbidden_auto,
        model_retry_delays=(0.0,),
    )
    assert res_no_auto.complete is False
    assert auto_probed is False

    # 4. Out-of-plan primary rescues single-kind plan; MockRunner/unknown rejected as peer
    out_of_plan_argvs: list[list[str]] = []

    def _out_of_plan_agy(argv: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        out_of_plan_argvs.append(list(argv))
        return _fake_agy_proc(argv)

    plan_oop = CouncilExecutionPlan(
        trigger=CouncilTriggerReason.PROTECTED_BRANCH,
        effective_mode="blocking",
        seats=1,
        max_parallel_seats=1,
        unavailable_seat_policy="peer_runner",
        auto_detect_peer_runner=False,
        members=(
            ResolvedCouncilMember("codex", "gpt-6.3-astra", ReasoningEffort.HIGH, "configured"),
        ),
    )
    res_oop = execute_council_seats(
        plan=plan_oop,
        run_id="run-oop",
        round_num=0,
        worktree_path=tmp_path,
        base_sha="a" * 40,
        head_sha="b" * 40,
        diff_text="+x=1\n",
        changed_files=["app/a.py"],
        timeout_sec=30,
        build_seat_spec_fn=lambda ch, mem: build_engine_seat_spec(
            spec,
            ch,
            trigger=CouncilTriggerReason.PROTECTED_BRANCH,
            member_model=mem.model,
            member_effort=mem.effort,
        ),
        member_targets=(
            BoundCouncilTarget(
                "configured",
                0,
                plan_oop.members[0],
                CodexRunner(codex_bin="/usr/bin/codex", runner_fn=_fail_codex),
                "/usr/bin/codex",
            ),
        ),
        primary_target=BoundCouncilTarget(
            "primary",
            None,
            ResolvedCouncilMember(
                "antigravity", "Gemini Carbon", ReasoningEffort.MEDIUM, "primary"
            ),
            AntigravityRunner(agy_bin="/usr/bin/agy", runner_fn=_out_of_plan_agy),
            "/usr/bin/agy",
        ),
        model_retry_delays=(0.0,),
    )
    assert res_oop.complete is True
    assert res_oop.degraded_homogeneity is False  # Diversity was already 1
    assert len(res_oop.reassigned_seats) == 1  # Provenance still surfaces independently!
    assert out_of_plan_argvs[0][out_of_plan_argvs[0].index("--model") + 1] == "Gemini Carbon"
    assert out_of_plan_argvs[0][out_of_plan_argvs[0].index("--effort") + 1] == "medium"

    # MockRunner / unknown runner cannot rescue via primary_target
    class _MysteryRunner:
        def run_review(self, req: ReviewRequest) -> ReviewResult:
            return ReviewResult(summary="should not run", findings=[])

    # Kind mismatch (MockRunner labeled as antigravity) raises ValueError immediately
    with pytest.raises(ValueError, match="MockRunner"):
        execute_council_seats(
            plan=plan_oop,
            run_id="run-bad-mock-mismatch",
            round_num=0,
            worktree_path=tmp_path,
            base_sha="a" * 40,
            head_sha="b" * 40,
            diff_text="+x=1\n",
            changed_files=["app/a.py"],
            timeout_sec=30,
            build_seat_spec_fn=lambda ch, mem: build_engine_seat_spec(
                spec,
                ch,
                trigger=CouncilTriggerReason.PROTECTED_BRANCH,
                member_model=mem.model,
                member_effort=mem.effort,
            ),
            member_targets=(
                BoundCouncilTarget(
                    "configured",
                    0,
                    plan_oop.members[0],
                    CodexRunner(codex_bin="/usr/bin/codex", runner_fn=_fail_codex),
                    "/usr/bin/codex",
                ),
            ),
            primary_target=BoundCouncilTarget(
                "primary",
                None,
                ResolvedCouncilMember("antigravity", None, None, "primary"),
                MockRunner(),
                None,
            ),
            model_retry_delays=(0.0,),
        )

    # MockRunner (mock kind) and unidentified _MysteryRunner are rejected as failover peers
    for bad_kind, bad_peer in (("mock", MockRunner()), ("antigravity", _MysteryRunner())):
        res_bad = execute_council_seats(
            plan=plan_oop,
            run_id="run-bad-peer",
            round_num=0,
            worktree_path=tmp_path,
            base_sha="a" * 40,
            head_sha="b" * 40,
            diff_text="+x=1\n",
            changed_files=["app/a.py"],
            timeout_sec=30,
            build_seat_spec_fn=lambda ch, mem: build_engine_seat_spec(
                spec,
                ch,
                trigger=CouncilTriggerReason.PROTECTED_BRANCH,
                member_model=mem.model,
                member_effort=mem.effort,
            ),
            member_targets=(
                BoundCouncilTarget(
                    "configured",
                    0,
                    plan_oop.members[0],
                    CodexRunner(codex_bin="/usr/bin/codex", runner_fn=_fail_codex),
                    "/usr/bin/codex",
                ),
            ),
            primary_target=BoundCouncilTarget(
                "primary",
                None,
                ResolvedCouncilMember(bad_kind, None, None, "primary"),
                bad_peer,
                None,
            ),
            model_retry_delays=(0.0,),
        )
        assert res_bad.complete is False

    _ = (ModelUnavailableError, RunnerUnavailableError)


def test_per_attempt_worktree_integrity_aborts_before_retry_and_failover(tmp_path: Path) -> None:
    """Worktree mutation on a failed attempt aborts immediately before retry or peer failover."""
    from forgecruise.council import BoundCouncilTarget, ResolvedCouncilMember
    from forgecruise.runners._protocol import ModelUnavailableError

    spec = SpecContract(
        id="FEAT-201",
        slug="integrity-pre-retry",
        title="Integrity check before retry",
        kind=SpecKind.FEAT,
        status=SpecStatus.READY,
        target_branch="main",
        allowed_paths=["app/"],
    )

    mutated = False
    codex_calls = 0
    agy_calls = 0

    class _MutatingCodex:
        runner_kind = RunnerKind.CODEX

        def run_review(self, _req: ReviewRequest, **_kw: Any) -> ReviewResult:
            nonlocal mutated, codex_calls
            codex_calls += 1
            mutated = True
            raise ModelUnavailableError("model missing")

    class _HealthyAgy:
        runner_kind = RunnerKind.ANTIGRAVITY

        def run_review(self, _req: ReviewRequest, **_kw: Any) -> ReviewResult:
            nonlocal agy_calls
            agy_calls += 1
            return ReviewResult(summary="ok", findings=[])

    plan = CouncilExecutionPlan(
        trigger=CouncilTriggerReason.PROTECTED_BRANCH,
        effective_mode="blocking",
        seats=2,
        max_parallel_seats=1,
        unavailable_seat_policy="peer_runner",
        members=(
            ResolvedCouncilMember("codex", "gpt-6.3-astra", None, "configured"),
            ResolvedCouncilMember("antigravity", "Gemini Neon", None, "configured"),
        ),
    )
    with pytest.raises(ReadOnlyReviewViolationError, match="mutated"):
        execute_council_seats(
            plan=plan,
            run_id="run-mut-pre",
            round_num=0,
            worktree_path=tmp_path,
            base_sha="a" * 40,
            head_sha="b" * 40,
            diff_text="+x=1\n",
            changed_files=["app/a.py"],
            timeout_sec=30,
            build_seat_spec_fn=lambda ch, mem: build_engine_seat_spec(
                spec,
                ch,
                trigger=CouncilTriggerReason.PROTECTED_BRANCH,
                member_model=mem.model,
                member_effort=mem.effort,
            ),
            member_targets=(
                BoundCouncilTarget(
                    "configured", 0, plan.members[0], _MutatingCodex(), "/bin/codex"
                ),
                BoundCouncilTarget("configured", 1, plan.members[1], _HealthyAgy(), "/bin/agy"),
            ),
            worktree_integrity_check=lambda: "worktree mutated on attempt 1" if mutated else None,
            model_retry_delays=(0.0,),
        )
    # Zero retries on codex and zero failover/sibling calls on agy after mutation!
    assert codex_calls == 1
    assert agy_calls == 0

    # Direct ReadOnlyReviewViolationError takes precedence even if stop_event is set!
    stop_ev = threading.Event()

    class _DirectViolation:
        runner_kind = RunnerKind.CODEX

        def run_review(self, _req: ReviewRequest, **_kw: Any) -> ReviewResult:
            stop_ev.set()
            raise ReadOnlyReviewViolationError("direct ro violation")

    with pytest.raises(ReadOnlyReviewViolationError, match="direct ro violation"):
        execute_council_seats(
            plan=plan,
            run_id="run-direct-ro",
            round_num=0,
            worktree_path=tmp_path,
            base_sha="a" * 40,
            head_sha="b" * 40,
            diff_text="+x=1\n",
            changed_files=["app/a.py"],
            timeout_sec=30,
            build_seat_spec_fn=lambda ch, mem: build_engine_seat_spec(
                spec,
                ch,
                trigger=CouncilTriggerReason.PROTECTED_BRANCH,
                member_model=mem.model,
                member_effort=mem.effort,
            ),
            member_targets=(
                BoundCouncilTarget(
                    "configured", 0, plan.members[0], _DirectViolation(), "/bin/codex"
                ),
                BoundCouncilTarget("configured", 1, plan.members[1], _HealthyAgy(), "/bin/agy"),
            ),
            stop_event=stop_ev,
            model_retry_delays=(0.0,),
        )


def test_single_owner_retry_caps_mixed_errors_and_permit_ordered_sharing(tmp_path: Path) -> None:
    """Verify exact retry limits (<=3 combined, no reset), non-retry errors, and permit sharing."""
    from forgecruise.council import BoundCouncilTarget, ResolvedCouncilMember
    from forgecruise.runners._protocol import (
        ModelUnavailableError,
        RunnerExecutionError,
        RunnerTimeoutError,
        RunnerUnavailableError,
    )

    spec = SpecContract(
        id="FEAT-202",
        slug="retry-caps",
        title="Retry caps and sharing",
        kind=SpecKind.FEAT,
        status=SpecStatus.READY,
        target_branch="main",
        allowed_paths=["app/"],
    )

    def _run_sequence(errors: list[Exception], *, policy: str = "fail_closed") -> tuple[int, Any]:
        calls = 0

        class _SeqRunner:
            runner_kind = RunnerKind.CODEX

            def run_review(self, _req: ReviewRequest, **_kw: Any) -> ReviewResult:
                nonlocal calls
                idx = calls
                calls += 1
                raise errors[min(idx, len(errors) - 1)]

        plan = CouncilExecutionPlan(
            trigger=CouncilTriggerReason.PROTECTED_BRANCH,
            effective_mode="blocking",
            seats=1,
            max_parallel_seats=1,
            unavailable_seat_policy=policy,  # type: ignore[arg-type]
            auto_detect_peer_runner=False,
            members=(ResolvedCouncilMember("codex", "gpt-6.3-astra", None, "configured"),),
        )
        res = execute_council_seats(
            plan=plan,
            run_id="run-seq",
            round_num=0,
            worktree_path=tmp_path,
            base_sha="a" * 40,
            head_sha="b" * 40,
            diff_text="+x=1\n",
            changed_files=["app/a.py"],
            timeout_sec=30,
            build_seat_spec_fn=lambda ch, mem: build_engine_seat_spec(
                spec,
                ch,
                trigger=CouncilTriggerReason.PROTECTED_BRANCH,
                member_model=mem.model,
                member_effort=mem.effort,
            ),
            member_targets=(
                BoundCouncilTarget("configured", 0, plan.members[0], _SeqRunner(), "/bin/codex"),
            ),
            model_retry_delays=(0.0,),
            transient_retry_delays=(0.0, 0.0),
        )
        return calls, res

    # ModelUnavailableError -> 1 initial + 1 retry = 2 attempts
    assert _run_sequence([ModelUnavailableError("m")] * 5)[0] == 2
    # TransientRunnerError -> 1 initial + 2 retries = 3 attempts
    assert _run_sequence([TransientRunnerError("t")] * 5)[0] == 3
    # Mixed error classes -> capped at 3 total attempts (NO counter reset!)
    assert (
        _run_sequence(
            [
                TransientRunnerError("t1"),
                ModelUnavailableError("m1"),
                TransientRunnerError("t2"),
                TransientRunnerError("t3"),
            ]
        )[0]
        == 3
    )
    # RunnerUnavailableError -> 0 retries = 1 attempt
    assert _run_sequence([RunnerUnavailableError("auth", reason_code="auth_failed")])[0] == 1
    # Timeout and deterministic parse error -> 0 retries, 0 failover = 1 attempt
    assert (
        _run_sequence(
            [RunnerTimeoutError("to", timeout_sec=10, elapsed_ms=10000)], policy="peer_runner"
        )[0]
        == 1
    )
    assert _run_sequence([RunnerExecutionError("invalid JSON")], policy="peer_runner")[0] == 1

    # Permit-ordered same-round unavailability sharing with semaphore(1):
    # Seat 1 gets RunnerUnavailableError (0 retries) -> publishes BEFORE releasing permit ->
    # Seat 2 acquires permit, rechecks registry, and skips codex with ZERO second codex call!
    codex_count = 0
    agy_count = 0
    count_lock = threading.Lock()

    class _AuthFailCodex:
        runner_kind = RunnerKind.CODEX

        def run_review(self, _req: ReviewRequest, **_kw: Any) -> ReviewResult:
            nonlocal codex_count
            with count_lock:
                codex_count += 1
            time.sleep(0.03)
            raise RunnerUnavailableError("401 unauthorized", reason_code="auth_failed")

    class _OkAgy:
        runner_kind = RunnerKind.ANTIGRAVITY

        def run_review(self, _req: ReviewRequest, **_kw: Any) -> ReviewResult:
            nonlocal agy_count
            with count_lock:
                agy_count += 1
            return ReviewResult(summary="ok", findings=[], duration_ms=10)

    plan_share = CouncilExecutionPlan(
        trigger=CouncilTriggerReason.PROTECTED_BRANCH,
        effective_mode="blocking",
        seats=3,
        max_parallel_seats=3,
        unavailable_seat_policy="peer_runner",
        members=(
            ResolvedCouncilMember("codex", "gpt-6.3-astra", None, "configured"),
            ResolvedCouncilMember("antigravity", "Gemini Neon", None, "configured"),
        ),
    )
    res_share = execute_council_seats(
        plan=plan_share,
        run_id="run-share",
        round_num=0,
        worktree_path=tmp_path,
        base_sha="a" * 40,
        head_sha="b" * 40,
        diff_text="+x=1\n",
        changed_files=["app/a.py"],
        timeout_sec=30,
        build_seat_spec_fn=lambda ch, mem: build_engine_seat_spec(
            spec,
            ch,
            trigger=CouncilTriggerReason.PROTECTED_BRANCH,
            member_model=mem.model,
            member_effort=mem.effort,
        ),
        member_targets=(
            BoundCouncilTarget(
                "configured", 0, plan_share.members[0], _AuthFailCodex(), "/bin/codex"
            ),
            BoundCouncilTarget("configured", 1, plan_share.members[1], _OkAgy(), "/bin/agy"),
        ),
        agent_call_semaphore=threading.Semaphore(1),
        model_retry_delays=(0.0,),
    )
    assert res_share.complete is True
    assert codex_count == 1  # Seat 3 reused Seat 1's unavailability without calling codex
    assert agy_count == 3  # Seat 2 primary + Seat 1 & Seat 3 peer fills

    # Next round starts fresh (registry is strictly per-round)
    codex_count = 0
    res_next_round = execute_council_seats(
        plan=plan_share,
        run_id="run-share",
        round_num=1,
        worktree_path=tmp_path,
        base_sha="a" * 40,
        head_sha="b" * 40,
        diff_text="+x=1\n",
        changed_files=["app/a.py"],
        timeout_sec=30,
        build_seat_spec_fn=lambda ch, mem: build_engine_seat_spec(
            spec,
            ch,
            trigger=CouncilTriggerReason.PROTECTED_BRANCH,
            member_model=mem.model,
            member_effort=mem.effort,
        ),
        member_targets=(
            BoundCouncilTarget(
                "configured", 0, plan_share.members[0], _AuthFailCodex(), "/bin/codex"
            ),
            BoundCouncilTarget("configured", 1, plan_share.members[1], _OkAgy(), "/bin/agy"),
        ),
        agent_call_semaphore=threading.Semaphore(1),
        model_retry_delays=(0.0,),
    )
    assert res_next_round.complete is True
    assert codex_count == 1


def test_skeptic_auto_mode_skips_after_peer_reassignment_and_approval_error_stays_stable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Auto Skeptic skips when reassigned peer matches verifier; approval_error stays stable."""
    repo = _init_repo(tmp_path)
    monkeypatch.setattr("forgecruise.council.DEFAULT_MODEL_RETRY_DELAYS", (0.0,))
    secret_tok = "ghp_1234567890abcdefghijklmnop"

    def _codex_fail_with_secret(argv: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            argv,
            1,
            stdout=json.dumps(
                {
                    "type": "turn.failed",
                    "error": {
                        "code": "model_not_found",
                        "message": f"Model missing | token={secret_tok}\nsecond line",
                    },
                }
            ),
            stderr="",
        )

    def _agy_with_blocking_finding(
        argv: list[str], *, input: str = "", **_kw: Any
    ) -> subprocess.CompletedProcess[str]:
        prompt = json.loads(input)["message"]["content"]
        findings = []
        if "security_invariants" in prompt:
            findings = [
                {
                    "severity": "major",
                    "category": "security",
                    "file_path": "app/change_r0.py",
                    "line": 1,
                    "title": "Finding from reassigned peer",
                    "detail": "Needs audit.",
                    "evidence_trace": "app/change_r0.py:1 -> issue",
                }
            ]
        envelope = {
            "status": "SUCCESS",
            "response": json.dumps({"summary": "Done | clean", "findings": findings}),
            "structured_output": {"summary": "Done | clean", "findings": findings},
        }
        return subprocess.CompletedProcess(
            argv, 0, stdout=json.dumps({"event": "result", "result": envelope}) + "\n", stderr=""
        )

    skeptic_invoked = False

    def _skeptic_proc(argv: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        nonlocal skeptic_invoked
        skeptic_invoked = True
        return _fake_agy_proc(argv)

    agy_member = AntigravityRunner(
        agy_bin="/usr/bin/agy", model="Gemini Neon", runner_fn=_agy_with_blocking_finding
    )
    codex_member = CodexRunner(
        codex_bin="/usr/bin/codex", model="gpt-6.3-astra", runner_fn=_codex_fail_with_secret
    )
    skeptic_agy = AntigravityRunner(
        agy_bin="/usr/bin/agy", model="Gemini Neon", runner_fn=_skeptic_proc
    )

    cfg = ProjectConfig(
        host=HostKind.LOCAL,
        default_verify_cmd="true",
        max_autofix_rounds=0,
        review_policy=ReviewPolicyConfig(
            skeptic_verifier_mode="auto",
            skeptic_verifier_runner=RunnerKind.ANTIGRAVITY,
            skeptic_verifier_model="Gemini Neon",
            council=CouncilPolicyConfig(
                mode="blocking",
                seats=2,
                unavailable_seat_policy="peer_runner",
                members=[
                    CouncilMemberConfig(runner=RunnerKind.ANTIGRAVITY, model="Gemini Neon"),
                    CouncilMemberConfig(runner=RunnerKind.CODEX, model="gpt-6.3-astra"),
                ],
            ),
        ),
    )
    posted: list[str] = []

    class _CapturingHost(LocalGitAdapter):
        def post_comment(self, *, pr_number: int, body: str) -> None:
            posted.append(body)

    coding_rec = _RecordingReviewRunner()
    st = RuntimeStore(repo / ".forgecruise" / "state" / "sk.db")
    host = _CapturingHost(repo, st)
    engine, spec_store, store, _sb, _h = _make_engine(
        repo,
        config=cfg,
        runner=coding_rec,
        review_runner=codex_member,
        skeptic_verifier_runner=skeptic_agy,
        council_member_runners=[agy_member, codex_member],
        host=host,
    )
    spec = _ready_spec(
        spec_store, spec_id="FEAT-203", slug="skeptic-reassign", target_branch="main"
    )
    run = engine.execute_spec(spec)
    assert run.phase == RunPhase.NEEDS_HUMAN
    # Skeptic auto-mode conservatively skipped because reassigned seat executed on Gemini Neon!
    assert skeptic_invoked is False
    evs = _run_events(store, run.id)
    assert any(ev.event_type == "review.skeptic_skipped" for ev in evs)
    council_ev = next(ev for ev in evs if ev.event_type == "review.council_completed")
    assert council_ev.payload["reassigned_seats"] == 1
    assert council_ev.payload["degraded_homogeneity"] is True
    assert secret_tok not in json.dumps(council_ev.payload)
    assert posted
    assert secret_tok not in posted[-1]
    assert "[REDACTED]" in posted[-1]
    assert "filled from `codex`" in posted[-1]
    assert "model_unavailable" in posted[-1]

    # Clean peer-filled run: approval_error() passes on the same frozen plan!
    agy_clean = AntigravityRunner(
        agy_bin="/usr/bin/agy", model="Gemini Neon", runner_fn=_fake_agy_proc
    )
    cfg_clean = cfg.model_copy(
        update={
            "review_policy": ReviewPolicyConfig(
                skeptic_verifier_mode="off",
                council=CouncilPolicyConfig(
                    mode="blocking",
                    seats=2,
                    unavailable_seat_policy="peer_runner",
                    members=[
                        CouncilMemberConfig(runner=RunnerKind.ANTIGRAVITY, model="Gemini Neon"),
                        CouncilMemberConfig(runner=RunnerKind.CODEX, model="gpt-6.3-astra"),
                    ],
                ),
            )
        }
    )
    eng2, ss2, _st2, _sb2, _h2 = _make_engine(
        repo,
        config=cfg_clean,
        council_member_runners=[agy_clean, codex_member],
    )
    spec2 = _ready_spec(ss2, spec_id="FEAT-204", slug="approval-stable", target_branch="main")
    run2 = eng2.execute_spec(spec2)
    assert run2.needs_human_gate == NeedsHumanGate.AWAITING_PR_APPROVAL
    assert eng2.runtime.approval_error(spec2, run2) is None


def test_seat_cumulative_wall_duration_covers_retries_and_backoff(tmp_path: Path) -> None:
    """Cumulative seat duration_ms reflects all attempts and backoff delays."""
    from forgecruise.council import BoundCouncilTarget, ResolvedCouncilMember
    from forgecruise.runners._protocol import ModelUnavailableError

    spec = SpecContract(
        id="FEAT-205",
        slug="cum-timing",
        title="Cumulative timing",
        kind=SpecKind.FEAT,
        status=SpecStatus.READY,
        target_branch="main",
        allowed_paths=["app/"],
    )
    attempts = 0

    class _FlakyCodex:
        runner_kind = RunnerKind.CODEX

        def run_review(self, _req: ReviewRequest, **_kw: Any) -> ReviewResult:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                time.sleep(0.03)
                raise ModelUnavailableError("transient metadata miss")
            return ReviewResult(summary="ok", findings=[], duration_ms=5)

    plan = CouncilExecutionPlan(
        trigger=CouncilTriggerReason.PROTECTED_BRANCH,
        effective_mode="blocking",
        seats=1,
        max_parallel_seats=1,
        members=(ResolvedCouncilMember("codex", "gpt-6.3-astra", None, "configured"),),
    )
    res = execute_council_seats(
        plan=plan,
        run_id="run-timing",
        round_num=0,
        worktree_path=tmp_path,
        base_sha="a" * 40,
        head_sha="b" * 40,
        diff_text="+x=1\n",
        changed_files=["app/a.py"],
        timeout_sec=30,
        build_seat_spec_fn=lambda ch, mem: build_engine_seat_spec(
            spec,
            ch,
            trigger=CouncilTriggerReason.PROTECTED_BRANCH,
            member_model=mem.model,
            member_effort=mem.effort,
        ),
        member_targets=(
            BoundCouncilTarget("configured", 0, plan.members[0], _FlakyCodex(), "/bin/codex"),
        ),
        model_retry_delays=(0.05,),
    )
    assert res.complete is True
    assert attempts == 2
    # Must reflect attempt 1 (30ms) + backoff (50ms) + attempt 2, NOT just final duration_ms (5ms)
    assert res.seat_results[0].duration_ms >= 65


# ======================================================================
# 5. FEAT-059: Unified Blocking Council <-> Auto-Fix Convergence Loop
# ======================================================================


def test_unified_promotion_multi_round_council_autofix_both_targets(tmp_path: Path) -> None:
    """Promotion Specs targeting non-protected and protected branches run Council on every round."""
    repo = _init_repo(tmp_path, branches=("test/basic_func_v0.0.1",))

    for idx, (target_branch, expected_phase, expected_gate) in enumerate(
        [
            ("test/basic_func_v0.0.1", RunPhase.MERGED, None),
            ("main", RunPhase.NEEDS_HUMAN, NeedsHumanGate.AWAITING_PR_APPROVAL),
        ],
        start=1,
    ):
        source_branch = f"feat/promo-multi-{idx}"
        _git(repo, "checkout", "-b", source_branch, target_branch)
        (repo / "app" / f"promo_{idx}.py").write_text(f"PROMO = {idx}\n", encoding="utf-8")
        _git(repo, "add", f"app/promo_{idx}.py")
        _git(repo, "commit", "-m", f"feat: promo {idx}")
        _git(repo, "checkout", "main")

        posted_comments: list[str] = []

        class _PromoCommentHost(LocalGitAdapter):
            def __init__(self, *args: Any, sink: list[str], **kwargs: Any) -> None:
                super().__init__(*args, **kwargs)
                self._sink = sink

            def post_comment(self, *, pr_number: int, body: str) -> None:
                self._sink.append(body)
                super().post_comment(pr_number=pr_number, body=body)

        def _promo_findings(req: ReviewRequest, *, _idx: int = idx) -> list[ReviewFinding]:
            if req.round_num == 0 and "correctness" in req.run_id:
                return [
                    ReviewFinding(
                        id=f"promo-r0-{_idx}",
                        run_id=req.run_id,
                        round_num=0,
                        severity=FindingSeverity.MAJOR,
                        category="correctness",
                        file_path=f"app/promo_{_idx}.py",
                        line=1,
                        title=f"Promotion blocker {_idx}",
                        detail="Needs autofix before promotion.",
                        evidence_trace=f"app/promo_{_idx}.py:1",
                    )
                ]
            return []

        rec = _RecordingReviewRunner(findings_fn=_promo_findings)
        cfg = ProjectConfig(
            host=HostKind.LOCAL,
            default_verify_cmd="true",
            protected_branches=["main"],
            max_autofix_rounds=2,
            promotion_autofix=True,
            review_policy=ReviewPolicyConfig(
                scope_policy=ReviewScopePolicy.FULL,
                skeptic_verifier_mode="off",
                promotion_final_audit=True,
                council=CouncilPolicyConfig(mode="blocking", seats=2),
            ),
        )
        st = RuntimeStore(repo / ".forgecruise" / "state" / f"promo_multi_{idx}.db")
        host = _PromoCommentHost(repo, st, sink=posted_comments)
        ss = FilesystemSpecStore(repo / "specs", repo_root=repo)
        sb = GitWorktreeSandbox(
            repo,
            protected_paths=cfg.protected_paths,
            worktrees_root=repo / ".forgecruise" / "state" / f"wt_promo_{idx}",
            state_dir=repo / ".forgecruise" / "state",
        )
        engine = WorkflowEngine(
            repo_root=repo,
            config=cfg,
            spec_store=ss,
            store=st,
            sandbox=sb,
            runner=rec,
            review_runner=rec,
            host=host,
        )
        promo = ss.create_promotion_spec(
            promote_from=source_branch,
            target_branch=target_branch,
            spec_id=f"PROMOTE-50{idx}",
            wait_for_branch_specs=False,
        )
        promo = ss.save_spec(promo.model_copy(update={"status": SpecStatus.READY}))
        run = engine.execute_promotion(promo)
        assert run.phase == expected_phase
        assert run.needs_human_gate == expected_gate

        # 2 rounds x 2 seats = 4 DISCOVERY Council calls; 0 legacy delta/final-audit calls
        assert len(rec.review_calls) == 4
        assert all(c.review_mode == ReviewMode.DISCOVERY for c in rec.review_calls)
        assert not any(
            c.review_mode
            in {
                ReviewMode.LEDGER_AUDIT,
                ReviewMode.DELTA_ATTACK,
                ReviewMode.DELTA_VERIFY,
                ReviewMode.FINAL_BLOCKER_AUDIT,
            }
            for c in rec.review_calls
        )
        evs = [ev for ev in _run_events(st, run.id) if ev.event_type == "review.council_completed"]
        assert [ev.payload["round"] for ev in evs] == [0, 1]
        assert len(posted_comments) == 2
        assert all("ForgeCruise Council Review (Blocking" in c for c in posted_comments)


def test_unified_protected_branch_three_round_delta_lifecycle(tmp_path: Path) -> None:
    """Protected-branch 3-round Council-Fix tracks OPEN -> RECURRED/FIXED -> FIXED cleanly."""
    from forgecruise.models import FindingDelta

    repo = _init_repo(tmp_path)
    primary_calls: list[ReviewRequest] = []
    seat_calls: list[ReviewRequest] = []

    def _primary_review(req: ReviewRequest, _stop: Any) -> ReviewResult:
        primary_calls.append(req)
        return ReviewResult(summary="unexpected primary", findings=[], duration_ms=5)

    def _seat_a_review(req: ReviewRequest, _stop: Any) -> ReviewResult:
        seat_calls.append(req)
        if req.round_num == 0:
            return ReviewResult(
                summary="two blockers",
                findings=[
                    ReviewFinding(
                        id="r0-a",
                        run_id=req.run_id,
                        round_num=0,
                        severity=FindingSeverity.BLOCKER,
                        category="correctness",
                        file_path="app/change_r0.py",
                        line=1,
                        title="Null pointer in handler",
                        detail="Handler dereferences None.",
                        evidence_trace="app/change_r0.py:1",
                    ),
                    ReviewFinding(
                        id="r0-b",
                        run_id=req.run_id,
                        round_num=0,
                        severity=FindingSeverity.MAJOR,
                        category="security",
                        file_path="app/change_r0.py",
                        line=1,
                        title="Unchecked input path",
                        detail="Missing path validation.",
                        evidence_trace="app/change_r0.py:1",
                    ),
                ],
                duration_ms=10,
            )
        if req.round_num == 1:
            return ReviewResult(
                summary="one remaining blocker",
                findings=[
                    ReviewFinding(
                        id="r1-a",
                        run_id=req.run_id,
                        round_num=1,
                        severity=FindingSeverity.BLOCKER,
                        category="correctness",
                        file_path="app/change_r0.py",
                        line=1,
                        title="Null pointer in handler",
                        detail="Handler still dereferences None.",
                        evidence_trace="app/change_r0.py:1",
                    )
                ],
                duration_ms=10,
            )
        return ReviewResult(summary="all clear", findings=[], duration_ms=10)

    def _seat_b_review(req: ReviewRequest, _stop: Any) -> ReviewResult:
        seat_calls.append(req)
        return ReviewResult(summary="seat_b clean", findings=[], duration_ms=10)

    primary = _RecordingReviewRunner(name="primary", on_review=_primary_review)
    seat_a = _RecordingReviewRunner(name="seat_a", on_review=_seat_a_review)
    seat_b = _RecordingReviewRunner(name="seat_b", on_review=_seat_b_review)

    cfg = ProjectConfig(
        host=HostKind.LOCAL,
        default_verify_cmd="true",
        protected_branches=["main"],
        max_autofix_rounds=2,
        review_policy=ReviewPolicyConfig(
            scope_policy=ReviewScopePolicy.FULL,
            skeptic_verifier_mode="off",
            council=CouncilPolicyConfig(
                mode="blocking",
                seats=2,
                members=[
                    CouncilMemberConfig(runner=RunnerKind.ANTIGRAVITY, model="Gemini Neon"),
                    CouncilMemberConfig(runner=RunnerKind.CODEX, model="astra-6.3"),
                ],
            ),
        ),
    )
    engine, spec_store, store, _sandbox, _host = _make_engine(
        repo,
        config=cfg,
        runner=primary,
        review_runner=primary,
        council_member_runners=[seat_a, seat_b],
    )
    spec = _ready_spec(spec_store, spec_id="FEAT-501", slug="three-round", target_branch="main")
    run = engine.execute_spec(spec)
    assert run.phase == RunPhase.NEEDS_HUMAN
    assert run.needs_human_gate == NeedsHumanGate.AWAITING_PR_APPROVAL
    assert len(primary_calls) == 0
    assert len(seat_calls) == 6
    assert all(req.review_mode == ReviewMode.DISCOVERY for req in seat_calls)

    council_evs = [
        ev for ev in _run_events(store, run.id) if ev.event_type == "review.council_completed"
    ]
    assert [ev.payload["round"] for ev in council_evs] == [0, 1, 2]

    all_findings = store.list_findings(run.id)
    r0_by_title = {f.title: f for f in all_findings if f.round_num == 0}
    r1_by_title = {f.title: f for f in all_findings if f.round_num == 1}
    assert r0_by_title["Unchecked input path"].delta == FindingDelta.FIXED
    assert r0_by_title["Null pointer in handler"].delta == FindingDelta.OPEN
    assert r1_by_title["Null pointer in handler"].delta == FindingDelta.FIXED
    assert [f for f in all_findings if f.round_num == 2] == []


def test_blocking_council_diff_budget_tier1_prioritization_and_coverage_gate(
    tmp_path: Path,
) -> None:
    """Blocking Council inspects >512 KiB diffs via pinned refs and fails closed on INCOMPLETE."""
    repo = _init_repo(tmp_path)

    # Sub-case A: > 512 KiB multi-file diff succeeds in Blocking Council without stdin truncation
    # or false INCOMPLETE pause; Round 0 blocker -> AutoFix -> Round 1 clean AWAITING_PR_APPROVAL.
    class _LargeMultiFileRunner(_RecordingReviewRunner):
        def run_coding(
            self,
            request: CodingRequest,
            lessons: list[Lesson],
            *,
            stop_event: threading.Event | None = None,
        ) -> CodingResult:
            _ = stop_event
            self.coding_calls.append((request, list(lessons)))
            (request.worktree_path / "app" / "small.py").write_text(
                f"SMALL_VAL = {request.round_num}\n", encoding="utf-8"
            )
            big_py = "\n".join(
                f"ROW_{request.round_num}_{i:05d} = '{'a' * 80}'" for i in range(4000)
            )
            (request.worktree_path / "app" / "large_module.py").write_text(
                big_py + "\n", encoding="utf-8"
            )
            doc_dir = request.worktree_path / "docs"
            doc_dir.mkdir(parents=True, exist_ok=True)
            big_doc = "\n".join(
                f"Section {request.round_num}.{i:05d}: {'x' * 80}" for i in range(2500)
            )
            (doc_dir / "big_guide.md").write_text(big_doc + "\n", encoding="utf-8")
            return CodingResult(summary=f"coded r{request.round_num}", duration_ms=10)

    def _r0_blocker_only(req: ReviewRequest) -> list[ReviewFinding]:
        if req.round_num == 0 and "correctness" in req.run_id:
            return [
                ReviewFinding(
                    id="cov-r0",
                    run_id=req.run_id,
                    round_num=0,
                    severity=FindingSeverity.MAJOR,
                    category="correctness",
                    file_path="app/small.py",
                    line=1,
                    title="Round 0 small issue",
                    detail="Fix small.",
                    evidence_trace="app/small.py:1",
                )
            ]
        return []

    rec_a = _LargeMultiFileRunner(findings_fn=_r0_blocker_only)
    cfg_a = ProjectConfig(
        host=HostKind.LOCAL,
        default_verify_cmd="true",
        protected_branches=["main"],
        review_policy=ReviewPolicyConfig(
            scope_policy=ReviewScopePolicy.FULL,
            skeptic_verifier_mode="off",
            final_audit_on_truncation=True,
            council=CouncilPolicyConfig(mode="blocking", seats=2),
        ),
    )
    eng_a, ss_a, st_a, _sb_a, _h_a = _make_engine(
        repo, config=cfg_a, runner=rec_a, review_runner=rec_a
    )
    spec_a = _ready_spec(
        ss_a,
        spec_id="FEAT-510",
        slug="tier1-priority",
        target_branch="main",
        allowed_paths=["app/", "docs/"],
    )
    run_a = eng_a.execute_spec(spec_a)
    assert run_a.phase == RunPhase.NEEDS_HUMAN
    assert run_a.needs_human_gate == NeedsHumanGate.AWAITING_PR_APPROVAL
    # Every Council seat received pinned-ref metadata and manifest for the >512 KiB multi-file diff
    assert len(rec_a.review_calls) == 4
    assert all(len(req.diff_text.encode("utf-8")) > 512 * 1024 for req in rec_a.review_calls)
    for req in rec_a.review_calls:
        manifest_paths = {e.path for e in req.diff_manifest}
        assert {"app/small.py", "app/large_module.py", "docs/big_guide.md"} <= manifest_paths
        assert req.include_working_tree is False
    # Zero false coverage_truncated events on pinned-ref >512 KiB diffs
    cov_evs_a = [
        ev for ev in _run_events(st_a, run_a.id) if ev.event_type == "review.coverage_truncated"
    ]
    assert cov_evs_a == []

    # Sub-case B: Runner-declared INCOMPLETE seat in Blocking Council fails closed at Gate #3
    class _IncompleteSeatRunner(_RecordingReviewRunner):
        def run_coding(
            self,
            request: CodingRequest,
            lessons: list[Lesson],
            *,
            stop_event: threading.Event | None = None,
        ) -> CodingResult:
            _ = stop_event
            self.coding_calls.append((request, list(lessons)))
            big_src = "\n".join(f"LINE_{i:04d} = '{'a' * 70}'" for i in range(300))
            (request.worktree_path / "app" / "big_tier1.py").write_text(
                big_src + "\n", encoding="utf-8"
            )
            return CodingResult(summary="coded big tier1", duration_ms=10)

        def run_review(
            self,
            request: ReviewRequest,
            *,
            stop_event: threading.Event | None = None,
        ) -> ReviewResult:
            _ = stop_event
            self.review_calls.append(request)
            if "security" in request.run_id:
                return ReviewResult(
                    summary="Incomplete seat inspection",
                    findings=[],
                    completion_status=ReviewCompletionStatus.INCOMPLETE,
                    incomplete_reason="Seat could not inspect app/big_tier1.py",
                    duration_ms=10,
                )
            return ReviewResult(summary="Clean seat", findings=[], duration_ms=10)

    posted: list[str] = []

    class _CovHost(LocalGitAdapter):
        def __init__(self, *args: Any, sink: list[str], **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self._sink = sink

        def post_comment(self, *, pr_number: int, body: str) -> None:
            self._sink.append(body)
            super().post_comment(pr_number=pr_number, body=body)

    rec_inc = _IncompleteSeatRunner()
    cfg_inc = ProjectConfig(
        host=HostKind.LOCAL,
        default_verify_cmd="true",
        protected_branches=["main"],
        review_policy=ReviewPolicyConfig(
            skeptic_verifier_mode="off",
            final_audit_on_truncation=True,
            council=CouncilPolicyConfig(mode="blocking", seats=2),
        ),
    )
    st_inc = RuntimeStore(repo / ".forgecruise" / "state" / "cov_FEAT-511.db")
    host_inc = _CovHost(repo, st_inc, sink=posted)
    ss_inc = FilesystemSpecStore(repo / "specs", repo_root=repo)
    sb_inc = GitWorktreeSandbox(
        repo,
        protected_paths=cfg_inc.protected_paths,
        worktrees_root=repo / ".forgecruise" / "state" / "wt_FEAT-511",
        state_dir=repo / ".forgecruise" / "state",
    )
    eng_inc = WorkflowEngine(
        repo_root=repo,
        config=cfg_inc,
        spec_store=ss_inc,
        store=st_inc,
        sandbox=sb_inc,
        runner=rec_inc,
        review_runner=rec_inc,
        host=host_inc,
    )
    spec_inc = _ready_spec(ss_inc, spec_id="FEAT-511", slug="feat-511", target_branch="main")
    run_inc = eng_inc.execute_spec(spec_inc)
    evs_inc = _run_events(st_inc, run_inc.id)
    council_ev = next(ev for ev in evs_inc if ev.event_type == "review.council_completed")
    assert not any(c.review_mode == ReviewMode.FINAL_BLOCKER_AUDIT for c in rec_inc.review_calls)
    assert run_inc.phase == RunPhase.NEEDS_HUMAN
    assert run_inc.needs_human_gate == NeedsHumanGate.CIRCUIT_BREAKER_TRIPPED
    assert council_ev.payload["verdict"] == CouncilVerdict.INCOMPLETE.value
    assert council_ev.payload["error_summary"] != ""
    assert len(posted) == 1
    assert "> **Incomplete:**" in posted[0]

    # Sub-case D: Lagging PR head suppresses Council comment even outside sync_pr_after_local_checks
    lag_comments: list[str] = []

    class _LaggingPrHost(LocalGitAdapter):
        def ensure_pull_request(self, *args: Any, **kwargs: Any) -> PullRequestInfo:
            pr = super().ensure_pull_request(*args, **kwargs)
            return pr.model_copy(update={"head_sha": "0" * 40})

        def get_pull_request(
            self, *, branch_name: str, pr_number: int | None = None
        ) -> PullRequestInfo | None:
            pr = super().get_pull_request(branch_name=branch_name, pr_number=pr_number)
            return pr.model_copy(update={"head_sha": "0" * 40}) if pr is not None else None

        def post_comment(self, *, pr_number: int, body: str) -> None:
            lag_comments.append(body)
            super().post_comment(pr_number=pr_number, body=body)

    rec_lag = _RecordingReviewRunner()
    cfg_lag = ProjectConfig(
        host=HostKind.LOCAL,
        default_verify_cmd="true",
        protected_branches=["main"],
        review_policy=ReviewPolicyConfig(
            skeptic_verifier_mode="off",
            council=CouncilPolicyConfig(mode="blocking", seats=2),
        ),
    )
    st_lag = RuntimeStore(repo / ".forgecruise" / "state" / "lag_comment.db")
    host_lag = _LaggingPrHost(repo, st_lag)
    ss_lag = FilesystemSpecStore(repo / "specs", repo_root=repo)
    sb_lag = GitWorktreeSandbox(
        repo,
        protected_paths=cfg_lag.protected_paths,
        worktrees_root=repo / ".forgecruise" / "state" / "wt_lag",
        state_dir=repo / ".forgecruise" / "state",
    )
    eng_lag = WorkflowEngine(
        repo_root=repo,
        config=cfg_lag,
        spec_store=ss_lag,
        store=st_lag,
        sandbox=sb_lag,
        runner=rec_lag,
        review_runner=rec_lag,
        host=host_lag,
    )
    spec_lag = _ready_spec(ss_lag, spec_id="FEAT-513", slug="lag-head", target_branch="main")
    run_lag = eng_lag.execute_spec(spec_lag)
    assert run_lag.phase == RunPhase.NEEDS_HUMAN
    assert lag_comments == []


def test_unified_council_convergence_guards_and_ping_pong_oscillation(tmp_path: Path) -> None:
    """Verify identical-set, stagnation, ping-pong [A,B]->[C]->[A], and max_autofix_rounds."""
    from forgecruise.models import FindingDelta

    def _mk_finding(run_id: str, rnd: int, tag: str) -> ReviewFinding:
        return ReviewFinding(
            id=f"{tag}-{rnd}",
            run_id=run_id,
            round_num=rnd,
            severity=FindingSeverity.MAJOR,
            category="correctness",
            file_path="app/core.py",
            line=1,
            title=f"Defect {tag}",
            detail=f"Detail for {tag}.",
            evidence_trace="app/core.py:1",
        )

    def _run_script(
        script: dict[int, list[str]],
        *,
        spec_id: str,
        max_autofix_rounds: int = 3,
        max_stagnant_rounds: int = 1,
    ) -> tuple[RunRecord, _RecordingReviewRunner, RuntimeStore]:
        repo = _init_repo(tmp_path / spec_id)

        def _findings_fn(req: ReviewRequest) -> list[ReviewFinding]:
            if "correctness" not in req.run_id:
                return []
            tags = script.get(req.round_num, [])
            return [_mk_finding(req.run_id, req.round_num, t) for t in tags]

        rec = _RecordingReviewRunner(findings_fn=_findings_fn)
        cfg = ProjectConfig(
            host=HostKind.LOCAL,
            default_verify_cmd="true",
            protected_branches=["main"],
            max_autofix_rounds=max_autofix_rounds,
            review_policy=ReviewPolicyConfig(
                scope_policy=ReviewScopePolicy.FULL,
                skeptic_verifier_mode="off",
                enforce_monotonic_convergence=True,
                max_stagnant_rounds=max_stagnant_rounds,
                council=CouncilPolicyConfig(mode="blocking", seats=2),
            ),
        )
        engine, spec_store, store, _sb, _h = _make_engine(
            repo, config=cfg, runner=rec, review_runner=rec
        )
        spec = _ready_spec(spec_store, spec_id=spec_id, slug=spec_id.lower(), target_branch="main")
        return engine.execute_spec(spec), rec, store

    # 1. Identical-set [A] -> [A] trips immediately
    r_ident, rec_ident, _ = _run_script({0: ["A"], 1: ["A"]}, spec_id="FEAT-520")
    assert r_ident.needs_human_gate == NeedsHumanGate.CIRCUIT_BREAKER_TRIPPED
    assert "identical blocking finding set" in (r_ident.status_reason or "")
    assert len(rec_ident.review_calls) == 4  # 2 rounds x 2 seats

    # 2. Non-decreasing [A] -> [B] -> [] continues within max_autofix_rounds (no false pause!)
    r_stag1, rec_stag1, _ = _run_script(
        {0: ["A"], 1: ["B"], 2: []}, spec_id="FEAT-521", max_stagnant_rounds=1
    )
    assert r_stag1.needs_human_gate == NeedsHumanGate.AWAITING_PR_APPROVAL
    assert len(rec_stag1.review_calls) == 6

    # 3. Non-decreasing [A] -> [B] -> [] advances and passes cleanly within budget
    r_stag2, rec_stag2, _ = _run_script(
        {0: ["A"], 1: ["B"], 2: []}, spec_id="FEAT-522", max_stagnant_rounds=2
    )
    assert r_stag2.needs_human_gate == NeedsHumanGate.AWAITING_PR_APPROVAL
    assert len(rec_stag2.review_calls) == 6

    # 4. Distinct ping-pong oscillation [A, B] -> [C] -> [A] (2 -> 1 -> 1; A recurs!)
    r_pp, rec_pp, st_pp = _run_script(
        {0: ["A", "B"], 1: ["C"], 2: ["A"]},
        spec_id="FEAT-523",
        max_autofix_rounds=3,
        max_stagnant_rounds=2,
    )
    assert r_pp.needs_human_gate == NeedsHumanGate.CIRCUIT_BREAKER_TRIPPED
    assert "ping-pong oscillation" in (r_pp.status_reason or "")
    assert len(rec_pp.review_calls) == 6  # Rounds 0, 1, 2
    r2_findings = [f for f in st_pp.list_findings(r_pp.id) if f.round_num == 2]
    assert len(r2_findings) == 1
    assert r2_findings[0].delta == FindingDelta.RECURRED

    # 5. max_autofix_rounds exhaustion stays on Council with 0 ordinary review fallbacks
    r_exh, rec_exh, _ = _run_script(
        {0: ["A", "B"], 1: ["C"]},
        spec_id="FEAT-524",
        max_autofix_rounds=1,
        max_stagnant_rounds=1,
    )
    assert r_exh.needs_human_gate == NeedsHumanGate.CIRCUIT_BREAKER_TRIPPED
    assert len(rec_exh.review_calls) == 4
    assert all(c.review_mode == ReviewMode.DISCOVERY for c in rec_exh.review_calls)


def test_unified_council_round1_safety_failover_integrity_skeptic_and_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round 1 preserves redaction, integrity, Skeptic + evidence, and fresh failover registry."""
    from forgecruise.runners._protocol import ModelUnavailableError

    # 1. Round 1 partial-seat failure -> redacted INCOMPLETE + CIRCUIT_BREAKER_TRIPPED
    repo1 = _init_repo(tmp_path / "r1_fail")
    secret_tok = "ghp_" + ("q" * 24)

    def _r1_seat_crash(req: ReviewRequest, _stop: Any) -> ReviewResult:
        if req.round_num == 0 and "correctness" in req.run_id:
            return ReviewResult(
                summary="r0 blocker",
                findings=[
                    ReviewFinding(
                        id="f-r0",
                        run_id=req.run_id,
                        round_num=0,
                        severity=FindingSeverity.MAJOR,
                        category="correctness",
                        file_path="app/change_r0.py",
                        line=1,
                        title="Round 0 blocker",
                        detail="Fix me.",
                        evidence_trace="app/change_r0.py:1",
                    )
                ],
                duration_ms=10,
            )
        if req.round_num == 1 and "security_invariants" in req.run_id:
            raise RuntimeError(f"round 1 crash token={secret_tok}")
        return ReviewResult(summary="ok", findings=[], duration_ms=10)

    rec1 = _RecordingReviewRunner(on_review=_r1_seat_crash)
    cfg1 = ProjectConfig(
        host=HostKind.LOCAL,
        default_verify_cmd="true",
        protected_branches=["main"],
        review_policy=ReviewPolicyConfig(
            scope_policy=ReviewScopePolicy.FULL,
            skeptic_verifier_mode="off",
            council=CouncilPolicyConfig(mode="blocking", seats=2),
        ),
    )
    eng1, ss1, st1, _sb1, _h1 = _make_engine(repo1, config=cfg1, runner=rec1, review_runner=rec1)
    run1 = eng1.execute_spec(_ready_spec(ss1, spec_id="FEAT-530", target_branch="main"))
    assert run1.needs_human_gate == NeedsHumanGate.CIRCUIT_BREAKER_TRIPPED
    assert secret_tok not in (run1.status_reason or "")
    evs1 = [ev for ev in _run_events(st1, run1.id) if ev.event_type == "review.council_completed"]
    assert [ev.payload["round"] for ev in evs1] == [0, 1]
    assert evs1[1].payload["verdict"] == CouncilVerdict.INCOMPLETE.value
    assert secret_tok not in json.dumps(evs1[1].payload)

    # 2. Round 1 worktree mutation -> ReadOnlyReviewViolationError (fail-closed pause)
    repo2 = _init_repo(tmp_path / "r1_mutate")

    def _r1_mutate(req: ReviewRequest, _stop: Any) -> ReviewResult:
        if req.round_num == 0 and "correctness" in req.run_id:
            return ReviewResult(
                summary="r0 blocker",
                findings=[
                    ReviewFinding(
                        id="f-m0",
                        run_id=req.run_id,
                        round_num=0,
                        severity=FindingSeverity.MAJOR,
                        category="correctness",
                        file_path="app/change_r0.py",
                        line=1,
                        title="Round 0 blocker",
                        detail="Fix me.",
                        evidence_trace="app/change_r0.py:1",
                    )
                ],
                duration_ms=10,
            )
        if req.round_num == 1 and "security_invariants" in req.run_id:
            (req.worktree_path / "dirty_r1.tmp").write_text("bad\n", encoding="utf-8")
        return ReviewResult(summary="ok", findings=[], duration_ms=10)

    rec2 = _RecordingReviewRunner(on_review=_r1_mutate)
    eng2, ss2, _st2, _sb2, _h2 = _make_engine(repo2, config=cfg1, runner=rec2, review_runner=rec2)
    run2 = eng2.execute_spec(_ready_spec(ss2, spec_id="FEAT-531", target_branch="main"))
    assert run2.needs_human_gate == NeedsHumanGate.CIRCUIT_BREAKER_TRIPPED
    assert "mutated read-only worktree" in (run2.status_reason or "")

    # 3. Round 1 Skeptic Verifier + enforce_evidence_requirement
    repo3 = _init_repo(tmp_path / "r1_skeptic")

    def _r0_and_r1_findings(req: ReviewRequest) -> list[ReviewFinding]:
        if "correctness" not in req.run_id:
            return []
        if req.round_num == 0:
            return [
                ReviewFinding(
                    id="sk-r0",
                    run_id=req.run_id,
                    round_num=0,
                    severity=FindingSeverity.MAJOR,
                    category="correctness",
                    file_path="app/change_r0.py",
                    line=1,
                    title="Real Round 0 defect",
                    detail="Must fix.",
                    evidence_trace="app/change_r0.py:1",
                )
            ]
        return [
            ReviewFinding(
                id="sk-r1-no-ev",
                run_id=req.run_id,
                round_num=1,
                severity=FindingSeverity.MAJOR,
                category="correctness",
                file_path="app/change_r1.py",
                line=None,
                title="Speculative Round 1 finding",
                detail="No trace.",
                evidence_trace="",
            ),
            ReviewFinding(
                id="sk-r1-fp",
                run_id=req.run_id,
                round_num=1,
                severity=FindingSeverity.MAJOR,
                category="correctness",
                file_path="app/change_r1.py",
                line=1,
                title="False positive Round 1",
                detail="Verify me.",
                evidence_trace="app/change_r1.py:1",
            ),
        ]

    class _RoundAwareSkeptic:
        def run_coding(self, *args: Any, **kwargs: Any) -> CodingResult:
            raise AssertionError("not used")

        def run_review(self, request: ReviewRequest, **_kw: Any) -> ReviewResult:
            assert request.review_mode == ReviewMode.SKEPTIC_VERIFY
            verdicts = [
                FindingVerificationVerdict(
                    finding_id=f.id,
                    confirmed=(request.round_num == 0),
                    rationale="Confirmed r0" if request.round_num == 0 else "Refuted r1",
                )
                for f in request.prior_findings
            ]
            return ReviewResult(summary="verified", findings=[], verdicts=verdicts, duration_ms=5)

    rec3 = _RecordingReviewRunner(findings_fn=_r0_and_r1_findings)
    cfg3 = ProjectConfig(
        host=HostKind.LOCAL,
        default_verify_cmd="true",
        protected_branches=["main"],
        review_policy=ReviewPolicyConfig(
            scope_policy=ReviewScopePolicy.FULL,
            require_evidence_trace=True,
            skeptic_verifier_mode="blocking_only",
            council=CouncilPolicyConfig(mode="blocking", seats=2),
        ),
    )
    eng3, ss3, st3, _sb3, _h3 = _make_engine(
        repo3,
        config=cfg3,
        runner=rec3,
        review_runner=rec3,
        skeptic_verifier_runner=_RoundAwareSkeptic(),
    )
    run3 = eng3.execute_spec(_ready_spec(ss3, spec_id="FEAT-532", target_branch="main"))
    assert run3.needs_human_gate == NeedsHumanGate.AWAITING_PR_APPROVAL
    r1_findings = [f for f in st3.list_findings(run3.id) if f.round_num == 1]
    assert any(f.disposition == FindingDisposition.REFUTED_BY_VERIFIER for f in r1_findings)
    assert any(
        f.title == "Speculative Round 1 finding" and not f.severity.blocks_merge
        for f in r1_findings
    )

    # 4. Fresh per-round unavailability registry (FIX-011): Codex fails over r0, recovers r1
    repo4 = _init_repo(tmp_path / "r1_fresh_registry")
    monkeypatch.setattr("forgecruise.council.DEFAULT_MODEL_RETRY_DELAYS", (0.0,))
    monkeypatch.setattr("forgecruise.council._check_real_runner_binary", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        "forgecruise.council._preflight_peer_target_ready", lambda *_a, **_kw: (True, "", "")
    )

    codex_rounds_seen: list[int] = []

    def _codex_fail_r0_only(
        argv: list[str], *, input: str = "", **_kw: Any
    ) -> subprocess.CompletedProcess[str]:
        if "change_r1.py" not in input:
            codex_rounds_seen.append(0)
            raise ModelUnavailableError("model not found on round 0")
        codex_rounds_seen.append(1)
        return _fake_codex_proc(argv)

    def _agy_r0_blocker_then_clean(
        argv: list[str], *, input: str = "", **_kw: Any
    ) -> subprocess.CompletedProcess[str]:
        prompt = json.loads(input)["message"]["content"]
        findings = []
        if "change_r1.py" not in prompt and "correctness" in prompt.lower():
            findings = [
                {
                    "severity": "major",
                    "category": "correctness",
                    "file_path": "app/change_r0.py",
                    "line": 1,
                    "title": "Round 0 bug",
                    "detail": "Fix round 0.",
                    "evidence_trace": "app/change_r0.py:1",
                }
            ]
        envelope = {
            "status": "SUCCESS",
            "response": json.dumps({"summary": "agy done", "findings": findings}),
            "structured_output": {"summary": "agy done", "findings": findings},
        }
        return subprocess.CompletedProcess(
            argv, 0, stdout=json.dumps({"event": "result", "result": envelope}) + "\n", stderr=""
        )

    agy_m = AntigravityRunner(
        agy_bin="/usr/bin/agy", model="Gemini Neon", runner_fn=_agy_r0_blocker_then_clean
    )
    codex_m = CodexRunner(
        codex_bin="/usr/bin/codex", model="gpt-6.3-astra", runner_fn=_codex_fail_r0_only
    )
    cfg4 = ProjectConfig(
        host=HostKind.LOCAL,
        default_verify_cmd="true",
        protected_branches=["main"],
        review_policy=ReviewPolicyConfig(
            scope_policy=ReviewScopePolicy.FULL,
            skeptic_verifier_mode="off",
            council=CouncilPolicyConfig(
                mode="blocking",
                seats=2,
                unavailable_seat_policy="peer_runner",
                members=[
                    CouncilMemberConfig(runner=RunnerKind.ANTIGRAVITY, model="Gemini Neon"),
                    CouncilMemberConfig(runner=RunnerKind.CODEX, model="gpt-6.3-astra"),
                ],
            ),
        ),
    )
    coding4 = _RecordingReviewRunner()
    eng4, ss4, st4, _sb4, _h4 = _make_engine(
        repo4,
        config=cfg4,
        runner=coding4,
        review_runner=codex_m,
        council_member_runners=[agy_m, codex_m],
    )
    run4 = eng4.execute_spec(_ready_spec(ss4, spec_id="FEAT-533", target_branch="main"))
    assert run4.needs_human_gate == NeedsHumanGate.AWAITING_PR_APPROVAL
    evs4 = [ev for ev in _run_events(st4, run4.id) if ev.event_type == "review.council_completed"]
    assert [ev.payload["round"] for ev in evs4] == [0, 1]
    assert evs4[0].payload["reassigned_seats"] == 1
    assert evs4[1].payload["reassigned_seats"] == 0
    assert 1 in codex_rounds_seen


def test_blocking_council_conflict_reentry_routes_directly_through_review_ops(
    tmp_path: Path,
) -> None:
    """Post-conflict re-entry runs unified Blocking Council directly via `_review_ops`."""
    from forgecruise.engine._coding import SpecImmutabilityGuard
    from forgecruise.models import FindingDelta

    repo = _init_repo(tmp_path)
    posted_comments: list[str] = []

    class _ReentryHost(LocalGitAdapter):
        def post_comment(self, *, pr_number: int, body: str) -> None:
            posted_comments.append(body)
            super().post_comment(pr_number=pr_number, body=body)

    cfg = ProjectConfig(
        host=HostKind.LOCAL,
        default_verify_cmd="true",
        protected_branches=["main"],
        review_policy=ReviewPolicyConfig(
            scope_policy=ReviewScopePolicy.FULL,
            skeptic_verifier_mode="off",
            council=CouncilPolicyConfig(mode="blocking", seats=2),
        ),
    )
    rec = _RecordingReviewRunner()
    st = RuntimeStore(repo / ".forgecruise" / "state" / "reentry.db")
    host = _ReentryHost(repo, st)
    ss = FilesystemSpecStore(repo / "specs", repo_root=repo)
    sb = GitWorktreeSandbox(
        repo,
        protected_paths=cfg.protected_paths,
        worktrees_root=repo / ".forgecruise" / "state" / "wt_reentry",
        state_dir=repo / ".forgecruise" / "state",
    )
    engine = WorkflowEngine(
        repo_root=repo,
        config=cfg,
        spec_store=ss,
        store=st,
        sandbox=sb,
        runner=rec,
        review_runner=rec,
        host=host,
    )
    spec = _ready_spec(ss, spec_id="FEAT-540", slug="reentry-matrix", target_branch="main")
    wt, base_sha = sb.prepare_worktree(spec.id, "fc/FEAT-540-reentry", "main")
    (wt / "app" / "m.py").write_text("M = 1\n", encoding="utf-8")
    old_head = sb.commit_all(wt, "feat: initial")
    (wt / "app" / "m.py").write_text("M = 2\n", encoding="utf-8")
    new_head = sb.commit_all(wt, "merge: resolved conflict")
    pr = host.ensure_pull_request(
        spec=spec,
        branch_name="fc/FEAT-540-reentry",
        target_branch="main",
        head_sha=new_head,
        body="pr",
    )

    # 1. Clean conflict re-entry marks prior findings FIXED, replaces stale round-1 notes,
    #    and runs exactly 1 Blocking Council full pass (2 DISCOVERY seats).
    run1 = st.create_run(
        RunRecord(
            id="run-reentry-clean",
            spec_id=spec.id,
            phase=RunPhase.IN_REVIEW,
            stage=RunStage.CONVERGE,
            branch_name="fc/FEAT-540-reentry",
            target_branch="main",
            base_sha=base_sha,
            head_sha=new_head,
        )
    )
    prior_ledger = [
        ReviewFinding(
            id="run-reentry-clean-converge-r0-f1",
            run_id=run1.id,
            round_num=0,
            severity=FindingSeverity.MAJOR,
            category="correctness",
            file_path="app/m.py",
            line=1,
            title="Prior round blocker",
            detail="Must be marked FIXED when clean re-entry persists.",
            evidence_trace="app/m.py:1",
        )
    ]
    persist_annotated_findings(engine.runtime, run1.id, 0, prior_ledger, stage="converge")
    persist_annotated_findings(
        engine.runtime,
        run1.id,
        1,
        [
            ReviewFinding(
                id=f"{run1.id}-converge-r1-f1",
                run_id=run1.id,
                round_num=1,
                severity=FindingSeverity.MINOR,
                category="style",
                file_path="app/m.py",
                line=1,
                title="Stale round 1 note",
                detail="Should be removed on clean replacement.",
            )
        ],
        stage="converge",
    )
    conv_cfg = ConvergenceConfig(
        stage="converge",
        handoff_stage=HandoffStage.CONVERGE,
        max_autofix_rounds=2,
        verify_cmd="true",
        coding_runner=rec,
        review_runner=rec,
        sync_pr=True,
        sync_pr_after_local_checks=False,
        commit_round0=False,
        post_review_comments=True,
    )
    out1 = engine.convergence.run(
        spec=spec,
        run=run1,
        worktree_path=wt,
        base_sha=base_sha,
        cfg=conv_cfg,
        active_lessons=[],
        immutability_guard=SpecImmutabilityGuard(ss, spec),
        initial_pr=pr,
        initial_round=1,
        initial_prev_head_sha=old_head,
        initial_frozen_ledger=prior_ledger,
        conflict_reentry_full_and_delta=True,
    )
    assert out1.passed is True
    assert len(rec.review_calls) == 2
    assert all(c.review_mode == ReviewMode.DISCOVERY for c in rec.review_calls)
    assert all(c.prev_head_sha is None for c in rec.review_calls)
    assert len(posted_comments) == 1
    r0_persisted = st.list_findings(run1.id, round_num=0)
    assert len(r0_persisted) == 1 and r0_persisted[0].delta == FindingDelta.FIXED
    assert st.list_findings(run1.id, round_num=1) == []

    # 2. Failed conflict re-entry suppresses unpushed PR comments and converges via AutoFix -> r1
    def _fail_r0_pass_r1(req: ReviewRequest) -> list[ReviewFinding]:
        if req.round_num == 0 and "correctness" in req.run_id:
            return [
                ReviewFinding(
                    id="re-fail",
                    run_id=req.run_id,
                    round_num=0,
                    severity=FindingSeverity.MAJOR,
                    category="correctness",
                    file_path="app/m.py",
                    line=1,
                    title="Conflict resolution bug",
                    detail="Broken merge resolution.",
                    evidence_trace="app/m.py:1",
                )
            ]
        return []

    posted_comments.clear()
    rec_loop = _RecordingReviewRunner(findings_fn=_fail_r0_pass_r1)
    run_loop = st.create_run(
        RunRecord(
            id="run-reentry-loop",
            spec_id=spec.id,
            phase=RunPhase.IN_REVIEW,
            stage=RunStage.CONVERGE,
            branch_name="fc/FEAT-540-reentry",
            target_branch="main",
            base_sha=base_sha,
            head_sha=new_head,
        )
    )
    loop_cfg = ConvergenceConfig(
        stage="converge",
        handoff_stage=HandoffStage.CONVERGE,
        max_autofix_rounds=2,
        verify_cmd="true",
        coding_runner=rec_loop,
        review_runner=rec_loop,
        sync_pr=True,
        sync_pr_after_local_checks=True,
        commit_round0=False,
        post_review_comments=True,
    )
    loop_out = engine.convergence.run(
        spec=spec,
        run=run_loop,
        worktree_path=wt,
        base_sha=base_sha,
        cfg=loop_cfg,
        active_lessons=[],
        immutability_guard=SpecImmutabilityGuard(ss, spec),
        initial_pr=pr.model_copy(update={"head_sha": old_head}),
        initial_prev_head_sha=old_head,
        conflict_reentry_full_and_delta=True,
    )
    assert loop_out.passed
    assert posted_comments == []  # Lagging/unpushed PR suppressed comments during local checks
    # Round 0 conflict re-entry (2 seats) -> AutoFix -> Round 1 Council (2 seats) = 4 DISCOVERY
    assert len(rec_loop.review_calls) == 4
    assert all(c.review_mode == ReviewMode.DISCOVERY for c in rec_loop.review_calls)


def test_authenticated_resume_validation_audit_states_and_newest_source_run(
    tmp_path: Path,
) -> None:
    """Direct converge_spec resume requires unified verification and clean newest audit state."""
    from forgecruise.models import FinalAuditStatus

    repo = _init_repo(tmp_path)
    rec = _RecordingReviewRunner()
    cfg = ProjectConfig(
        host=HostKind.LOCAL,
        default_verify_cmd="true",
        protected_branches=["main"],
        review_policy=ReviewPolicyConfig(
            skeptic_verifier_mode="off",
            council=CouncilPolicyConfig(mode="blocking", seats=2),
        ),
    )
    engine, spec_store, store, sandbox, host = _make_engine(
        repo, config=cfg, runner=rec, review_runner=rec
    )
    spec = _ready_spec(spec_store, spec_id="FEAT-550", slug="auth-resume", target_branch="main")
    branch = f"fc/{spec.id}-{spec.slug}"
    wt, base_sha = sandbox.prepare_worktree(spec.id, branch, "main")
    (wt / "app" / "res.py").write_text("RES = 1\n", encoding="utf-8")
    head_sha = sandbox.commit_all(wt, "feat: resume target")
    pr = host.ensure_pull_request(
        spec=spec, branch_name=branch, target_branch="main", head_sha=head_sha, body="pr"
    )

    # 1. Unverified SHA (no prior run) -> refuses skip and runs fresh Blocking Council!
    rec.review_calls.clear()
    r_unver = engine.converge_spec(spec, pr=pr, resume_verified_head_sha=head_sha)
    assert r_unver.needs_human_gate == NeedsHumanGate.AWAITING_PR_APPROVAL
    assert len(rec.review_calls) == 2
    assert all(c.review_mode == ReviewMode.DISCOVERY for c in rec.review_calls)

    # 2. Pre-upgrade / non-matching fingerprint on newest source run -> refuses skip!
    stale_fp_run = store.create_run(
        RunRecord(
            id=store.next_run_id(),
            spec_id=spec.id,
            phase=RunPhase.NEEDS_HUMAN,
            stage=RunStage.CONVERGE,
            branch_name=branch,
            target_branch="main",
            pr_number=pr.number,
            pr_url=pr.url,
            base_sha=base_sha,
            head_sha=head_sha,
        )
    )
    store.record_verification(stale_fp_run.id, "legacy-pre-upgrade-fingerprint")
    rec.review_calls.clear()
    r_pre = engine.converge_spec(spec, pr=pr, resume_verified_head_sha=head_sha)
    assert r_pre.needs_human_gate == NeedsHumanGate.AWAITING_PR_APPROVAL
    assert len(rec.review_calls) == 2

    # 3. Valid unified source run exists, THEN newer run has RUNNING / INCOMPLETE / PENDING
    #    audit state -> MUST refuse skip and NEVER fall back to older green r_pre!
    plan = engine.runtime.resolve_council_plan(spec, stage="converge", review_runner=rec)
    expected_fp = engine.runtime.verification_fingerprint(
        spec, head_sha, stage="converge", council_plan=plan
    )
    for bad_status in (
        FinalAuditStatus.RUNNING,
        FinalAuditStatus.INCOMPLETE,
        FinalAuditStatus.PENDING,
    ):
        # Seed an older green run right before the bad run to prove no fallback to older green!
        older_green = store.create_run(
            RunRecord(
                id=store.next_run_id(),
                spec_id=spec.id,
                phase=RunPhase.NEEDS_HUMAN,
                stage=RunStage.CONVERGE,
                branch_name=branch,
                target_branch="main",
                pr_number=pr.number,
                pr_url=pr.url,
                base_sha=base_sha,
                head_sha=head_sha,
            )
        )
        store.record_verification(older_green.id, expected_fp)

        newer_bad = store.create_run(
            RunRecord(
                id=store.next_run_id(),
                spec_id=spec.id,
                phase=RunPhase.NEEDS_HUMAN,
                stage=RunStage.CONVERGE,
                branch_name=branch,
                target_branch="main",
                pr_number=pr.number,
                pr_url=pr.url,
                base_sha=base_sha,
                head_sha=head_sha,
            )
        )
        store.record_verification(newer_bad.id, expected_fp)
        with store._write_tx():
            store._conn.execute(
                "INSERT OR REPLACE INTO run_review_audit_state "
                "(run_id, final_audit_status, final_audit_head_sha, final_audit_base_sha, "
                "final_audit_policy_digest, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    newer_bad.id,
                    bad_status.value,
                    head_sha,
                    base_sha,
                    "p0",
                    "2026-12-25T00:00:00Z",
                ),
            )

        rec.review_calls.clear()
        r_bad = engine.converge_spec(spec, pr=pr, resume_verified_head_sha=head_sha)
        assert r_bad.needs_human_gate == NeedsHumanGate.AWAITING_PR_APPROVAL
        assert len(rec.review_calls) == 2

    # 4. Stale COMPLETED WITHOUT unified evidence -> refuses skip
    stale_no_ev = store.create_run(
        RunRecord(
            id=store.next_run_id(),
            spec_id=spec.id,
            phase=RunPhase.NEEDS_HUMAN,
            stage=RunStage.CONVERGE,
            branch_name=branch,
            target_branch="main",
            pr_number=pr.number,
            pr_url=pr.url,
            base_sha=base_sha,
            head_sha=head_sha,
        )
    )
    with store._write_tx():
        store._conn.execute(
            "INSERT OR REPLACE INTO run_review_audit_state "
            "(run_id, final_audit_status, final_audit_head_sha, final_audit_base_sha, "
            "final_audit_policy_digest, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
            (
                stale_no_ev.id,
                FinalAuditStatus.COMPLETED.value,
                "0" * 40,
                "1" * 40,
                "old",
                "2026-12-25T00:00:00Z",
            ),
        )
    rec.review_calls.clear()
    r_stale_no = engine.converge_spec(spec, pr=pr, resume_verified_head_sha=head_sha)
    assert len(rec.review_calls) == 2
    assert r_stale_no.needs_human_gate == NeedsHumanGate.AWAITING_PR_APPROVAL

    # 5. Stale COMPLETED WITH valid unified evidence on newest source run -> skips cleanly!
    stale_with_ev = store.create_run(
        RunRecord(
            id=store.next_run_id(),
            spec_id=spec.id,
            phase=RunPhase.NEEDS_HUMAN,
            stage=RunStage.CONVERGE,
            branch_name=branch,
            target_branch="main",
            pr_number=pr.number,
            pr_url=pr.url,
            base_sha=base_sha,
            head_sha=head_sha,
        )
    )
    with store._write_tx():
        store._conn.execute(
            "INSERT OR REPLACE INTO run_review_audit_state "
            "(run_id, final_audit_status, final_audit_head_sha, final_audit_base_sha, "
            "final_audit_policy_digest, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
            (
                stale_with_ev.id,
                FinalAuditStatus.COMPLETED.value,
                "0" * 40,
                "1" * 40,
                "old",
                "2026-12-25T00:00:00Z",
            ),
        )
    store.record_verification(stale_with_ev.id, expected_fp)
    rec.review_calls.clear()
    r_stale_yes = engine.converge_spec(spec, pr=pr, resume_verified_head_sha=head_sha)
    assert r_stale_yes.needs_human_gate == NeedsHumanGate.AWAITING_PR_APPROVAL
    assert len(rec.review_calls) == 0

    # 6. Non-Blocking resume behavior preserved (council.mode="off")
    rec_off = _RecordingReviewRunner()
    cfg_off = cfg.model_copy(
        update={
            "review_policy": ReviewPolicyConfig(
                skeptic_verifier_mode="off",
                council=CouncilPolicyConfig(mode="off"),
            )
        }
    )
    eng_off, ss_off, st_off, sb_off, h_off = _make_engine(
        repo, config=cfg_off, runner=rec_off, review_runner=rec_off
    )
    spec_off = _ready_spec(ss_off, spec_id="FEAT-551", slug="off-resume", target_branch="main")
    b_off = f"fc/{spec_off.id}-{spec_off.slug}"
    wt_off, _base_off = sb_off.prepare_worktree(spec_off.id, b_off, "main")
    (wt_off / "app" / "off.py").write_text("OFF = 1\n", encoding="utf-8")
    sha_off = sb_off.commit_all(wt_off, "feat: off resume")
    pr_off = h_off.ensure_pull_request(
        spec=spec_off, branch_name=b_off, target_branch="main", head_sha=sha_off, body="pr"
    )
    # No prior bad audit -> non-Blocking direct resume skips cleanly
    r_off_ok = eng_off.converge_spec(spec_off, pr=pr_off, resume_verified_head_sha=sha_off)
    assert r_off_ok.needs_human_gate == NeedsHumanGate.AWAITING_PR_APPROVAL
    assert len(rec_off.review_calls) == 0
    # Prior source run with PENDING audit -> non-Blocking direct resume refuses skip
    with st_off._write_tx():
        st_off._conn.execute(
            "INSERT OR REPLACE INTO run_review_audit_state "
            "(run_id, final_audit_status, updated_at) VALUES (?, ?, ?)",
            (r_off_ok.id, FinalAuditStatus.PENDING.value, "2026-12-25T00:00:00Z"),
        )
    r_off_pend = eng_off.converge_spec(spec_off, pr=pr_off, resume_verified_head_sha=sha_off)
    assert r_off_pend.needs_human_gate == NeedsHumanGate.AWAITING_PR_APPROVAL
    assert len(rec_off.review_calls) == 1


def test_two_pass_dispatch_truncation_no_final_audit_and_stage_isolated_deltas(
    tmp_path: Path,
) -> None:
    """Two-pass dispatch->converge skips converge FINAL_BLOCKER_AUDIT and isolates stage deltas."""
    from forgecruise.models import FindingDelta

    repo = _init_repo(tmp_path)

    class _BigTwoPassRunner(_RecordingReviewRunner):
        def run_coding(
            self,
            request: CodingRequest,
            lessons: list[Lesson],
            *,
            stop_event: threading.Event | None = None,
        ) -> CodingResult:
            _ = stop_event
            self.coding_calls.append((request, list(lessons)))
            big_src = "\n".join(
                f"TP_{request.round_num}_{i:04d} = '{'z' * 65}'" for i in range(300)
            )
            (request.worktree_path / "app" / "twopass.py").write_text(
                big_src + "\n", encoding="utf-8"
            )
            return CodingResult(summary=f"coded r{request.round_num}", duration_ms=10)

        def run_review(
            self,
            request: ReviewRequest,
            *,
            stop_event: threading.Event | None = None,
        ) -> ReviewResult:
            res = super().run_review(request, stop_event=stop_event)
            if request.stage == "dispatch" and request.review_mode == ReviewMode.DISCOVERY:
                return res.model_copy(
                    update={
                        "tier1_coverage_ratio": 0.5,
                        "diff_coverage_ratio": 0.5,
                        "tier1_truncated_bytes": 4096,
                        "truncated_bytes": 4096,
                        "truncated_files": ["app/twopass.py"],
                    }
                )
            return res

    rec = _BigTwoPassRunner()
    cfg = ProjectConfig(
        host=HostKind.LOCAL,
        default_verify_cmd="true",
        dispatch_verify_cmd="true",
        converge_verify_cmd="true && true",
        protected_branches=["main"],
        review_policy=ReviewPolicyConfig(
            skeptic_verifier_mode="off",
            council=CouncilPolicyConfig(mode="blocking", seats=2),
        ),
    )
    engine, spec_store, store, _sandbox, _host = _make_engine(
        repo, config=cfg, runner=rec, review_runner=rec
    )
    spec = _ready_spec(spec_store, spec_id="FEAT-560", slug="two-pass-iso", target_branch="main")
    spec = spec_store.save_spec(spec.model_copy(update={"verify_cmd": None}))
    run = engine.execute_spec(spec)
    assert run.phase == RunPhase.NEEDS_HUMAN
    assert run.needs_human_gate == NeedsHumanGate.AWAITING_PR_APPROVAL
    # Neither dispatch nor converge Blocking Council dispatches retired FINAL_BLOCKER_AUDIT
    assert not any(c.review_mode == ReviewMode.FINAL_BLOCKER_AUDIT for c in rec.review_calls)
    assert store.get_review_audit_state(run.id).had_tier1_truncation is True

    # Stage-isolated delta persistence: dispatch and converge sharing round_num=0 and round_num=1
    run_iso = store.create_run(
        RunRecord(
            id="run-stage-iso",
            spec_id=spec.id,
            phase=RunPhase.IN_REVIEW,
            stage=RunStage.FULL,
            branch_name="fc/FEAT-560-iso",
            target_branch="main",
            head_sha="a" * 40,
        )
    )
    persist_annotated_findings(
        engine.runtime,
        run_iso.id,
        0,
        [
            ReviewFinding(
                id="d-r0",
                run_id=run_iso.id,
                round_num=0,
                severity=FindingSeverity.MAJOR,
                category="correctness",
                file_path="app/twopass.py",
                line=1,
                title="Shared title across stages",
                detail="Dispatch r0.",
            )
        ],
        stage="dispatch",
    )
    persist_annotated_findings(
        engine.runtime,
        run_iso.id,
        1,
        [
            ReviewFinding(
                id="d-r1",
                run_id=run_iso.id,
                round_num=1,
                severity=FindingSeverity.MAJOR,
                category="correctness",
                file_path="app/twopass.py",
                line=1,
                title="Shared title across stages",
                detail="Dispatch r1.",
            )
        ],
        stage="dispatch",
    )
    # Converge starts at round_num=1 with the same title -> MUST be OPEN (not RECURRED),
    # and MUST NOT mutate dispatch's r0/r1 deltas!
    conv_r1 = persist_annotated_findings(
        engine.runtime,
        run_iso.id,
        1,
        [
            ReviewFinding(
                id="c-r1",
                run_id=run_iso.id,
                round_num=1,
                severity=FindingSeverity.MAJOR,
                category="correctness",
                file_path="app/twopass.py",
                line=1,
                title="Shared title across stages",
                detail="Converge r1.",
            )
        ],
        stage="converge",
    )
    assert len(conv_r1) == 1
    assert conv_r1[0].delta == FindingDelta.OPEN

    # Converge round 2 clean marks converge r1 FIXED without touching dispatch rows!
    persist_annotated_findings(engine.runtime, run_iso.id, 2, [], stage="converge")
    stored = {f.id: f for f in store.list_findings(run_iso.id)}
    assert stored["run-stage-iso-dispatch-r0-f1"].delta == FindingDelta.OPEN
    assert stored["run-stage-iso-dispatch-r1-f1"].delta == FindingDelta.RECURRED
    assert stored["run-stage-iso-converge-r1-f1"].delta == FindingDelta.FIXED


def test_plan_digest_unified_council_loop_and_advisory_untouched(tmp_path: Path) -> None:
    """Blocking Council plan_digest includes unified_council_loop; Advisory/inactive unchanged."""
    import hashlib

    member = ResolvedCouncilMember(
        runner_kind="codex", model="astra-6.3", effort=ReasoningEffort.HIGH, source="configured"
    )
    blocking_plan = CouncilExecutionPlan(
        trigger=CouncilTriggerReason.PROTECTED_BRANCH,
        effective_mode="blocking",
        seats=2,
        max_parallel_seats=2,
        members=(member,),
    )
    advisory_plan = CouncilExecutionPlan(
        trigger=CouncilTriggerReason.PROTECTED_BRANCH,
        effective_mode="advisory",
        seats=2,
        max_parallel_seats=2,
        members=(member,),
    )
    inactive_plan = CouncilExecutionPlan(
        trigger=None, effective_mode="off", seats=0, max_parallel_seats=1, members=()
    )

    assert blocking_plan.is_blocking is True
    assert advisory_plan.is_blocking is False
    assert inactive_plan.is_blocking is False

    def _legacy_digest(plan: CouncilExecutionPlan) -> str:
        if not plan.is_active:
            payload: dict[str, Any] = {"active": False}
        else:
            payload = {
                "active": True,
                "trigger": plan.trigger.value if plan.trigger is not None else None,
                "effective_mode": plan.effective_mode,
                "seats": plan.seats,
                "unavailable_seat_policy": plan.unavailable_seat_policy,
                "assignments": [
                    {
                        "seat_index": idx + 1,
                        "seat_id": charter.seat_id,
                        "runner": mem.runner_kind,
                        "model": mem.model,
                        "effort": mem.effort.value if mem.effort is not None else None,
                    }
                    for idx, (charter, mem) in enumerate(plan.seat_assignments())
                ],
            }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

    # Blocking digest differs from legacy pre-upgrade digest (includes unified_council_loop: True)
    assert blocking_plan.plan_digest() != _legacy_digest(blocking_plan)
    # Advisory and inactive digests are 100% unchanged!
    assert advisory_plan.plan_digest() == _legacy_digest(advisory_plan)
    assert inactive_plan.plan_digest() == _legacy_digest(inactive_plan)

    # Pre-upgrade verification fails closed on approval_error(); dispatch/converge parity holds
    repo = _init_repo(tmp_path)
    cfg = ProjectConfig(
        host=HostKind.LOCAL,
        default_verify_cmd="true",
        protected_branches=["main"],
        review_policy=ReviewPolicyConfig(
            council=CouncilPolicyConfig(
                mode="blocking",
                seats=2,
                members=[
                    CouncilMemberConfig(
                        runner=RunnerKind.CODEX, model="astra-6.3", effort=ReasoningEffort.HIGH
                    )
                ],
            )
        ),
    )
    engine, spec_store, store, _sb, _h = _make_engine(repo, config=cfg)
    spec = _ready_spec(spec_store, spec_id="FEAT-570", slug="digest-upgrade", target_branch="main")
    assert engine.runtime.resolve_review_profile(
        stage="dispatch", spec=spec
    ) == engine.runtime.resolve_review_profile(stage="converge", spec=spec)

    run = store.create_run(
        RunRecord(
            id="run-legacy-upgrade",
            spec_id=spec.id,
            phase=RunPhase.NEEDS_HUMAN,
            stage=RunStage.CONVERGE,
            branch_name="fc/FEAT-570-digest-upgrade",
            target_branch="main",
            head_sha="a" * 40,
        )
    )
    # Recording a legacy pre-upgrade fingerprint fails approval_error()
    legacy_fields = [
        engine.runtime.verification_fingerprint(spec, run.head_sha, stage="converge"),
    ]
    store.record_verification(run.id, _legacy_digest(blocking_plan))
    assert engine.runtime.approval_error(spec, run) is not None
    # Recording the current unified fingerprint passes approval_error()
    store.record_verification(run.id, legacy_fields[0])
    assert engine.runtime.approval_error(spec, run) is None


@pytest.mark.parametrize("refusing_kind", ["codex", "antigravity"])
def test_fix_021_policy_refusal_is_terminal_no_peer_replacement_and_preserves_peer_findings(
    tmp_path: Path,
    refusing_kind: str,
) -> None:
    """RunnerPolicyRefusalError takes 1 attempt, zero peer replacement, and preserves peer data."""
    from forgecruise.council import BoundCouncilTarget

    spec = SpecContract(
        id="FIX-021",
        slug="policy-refusal-council",
        title="Policy refusal terminal seat handling",
        kind=SpecKind.FIX,
        status=SpecStatus.READY,
        target_branch="main",
        allowed_paths=["app/"],
    )

    codex_calls: list[str] = []
    agy_calls: list[str] = []
    peer_finding = {
        "severity": "major",
        "category": "security",
        "file_path": "app/core.py",
        "line": 12,
        "title": "Preserved sibling seat finding",
        "detail": "Concrete defect found by healthy peer seat.",
        "evidence_trace": "app/core.py:12 -> unchecked input -> crash",
    }

    def _codex_runner_fn(
        argv: list[str], *, input: str = "", **_kw: Any
    ) -> subprocess.CompletedProcess[str]:
        codex_calls.append(input)
        if refusing_kind == "codex":
            out = (
                "\n".join(
                    json.dumps(ev)
                    for ev in (
                        {"type": "thread.started", "thread_id": "t-ref"},
                        {
                            "type": "turn.failed",
                            "error": {
                                "code": "content_policy_violation",
                                "message": "HTTP 403 Forbidden: blocked by safety policy",
                            },
                        },
                    )
                )
                + "\n"
            )
            return subprocess.CompletedProcess(argv, 1, stdout=out, stderr="")
        verdict = {"summary": "Codex sibling found issue", "findings": [peer_finding]}
        out = (
            "\n".join(
                json.dumps(ev)
                for ev in (
                    {"type": "thread.started", "thread_id": "t-ok"},
                    {"type": "turn.started"},
                    {
                        "type": "item.completed",
                        "item": {"type": "agent_message", "text": json.dumps(verdict)},
                    },
                    {"type": "turn.completed"},
                )
            )
            + "\n"
        )
        return subprocess.CompletedProcess(argv, 0, stdout=out, stderr="")

    def _agy_runner_fn(
        argv: list[str], *, input: str = "", **_kw: Any
    ) -> subprocess.CompletedProcess[str]:
        agy_calls.append(input)
        if refusing_kind == "antigravity":
            out = (
                json.dumps(
                    {
                        "event": "result",
                        "result": {
                            "status": "ERROR",
                            "finished_reason": "SAFETY",
                            "error": {
                                "code": "prohibited_content",
                                "message": "403 Forbidden: refused by safety filter",
                            },
                        },
                    }
                )
                + "\n"
            )
            return subprocess.CompletedProcess(argv, 0, stdout=out, stderr="")
        verdict = {"summary": "Antigravity sibling found issue", "findings": [peer_finding]}
        out = (
            json.dumps(
                {
                    "event": "result",
                    "result": {
                        "status": "SUCCESS",
                        "response": json.dumps(verdict),
                        "structured_output": verdict,
                    },
                }
            )
            + "\n"
        )
        return subprocess.CompletedProcess(argv, 0, stdout=out, stderr="")

    plan = CouncilExecutionPlan(
        trigger=CouncilTriggerReason.PROTECTED_BRANCH,
        effective_mode="blocking",
        seats=2,
        max_parallel_seats=1,
        unavailable_seat_policy="peer_runner",
        members=(
            ResolvedCouncilMember("codex", "gpt-5.4", ReasoningEffort.HIGH, "configured"),
            ResolvedCouncilMember("antigravity", "Gemini Neon", ReasoningEffort.HIGH, "configured"),
        ),
    )

    res = execute_council_seats(
        plan=plan,
        run_id="run-021-council",
        round_num=0,
        worktree_path=tmp_path,
        base_sha="a" * 40,
        head_sha="b" * 40,
        diff_text="+x = 1\n",
        changed_files=["app/core.py"],
        timeout_sec=30,
        build_seat_spec_fn=lambda ch, mem: build_engine_seat_spec(
            spec,
            ch,
            trigger=CouncilTriggerReason.PROTECTED_BRANCH,
            member_model=mem.model,
            member_effort=mem.effort,
        ),
        member_targets=(
            BoundCouncilTarget(
                "configured",
                0,
                plan.members[0],
                CodexRunner(codex_bin="/usr/bin/codex", runner_fn=_codex_runner_fn),
                "/usr/bin/codex",
            ),
            BoundCouncilTarget(
                "configured",
                1,
                plan.members[1],
                AntigravityRunner(agy_bin="/usr/bin/agy", runner_fn=_agy_runner_fn),
                "/usr/bin/agy",
            ),
        ),
        model_retry_delays=(0.0,),
        transient_retry_delays=(0.0, 0.0),
    )

    # Exactly 1 attempt per runner: zero retries on refusal AND zero peer replacement!
    assert len(codex_calls) == 1
    assert len(agy_calls) == 1
    assert res.reassigned_seats == ()
    assert res.complete is False
    assert res.verdict == CouncilVerdict.INCOMPLETE

    refused_seat = next(s for s in res.seat_results if s.runner_name == refusing_kind)
    healthy_seat = next(s for s in res.seat_results if s.runner_name != refusing_kind)

    assert refused_seat.status == "error"
    assert refused_seat.reassigned_from is None
    assert refused_seat.reassign_reason_code is None
    assert refused_seat.review_result is None
    assert refused_seat.error is not None

    assert healthy_seat.status == "ok"
    assert healthy_seat.review_result is not None
    assert len(healthy_seat.review_result.findings) == 1
    assert healthy_seat.review_result.findings[0].title == "Preserved sibling seat finding"
    assert any(f.title == "Preserved sibling seat finding" for f in res.findings)
    assert any(f.title == "Preserved sibling seat finding" for f in res.merged_result.findings)
