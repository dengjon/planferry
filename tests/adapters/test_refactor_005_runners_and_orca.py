"""REFACTOR-005 tests: concurrent runner stop_event isolation and streamlined Orca ADE."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from forgecruise.ade.orca import (
    OrcaAgentRunner,
    OrcaCancellationUnconfirmedError,
    OrcaCLIClient,
    OrcaWorktreeObserver,
    OrcaWorktreeSandbox,
)
from forgecruise.config import (
    OrcaConfig,
    ProjectConfig,
    RunnerKind,
    SandboxKind,
    WorkspaceConfig,
    load_workspace_project_context,
    project_config_path,
    project_dir_path,
    resolve_workspace,
    save_config,
    save_workspace_config,
)
from forgecruise.engine import WorkflowEngine
from forgecruise.factory import build_engine
from forgecruise.harness.lessons import FilesystemLessonStore
from forgecruise.hosts.local import LocalGitAdapter
from forgecruise.models import (
    CodingRequest,
    Lesson,
    NeedsHumanGate,
    ReasoningEffort,
    RunPhase,
    SpecContract,
    SpecKind,
    SpecStatus,
)
from forgecruise.runners.antigravity import AntigravityRunner
from forgecruise.runners.codex import CodexRunner, RunnerExecutionError
from forgecruise.runners.mock import MockRunner
from forgecruise.specs import FilesystemSpecStore
from forgecruise.store import RuntimeStore


def _sample_spec(spec_id: str = "FIX-050") -> SpecContract:
    return SpecContract(
        id=spec_id,
        slug="orca-streamline",
        title="Test Orca ADE hardening",
        kind=SpecKind.FIX,
        status=SpecStatus.READY,
        target_branch="main",
        spec_review=False,
        allowed_paths=["app/"],
        body_markdown="## Goal\nImplement cleanly.\n",
    )


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-c", "core.hooksPath=/dev/null", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _make_fake_cli_script(tmp_path: Path, name: str, *, mode: str) -> Path:
    """Create an executable script supporting `--version`/`--help` and SLOW/FAST prompts."""
    script_path = tmp_path / name
    if mode == "codex":
        body = f"""#!{sys.executable}
import json, sys, time
args = sys.argv[1:]
if args == ["--version"]:
    print("codex-cli 0.178.0")
    sys.exit(0)
if args == ["exec", "--help"]:
    print("--sandbox workspace-write read-only --approve-for-me --ephemeral --ignore-rules")
    sys.exit(0)
assert "--approve-for-me" in args and "--sandbox" not in args and "workspace-write" not in args, (
    args
)
assert "--full-auto" not in args, args
prompt = sys.stdin.read()
if "FIX-901" in prompt:
    time.sleep(20)
print(json.dumps({{"type": "thread.started", "thread_id": "t-fast"}}))
print(json.dumps({{"type": "turn.started"}}))
msg = {{"type": "item.completed", "item": {{"type": "agent_message", "text": "ok-fast"}}}}
print(json.dumps(msg))
print(json.dumps({{"type": "turn.completed"}}))
"""
    else:
        body = f"""#!{sys.executable}
import json, sys, time
args = sys.argv[1:]
if args == ["--version"]:
    print("1.6.4")
    sys.exit(0)
if args == ["--help"]:
    print("--dangerously-skip-permissions --sandbox")
    sys.exit(0)
prompt = sys.stdin.read()
if "FIX-901" in prompt:
    time.sleep(20)
print(json.dumps({{"response": "ok-fast-agy"}}))
"""
    script_path.write_text(body, encoding="utf-8")
    script_path.chmod(0o755)
    return script_path


@pytest.mark.parametrize("kind", ["codex", "antigravity"])
def test_shared_runner_isolates_per_spec_stop_event_concurrently(tmp_path: Path, kind: str) -> None:
    """Cancelling stop_event_a on a SHARED runner must NEVER cancel sibling worker B."""
    cli = _make_fake_cli_script(tmp_path, f"fake_{kind}.py", mode=kind)
    runner: CodexRunner | AntigravityRunner
    if kind == "codex":
        runner = CodexRunner(codex_bin=str(cli), coding_timeout_sec=30)
    else:
        runner = AntigravityRunner(agy_bin=str(cli), coding_timeout_sec=30)

    stop_a = threading.Event()
    stop_b = threading.Event()
    outcomes: dict[str, Any] = {}

    def _run_worker(key: str, spec_id: str, stop_ev: threading.Event) -> None:
        req = CodingRequest(
            run_id=f"run-{key}",
            spec=_sample_spec(spec_id),
            worktree_path=tmp_path,
            base_sha="a" * 40,
            round_num=0,
        )
        try:
            outcomes[key] = runner.run_coding(req, [], stop_event=stop_ev)
        except Exception as exc:  # noqa: BLE001
            outcomes[key] = exc

    t_a = threading.Thread(target=_run_worker, args=("a", "FIX-901", stop_a))
    t_b = threading.Thread(target=_run_worker, args=("b", "FIX-902", stop_b))
    t_a.start()
    time.sleep(0.15)
    t_b.start()
    time.sleep(0.1)
    # Cancel ONLY worker A while worker B runs on the exact same runner instance!
    stop_a.set()

    t_a.join(timeout=10.0)
    t_b.join(timeout=10.0)

    assert isinstance(outcomes["a"], RunnerExecutionError)
    assert not isinstance(outcomes["b"], Exception), outcomes["b"]
    assert "ok-fast" in outcomes["b"].output_log


def test_orca_poll_states_current_turn_extraction_and_zero_double_launch(tmp_path: Path) -> None:
    """Verify starting/queued/working polling, current-turn text only, and no double-launch."""
    calls: list[list[str]] = []
    poll_states = iter(["starting", "queued", "working", "idle"])
    fail_read_after_send = False

    def fake_orca(argv: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(list(argv))
        sub = argv[1:3]
        if sub == ["agent", "launch"]:
            # Launch WITHOUT requestId to exercise _poll_until_idle() state machine
            return subprocess.CompletedProcess(
                argv,
                0,
                stdout=json.dumps({"ok": True, "result": {"orcaSessionId": "orca_session_id:s1"}}),
                stderr="",
            )
        if sub == ["agent", "send"]:
            # Turn accepted with requestId
            return subprocess.CompletedProcess(
                argv,
                0,
                stdout=json.dumps({"ok": True, "result": {"requestId": "req-send-2"}}),
                stderr="",
            )
        if sub == ["agent", "wait"]:
            return subprocess.CompletedProcess(
                argv,
                0,
                stdout=json.dumps({"ok": True, "result": {"status": "done", "outcome": "success"}}),
                stderr="",
            )
        if sub == ["agent", "read"]:
            if fail_read_after_send:
                # Fail read AFTER agent_send accepted turn!
                return subprocess.CompletedProcess(
                    argv,
                    1,
                    stdout=json.dumps({"ok": False, "error": {"code": "io_error", "message": "x"}}),
                    stderr="",
                )
            state = next(poll_states, "idle")
            entries = [
                {"role": "user", "text": "turn 0 prompt"},
                {"role": "assistant", "text": "OLD-TURN-REPLY"},
            ]
            if state == "idle":
                entries.extend(
                    [
                        {"role": "user", "text": "turn 1 prompt"},
                        {"role": "assistant", "text": "NEW-TURN-REPLY"},
                    ]
                )
            return subprocess.CompletedProcess(
                argv,
                0,
                stdout=json.dumps({"ok": True, "result": {"state": state, "entries": entries}}),
                stderr="",
            )
        raise AssertionError(f"Unexpected Orca command: {argv}")

    client = OrcaCLIClient(
        cli_bin="orca-ide",
        runner_fn=fake_orca,
        platform="linux",
        which_fn=lambda name: f"/opt/orca/bin/{name}",
        max_retries=0,
    )
    now = [0.0]
    runner = OrcaAgentRunner(
        orca_config=OrcaConfig(poll_interval_sec=0.5),
        client=client,
        monotonic_fn=lambda: now[0],
        sleep_fn=lambda s: now.__setitem__(0, now[0] + s),
    )

    # 1. Launch without requestId polls through starting -> queued -> working -> idle
    res = runner.run_coding(
        CodingRequest(
            run_id="run-1",
            spec=_sample_spec(),
            worktree_path=tmp_path,
            base_sha="a" * 40,
            round_num=0,
        ),
        [],
    )
    assert res.session_ref == "orca_session_id:s1"
    read_calls = [c for c in calls if c[1:3] == ["agent", "read"]]
    assert len(read_calls) == 4
    assert all("--limit" in c and "100" in c for c in read_calls)

    # 2. Follow-up turn extracts ONLY the new turn's assistant output (excluding OLD-TURN-REPLY)
    calls.clear()
    prior_read_done = False

    def fake_orca_turn2(argv: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        nonlocal prior_read_done
        calls.append(list(argv))
        sub = argv[1:3]
        if sub == ["agent", "read"]:
            if not prior_read_done:
                prior_read_done = True
                return subprocess.CompletedProcess(
                    argv,
                    0,
                    stdout=json.dumps(
                        {
                            "ok": True,
                            "result": {
                                "state": "idle",
                                "entries": [
                                    {"role": "user", "text": "turn 0"},
                                    {"role": "assistant", "text": "OLD-TURN-REPLY"},
                                ],
                            },
                        }
                    ),
                    stderr="",
                )
            return subprocess.CompletedProcess(
                argv,
                0,
                stdout=json.dumps(
                    {
                        "ok": True,
                        "result": {
                            "state": "idle",
                            "entries": [
                                {"role": "user", "text": "turn 0"},
                                {"role": "assistant", "text": "OLD-TURN-REPLY"},
                                {"role": "user", "text": "turn 1"},
                                {"role": "assistant", "text": "CURRENT-TURN-ONLY"},
                            ],
                        },
                    }
                ),
                stderr="",
            )
        return fake_orca(argv)

    client._runner_fn = fake_orca_turn2
    res2 = runner.run_coding(
        CodingRequest(
            run_id="run-1",
            spec=_sample_spec(),
            worktree_path=tmp_path,
            base_sha="a" * 40,
            round_num=1,
            is_autofix=True,
            session_ref="orca_session_id:s1",
        ),
        [],
    )
    assert "CURRENT-TURN-ONLY" in res2.output_log
    assert "OLD-TURN-REPLY" not in res2.output_log

    # 3. `agent_send` succeeds (turn accepted), then `agent_read` fails -> ZERO fallback launch!
    calls.clear()
    fail_read_after_send = True
    client._runner_fn = fake_orca
    with pytest.raises(RunnerExecutionError, match="agent read"):
        runner.run_coding(
            CodingRequest(
                run_id="run-1",
                spec=_sample_spec(),
                worktree_path=tmp_path,
                base_sha="a" * 40,
                round_num=2,
                is_autofix=True,
                session_ref="orca_session_id:s1",
            ),
            [],
        )
    assert [c[1:3] for c in calls if c[1:3] == ["agent", "launch"]] == []
    assert any(c[1:3] == ["agent", "send"] for c in calls)


def test_orca_unconfirmed_cancel_preserves_worktree_and_retry_realigns_branch(
    temp_repo: Path, tmp_path: Path
) -> None:
    """Unconfirmed cancel keeps worktree & pauses NEEDS_HUMAN; retry reuses Orca worktree."""
    orca_wt_root = tmp_path / "orca-wt"
    orca_wt_root.mkdir()
    created_paths: dict[str, Path] = {}
    recorded_cmds: list[list[str]] = []

    def fake_orca(argv: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        recorded_cmds.append(list(argv))
        sub = argv[1:3]
        if sub == ["repo", "list"]:
            return subprocess.CompletedProcess(
                argv,
                0,
                stdout=json.dumps(
                    {
                        "ok": True,
                        "result": {"repos": [{"id": "repo-x", "path": str(temp_repo.resolve())}]},
                    }
                ),
                stderr="",
            )
        if sub == ["worktree", "create"]:
            wt_dir = orca_wt_root / f"wt-{len(created_paths)}"
            _git(temp_repo, "worktree", "add", "--detach", str(wt_dir), "main")
            wt_id = f"repo-x::{wt_dir}"
            created_paths[wt_id] = wt_dir
            return subprocess.CompletedProcess(
                argv,
                0,
                stdout=json.dumps(
                    {"ok": True, "result": {"worktree": {"id": wt_id, "path": str(wt_dir)}}}
                ),
                stderr="",
            )
        if sub == ["worktree", "list"]:
            items = [
                {
                    "id": wt_id,
                    "path": str(wt_dir),
                    "branch": _git(wt_dir, "symbolic-ref", "--short", "-q", "HEAD"),
                }
                for wt_id, wt_dir in created_paths.items()
            ]
            return subprocess.CompletedProcess(
                argv, 0, stdout=json.dumps({"ok": True, "result": {"worktrees": items}}), stderr=""
            )
        if sub == ["worktree", "set"]:
            return subprocess.CompletedProcess(
                argv, 0, stdout='{"ok": true, "result": {}}', stderr=""
            )
        if sub == ["agent", "launch"]:
            return subprocess.CompletedProcess(
                argv,
                0,
                stdout=json.dumps(
                    {
                        "ok": True,
                        "result": {
                            "orcaSessionId": "orca_session_id:stuck",
                            "requestId": "req-stuck",
                        },
                    }
                ),
                stderr="",
            )
        if sub == ["agent", "wait"]:
            return subprocess.CompletedProcess(
                argv,
                2,
                stdout=json.dumps({"ok": False, "result": {"status": "timed_out"}}),
                stderr="",
            )
        if sub == ["agent", "cancel"]:
            # Simulate CLI lacking cancel support / still working -> UNCONFIRMED cancel
            return subprocess.CompletedProcess(
                argv,
                1,
                stdout=json.dumps(
                    {"ok": False, "error": {"code": "unsupported", "message": "no cancel"}}
                ),
                stderr="",
            )
        if sub == ["agent", "read"]:
            return subprocess.CompletedProcess(
                argv,
                0,
                stdout=json.dumps({"ok": True, "result": {"state": "working", "entries": []}}),
                stderr="",
            )
        raise AssertionError(f"Unexpected Orca command: {argv}")

    client = OrcaCLIClient(
        cli_bin="orca-ide",
        runner_fn=fake_orca,
        platform="linux",
        which_fn=lambda name: f"/opt/orca/bin/{name}",
        max_retries=0,
    )
    now = [0.0]

    def _adv_sleep(s: float) -> None:
        now[0] += max(s, 60.0)

    sandbox = OrcaWorktreeSandbox(
        temp_repo,
        protected_paths=["tests/"],
        orca_config=OrcaConfig(keep_worktree_on_needs_human=True),
        client=client,
    )
    observer = OrcaWorktreeObserver(sandbox, client=client)
    runner = OrcaAgentRunner(
        orca_config=OrcaConfig(turn_timeout_sec=30),
        client=client,
        sandbox=sandbox,
        monotonic_fn=lambda: now[0],
        sleep_fn=_adv_sleep,
    )

    # 1. Direct stop_event triggers unconfirmed cancel error with preserve_worktree=True
    stop_ev = threading.Event()
    wt_path, base_sha = sandbox.prepare_worktree("FIX-050", "fc/FIX-050-retry", "main")
    with pytest.raises(OrcaCancellationUnconfirmedError) as exc_info:
        # Advance clock past timeout inside wait to hit cancel path
        now[0] = 0.0
        runner._handle_stop_cancellation("orca_session_id:stuck", request_id="req-stuck")
    assert exc_info.value.preserve_worktree is True
    assert stop_ev.is_set() is False

    # 2. WorkflowEngine pauses to NEEDS_HUMAN and preserves worktree on unconfirmed cancel
    spec_store = FilesystemSpecStore(temp_repo / "specs", repo_root=temp_repo)
    spec_store.ensure_dirs()
    spec = spec_store.create_spec(
        kind=SpecKind.FIX, slug="retry-align", target_branch="main", allowed_paths=["app/"]
    )
    spec_store.mark_ready(spec.id)
    cfg = ProjectConfig(
        project_name="orca-test",
        default_branch="main",
        default_verify_cmd="true",
        orca=OrcaConfig(keep_worktree_on_needs_human=True),
    )

    class _UnconfirmedCancelRunner(MockRunner):
        def run_coding(
            self,
            request: CodingRequest,
            lessons: list[Lesson],
            *,
            stop_event: threading.Event | None = None,
        ) -> Any:
            _ = (request, lessons, stop_event)
            raise OrcaCancellationUnconfirmedError(
                "Orca agent turn cancellation could not be confirmed; preserving worktree."
            )

    with RuntimeStore(tmp_path / "rt.db") as store:
        engine = WorkflowEngine(
            repo_root=temp_repo,
            config=cfg,
            spec_store=spec_store,
            store=store,
            sandbox=sandbox,
            worktree_observer=observer,
            runner=_UnconfirmedCancelRunner(),
            review_runner=MockRunner(),
            host=LocalGitAdapter(temp_repo, store),
        )
        runs = engine.tick(spec_id=spec.id)
        assert len(runs) == 1
        assert runs[0].phase == RunPhase.NEEDS_HUMAN
        assert runs[0].needs_human_gate == NeedsHumanGate.CIRCUIT_BREAKER_TRIPPED
        assert runs[0].worktree_path is not None
        preserved_wt = Path(runs[0].worktree_path)
        assert preserved_wt.is_dir()
        # No `worktree rm` called!
        assert not any(c[1:3] == ["worktree", "rm"] for c in recorded_cmds)

        # 3. Retry over preserved Orca worktree reuses & realigns branch cleanly (Git 2.44+ safe!)
        (preserved_wt / "app" / "dirty_leftover.py").write_text("DIRTY = 1\n", encoding="utf-8")
        reused_wt, reused_base = sandbox.prepare_worktree(spec.id, runs[0].branch_name, "main")
        assert reused_wt == preserved_wt
        assert reused_base == base_sha
        assert _git(reused_wt, "symbolic-ref", "--short", "HEAD") == runs[0].branch_name
        assert not (reused_wt / "app" / "dirty_leftover.py").exists()


def test_factory_pairs_orca_coding_with_headless_reviewer_in_single_and_multi_project(
    temp_repo: Path, tmp_path: Path
) -> None:
    """factory.build_engine pairs coding_runner=orca with headless reviewer + observer."""
    # 1. Single-project mode
    save_config(
        temp_repo,
        ProjectConfig(
            project_name="single-orca",
            default_branch="main",
            sandbox=SandboxKind.ORCA,
            runner=RunnerKind.ORCA,
            coding_model="gpt-5",
            coding_effort=ReasoningEffort.HIGH,
            orca=OrcaConfig(coding_agent="codex"),
        ),
    )
    single_ctx = resolve_workspace(temp_repo, explicit_path=True)
    with RuntimeStore(tmp_path / "single.db") as s_store:
        s_engine = build_engine(
            single_ctx,
            FilesystemSpecStore(single_ctx.specs_root, repo_root=single_ctx.control_root),
            FilesystemLessonStore(single_ctx.lessons_dir),
            s_store,
        )
        assert isinstance(s_engine.sandbox, OrcaWorktreeSandbox)
        assert isinstance(s_engine.worktree_observer, OrcaWorktreeObserver)
        assert isinstance(s_engine.runner, OrcaAgentRunner)
        assert s_engine.runner.model == "gpt-5"
        assert s_engine.runner.effort == ReasoningEffort.HIGH
        assert not isinstance(s_engine.review_runner, OrcaAgentRunner)
        assert isinstance(s_engine.review_runner, CodexRunner)

    # 2. Multi-project workspace mode produces identical wiring
    ws = tmp_path / "ws"
    ws_cfg = WorkspaceConfig(
        sandbox=SandboxKind.ORCA,
        runner=RunnerKind.ORCA,
        coding_model="Gemini Neon (High)",
        coding_effort=ReasoningEffort.MEDIUM,
        orca=OrcaConfig(coding_agent="antigravity"),
    )
    save_workspace_config(ws, ws_cfg)
    pdir = project_dir_path(ws, ws_cfg, "svc")
    pdir.mkdir(parents=True, exist_ok=True)
    project_config_path(pdir).write_text(
        f"project_name: svc\nrepo_path: {temp_repo}\ndefault_branch: main\n",
        encoding="utf-8",
    )
    multi_ctx = load_workspace_project_context(ws, "svc")
    with RuntimeStore(tmp_path / "multi.db") as m_store:
        m_engine = build_engine(
            multi_ctx,
            FilesystemSpecStore(multi_ctx.specs_root, repo_root=multi_ctx.control_root),
            FilesystemLessonStore(multi_ctx.lessons_dir),
            m_store,
        )
        assert isinstance(m_engine.sandbox, OrcaWorktreeSandbox)
        assert isinstance(m_engine.worktree_observer, OrcaWorktreeObserver)
        assert isinstance(m_engine.runner, OrcaAgentRunner)
        assert not isinstance(m_engine.review_runner, OrcaAgentRunner)
        assert isinstance(m_engine.review_runner, AntigravityRunner)


def test_orca_wait_outcomes_receipt_preservation_and_limited_transcript(tmp_path: Path) -> None:
    """Verify wait outcomes, receipt preservation, limited transcripts, and ambiguous send."""
    calls: list[list[str]] = []
    mode = "missing_outcome"
    read_count = 0

    def fake_orca(argv: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        nonlocal read_count
        calls.append(list(argv))
        sub = argv[1:3]
        if sub == ["agent", "read"]:
            read_count += 1
            if mode == "limit_fallback" and "--limit" in argv:
                return subprocess.CompletedProcess(
                    argv,
                    2,
                    stdout=json.dumps(
                        {
                            "ok": False,
                            "error": {
                                "code": "unknown_option",
                                "message": "Unknown option: --limit",
                            },
                        }
                    ),
                    stderr="",
                )
            if mode == "limited_confirmed":
                # Simulate Orca's capped 20-entry sliding window (both before and after turn)
                if read_count == 1:
                    prior_entries = [
                        {
                            "kind": "message",
                            "role": "user" if i % 2 == 0 else "assistant",
                            "text": f"old-{i}",
                        }
                        for i in range(20)
                    ]
                    return subprocess.CompletedProcess(
                        argv,
                        0,
                        stdout=json.dumps(
                            {
                                "ok": True,
                                "result": {
                                    "state": "idle",
                                    "limited": True,
                                    "entries": prior_entries,
                                },
                            }
                        ),
                        stderr="",
                    )
                post_entries = [
                    {
                        "kind": "message",
                        "role": "user" if i % 2 == 0 else "assistant",
                        "text": f"old-{i}",
                    }
                    for i in range(18)
                ] + [
                    {"kind": "message", "role": "user", "text": "current prompt"},
                    {"kind": "message", "role": "assistant", "text": "CONFIRMED-LIMITED-REPLY"},
                ]
                return subprocess.CompletedProcess(
                    argv,
                    0,
                    stdout=json.dumps(
                        {
                            "ok": True,
                            "result": {
                                "state": "idle",
                                "limited": True,
                                "entries": post_entries,
                            },
                        }
                    ),
                    stderr="",
                )
            if mode == "ambiguous_tail_changed":
                # Transcript changed and state is idle, but send was ambiguous -> fail closed!
                entries = [
                    {"kind": "message", "role": "user", "text": "old"},
                    {"kind": "message", "role": "assistant", "text": "OLD"},
                ]
                if read_count > 1:
                    entries.extend(
                        [
                            {"kind": "message", "role": "user", "text": "new"},
                            {"kind": "message", "role": "assistant", "text": "UNCONFIRMED-TAIL"},
                        ]
                    )
                return subprocess.CompletedProcess(
                    argv,
                    0,
                    stdout=json.dumps(
                        {"ok": True, "result": {"state": "idle", "entries": entries}}
                    ),
                    stderr="",
                )
            default_entries = [
                {"kind": "message", "role": "user", "text": "old turn"},
                {"kind": "message", "role": "assistant", "text": "OLD-REPLY"},
            ]
            if read_count > (2 if mode == "limit_fallback" else 1):
                default_entries.extend(
                    [
                        {"kind": "message", "role": "user", "text": "new turn"},
                        {"kind": "message", "role": "assistant", "text": "RECEIPT-OK"},
                    ]
                )
            return subprocess.CompletedProcess(
                argv,
                0,
                stdout=json.dumps(
                    {
                        "ok": True,
                        "result": {
                            "state": "idle",
                            "entries": default_entries,
                        },
                    }
                ),
                stderr="",
            )
        if sub == ["agent", "send"]:
            if mode == "receipt_in_error":
                return subprocess.CompletedProcess(
                    argv,
                    1,
                    stdout=json.dumps(
                        {
                            "ok": False,
                            "error": {
                                "code": "runtime_warning",
                                "message": "partial ack",
                                "details": {"requestId": "req-from-err"},
                            },
                        }
                    ),
                    stderr="",
                )
            if mode == "ambiguous_tail_changed":
                return subprocess.CompletedProcess(
                    argv,
                    0,
                    stdout=json.dumps({"ok": True, "result": {"status": "queued"}}),
                    stderr="",
                )
            return subprocess.CompletedProcess(
                argv,
                0,
                stdout=json.dumps({"ok": True, "result": {"requestId": f"req-{mode}"}}),
                stderr="",
            )
        if sub == ["agent", "wait"]:
            if mode == "missing_outcome":
                return subprocess.CompletedProcess(
                    argv,
                    0,
                    stdout=json.dumps({"ok": True, "result": {"status": "done"}}),
                    stderr="",
                )
            if mode == "shared":
                return subprocess.CompletedProcess(
                    argv,
                    1,
                    stdout=json.dumps({"ok": False, "result": {"status": "shared"}}),
                    stderr="",
                )
            return subprocess.CompletedProcess(
                argv,
                0,
                stdout=json.dumps({"ok": True, "result": {"status": "done", "outcome": "success"}}),
                stderr="",
            )
        raise AssertionError(f"Unexpected Orca command: {argv}")

    client = OrcaCLIClient(
        cli_bin="orca-ide",
        runner_fn=fake_orca,
        platform="linux",
        which_fn=lambda name: f"/opt/orca/bin/{name}",
        max_retries=0,
    )
    runner = OrcaAgentRunner(orca_config=OrcaConfig(), client=client)

    req = CodingRequest(
        run_id="run-wait",
        spec=_sample_spec(),
        worktree_path=tmp_path,
        base_sha="a" * 40,
        round_num=1,
        is_autofix=True,
        session_ref="orca_session_id:s1",
    )

    # 1. `status == "done"` with missing `outcome` is rejected
    mode = "missing_outcome"
    with pytest.raises(RunnerExecutionError, match="outcome='success'"):
        runner.run_coding(req, [])

    # 2. `status == "shared"` fails closed with OrcaCancellationUnconfirmedError & zero launch
    calls.clear()
    mode = "shared"
    with pytest.raises(OrcaCancellationUnconfirmedError) as shared_exc:
        runner.run_coding(req, [])
    assert shared_exc.value.preserve_worktree is True
    assert not any(c[1:3] == ["agent", "launch"] for c in calls)

    # 3. `agent send` error payload with `requestId` receipt preserves receipt and waits on it
    calls.clear()
    read_count = 0
    mode = "receipt_in_error"
    res_receipt = runner.run_coding(req, [])
    assert res_receipt.output_log == "RECEIPT-OK"
    assert any(c[1:3] == ["agent", "wait"] and c[3] == "req-from-err" for c in calls)
    assert not any(c[1:3] == ["agent", "launch"] for c in calls)

    # 4. `limited: true` capped transcript extracts confirmed turn output cleanly (not [])
    calls.clear()
    read_count = 0
    mode = "limited_confirmed"
    res_limited = runner.run_coding(req, [])
    assert res_limited.output_log == "CONFIRMED-LIMITED-REPLY"
    assert "old-17" not in res_limited.output_log

    # 5. Ambiguous send without requestId fails closed even when transcript tail changed & idle
    calls.clear()
    read_count = 0
    mode = "ambiguous_tail_changed"
    with pytest.raises(OrcaCancellationUnconfirmedError) as ambig_exc:
        runner.run_coding(req, [])
    assert ambig_exc.value.preserve_worktree is True
    assert not any(c[1:3] == ["agent", "launch"] for c in calls)

    # 6. Older CLI rejecting `--limit` falls back once without `--limit` and remembers it
    calls.clear()
    read_count = 0
    mode = "limit_fallback"
    res_fb = runner.run_coding(req, [])
    assert res_fb.output_log == "RECEIPT-OK"
    read_cmds = [c for c in calls if c[1:3] == ["agent", "read"]]
    # First read tried --limit 100 and fell back; post-wait read skipped --limit immediately
    assert len(read_cmds) == 3
    assert "--limit" in read_cmds[0]
    assert "--limit" not in read_cmds[1]
    assert "--limit" not in read_cmds[2]


def test_orca_cancel_unknown_command_and_stale_done_remain_fail_closed(tmp_path: Path) -> None:
    """`agent cancel` never fabricates confirmation from `done` states or `terminal close`."""
    calls: list[list[str]] = []
    cancel_response: subprocess.CompletedProcess[str]

    def fake_orca(argv: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(list(argv))
        sub = argv[1:3]
        if sub == ["agent", "cancel"]:
            return cancel_response
        if sub == ["agent", "read"]:
            return subprocess.CompletedProcess(
                argv,
                0,
                stdout=json.dumps({"ok": True, "result": {"state": "done", "entries": []}}),
                stderr="",
            )
        raise AssertionError(f"Unexpected Orca command: {argv}")

    client = OrcaCLIClient(
        cli_bin="orca-ide",
        runner_fn=fake_orca,
        platform="linux",
        which_fn=lambda name: f"/opt/orca/bin/{name}",
        max_retries=0,
    )

    # 1. Orca 1.4.320 `Unknown command: agent cancel` -> fail-closed without agent_read/close
    cancel_response = subprocess.CompletedProcess(
        ["orca-ide", "agent", "cancel"],
        1,
        stdout="",
        stderr="Unknown command: agent cancel",
    )
    confirmed, detail = client.agent_cancel("orca_session_id:s1", request_id="req-1")
    assert confirmed is False
    assert "does not support cancelling" in detail
    assert [c[1:3] for c in calls] == [["agent", "cancel"]]

    # 2. Stale `status: "done"` without explicit `cancelled: true` -> still fail-closed!
    calls.clear()
    cancel_response = subprocess.CompletedProcess(
        ["orca-ide", "agent", "cancel"],
        0,
        stdout=json.dumps({"ok": True, "result": {"status": "done"}}),
        stderr="",
    )
    confirmed_done, _detail_done = client.agent_cancel("orca_session_id:s1", request_id="req-1")
    assert confirmed_done is False
    assert [c[1:3] for c in calls] == [["agent", "cancel"]]

    # 3. Explicit `cancelled: true` confirms cancellation
    calls.clear()
    cancel_response = subprocess.CompletedProcess(
        ["orca-ide", "agent", "cancel"],
        0,
        stdout=json.dumps({"ok": True, "result": {"cancelled": True}}),
        stderr="",
    )
    confirmed_ok, detail_ok = client.agent_cancel("orca_session_id:s1", request_id="req-1")
    assert confirmed_ok is True
    assert detail_ok == "cancelled"

    # 4. Timeout with unsupported cancel sets cancellation_confirmed=False on RunnerTimeoutError
    now = [0.0]
    runner = OrcaAgentRunner(
        orca_config=OrcaConfig(turn_timeout_sec=30),
        client=client,
        monotonic_fn=lambda: now[0],
        sleep_fn=lambda s: now.__setitem__(0, now[0] + s),
    )
    cancel_response = subprocess.CompletedProcess(
        ["orca-ide", "agent", "cancel"],
        1,
        stdout="",
        stderr="Unknown command: agent cancel",
    )
    now[0] = 15.0
    from forgecruise.runners._protocol import RunnerTimeoutError

    with pytest.raises(RunnerTimeoutError) as timeout_exc:
        runner._raise_timeout_with_cancel(
            session_ref="orca_session_id:s1",
            request_id="req-1",
            timeout_sec=10,
            start_monotonic=0.0,
        )
    assert getattr(timeout_exc.value, "cancellation_confirmed", None) is False
    assert not any(c[1:3] == ["terminal", "close"] for c in calls)
