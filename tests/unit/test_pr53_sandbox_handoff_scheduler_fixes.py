"""Regression coverage for PR 53 sandbox, archival, intent and Orca fixes."""

import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from forgecruise.ade.orca import OrcaAgentRunner, OrcaCancellationUnconfirmedError, OrcaCLIError
from forgecruise.handoff import ControlPlaneSyncer
from forgecruise.models import (
    CodingRequest,
    ControlIntent,
    ControlIntentKind,
    ControlIntentStatus,
    NeedsHumanGate,
    RunPhase,
    SpecKind,
    SpecStatus,
    compute_spec_sha,
)
from forgecruise.scheduler import ConcurrentScheduler, ScheduledProject
from forgecruise.specs import FilesystemSpecStore, SpecValidationError
from forgecruise.workspace import GitWorktreeSandbox, run_subprocess_bounded


@pytest.mark.parametrize("name", [b"odd\xff", b"odd\rname"])
def test_raw_symlink_names(temp_repo: Path, name: bytes) -> None:
    sandbox = GitWorktreeSandbox(temp_repo, protected_paths=[])
    spec = FilesystemSpecStore(temp_repo / "specs").create_spec(
        kind=SpecKind.FIX, slug="raw", allowed_paths=["app/", "specs/"]
    )
    (temp_repo / "app" / os.fsdecode(name)).symlink_to(temp_repo.parent)
    result = sandbox.check_path_boundaries(temp_repo, "HEAD", spec)
    assert not result.passed
    assert "resolves outside worktree" in result.reason


def test_detached_pipe_timeout() -> None:
    start = time.monotonic()
    result = run_subprocess_bounded(["/bin/sh", "-c", "setsid sleep 4 & wait"], timeout_sec=0.1)
    assert result.timed_out and result.returncode == 124
    assert time.monotonic() - start < 1


def test_full_duplex_pipes() -> None:
    payload = "导航" * 65536
    result = run_subprocess_bounded(
        ["/bin/sh", "-c", "head -c 200000 /dev/zero >&2; cat"],
        stdin_text=payload,
        timeout_sec=3,
    )
    assert result.stdout == payload
    assert result.stderr == "\x00" * 200000


@pytest.mark.parametrize("component", ["nested", "specs", "active", "archive", "spec", "spec.md"])
def test_store_rejects_symlink_components(tmp_path: Path, component: str) -> None:
    store = FilesystemSpecStore(tmp_path / "nested/specs", repo_root=tmp_path)
    spec = store.create_spec(kind=SpecKind.FIX, slug="safe")
    file = store.resolve_spec_path(spec)
    path = {
        "nested": tmp_path / "nested",
        "specs": store.specs_root,
        "active": store.active_dir,
        "archive": store.archive_dir,
        "spec": file.parent,
        "spec.md": file,
    }[component]
    target = path.rename(tmp_path / "redirect")
    path.symlink_to(target)
    with pytest.raises(SpecValidationError, match="Symlink"):
        store.archive_spec(spec.id)
    assert file.is_file()


def test_occupied_archive_preserved(tmp_path: Path) -> None:
    store = FilesystemSpecStore(tmp_path / "specs")
    spec = store.create_spec(kind=SpecKind.FIX, slug="safe")
    dest = store.archive_dir / store.resolve_spec_path(spec).parent.name
    dest.mkdir()
    (dest / "notes").write_text("keep")
    with pytest.raises(SpecValidationError, match="occupied"):
        store.archive_spec(spec.id)
    assert (dest / "notes").read_text() == "keep"


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-c", "core.hooksPath=/dev/null", *args], cwd=repo, text=True
    )


@pytest.mark.parametrize("redirect", [True, False])
def test_remote_archive(temp_repo: Path, tmp_path: Path, redirect: bool) -> None:
    store = FilesystemSpecStore(temp_repo / "specs")
    spec = store.create_spec(kind=SpecKind.FIX, slug="safe")
    name = f"{spec.id}-导航[1]"
    store.resolve_spec_path(spec).parent.rename(store.active_dir / name)
    sha = compute_spec_sha(store.get_spec(spec.id))
    external = tmp_path / "external"
    sentinel = external / name / "notes"
    sentinel.parent.mkdir(parents=True)
    sentinel.write_text("keep")
    if redirect:
        store.archive_dir.rmdir()
        store.archive_dir.symlink_to(external)
    _git(temp_repo, "add", "specs")
    _git(temp_repo, "commit", "-m", "fixture")
    remote = tmp_path / "remote.git"
    _git(temp_repo, "init", "--bare", str(remote))
    _git(temp_repo, "remote", "add", "origin", str(remote))
    _git(temp_repo, "push", "origin", "main")
    if redirect:
        store.archive_dir.unlink()
    syncer = ControlPlaneSyncer(temp_repo)
    if redirect:
        with pytest.raises(SpecValidationError, match="Symlink"):
            syncer.archive_and_push_spec(spec.id, expected_spec_sha=sha)
        assert sentinel.read_text() == "keep"
    else:
        result = syncer.archive_and_push_spec(spec.id, expected_spec_sha=sha)
        assert result.pushed
        files = _git(remote, "ls-tree", "-rz", "--name-only", "main", "--", "specs")
        assert files == f"specs/archive/{name}/spec.md\x00"
        assert f"specs/active/{name}/spec.md" in result.staged_paths


def _project(name: str, kind: ControlIntentKind) -> ScheduledProject:
    engine = Mock()
    engine.store.list_pending_intents.return_value = [
        ControlIntent(id=1, kind=kind, spec_id="FIX-001")
    ]
    engine.spec_store.get_spec.return_value = Mock(
        id="FIX-001", archived=False, target_branch="main", status=SpecStatus.READY
    )
    engine.store.get_latest_run_for_spec.return_value = Mock(
        id="run",
        head_sha="abc",
        branch_name="feature",
        pr_number=2,
        phase=RunPhase.NEEDS_HUMAN,
        needs_human_gate=NeedsHumanGate.AWAITING_PR_APPROVAL,
    )
    engine.runtime.safe_get_pull_request.return_value = Mock(
        target_branch="main", branch_name="feature"
    )
    engine.runtime.resolve_live_pr_head_sha.return_value = "abc"
    return ScheduledProject(project_id=name, engine=engine, max_concurrent_runs=1)


@pytest.mark.parametrize("pending_abort", [True, False])
def test_project_local_intent_ids(pending_abort: bool) -> None:
    a = _project("a", ControlIntentKind.APPROVE_PR)
    b = _project("b", ControlIntentKind.ABORT)
    scheduler = ConcurrentScheduler(projects=[a, b])
    if pending_abort:
        scheduler._pending_aborts[("a", "FIX-001")] = [
            ControlIntent(id=1, kind=ControlIntentKind.ABORT, spec_id="FIX-001")
        ]
    with ThreadPoolExecutor() as executor:
        scheduler._drain_control_intents(executor, lambda _: None)
    b.engine.abort_spec.assert_called_once_with("FIX-001")
    if not pending_abort:
        pins = a.engine.approve_pr.call_args.kwargs
        assert pins["expected_run_id"] == "run" and pins["expected_head_sha"] == "abc"


@pytest.mark.parametrize("fault", ["missing", "head", "branch", "target", "unknown", "unreviewed"])
def test_approve_requires_live_match(fault: str) -> None:
    project = _project("a", ControlIntentKind.APPROVE_PR)
    engine = project.engine
    lookup = engine.runtime.safe_get_pull_request
    if fault == "missing":
        lookup.return_value = None
    elif fault == "branch":
        lookup.return_value.branch_name = "other"
    elif fault == "target":
        lookup.return_value.target_branch = "other"
    elif fault == "unreviewed":
        engine.store.get_latest_run_for_spec.return_value.head_sha = None
    else:
        engine.runtime.resolve_live_pr_head_sha.return_value = None if fault == "unknown" else "new"
    scheduler = ConcurrentScheduler(projects=[project])
    with ThreadPoolExecutor() as executor:
        expected_dispatched = 0 if fault == "unreviewed" else 1
        assert scheduler._drain_control_intents(executor, lambda _: None) == expected_dispatched
    scheduler._reap_completed()
    assert engine.store.complete_intent.call_args.kwargs["status"] == ControlIntentStatus.FAILED
    engine.approve_pr.assert_not_called()


@pytest.mark.parametrize(
    "code", ["invalid_json", "cli_timeout", "broken_pipe", "unproven", "session_not_found"]
)
def test_orca_send_rejection_vs_ambiguity(tmp_path: Path, code: str) -> None:
    spec = FilesystemSpecStore(tmp_path / "specs").create_spec(kind=SpecKind.FIX, slug="safe")
    request = CodingRequest(
        run_id="run", spec=spec, worktree_path=tmp_path, base_sha="abc", session_ref="old"
    )
    client = Mock()
    client.agent_send.side_effect = OrcaCLIError(code, code=code)
    client.agent_read.return_value = {
        "state": "idle",
        "entries": [{"role": "assistant", "text": "old"}],
    }
    runner = OrcaAgentRunner(client=client)
    with patch.object(runner, "_launch_and_collect", return_value=("new", "done", 1)) as launch:
        if code == "session_not_found":
            assert runner.run_coding(request, []).session_ref == "new"
            launch.assert_called_once()
        else:
            with pytest.raises(OrcaCancellationUnconfirmedError):
                runner.run_coding(request, [])
            launch.assert_not_called()


@pytest.mark.parametrize("name", [" ", " app/evil.py", "app\\evil.py", os.fsdecode(b"app/odd\xff")])
def test_ambiguous_git_names_are_rejected_and_serializable(temp_repo, name):
    sandbox = GitWorktreeSandbox(temp_repo, protected_paths=[])
    spec = FilesystemSpecStore(temp_repo / "specs").create_spec(
        kind=SpecKind.FIX, slug="raw", allowed_paths=["app/", "specs/"]
    )
    path = temp_repo / name
    path.parent.mkdir(exist_ok=True)
    path.write_text("x")
    assert sandbox.snapshot_worktree_state(temp_repo)
    result = sandbox.check_path_boundaries(temp_repo, "HEAD", spec)
    assert not result.passed and result.model_dump_json()


@pytest.mark.parametrize("flag", ["--skip-worktree", "--assume-unchanged"])
def test_index_cannot_hide_verified_files(temp_repo, flag):
    sandbox = GitWorktreeSandbox(temp_repo, protected_paths=[])
    spec = FilesystemSpecStore(temp_repo / "specs").create_spec(kind=SpecKind.FIX, slug="hidden")
    path = _git(temp_repo, "ls-files").splitlines()[0]
    _git(temp_repo, "update-index", flag, path)
    assert "Unsafe index" in sandbox.check_path_boundaries(temp_repo, "HEAD", spec).reason


def test_masked_staged_symlink(temp_repo):
    sandbox = GitWorktreeSandbox(temp_repo, protected_paths=[])
    spec = FilesystemSpecStore(temp_repo / "specs").create_spec(kind=SpecKind.FIX, slug="masked")
    link = temp_repo / "app/link"
    link.symlink_to(temp_repo.parent)
    _git(temp_repo, "add", "app/link")
    link.unlink()
    link.symlink_to("service.py")
    assert "Masked Git symlink" in sandbox.check_path_boundaries(temp_repo, "HEAD", spec).reason


def test_directory_glob_and_reordered_ignore(temp_repo):
    from forgecruise.workspace import match_repo_path_rule

    assert match_repo_path_rule("packages/api/secrets/key", "packages/*/secrets/")
    assert match_repo_path_rule("migrations/001.sql", "**/migrations/")
    sandbox = GitWorktreeSandbox(temp_repo, protected_paths=["tests/"])
    spec = FilesystemSpecStore(temp_repo / "specs").create_spec(kind=SpecKind.FIX, slug="ignored")
    ignore = temp_repo / ".gitignore"
    ignore.write_text("*.py\n!tests/hidden.py\n")
    _git(temp_repo, "add", ".gitignore")
    _git(temp_repo, "commit", "-m", "base")
    ignore.write_text("!tests/hidden.py\n*.py\n")
    (temp_repo / "tests/hidden.py").write_text("x")
    assert (
        "tests/hidden.py"
        in sandbox.check_path_boundaries(temp_repo, "HEAD", spec).unauthorized_protected
    )


def test_spec_and_handoff_reject_replaced_paths(tmp_path):
    from forgecruise.engine._coding import SpecImmutabilityGuard
    from forgecruise.handoff import GitStateChannel, HandoffError

    store = FilesystemSpecStore(tmp_path / "specs")
    spec = store.create_spec(kind=SpecKind.FIX, slug="guard")
    guard = SpecImmutabilityGuard(store, spec)
    victim = tmp_path / "victim"
    victim.write_text("keep me")
    guard.spec_path.unlink()
    guard.spec_path.symlink_to(victim)
    assert guard.check_and_restore()
    assert victim.read_text() == "keep me"
    channel = GitStateChannel(tmp_path)
    channel.worktree_path.mkdir(parents=True)
    (channel.worktree_path / "specs").symlink_to(tmp_path)
    with pytest.raises(HandoffError):
        channel._read_worktree_envelope(Path("specs/victim"))


def test_supervised_timeout_reaps_detached_child(tmp_path):
    import sys

    if sys.platform != "linux":
        pytest.skip("Linux subreaper")
    res = run_subprocess_bounded(
        ["/bin/sh", "-c", "setsid sleep 8 >/dev/null 2>&1 & echo $! > pid; wait"],
        cwd=tmp_path,
        timeout_sec=0.3,
    )
    assert res.timed_out
    with pytest.raises(ProcessLookupError):
        os.kill(int((tmp_path / "pid").read_text()), 0)


def test_approval_worker_reserves_slot_and_renews_lease():
    import threading

    project = _project("a", ControlIntentKind.APPROVE_PR)
    scheduler = ConcurrentScheduler(projects=[project])
    unblock = threading.Event()
    project.engine.approve_pr.side_effect = lambda *a, **kw: unblock.wait(2)
    with ThreadPoolExecutor() as pool:
        assert scheduler._drain_control_intents(pool, lambda _: None) == 1
        try:
            assert scheduler._in_flight_for_project("a")[0].kind == "approve_pr"
            scheduler._in_flight_for_project("a")[0].last_lease_renew_monotonic = float("-inf")
            scheduler._renew_in_flight_leases()
            project.engine.store.renew_run_lease.assert_called_once()
        finally:
            unblock.set()


def test_quarantine_corrupt_rows_without_blocking_queue(runtime_store):
    store = runtime_store
    bad = store.enqueue_intent(kind=ControlIntentKind.ABORT, spec_id="FIX-001")
    good = store.enqueue_intent(kind=ControlIntentKind.RETRY, spec_id="FIX-002")
    store._conn.execute("UPDATE control_intents SET payload_json='bad' WHERE id=?", (bad.id,))
    assert [entry.id for entry in store.list_pending_intents()] == [good.id]
    assert (
        store._conn.execute("SELECT status from control_intents WHERE id=?", (bad.id,)).fetchone()[
            0
        ]
        == "failed"
    )
    store.append_event("test", "bad")
    store._conn.execute("UPDATE events SET payload_json='broken'")
    store.append_event("test", "good")
    assert [e.event_type for e in store.list_events()] == ["daemon.error", "test"]


def test_failed_commit_rolls_back(runtime_store):
    import sqlite3

    with pytest.raises(sqlite3.IntegrityError), runtime_store._write_tx():
        runtime_store._conn.execute("PRAGMA defer_foreign_keys=ON")
        runtime_store._conn.execute("INSERT INTO verified_runs VALUES ('absent','f')")
    assert not runtime_store._conn.in_transaction


def test_v1_handoff_digest_and_ref_validation():
    from forgecruise.config import ProjectConfig
    from forgecruise.models import SpecContract

    for kwargs in ({"spec_dir": "."}, {"default_branch": "-x"}, {"handoff_branch": "x..y"}):
        with pytest.raises(ValueError):
            ProjectConfig(**kwargs)
    spec = SpecContract(id="FC-010", title="check", verify_cmd="echo ghp_1234567890123456")
    # Identical input under master cf7b128.
    assert (
        compute_spec_sha(spec) == "a8cf64c648c0219ea3bded23097deb5eb0d41a236d5c58156f677d22729b333e"
    )
    assert compute_spec_sha(spec.model_copy(update={"coding_model": "other"})) != compute_spec_sha(
        spec
    )
