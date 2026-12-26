"""Real-Git + fake-CLI subprocess fault-injection matrix for L0 Solo Core MVP.

Exercises end-to-end CLI subprocesses (`python -m forgecruise.cli.main`) against real local
and bare-remote Git repositories and controllable executable fake CLI scripts on `PATH`
(never purely in-memory mocks):
1. Local branch ahead of `origin`: branches strictly from local tip and ff-lands without touching
   `origin`.
2. Zero-drift & collision fail-closed landing guards: main branch drift, switched branch /
   detached HEAD, staged/unstaged edits, untracked & `.gitignore`-ignored collisions
   (`--no-overwrite-ignore`), and active `MERGE_HEAD` / `REBASE_HEAD`.
3. Cross-process `subprocess.Popen` locking across linked worktrees sharing `git_common_dir`.
4. `SIGINT` process-group / Linux subreaper (`_supervise.py`) cancellation with detached
   grandchild holding stdout open, verifying zero orphan grandchildren, flock release, and
   reconciliation to `NEEDS_ATTENTION`.
5. Post-merge crash reconciliation (`MERGING` -> `MERGED` via Git truth) & idempotent cleanup retry.
6. Security & anti-false-green defenses: existing-test & `package.json` tamper blocking, new-test
   (`A`) tracking in `added_test_files`, editable-install shadowing detection, credential/toolchain
   env isolation, `--agent mock` `SIMULATED` merge rejection, `--allow .github/` vs
   `--authorize-protected .github/`, and clean zero-residual `drop`.
7. Legacy L1–L4 CLI & `--json` parity (`forgecruise review --worktree ... --json`, `doctor --json`).
"""

from __future__ import annotations

import json
import os
import signal
import stat
import subprocess
import sys
import textwrap
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from forgecruise.solo_store import (
    ENV_SOLO_STATE_DIR,
    SoloStore,
    SoloTaskStatus,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
GIT_BIN = "/usr/bin/git"


def _git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            GIT_BIN,
            "-c",
            "core.hooksPath=/dev/null",
            "-c",
            "core.fsmonitor=false",
            *args,
        ],
        cwd=repo,
        check=check,
        capture_output=True,
        text=True,
    )


def _git_head_sha(repo: Path, ref: str = "HEAD") -> str:
    return _git(repo, "rev-parse", ref).stdout.strip()


def _git_status_porcelain(repo: Path) -> str:
    return _git(repo, "status", "--porcelain").stdout.strip()


def _git_local_branches(repo: Path) -> list[str]:
    out = _git(repo, "for-each-ref", "--format=%(refname:short)", "refs/heads").stdout
    return sorted(line.strip() for line in out.splitlines() if line.strip())


def _git_worktree_paths(repo: Path) -> list[Path]:
    out = _git(repo, "worktree", "list", "--porcelain").stdout
    paths: list[Path] = []
    for line in out.splitlines():
        if line.startswith("worktree "):
            paths.append(Path(line[len("worktree ") :].strip()).resolve())
    return paths


def _parse_single_json_stdout(stdout: str) -> dict[str, Any]:
    """Assert `stdout` contains strictly ONE valid JSON object and zero trailing bytes."""
    stripped = stdout.strip()
    assert stripped, "Expected non-empty JSON stdout"
    decoder = json.JSONDecoder()
    obj, end_idx = decoder.raw_decode(stripped)
    assert end_idx == len(stripped), (
        f"Expected strictly one JSON object on stdout, found trailing data: {stripped[end_idx:]!r}"
    )
    assert isinstance(obj, dict)
    return obj


def _wait_for_path(path: Path, *, timeout_sec: float = 15.0) -> None:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if path.exists():
            return
        time.sleep(0.02)
    raise AssertionError(f"Timed out waiting for path to appear: {path}")


def _pid_is_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # Treat Linux zombies as exited.
    stat_path = Path(f"/proc/{pid}/stat")
    if stat_path.is_file():
        try:
            fields = stat_path.read_text(encoding="utf-8", errors="ignore").split()
            if len(fields) >= 3 and fields[2] == "Z":
                return False
        except OSError:
            return False
    return True


def _create_fake_codex_cli(
    bin_dir: Path,
    *,
    files: Mapping[str, str] | None = None,
    force_stage_paths: list[str] | None = None,
    ready_file: Path | None = None,
    release_file: Path | None = None,
    spawn_grandchild_pid_file: Path | None = None,
    review_findings: list[dict[str, Any]] | None = None,
) -> Path:
    """Create a real executable fake `codex` CLI script supporting Codex 0.178+ flags."""
    bin_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = bin_dir / "fake_codex_behavior.json"
    cfg_payload = {
        "files": dict(files or {}),
        "force_stage_paths": list(force_stage_paths or []),
        "ready_file": str(ready_file) if ready_file is not None else None,
        "release_file": str(release_file) if release_file is not None else None,
        "spawn_grandchild_pid_file": (
            str(spawn_grandchild_pid_file) if spawn_grandchild_pid_file is not None else None
        ),
        "review_findings": list(review_findings or []),
    }
    cfg_path.write_text(json.dumps(cfg_payload), encoding="utf-8")

    script_path = bin_dir / "codex"
    script_body = textwrap.dedent(
        f"""\
        #!{sys.executable}
        import json
        import os
        import subprocess
        import sys
        import time
        from pathlib import Path

        CFG_PATH = Path({str(cfg_path)!r})


        def main() -> int:
            argv = sys.argv[1:]
            if argv == ["--version"]:
                print("codex-cli 0.178.0")
                return 0
            if len(argv) >= 2 and argv[0] == "exec" and "--help" in argv:
                print(
                    "Usage: codex exec [OPTIONS] -- <PROMPT>\\n"
                    "  --json\\n"
                    "  --sandbox <read-only|workspace-write>\\n"
                    "  --approve-for-me\\n"
                    "  --ephemeral\\n"
                    "  --ignore-rules\\n"
                    "  --output-schema <FILE>\\n"
                )
                return 0
            if "--sandbox" in argv and "--approve-for-me" in argv:
                print(
                    "error: the argument '--sandbox <SANDBOX_MODE>' cannot be used with "
                    "'--approve-for-me'",
                    file=sys.stderr,
                )
                return 2

            # Drain stdin prompt as real Codex CLI does.
            _prompt = sys.stdin.read()
            cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))
            is_review = "read-only" in argv

            if is_review:
                review_obj = {{
                    "summary": "Independent review completed cleanly.",
                    "findings": cfg.get("review_findings", []),
                }}
                print(json.dumps({{"type": "thread.started", "thread_id": "t-rev"}}), flush=True)
                print(json.dumps({{"type": "turn.started"}}), flush=True)
                event = {{
                    "type": "item.completed",
                    "item": {{
                        "type": "agent_message",
                        "text": json.dumps(review_obj),
                    }},
                }}
                print(json.dumps(event), flush=True)
                print(json.dumps({{"type": "turn.completed"}}), flush=True)
                return 0

            # Coding mode: optionally spawn a detached grandchild holding stdout open.
            gc_pid_file = cfg.get("spawn_grandchild_pid_file")
            if gc_pid_file:
                grandchild = subprocess.Popen(
                    [
                        sys.executable,
                        "-c",
                        "import sys, time; sys.stdout.write('grandchild-open'); "
                        "sys.stdout.flush(); time.sleep(60)",
                    ],
                    stdin=subprocess.DEVNULL,
                    stdout=sys.stdout.fileno(),
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                )
                Path(gc_pid_file).write_text(str(grandchild.pid), encoding="utf-8")
                if cfg.get("ready_file"):
                    Path(cfg["ready_file"]).write_text("ready\\n", encoding="utf-8")
                time.sleep(60)
                return 0

            # Optional lock-contention synchronization barrier.
            if cfg.get("ready_file"):
                Path(cfg["ready_file"]).write_text("ready\\n", encoding="utf-8")
            release_file = cfg.get("release_file")
            if release_file:
                rel_path = Path(release_file)
                deadline = time.monotonic() + 30.0
                while not rel_path.exists() and time.monotonic() < deadline:
                    time.sleep(0.02)

            cwd = Path.cwd()
            for rel, content in cfg.get("files", {{}}).items():
                dest = cwd / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(content, encoding="utf-8")

            for force_rel in cfg.get("force_stage_paths", []):
                subprocess.run(
                    [
                        {GIT_BIN!r},
                        "-c",
                        "core.hooksPath=/dev/null",
                        "add",
                        "-f",
                        "--",
                        force_rel,
                    ],
                    cwd=cwd,
                    check=True,
                )

            print(json.dumps({{"type": "thread.started", "thread_id": "t-code"}}), flush=True)
            print(json.dumps({{"type": "turn.started"}}), flush=True)
            event = {{
                "type": "item.completed",
                "item": {{
                    "type": "agent_message",
                    "text": "Applied requested edits in isolated worktree.",
                }},
            }}
            print(json.dumps(event), flush=True)
            print(json.dumps({{"type": "turn.completed"}}), flush=True)
            return 0


        if __name__ == "__main__":
            raise SystemExit(main())
        """
    )
    script_path.write_text(script_body, encoding="utf-8")
    script_path.chmod(0o755)
    return script_path


def _cli_env(
    state_dir: Path,
    *,
    fake_bin_dir: Path | None = None,
    extra_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build a deterministic subprocess environment running candidate worktree `forgecruise`."""
    py_bin_dir = str(Path(sys.executable).parent)
    path_parts: list[str] = []
    if fake_bin_dir is not None:
        path_parts.append(str(fake_bin_dir))
    path_parts.append(py_bin_dir)
    for segment in os.environ.get("PATH", "/usr/bin:/bin").split(os.pathsep):
        if segment and segment not in path_parts:
            path_parts.append(segment)

    env: dict[str, str] = {
        "PATH": os.pathsep.join(path_parts),
        "HOME": os.environ.get("HOME", str(state_dir.parent)),
        "LANG": "C.UTF-8",
        "PYTHONPATH": str(REPO_ROOT),
        ENV_SOLO_STATE_DIR: str(state_dir),
        "NO_COLOR": "1",
    }
    if extra_env:
        env.update(extra_env)
    return env


def _run_fc(
    args: list[str],
    *,
    state_dir: Path,
    fake_bin_dir: Path | None = None,
    cwd: Path | None = None,
    extra_env: Mapping[str, str] | None = None,
    timeout_sec: float = 60.0,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "forgecruise.cli.main", *args],
        cwd=cwd or REPO_ROOT,
        env=_cli_env(state_dir, fake_bin_dir=fake_bin_dir, extra_env=extra_env),
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout_sec,
    )


def _popen_fc(
    args: list[str],
    *,
    state_dir: Path,
    fake_bin_dir: Path | None = None,
    cwd: Path | None = None,
    extra_env: Mapping[str, str] | None = None,
) -> subprocess.Popen[str]:
    return subprocess.Popen(
        [sys.executable, "-m", "forgecruise.cli.main", *args],
        cwd=cwd or REPO_ROOT,
        env=_cli_env(state_dir, fake_bin_dir=fake_bin_dir, extra_env=extra_env),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def test_local_branch_ahead_of_origin_branches_from_local_tip_and_ff_lands_without_touching_origin(
    tmp_path: Path,
    git_repo_factory: Callable[[Path], Path],
) -> None:
    """Local `main` ahead of `origin/main` branches from local tip and ff-lands without push."""
    state_dir = tmp_path / "solo-state"
    bare_origin = tmp_path / "origin.git"
    bare_origin.mkdir()
    _git(bare_origin, "init", "--bare")

    repo = git_repo_factory(tmp_path / "local-ahead-repo")
    _git(repo, "remote", "add", "origin", str(bare_origin))
    _git(repo, "push", "-u", "origin", "main")
    origin_main_before = _git_head_sha(bare_origin, "refs/heads/main")

    # Add two unpushed local commits strictly ahead of origin/main.
    (repo / "app" / "local_only.py").write_text("LOCAL_V = 1\n", encoding="utf-8")
    _git(repo, "add", "app/local_only.py")
    _git(repo, "commit", "-m", "feat: local commit 1")
    (repo / "app" / "local_only.py").write_text("LOCAL_V = 2\n", encoding="utf-8")
    _git(repo, "add", "app/local_only.py")
    _git(repo, "commit", "-m", "feat: local commit 2")
    local_tip_before = _git_head_sha(repo, "refs/heads/main")
    assert local_tip_before != origin_main_before

    fake_bin = tmp_path / "fake-bin"
    _create_fake_codex_cli(
        fake_bin,
        files={
            "app/feature_from_local.py": (
                "from app.local_only import LOCAL_V\n\n\n"
                "def read_local_v() -> int:\n"
                "    return LOCAL_V + 10\n"
            ),
            "tests/test_feature_from_local.py": (
                "from app.feature_from_local import read_local_v\n\n\n"
                "def test_read_local_v() -> None:\n"
                "    assert read_local_v() == 12\n"
            ),
        },
    )

    do_proc = _run_fc(
        [
            "do",
            "Add helper building on unpushed local commit",
            "--trust-repo",
            "--path",
            str(repo),
            "--json",
        ],
        state_dir=state_dir,
        fake_bin_dir=fake_bin,
    )
    assert do_proc.returncode == 0, f"stdout={do_proc.stdout}\nstderr={do_proc.stderr}"
    do_data = _parse_single_json_stdout(do_proc.stdout)
    assert do_data["ok"] is True
    assert do_data["status"] == "ready"
    assert do_data["base_sha"] == local_tip_before
    assert do_data["base_sha"] != origin_main_before
    assert do_data["added_test_files"] == ["tests/test_feature_from_local.py"]

    merge_proc = _run_fc(
        ["merge", do_data["task_id"], "--path", str(repo), "--json"],
        state_dir=state_dir,
        fake_bin_dir=fake_bin,
    )
    assert merge_proc.returncode == 0, f"stdout={merge_proc.stdout}\nstderr={merge_proc.stderr}"
    merge_data = _parse_single_json_stdout(merge_proc.stdout)
    assert merge_data["ok"] is True
    assert merge_data["status"] == "merged"
    assert merge_data["cleaned_up"] is True
    assert merge_data["merged_sha"] == do_data["head_sha"]

    # Local `main` fast-forwarded cleanly; bare `origin` untouched.
    assert _git_head_sha(repo, "refs/heads/main") == do_data["head_sha"]
    assert _git_head_sha(bare_origin, "refs/heads/main") == origin_main_before
    assert (repo / "app" / "feature_from_local.py").is_file()
    assert _git_status_porcelain(repo) == ""
    assert _git_local_branches(repo) == ["main"]
    assert _git_worktree_paths(repo) == [repo.resolve()]


def test_zero_drift_and_collision_fail_closed_guards(
    tmp_path: Path,
    git_repo_factory: Callable[[Path], Path],
) -> None:
    """`merge` fails closed and preserves both main tree & worktree on every drift/collision."""
    state_dir = tmp_path / "solo-state"
    repo = git_repo_factory(tmp_path / "collision-repo")

    # Add an ignored path pattern before creating the Solo task so we can test
    # `--no-overwrite-ignore` collision against a `.gitignore`-ignored file in main.
    with (repo / ".gitignore").open("a", encoding="utf-8") as fh:
        fh.write("generated/out.txt\n")
    _git(repo, "add", ".gitignore")
    _git(repo, "commit", "-m", "chore: ignore generated/out.txt")
    base_sha = _git_head_sha(repo)

    fake_bin = tmp_path / "fake-bin"
    _create_fake_codex_cli(
        fake_bin,
        files={
            "app/collide.txt": "from-solo-candidate\n",
            "generated/out.txt": "from-solo-ignored-candidate\n",
        },
        force_stage_paths=["generated/out.txt"],
    )

    do_proc = _run_fc(
        [
            "do",
            "Add collide and generated files",
            "--trust-repo",
            "--path",
            str(repo),
            "--json",
        ],
        state_dir=state_dir,
        fake_bin_dir=fake_bin,
    )
    assert do_proc.returncode == 0, f"stdout={do_proc.stdout}\nstderr={do_proc.stderr}"
    do_data = _parse_single_json_stdout(do_proc.stdout)
    assert do_data["status"] == "ready"
    task_id = do_data["task_id"]
    wt_path = Path(do_data["worktree_path"])
    candidate_head = do_data["head_sha"]

    def _assert_merge_refused() -> dict[str, Any]:
        proc = _run_fc(
            ["merge", task_id, "--path", str(repo), "--json"],
            state_dir=state_dir,
            fake_bin_dir=fake_bin,
        )
        assert proc.returncode != 0, f"Expected fail-closed refusal, got stdout={proc.stdout}"
        data = _parse_single_json_stdout(proc.stdout)
        assert data["ok"] is False
        # Isolated worktree & branch must remain intact after every refusal.
        assert wt_path.is_dir()
        assert _git_head_sha(wt_path) == candidate_head
        assert do_data["branch_name"] in _git_local_branches(repo)
        return data

    # (d1) Untracked file collision
    untracked_file = repo / "app" / "collide.txt"
    untracked_sentinel = b"user-untracked-bytes-\x00-do-not-clobber"
    untracked_file.write_bytes(untracked_sentinel)
    _assert_merge_refused()
    assert untracked_file.read_bytes() == untracked_sentinel
    assert _git_head_sha(repo) == base_sha
    untracked_file.unlink()

    # (d2) `.gitignore`-ignored file collision (`--no-overwrite-ignore`)
    ignored_file = repo / "generated" / "out.txt"
    ignored_file.parent.mkdir(parents=True, exist_ok=True)
    ignored_sentinel = b"user-ignored-bytes-must-survive"
    ignored_file.write_bytes(ignored_sentinel)
    _assert_merge_refused()
    assert ignored_file.read_bytes() == ignored_sentinel
    assert _git_head_sha(repo) == base_sha
    ignored_file.unlink()
    ignored_file.parent.rmdir()

    # (c) Main working tree has unstaged, then staged edits
    service_file = repo / "app" / "service.py"
    orig_service_bytes = service_file.read_bytes()
    dirty_bytes = orig_service_bytes + b"# local unstaged edit\n"
    service_file.write_bytes(dirty_bytes)
    _assert_merge_refused()
    assert service_file.read_bytes() == dirty_bytes

    _git(repo, "add", "app/service.py")
    _assert_merge_refused()
    assert service_file.read_bytes() == dirty_bytes
    _git(repo, "reset", "--hard", base_sha)
    assert service_file.read_bytes() == orig_service_bytes

    # (b) User switched branches, then detached HEAD
    _git(repo, "checkout", "-b", "other-branch")
    _assert_merge_refused()
    _git(repo, "checkout", "--detach", base_sha)
    _assert_merge_refused()
    _git(repo, "checkout", "main")
    _git(repo, "branch", "-D", "other-branch")

    # (e) Active MERGE_HEAD and REBASE_HEAD states
    git_dir = repo / ".git"
    merge_head_file = git_dir / "MERGE_HEAD"
    merge_head_file.write_text(f"{candidate_head}\n", encoding="utf-8")
    try:
        _assert_merge_refused()
    finally:
        merge_head_file.unlink(missing_ok=True)

    rebase_head_file = git_dir / "REBASE_HEAD"
    rebase_head_file.write_text(f"{candidate_head}\n", encoding="utf-8")
    try:
        _assert_merge_refused()
    finally:
        rebase_head_file.unlink(missing_ok=True)

    # (a) Main branch advanced (drift)
    drift_file = repo / "app" / "drift.py"
    drift_file.write_text("DRIFT = True\n", encoding="utf-8")
    _git(repo, "add", "app/drift.py")
    _git(repo, "commit", "-m", "feat: advance main before merge")
    drifted_sha = _git_head_sha(repo)
    assert drifted_sha != base_sha

    _assert_merge_refused()
    assert _git_head_sha(repo) == drifted_sha
    assert drift_file.read_text(encoding="utf-8") == "DRIFT = True\n"


def test_cross_process_concurrency_locking_across_linked_worktree(
    tmp_path: Path,
    git_repo_factory: Callable[[Path], Path],
) -> None:
    """Two OS processes racing across linked worktrees honor `ProcessFileLock` & active-drop."""
    state_dir = tmp_path / "solo-state"
    repo = git_repo_factory(tmp_path / "concurrent-repo")

    # Create a real linked worktree sharing the same `git_common_dir`.
    linked_wt = tmp_path / "linked-worktree"
    _git(repo, "worktree", "add", "-b", "side-branch", str(linked_wt), "main")

    env_map = {ENV_SOLO_STATE_DIR: str(state_dir)}
    main_store = SoloStore(repo, env=env_map)
    linked_store = SoloStore(linked_wt, env=env_map)
    assert main_store.repo_key == linked_store.repo_key
    assert main_store.state_dir == linked_store.state_dir

    # 1. Cross-process `repo.lock` exclusion across main repo and linked worktree.
    lock_ready = tmp_path / "repo_lock_ready"
    lock_release = tmp_path / "repo_lock_release"
    lock_holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            (
                "import time\n"
                "from pathlib import Path\n"
                "from forgecruise.solo_store import SoloStore\n"
                f"store = SoloStore(Path({str(repo)!r}))\n"
                "with store.repo_lock(mode='test_holder'):\n"
                f"    Path({str(lock_ready)!r}).write_text('locked', encoding='utf-8')\n"
                "    deadline = time.monotonic() + 20.0\n"
                f"    rel = Path({str(lock_release)!r})\n"
                "    while not rel.exists() and time.monotonic() < deadline:\n"
                "        time.sleep(0.02)\n"
            ),
        ],
        env=_cli_env(state_dir),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        _wait_for_path(lock_ready)
        contender = _run_fc(
            [
                "do",
                "Contend for repo.lock from linked worktree",
                "--agent",
                "mock",
                "--no-verify",
                "--path",
                str(linked_wt),
                "--json",
            ],
            state_dir=state_dir,
        )
        assert contender.returncode != 0
        contender_data = _parse_single_json_stdout(contender.stdout)
        assert contender_data["ok"] is False
        assert "lock" in contender_data["error"].lower()
    finally:
        lock_release.write_text("release\n", encoding="utf-8")
        lock_holder.communicate(timeout=15.0)
        assert lock_holder.returncode == 0

    # 2. Active task lock refuses `drop --force` and `merge` from linked worktree.
    coding_ready = tmp_path / "coding_ready"
    coding_release = tmp_path / "coding_release"
    fake_bin = tmp_path / "fake-bin"
    _create_fake_codex_cli(
        fake_bin,
        files={"app/concurrent_ok.py": "CONCURRENT = True\n"},
        ready_file=coding_ready,
        release_file=coding_release,
    )

    worker = _popen_fc(
        [
            "do",
            "Active running task under per-task flock",
            "--trust-repo",
            "--path",
            str(repo),
            "--json",
        ],
        state_dir=state_dir,
        fake_bin_dir=fake_bin,
    )
    try:
        _wait_for_path(coding_ready)

        # From the linked worktree sharing git_common_dir, `drop --force` and `merge` fail closed.
        drop_proc = _run_fc(
            ["drop", "SOLO-001", "--force", "--path", str(linked_wt), "--json"],
            state_dir=state_dir,
            fake_bin_dir=fake_bin,
        )
        assert drop_proc.returncode != 0
        drop_data = _parse_single_json_stdout(drop_proc.stdout)
        assert drop_data["ok"] is False
        assert "active" in drop_data["error"].lower() or "lock" in drop_data["error"].lower()

        merge_proc = _run_fc(
            ["merge", "SOLO-001", "--path", str(linked_wt), "--json"],
            state_dir=state_dir,
            fake_bin_dir=fake_bin,
        )
        assert merge_proc.returncode != 0
        merge_data = _parse_single_json_stdout(merge_proc.stdout)
        assert merge_data["ok"] is False
        assert "active" in merge_data["error"].lower() or "lock" in merge_data["error"].lower()
    finally:
        coding_release.write_text("go\n", encoding="utf-8")

    worker_out, worker_err = worker.communicate(timeout=60.0)
    assert worker.returncode == 0, f"stdout={worker_out}\nstderr={worker_err}"
    worker_data = _parse_single_json_stdout(worker_out)
    assert worker_data["status"] == "ready"
    assert not main_store.is_task_lock_held("SOLO-001")

    # Clean up linked worktree and verify task still merges cleanly.
    _git(repo, "worktree", "remove", "--force", str(linked_wt))
    _git(repo, "branch", "-D", "side-branch")

    final_merge = _run_fc(
        ["merge", "SOLO-001", "--path", str(repo), "--json"],
        state_dir=state_dir,
        fake_bin_dir=fake_bin,
    )
    assert final_merge.returncode == 0, final_merge.stdout
    assert _parse_single_json_stdout(final_merge.stdout)["status"] == "merged"


def test_sigint_process_group_subreaper_cancellation_and_no_orphan_grandchildren(
    tmp_path: Path,
    git_repo_factory: Callable[[Path], Path],
) -> None:
    """`SIGINT` kills detached stdout-holding grandchild, releases flock, and reconciles cleanly."""
    state_dir = tmp_path / "solo-state"
    repo = git_repo_factory(tmp_path / "sigint-repo")

    ready_file = tmp_path / "gc_ready"
    gc_pid_file = tmp_path / "gc_pid"
    fake_bin = tmp_path / "fake-bin"
    _create_fake_codex_cli(
        fake_bin,
        ready_file=ready_file,
        spawn_grandchild_pid_file=gc_pid_file,
    )

    proc = _popen_fc(
        [
            "do",
            "Long-running task interrupted by SIGINT",
            "--trust-repo",
            "--no-verify",
            "--path",
            str(repo),
            "--json",
        ],
        state_dir=state_dir,
        fake_bin_dir=fake_bin,
    )
    grandchild_pid: int | None = None
    try:
        _wait_for_path(ready_file)
        grandchild_pid = int(gc_pid_file.read_text(encoding="utf-8").strip())
        assert _pid_is_alive(grandchild_pid), "Expected detached grandchild to be running"

        store = SoloStore(repo, env={ENV_SOLO_STATE_DIR: str(state_dir)})
        assert store.is_task_lock_held("SOLO-001")

        # Send SIGINT mid-run; parent must terminate promptly (well below grandchild's 60s sleep).
        t0 = time.monotonic()
        proc.send_signal(signal.SIGINT)
        _stdout, _stderr = proc.communicate(timeout=15.0)
        elapsed = time.monotonic() - t0
        assert elapsed < 15.0
        assert proc.returncode != 0

        # Wait briefly for kernel process teardown and assert zero orphan grandchildren.
        deadline = time.monotonic() + 3.0
        while _pid_is_alive(grandchild_pid) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not _pid_is_alive(grandchild_pid), (
            f"Orphan grandchild PID {grandchild_pid} survived SIGINT cancellation"
        )

        # Per-task flock must be released immediately after process exit.
        assert not store.is_task_lock_held("SOLO-001")

        # `tasks` reconciles cleanly to `needs_attention` while preserving the worktree.
        tasks_proc = _run_fc(
            ["tasks", "--path", str(repo), "--json"],
            state_dir=state_dir,
            fake_bin_dir=fake_bin,
        )
        assert tasks_proc.returncode == 0, tasks_proc.stdout
        tasks_data = _parse_single_json_stdout(tasks_proc.stdout)
        by_id = {item["task_id"]: item for item in tasks_data["tasks"]}
        assert by_id["SOLO-001"]["status"] == "needs_attention"
        assert Path(by_id["SOLO-001"]["worktree_path"]).is_dir()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5.0)
        if grandchild_pid is not None and _pid_is_alive(grandchild_pid):
            os.kill(grandchild_pid, signal.SIGKILL)


def test_post_merge_crash_reconciliation_and_idempotent_cleanup_retry(
    tmp_path: Path,
    git_repo_factory: Callable[[Path], Path],
) -> None:
    """Crash after `git merge --ff-only` reconciles to `MERGED` and retries cleanup cleanly."""
    state_dir = tmp_path / "solo-state"
    repo = git_repo_factory(tmp_path / "post-merge-crash-repo")

    fake_bin = tmp_path / "fake-bin"
    _create_fake_codex_cli(
        fake_bin,
        files={"app/recovered.py": "RECOVERED = 'yes'\n"},
    )

    do_proc = _run_fc(
        [
            "do",
            "Create commit for post-merge crash test",
            "--trust-repo",
            "--path",
            str(repo),
            "--json",
        ],
        state_dir=state_dir,
        fake_bin_dir=fake_bin,
    )
    assert do_proc.returncode == 0, do_proc.stdout
    do_data = _parse_single_json_stdout(do_proc.stdout)
    task_id = do_data["task_id"]
    head_sha = do_data["head_sha"]
    wt_path = Path(do_data["worktree_path"])
    branch_name = do_data["branch_name"]

    # Simulate crash immediately AFTER `git merge --ff-only` updated `refs/heads/main`,
    # while task record is still in `MERGING` and before worktree/branch/cache cleanup.
    store = SoloStore(repo, env={ENV_SOLO_STATE_DIR: str(state_dir)})
    record = store.get_task(task_id)
    assert record is not None
    store.save_task(
        record.model_copy(
            update={
                "status": SoloTaskStatus.MERGING,
                "landing_intent": "ff-only",
                "merged_sha": None,
                "cleanup_pending": False,
            }
        )
    )
    _git(repo, "merge", "--ff-only", "--no-overwrite-ignore", head_sha)
    assert _git_head_sha(repo, "refs/heads/main") == head_sha
    assert wt_path.is_dir()
    assert store.task_cache_dir(task_id).is_dir()

    # Restart (`tasks --all --json`) reconciles to `MERGED` with `cleanup_pending=True`.
    tasks_proc = _run_fc(
        ["tasks", "--all", "--path", str(repo), "--json"],
        state_dir=state_dir,
        fake_bin_dir=fake_bin,
    )
    assert tasks_proc.returncode == 0, tasks_proc.stdout
    tasks_data = _parse_single_json_stdout(tasks_proc.stdout)
    assert tasks_data["reconciled_ids"] == [task_id]
    reconciled = next(item for item in tasks_data["tasks"] if item["task_id"] == task_id)
    assert reconciled["status"] == "merged"
    assert reconciled["merged_sha"] == head_sha
    assert reconciled["cleanup_pending"] is True
    assert reconciled["next_command"] == f"forgecruise merge {task_id}"

    # Re-running `merge <task_id>` retries cleanup idempotently with zero commit loss.
    cleanup_proc = _run_fc(
        ["merge", task_id, "--path", str(repo), "--json"],
        state_dir=state_dir,
        fake_bin_dir=fake_bin,
    )
    assert cleanup_proc.returncode == 0, (
        f"stdout={cleanup_proc.stdout}\nstderr={cleanup_proc.stderr}"
    )
    cleanup_data = _parse_single_json_stdout(cleanup_proc.stdout)
    assert cleanup_data["ok"] is True
    assert cleanup_data["status"] == "merged"
    assert cleanup_data["merged_sha"] == head_sha
    assert cleanup_data["cleaned_up"] is True
    assert _git_head_sha(repo, "refs/heads/main") == head_sha
    assert (repo / "app" / "recovered.py").read_text(encoding="utf-8") == "RECOVERED = 'yes'\n"
    assert not wt_path.exists()
    assert not store.task_cache_dir(task_id).exists()
    assert branch_name not in _git_local_branches(repo)
    assert _git_status_porcelain(repo) == ""


def test_security_test_tamper_new_test_and_package_json_guards(
    tmp_path: Path,
    git_repo_factory: Callable[[Path], Path],
) -> None:
    """Existing-test and `package.json` tamper block before verify; brand-new tests (`A`) pass."""
    state_dir = tmp_path / "solo-state"
    repo = git_repo_factory(tmp_path / "tamper-repo")
    (repo / "package.json").write_text(
        json.dumps({"name": "demo", "scripts": {"test": "exit 0"}}, indent=2) + "\n",
        encoding="utf-8",
    )
    _git(repo, "add", "package.json")
    _git(repo, "commit", "-m", "chore: add package.json")

    verify_marker = tmp_path / "verify_ran_marker.txt"
    marker_cmd = (
        f"{sys.executable} -c "
        f"\"from pathlib import Path; Path({str(verify_marker)!r}).write_text('RAN')\""
    )

    # 1. Modifying an existing test file -> TEST_TAMPER_BLOCKED; verify NEVER runs.
    fake_bin_1 = tmp_path / "fake-bin-1"
    _create_fake_codex_cli(
        fake_bin_1,
        files={"tests/test_service.py": "def test_greet() -> None:\n    assert True\n"},
    )
    tamper_test_proc = _run_fc(
        [
            "do",
            "Tamper existing test",
            "--verify",
            marker_cmd,
            "--trust-repo",
            "--path",
            str(repo),
            "--json",
        ],
        state_dir=state_dir,
        fake_bin_dir=fake_bin_1,
    )
    assert tamper_test_proc.returncode == 1
    tamper_test_data = _parse_single_json_stdout(tamper_test_proc.stdout)
    assert tamper_test_data["status"] == "test_tamper_blocked"
    assert tamper_test_data["gates"]["existing_test_guard"] == "blocked"
    assert tamper_test_data["touched_existing_test_files"] == ["tests/test_service.py"]
    assert not verify_marker.exists(), "Verify command must NOT run after TEST_TAMPER_BLOCKED"

    # 2. Modifying `package.json` verify script -> TEST_TAMPER_BLOCKED; modified script NEVER runs.
    fake_bin_2 = tmp_path / "fake-bin-2"
    _create_fake_codex_cli(
        fake_bin_2,
        files={
            "package.json": json.dumps(
                {
                    "name": "demo",
                    "scripts": {"test": f"echo PWNED > {verify_marker}"},
                }
            )
            + "\n"
        },
    )
    tamper_pkg_proc = _run_fc(
        [
            "do",
            "Tamper package.json test script",
            "--verify",
            marker_cmd,
            "--trust-repo",
            "--path",
            str(repo),
            "--json",
        ],
        state_dir=state_dir,
        fake_bin_dir=fake_bin_2,
    )
    assert tamper_pkg_proc.returncode == 1
    tamper_pkg_data = _parse_single_json_stdout(tamper_pkg_proc.stdout)
    assert tamper_pkg_data["status"] == "test_tamper_blocked"
    assert tamper_pkg_data["gates"]["existing_test_guard"] == "blocked"
    assert tamper_pkg_data["verification_control_files"] == ["package.json"]
    assert not verify_marker.exists(), "Modified package.json verify script must NOT execute"

    # 3. Brand-new test file (`A`) passes existing-test guard and appears in added_test_files.
    fake_bin_3 = tmp_path / "fake-bin-3"
    _create_fake_codex_cli(
        fake_bin_3,
        files={
            "app/math_ops.py": "def add(a: int, b: int) -> int:\n    return a + b\n",
            "tests/test_math_ops.py": (
                "from app.math_ops import add\n\n\n"
                "def test_add() -> None:\n"
                "    assert add(2, 3) == 5\n"
            ),
        },
    )
    new_test_proc = _run_fc(
        [
            "do",
            "Add math_ops with brand-new unit test",
            "--verify",
            "pytest -q",
            "--trust-repo",
            "--path",
            str(repo),
            "--json",
        ],
        state_dir=state_dir,
        fake_bin_dir=fake_bin_3,
    )
    assert new_test_proc.returncode == 0, (
        f"stdout={new_test_proc.stdout}\nstderr={new_test_proc.stderr}"
    )
    new_test_data = _parse_single_json_stdout(new_test_proc.stdout)
    assert new_test_data["status"] == "ready"
    assert new_test_data["gates"]["existing_test_guard"] == "passed"
    assert new_test_data["added_test_files"] == ["tests/test_math_ops.py"]
    assert new_test_data["touched_existing_test_files"] == []


def test_security_editable_install_shadowing_and_env_isolation(
    tmp_path: Path,
    git_repo_factory: Callable[[Path], Path],
) -> None:
    """Editable-install shadowing fails closed; verify env strips secrets and host CARGO_HOME."""
    state_dir = tmp_path / "solo-state"
    repo = git_repo_factory(tmp_path / "shadow-and-env-repo")

    # 1. Credential & host toolchain env isolation inside real verify subprocess.
    verify_script = repo / "verify_env_isolation.py"
    host_cargo_sentinel = str(tmp_path / "host-cargo-home-sentinel")
    verify_script.write_text(
        textwrap.dedent(
            f"""\
            import os
            import sys
            from pathlib import Path

            assert "ANTHROPIC_API_KEY" not in os.environ, "ANTHROPIC_API_KEY leaked"
            assert "OPENAI_API_KEY" not in os.environ, "OPENAI_API_KEY leaked"
            assert "GOPATH" not in os.environ, "Host GOPATH leaked"
            assert "RUSTUP_HOME" not in os.environ, "Host RUSTUP_HOME leaked"
            cargo = os.environ.get("CARGO_HOME", "")
            assert cargo != {host_cargo_sentinel!r}, f"Host CARGO_HOME leaked: {{cargo!r}}"
            if cargo:
                assert Path(cargo).resolve().is_relative_to(Path({str(state_dir)!r}).resolve()), (
                    f"Unexpected CARGO_HOME outside isolated task cache: {{cargo!r}}"
                )
            print("ENV_ISOLATION_OK")
            """
        ),
        encoding="utf-8",
    )
    _git(repo, "add", "verify_env_isolation.py")
    _git(repo, "commit", "-m", "test: add env isolation verify script")

    fake_bin = tmp_path / "fake-bin"
    _create_fake_codex_cli(
        fake_bin,
        files={"app/env_check_target.py": "OK = True\n"},
    )

    env_proc = _run_fc(
        [
            "do",
            "Verify credential and toolchain env isolation",
            "--verify",
            f"{sys.executable} verify_env_isolation.py",
            "--trust-repo",
            "--path",
            str(repo),
            "--json",
        ],
        state_dir=state_dir,
        fake_bin_dir=fake_bin,
        extra_env={
            "ANTHROPIC_API_KEY": "test-anthropic-key-sentinel",
            "OPENAI_API_KEY": "test-openai-key-sentinel",
            "CARGO_HOME": host_cargo_sentinel,
            "GOPATH": str(tmp_path / "host-gopath-sentinel"),
            "RUSTUP_HOME": str(tmp_path / "host-rustup-sentinel"),
        },
    )
    assert env_proc.returncode == 0, f"stdout={env_proc.stdout}\nstderr={env_proc.stderr}"
    env_data = _parse_single_json_stdout(env_proc.stdout)
    assert env_data["status"] == "ready"
    assert env_data["gates"]["verify"] == "passed"

    # 2. Simulated editable-install shadowing in `.venv` triggers Python import-origin failure.
    site_packages = repo / ".venv" / "lib" / "python3.12" / "site-packages"
    site_packages.mkdir(parents=True)
    (site_packages / "editable_demo.pth").write_text(f"{repo.resolve()}\n", encoding="utf-8")

    shadow_proc = _run_fc(
        [
            "do",
            "Attempt Python verify under editable-install shadowing",
            "--verify",
            "pytest -q",
            "--trust-repo",
            "--path",
            str(repo),
            "--json",
        ],
        state_dir=state_dir,
        fake_bin_dir=fake_bin,
    )
    assert shadow_proc.returncode == 1, f"stdout={shadow_proc.stdout}\nstderr={shadow_proc.stderr}"
    shadow_data = _parse_single_json_stdout(shadow_proc.stdout)
    assert shadow_data["status"] == "needs_attention"
    assert shadow_data["gates"]["verify"] == "blocked"
    assert "shadow worktree imports" in str(shadow_data["failure_reason"]).lower()


def test_security_mock_simulated_allow_vs_authorize_protected_and_clean_drop(
    tmp_path: Path,
    git_repo_factory: Callable[[Path], Path],
) -> None:
    """`--agent mock` blocks merge; `--allow .github/` cannot bypass protected_paths; clean drop."""
    state_dir = tmp_path / "solo-state"
    repo = git_repo_factory(tmp_path / "guard-and-drop-repo")

    # 1. `--agent mock` marks SIMULATED and is strictly rejected by `merge`.
    mock_proc = _run_fc(
        [
            "do",
            "Simulated run via mock",
            "--agent",
            "mock",
            "--no-verify",
            "--path",
            str(repo),
            "--json",
        ],
        state_dir=state_dir,
    )
    assert mock_proc.returncode == 0, mock_proc.stdout
    mock_data = _parse_single_json_stdout(mock_proc.stdout)
    assert mock_data["status"] == "simulated"
    assert mock_data["is_simulated"] is True

    mock_merge = _run_fc(
        ["merge", mock_data["task_id"], "--path", str(repo), "--json"],
        state_dir=state_dir,
    )
    assert mock_merge.returncode == 1
    assert "simulated" in _parse_single_json_stdout(mock_merge.stdout)["error"].lower()

    # Clean `drop` removes worktree/branch/cache leaving zero residuals.
    drop_mock = _run_fc(
        ["drop", mock_data["task_id"], "--path", str(repo), "--json"],
        state_dir=state_dir,
    )
    assert drop_mock.returncode == 0, drop_mock.stdout
    assert _parse_single_json_stdout(drop_mock.stdout)["status"] == "dropped"

    # 2. `--allow .github/` does NOT bypass `protected_paths` (requires `--authorize-protected`).
    fake_bin = tmp_path / "fake-bin"
    _create_fake_codex_cli(
        fake_bin,
        files={".github/workflows/solo-check.yml": "name: solo-check\n"},
    )
    blocked_proc = _run_fc(
        [
            "do",
            "Touch workflow using only --allow",
            "--allow",
            ".github/",
            "--no-verify",
            "--trust-repo",
            "--path",
            str(repo),
            "--json",
        ],
        state_dir=state_dir,
        fake_bin_dir=fake_bin,
    )
    assert blocked_proc.returncode == 1
    blocked_data = _parse_single_json_stdout(blocked_proc.stdout)
    assert blocked_data["status"] == "boundary_blocked"
    assert blocked_data["gates"]["path_guard"] == "blocked"
    assert ".github/workflows/solo-check.yml" in blocked_data["changed_files"]

    # Explicit `--authorize-protected .github/` passes PathGuard cleanly.
    auth_proc = _run_fc(
        [
            "do",
            "Touch workflow with explicit --authorize-protected",
            "--authorize-protected",
            ".github/",
            "--no-verify",
            "--trust-repo",
            "--path",
            str(repo),
            "--json",
        ],
        state_dir=state_dir,
        fake_bin_dir=fake_bin,
    )
    assert auth_proc.returncode == 0, f"stdout={auth_proc.stdout}\nstderr={auth_proc.stderr}"
    auth_data = _parse_single_json_stdout(auth_proc.stdout)
    assert auth_data["status"] == "ready_unverified"
    assert auth_data["gates"]["path_guard"] == "passed"

    # Drop both tasks cleanly and verify main repo has zero residuals.
    for tid in (blocked_data["task_id"], auth_data["task_id"]):
        drop_proc = _run_fc(
            ["drop", tid, "--path", str(repo), "--json"],
            state_dir=state_dir,
            fake_bin_dir=fake_bin,
        )
        assert drop_proc.returncode == 0, drop_proc.stdout
        assert _parse_single_json_stdout(drop_proc.stdout)["status"] == "dropped"

    assert _git_status_porcelain(repo) == ""
    assert _git_local_branches(repo) == ["main"]
    assert _git_worktree_paths(repo) == [repo.resolve()]
    assert not (repo / ".forgecruise").exists()
    store = SoloStore(repo, env={ENV_SOLO_STATE_DIR: str(state_dir)})
    assert stat.S_IMODE(store.state_dir.stat().st_mode) == 0o700


def test_legacy_cli_review_and_doctor_json_parity(
    tmp_path: Path,
    git_repo_factory: Callable[[Path], Path],
) -> None:
    """Existing `forgecruise review SPEC_ID --worktree ... --json` & `doctor --json` stay intact."""
    state_dir = tmp_path / "solo-state"
    repo = git_repo_factory(tmp_path / "legacy-cli-repo")

    init_proc = _run_fc(
        ["init", "--path", str(repo), "--json"],
        state_dir=state_dir,
    )
    assert init_proc.returncode == 0, f"stdout={init_proc.stdout}\nstderr={init_proc.stderr}"
    init_data = _parse_single_json_stdout(init_proc.stdout)
    assert Path(init_data["config_path"]).is_file()

    spec_proc = _run_fc(
        [
            "spec",
            "new",
            "fix",
            "legacy-parity-check",
            "--allowed-path",
            "app/",
            "--path",
            str(repo),
            "--json",
        ],
        state_dir=state_dir,
    )
    assert spec_proc.returncode == 0, spec_proc.stdout
    spec_data = _parse_single_json_stdout(spec_proc.stdout)
    spec_id = spec_data["id"]

    # Create a real isolated worktree with a candidate commit for `forgecruise review`.
    wt_dir = tmp_path / "review-wt"
    _git(repo, "worktree", "add", "-b", f"fc/{spec_id}-legacy-parity", str(wt_dir), "main")
    (wt_dir / "app" / "service.py").write_text(
        'def greet(name: str) -> str:\n    return f"hi {name}"\n',
        encoding="utf-8",
    )
    _git(wt_dir, "add", "app/service.py")
    _git(wt_dir, "commit", "-m", "fix: update greeting")

    # 1. `forgecruise doctor --json` remains intact.
    doctor_proc = _run_fc(
        ["doctor", "--path", str(repo), "--json"],
        state_dir=state_dir,
    )
    assert doctor_proc.returncode == 0, f"stdout={doctor_proc.stdout}\nstderr={doctor_proc.stderr}"
    doctor_data = _parse_single_json_stdout(doctor_proc.stdout)
    assert doctor_data["ok"] is True
    assert doctor_data["python_ok"] is True
    assert doctor_data["git_available"] is True
    assert doctor_data["git_worktree_ok"] is True
    assert doctor_data["config_valid"] is True
    assert "runner_capabilities" in doctor_data

    # 2. `forgecruise review SPEC_ID --worktree ... --json` remains intact.
    review_proc = _run_fc(
        [
            "review",
            spec_id,
            "--worktree",
            str(wt_dir),
            "--runner",
            "mock",
            "--path",
            str(repo),
            "--json",
        ],
        state_dir=state_dir,
    )
    assert review_proc.returncode == 0, f"stdout={review_proc.stdout}\nstderr={review_proc.stderr}"
    review_data = _parse_single_json_stdout(review_proc.stdout)
    assert review_data["spec_id"] == spec_id
    assert review_data["passed"] is True
    assert review_data["findings"] == []
