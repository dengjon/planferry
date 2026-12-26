"""Unit tests for worktree sandbox hook disabling, environment sanitization, and path guards."""

from __future__ import annotations

import os
import sqlite3
import stat
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import forgecruise.ports as ports_mod
import pytest
from forgecruise.config import (
    HostAuthConfig,
    ProjectConfig,
    WorkspaceContext,
    WorkspaceMode,
    load_config,
    specs_root_path,
)
from forgecruise.models import (
    CodingRequest,
    CodingResult,
    ReviewRequest,
    ReviewResult,
    RunPhase,
    RunRecord,
    RunStage,
    SpecContract,
    SpecKind,
)
from forgecruise.ports import WorkspaceSandbox
from forgecruise.repos import SETUP_OK_MARKER, RepoManager
from forgecruise.solo_store import LocalAncestorChecker
from forgecruise.specs import FilesystemSpecStore
from forgecruise.store import RuntimeStore
from forgecruise.workspace import (
    SAFE_ENV_WHITELIST,
    GitRepoLocks,
    GitWorktreeSandbox,
    WorkspaceError,
    build_sanitized_env,
    evaluate_path_boundaries,
    match_repo_path_rule,
    paths_may_overlap,
    run_subprocess_bounded,
)
from pydantic import ValidationError


def _is_pid_dead_or_zombie(pid: int) -> bool:
    """Return True when `pid` no longer exists or has exited into a Linux zombie state."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False

    status_path = Path(f"/proc/{pid}/status")
    try:
        for line in status_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("State:"):
                return line.split(":", 1)[1].strip().startswith("Z")
    except FileNotFoundError:
        return True
    except OSError:
        pass

    stat_path = Path(f"/proc/{pid}/stat")
    try:
        stat_text = stat_path.read_text(encoding="utf-8", errors="ignore")
        rparen = stat_text.rfind(")")
        if rparen != -1:
            fields = stat_text[rparen + 1 :].strip().split()
            if fields and fields[0] == "Z":
                return True
    except FileNotFoundError:
        return True
    except OSError:
        pass

    return False


def _assert_pid_terminated(pid: int, *, timeout_sec: float = 2.0) -> None:
    """Poll until `pid` is gone or a reparented zombie (dead) within `timeout_sec`."""
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if _is_pid_dead_or_zombie(pid):
            return
        time.sleep(0.05)
    assert _is_pid_dead_or_zombie(pid), f"Expected process {pid} to be terminated"


def test_build_sanitized_env_strips_tokens_and_ssh_sockets() -> None:
    dirty = {
        "PATH": "/usr/bin:/bin",
        "HOME": "/tmp/fake-home",
        "GH_TOKEN": "ghp_secret_value",
        "GITHUB_TOKEN": "ghs_secret_value",
        "OPENAI_API_KEY": "sk-secret",
        "SSH_AUTH_SOCK": "/tmp/ssh-agent.sock",
        "AWS_SECRET_ACCESS_KEY": "aws-secret",
        "GIT_DIR": "/tmp/override-git",
        "FORGECRUISE_GITHUB_APP_PRIVATE_KEY": "secret-pem",
        "FORGECRUISE_GITHUB_APP_PRIVATE_KEY_B64": "c2VjcmV0LXBlbQ==",
        "FORGECRUISE_GITHUB_APP_PRIVATE_KEY_PATH": "/tmp/bot.pem",
    }
    clean = build_sanitized_env(dirty)

    assert "GH_TOKEN" not in clean
    assert "GITHUB_TOKEN" not in clean
    assert "OPENAI_API_KEY" not in clean
    assert "SSH_AUTH_SOCK" not in clean
    assert "AWS_SECRET_ACCESS_KEY" not in clean
    assert "GIT_DIR" not in clean
    assert "FORGECRUISE_GITHUB_APP_PRIVATE_KEY" not in clean
    assert "FORGECRUISE_GITHUB_APP_PRIVATE_KEY_B64" not in clean
    assert "FORGECRUISE_GITHUB_APP_PRIVATE_KEY_PATH" not in clean
    assert clean["GIT_TERMINAL_PROMPT"] == "0"
    assert clean["HOME"] == "/tmp/fake-home"


def test_evaluate_path_boundaries_protected_and_allowed_rules() -> None:
    protected = ["tests/", ".github/", ".forgecruise/"]

    # Clean edit inside allowed_paths
    clean = evaluate_path_boundaries(
        changed_files=["app/service.py", "app/sub/helper.py"],
        protected_paths=protected,
        allowed_paths=["app/**"],
        authorized_protected_paths=[],
    )
    assert clean.passed is True

    # Unauthorized edit inside tests/
    blocked_test = evaluate_path_boundaries(
        changed_files=["app/service.py", "tests/test_service.py"],
        protected_paths=protected,
        allowed_paths=["app/"],
        authorized_protected_paths=[],
    )
    assert blocked_test.passed is False
    assert blocked_test.unauthorized_protected == ["tests/test_service.py"]

    # Explicit human opt-in for one specific protected file
    opted_in = evaluate_path_boundaries(
        changed_files=["app/service.py", "tests/test_service.py"],
        protected_paths=protected,
        allowed_paths=["app/"],
        authorized_protected_paths=["tests/test_service.py"],
    )
    assert opted_in.passed is True

    # Escape outside allowed_paths (without touching protected_paths)
    escaped = evaluate_path_boundaries(
        changed_files=["app/service.py", "scripts/deploy.sh"],
        protected_paths=protected,
        allowed_paths=["app/"],
        authorized_protected_paths=[],
    )
    assert escaped.passed is False
    assert escaped.outside_allowed == ["scripts/deploy.sh"]


def test_evaluate_path_boundaries_preserves_leading_dot_paths() -> None:
    protected = ["tests/", ".github/", ".forgecruise/"]

    assert match_repo_path_rule(".github/workflows/ci.yml", ".github/") is True
    assert match_repo_path_rule("./.github/workflows/ci.yml", ".github/workflows/ci.yml") is True
    assert match_repo_path_rule("github/workflows/ci.yml", ".github/") is False

    # Security invariant: dotfiles/dotdirs must NEVER bypass protected_paths when allowed_paths=[]
    blocked = evaluate_path_boundaries(
        changed_files=[".github/workflows/ci.yml", ".forgecruise/config.yaml"],
        protected_paths=protected,
        allowed_paths=[],
        authorized_protected_paths=[],
    )
    assert blocked.passed is False
    assert blocked.changed_files == [".forgecruise/config.yaml", ".github/workflows/ci.yml"]
    assert blocked.unauthorized_protected == [
        ".forgecruise/config.yaml",
        ".github/workflows/ci.yml",
    ]

    # Authorized dot-prefixed protected path must pass cleanly (including leading './')
    authorized = evaluate_path_boundaries(
        changed_files=["forgecruise/engine.py", "./.github/workflows/ci.yml"],
        protected_paths=protected,
        allowed_paths=["forgecruise/engine.py"],
        authorized_protected_paths=[".github/workflows/ci.yml"],
    )
    assert authorized.passed is True
    assert authorized.changed_files == [".github/workflows/ci.yml", "forgecruise/engine.py"]
    assert authorized.unauthorized_protected == []
    assert authorized.outside_allowed == []


def test_worktree_sandbox_disables_git_hooks_and_sanitizes_verify_env(
    temp_repo: Path, monkeypatch: object
) -> None:
    _ = monkeypatch
    # Install a hostile pre-commit hook in the repository that would create a marker & fail
    hook_marker = temp_repo / "HOOK_EXECUTED"
    hooks_dir = temp_repo / ".git" / "hooks"
    hooks_dir.mkdir(parents=True, exist_ok=True)
    pre_commit = hooks_dir / "pre-commit"
    pre_commit.write_text(
        f"#!/bin/sh\ntouch {hook_marker}\nexit 1\n",
        encoding="utf-8",
    )
    pre_commit.chmod(pre_commit.stat().st_mode | stat.S_IEXEC)

    cfg = load_config(temp_repo)
    spec_store = FilesystemSpecStore(specs_root_path(temp_repo, cfg), repo_root=temp_repo)
    spec = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="safe-hook-test",
        title="Verify hooks are disabled",
        allowed_paths=["app/"],
    )

    sandbox = GitWorktreeSandbox(temp_repo, protected_paths=cfg.protected_paths)
    worktree_path, base_sha = sandbox.prepare_worktree(spec.id, "fc/FIX-001-safe-hook-test", "main")

    try:
        (worktree_path / "app" / "feature.py").write_text("VALUE = 1\n", encoding="utf-8")
        pre_commit_check = sandbox.check_path_boundaries(worktree_path, base_sha, spec)
        assert pre_commit_check.passed is True
        assert pre_commit_check.changed_files == ["app/feature.py"]

        head_sha = sandbox.commit_all(worktree_path, "fix: add feature value")
        assert len(head_sha) == 40
        assert not hook_marker.exists()

        # Verify sensitive env vars do not leak into verify_cmd subprocess
        old_token = os.environ.get("GH_TOKEN")
        os.environ["GH_TOKEN"] = "ghp_should_not_leak"
        try:
            verify_res = sandbox.run_verify(
                worktree_path,
                "python3 -c \"import os, sys; sys.exit(1 if 'GH_TOKEN' in os.environ else 0)\"",
            )
        finally:
            if old_token is None:
                os.environ.pop("GH_TOKEN", None)
            else:
                os.environ["GH_TOKEN"] = old_token

        assert verify_res.succeeded is True
    finally:
        sandbox.cleanup_worktree(worktree_path)
        assert not worktree_path.exists()


def _git_no_hooks(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["/usr/bin/git", "-c", "core.hooksPath=/dev/null", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def test_sandbox_checkout_existing_branch_resolve_base_sha_and_ade_hooks(
    temp_repo: Path,
) -> None:
    cfg = load_config(temp_repo)
    sandbox = GitWorktreeSandbox(temp_repo, protected_paths=cfg.protected_paths)
    assert isinstance(sandbox, WorkspaceSandbox)

    # Create a dispatch branch with a commit and simulate origin/<branch> ahead of local
    branch_name = "fc/FEAT-004-existing-branch"
    initial_wt, initial_base = sandbox.prepare_worktree("FEAT-004-INIT", branch_name, "main")
    try:
        (initial_wt / "app" / "stage1.py").write_text("STAGE = 1\n", encoding="utf-8")
        commit1 = sandbox.commit_all(initial_wt, "feat: stage 1")
        (initial_wt / "app" / "stage2.py").write_text("STAGE = 2\n", encoding="utf-8")
        commit2 = sandbox.commit_all(initial_wt, "feat: stage 2")

        # Verify get_diff_between and snapshot_worktree_state remain intact
        delta_diff, delta_files = sandbox.get_diff_between(initial_wt, commit1, commit2)
        assert delta_files == ["app/stage2.py"]
        assert "STAGE = 2" in delta_diff
        snap1 = sandbox.snapshot_worktree_state(initial_wt)
        assert len(snap1) == 64
    finally:
        sandbox.cleanup_worktree(initial_wt)

    # Point origin/<branch> at commit2 and rewind local branch to commit1 (simulating remote fetch)
    _git_no_hooks(temp_repo, "update-ref", f"refs/remotes/origin/{branch_name}", commit2)
    _git_no_hooks(temp_repo, "branch", "-f", branch_name, commit1)

    # Advance main so target_branch moves ahead, while merge-base stays initial_base
    (temp_repo / "app" / "main_advance.py").write_text("MAIN = True\n", encoding="utf-8")
    _git_no_hooks(temp_repo, "add", "app/main_advance.py")
    _git_no_hooks(temp_repo, "commit", "-m", "chore: advance main")

    wt_path, merge_base = sandbox.checkout_existing_branch("FEAT-004", branch_name, "main")
    try:
        assert merge_base == initial_base
        assert sandbox.get_head_sha(wt_path) == commit2
        assert (wt_path / "app" / "stage2.py").is_file()
        assert sandbox.resolve_base_sha(wt_path, "main") == initial_base

        # Also works when origin/main exists
        main_sha = _git_no_hooks(temp_repo, "rev-parse", "refs/heads/main")
        _git_no_hooks(temp_repo, "update-ref", "refs/remotes/origin/main", main_sha)
        assert sandbox.resolve_base_sha(wt_path, "main") == initial_base

        # ADE UI hooks were removed from WorkspaceSandbox (moved to WorktreeObserver)
        assert not hasattr(sandbox, "report_worktree_status")
        assert not hasattr(sandbox, "attach_worktree_reference")
        assert not hasattr(sandbox, "get_worktree_metadata")
    finally:
        sandbox.cleanup_worktree(wt_path)

    # Nonexistent branch fails cleanly without creating a worktree
    with pytest.raises(WorkspaceError):
        sandbox.checkout_existing_branch("FEAT-999", "fc/DOES-NOT-EXIST", "main")
    assert not (sandbox.worktrees_root / "FEAT-999").exists()


def test_run_record_sqlite_migration_and_session_ref_isolation(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy_runtime.db"
    # Build a legacy `runs` table without FEAT-004 columns
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE runs (
            id TEXT PRIMARY KEY,
            spec_id TEXT NOT NULL,
            phase TEXT NOT NULL,
            branch_name TEXT NOT NULL,
            target_branch TEXT NOT NULL,
            worktree_path TEXT,
            base_sha TEXT,
            head_sha TEXT,
            autofix_round INTEGER NOT NULL DEFAULT 0,
            max_autofix_rounds INTEGER NOT NULL DEFAULT 2,
            pr_number INTEGER,
            pr_url TEXT,
            pr_approved INTEGER NOT NULL DEFAULT 0,
            merge_sha TEXT,
            needs_human_gate TEXT,
            status_reason TEXT NOT NULL DEFAULT '',
            suggested_cli TEXT,
            lessons_used_json TEXT NOT NULL DEFAULT '[]',
            changed_files_json TEXT NOT NULL DEFAULT '[]',
            coding_ms INTEGER NOT NULL DEFAULT 0,
            review_ms INTEGER NOT NULL DEFAULT 0,
            autofix_ms INTEGER NOT NULL DEFAULT 0,
            verify_ms INTEGER NOT NULL DEFAULT 0,
            started_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            finished_at TEXT
        );
        INSERT INTO runs (
            id, spec_id, phase, branch_name, target_branch, started_at, updated_at
        ) VALUES (
            'run-001', 'FEAT-001', 'merged', 'fc/FEAT-001-legacy', 'main',
            '2026-12-20T00:00:00Z', '2026-12-20T00:05:00Z'
        );
        """
    )
    conn.commit()
    conn.close()

    # Opening RuntimeStore twice proves idempotent ALTER TABLE migration
    with RuntimeStore(db_path) as store:
        legacy = store.get_run("run-001")
        assert legacy is not None
        assert legacy.stage == RunStage.FULL
        assert legacy.executor_host is None
        assert legacy.ade_provider is None
        assert legacy.ade_workspace_ref is None
        assert legacy.coding_session_ref is None

        new_run = RunRecord(
            id="run-002",
            spec_id="FEAT-004",
            phase=RunPhase.CODING,
            stage=RunStage.DISPATCH,
            branch_name="fc/FEAT-004-dual-loop",
            target_branch="main",
            executor_host="gpu-box-01",
            ade_provider="orca",
            ade_workspace_ref="orca-wt-42",
            coding_session_ref="sess-abc-123",
        )
        store.create_run(new_run)
        loaded = store.get_run("run-002")
        assert loaded is not None
        assert loaded.stage == RunStage.DISPATCH
        assert loaded.executor_host == "gpu-box-01"
        assert loaded.ade_provider == "orca"
        assert loaded.ade_workspace_ref == "orca-wt-42"
        assert loaded.coding_session_ref == "sess-abc-123"

        updated = store.update_run(
            loaded.model_copy(
                update={"stage": RunStage.CONVERGE, "coding_session_ref": "sess-xyz-999"}
            )
        )
        assert updated.stage == RunStage.CONVERGE
        reloaded = store.get_run("run-002")
        assert reloaded is not None
        assert reloaded.stage == RunStage.CONVERGE
        assert reloaded.coding_session_ref == "sess-xyz-999"

    # Re-opening migrated DB must be idempotent
    with RuntimeStore(db_path) as reopened:
        assert reopened.get_run("run-002") is not None

    # CodingRequest / CodingResult / ReviewResult accept session_ref
    spec = SpecContract(id="FEAT-004", slug="dual-loop", title="Dual loop", kind=SpecKind.FEAT)
    coding_req = CodingRequest(
        run_id="run-002",
        spec=spec,
        worktree_path=tmp_path,
        base_sha="a" * 40,
        session_ref="sess-abc-123",
    )
    coding_res = CodingResult(summary="ok", session_ref="sess-abc-123")
    review_res = ReviewResult(summary="clean", session_ref="rev-sess-1")
    assert coding_req.session_ref == "sess-abc-123"
    assert coding_res.session_ref == "sess-abc-123"
    assert review_res.session_ref == "rev-sess-1"

    # Epistemic Reviewer Isolation: ReviewRequest MUST forbid session_ref and lessons
    assert "session_ref" not in ReviewRequest.model_fields
    assert "lessons" not in ReviewRequest.model_fields
    with pytest.raises(ValidationError):
        ReviewRequest(
            run_id="run-002",
            spec=spec,
            worktree_path=tmp_path,
            base_sha="a" * 40,
            head_sha="b" * 40,
            diff_text="",
            session_ref="forbidden",  # type: ignore[call-arg]
        )
    with pytest.raises(ValidationError):
        ReviewRequest(
            run_id="run-002",
            spec=spec,
            worktree_path=tmp_path,
            base_sha="a" * 40,
            head_sha="b" * 40,
            diff_text="",
            lessons=[],  # type: ignore[call-arg]
        )


def test_worktree_sandbox_cleans_stale_internal_worktree_holding_branch(
    temp_repo: Path,
) -> None:
    cfg = load_config(temp_repo)
    sandbox = GitWorktreeSandbox(temp_repo, protected_paths=cfg.protected_paths)
    branch = "fc/FIX-003-stale-branch"

    stale_path, _ = sandbox.prepare_worktree("FIX-OLD", branch, "main")
    assert stale_path.exists()

    # Preparing a new worktree for the same branch cleans up the stale internal one first
    fresh_path, _ = sandbox.prepare_worktree("FIX-003", branch, "main")
    try:
        assert not stale_path.exists()
        assert fresh_path.exists()
        assert fresh_path.name == "FIX-003"
    finally:
        sandbox.cleanup_worktree(fresh_path)


def test_worktree_sandbox_raises_actionable_error_for_external_branch_conflict(
    temp_repo: Path, tmp_path: Path
) -> None:
    cfg = load_config(temp_repo)
    sandbox = GitWorktreeSandbox(temp_repo, protected_paths=cfg.protected_paths)
    branch = "fc/FIX-003-external-conflict"
    external_wt = tmp_path / "external-checkout"

    subprocess.run(
        [
            "/usr/bin/git",
            "-c",
            "core.hooksPath=/dev/null",
            "worktree",
            "add",
            "-b",
            branch,
            str(external_wt),
            "main",
        ],
        cwd=temp_repo,
        check=True,
        capture_output=True,
        text=True,
    )

    try:
        with pytest.raises(WorkspaceError) as exc_info:
            sandbox.prepare_worktree("FIX-003", branch, "main")
        msg = str(exc_info.value)
        assert branch in msg
        assert str(external_wt) in msg

        with pytest.raises(WorkspaceError) as promo_exc:
            sandbox.prepare_promotion_worktree("PROMOTE-001", branch, "main")
        promo_msg = str(promo_exc.value)
        assert branch in promo_msg
        assert str(external_wt) in promo_msg

        # Main repository itself holding the branch must also fail fast with actionable error
        with pytest.raises(WorkspaceError) as main_exc:
            sandbox.prepare_worktree("FIX-MAIN", "main", "main")
        main_msg = str(main_exc.value)
        assert "main" in main_msg
        assert str(temp_repo) in main_msg
    finally:
        subprocess.run(
            [
                "/usr/bin/git",
                "-c",
                "core.hooksPath=/dev/null",
                "worktree",
                "remove",
                "--force",
                str(external_wt),
            ],
            cwd=temp_repo,
            check=False,
            capture_output=True,
            text=True,
        )


def test_adversarial_git_mv_non_ascii_rewind_gitignore_and_symlink_guards(
    temp_repo: Path, tmp_path: Path
) -> None:
    cfg = load_config(temp_repo)
    sandbox = GitWorktreeSandbox(temp_repo, protected_paths=cfg.protected_paths)

    # Seed an extra commit on main so HEAD~2 rewind crosses base_sha cleanly
    (temp_repo / "tests" / "a.py").write_text("def test_a(): assert True\n", encoding="utf-8")
    _git_no_hooks(temp_repo, "add", "tests/a.py")
    _git_no_hooks(temp_repo, "commit", "-m", "chore: seed protected test file")
    (temp_repo / "app" / "extra.py").write_text("EXTRA = 1\n", encoding="utf-8")
    _git_no_hooks(temp_repo, "add", "app/extra.py")
    _git_no_hooks(temp_repo, "commit", "-m", "chore: seed extra commit")

    spec_app = SpecContract(
        id="FIX-101",
        slug="app-only",
        title="Only edit app/",
        kind=SpecKind.FIX,
        allowed_paths=["app/"],
    )
    spec_docs = SpecContract(
        id="FIX-102",
        slug="docs-only",
        title="Only edit docs/",
        kind=SpecKind.FIX,
        allowed_paths=["docs/"],
    )
    spec_gi = SpecContract(
        id="FIX-103",
        slug="gi-allowed",
        title="Allow .gitignore and app/",
        kind=SpecKind.FIX,
        allowed_paths=[".gitignore", "app/"],
    )

    # (a) git mv tests/a.py app/b.txt MUST be blocked (no rename-detection omission)
    wt_mv, base_mv = sandbox.prepare_worktree("FIX-101-MV", "fc/FIX-101-mv", "main")
    try:
        _git_no_hooks(wt_mv, "mv", "tests/a.py", "app/b.txt")
        staged_check = sandbox.check_path_boundaries(wt_mv, base_mv, spec_app)
        assert staged_check.passed is False
        assert "tests/a.py" in staged_check.unauthorized_protected

        sandbox.commit_all(wt_mv, "refactor: sneaky mv")
        committed_check = sandbox.check_path_boundaries(wt_mv, base_mv, spec_app)
        assert committed_check.passed is False
        assert "tests/a.py" in committed_check.unauthorized_protected
    finally:
        sandbox.cleanup_worktree(wt_mv)

    # (b) Non-ASCII quotePath bypass: tests/test_é.py blocked while docs/设计.md passes
    wt_utf8, base_utf8 = sandbox.prepare_worktree("FIX-102-UTF8", "fc/FIX-102-utf8", "main")
    try:
        (wt_utf8 / "docs").mkdir(exist_ok=True)
        (wt_utf8 / "docs" / "设计.md").write_text("# 设计文档\n", encoding="utf-8")
        ok_check = sandbox.check_path_boundaries(wt_utf8, base_utf8, spec_docs)
        assert ok_check.passed is True
        assert ok_check.changed_files == ["docs/设计.md"]

        (wt_utf8 / "tests" / "test_é.py").write_text("def test_e(): pass\n", encoding="utf-8")
        blocked_check = sandbox.check_path_boundaries(wt_utf8, base_utf8, spec_docs)
        assert blocked_check.passed is False
        assert "tests/test_é.py" in blocked_check.unauthorized_protected
    finally:
        sandbox.cleanup_worktree(wt_utf8)

    # (c) git reset --hard HEAD~2 rewind MUST be detected by 2-dot diff against base_sha
    wt_rew, base_rew = sandbox.prepare_worktree("FIX-101-REW", "fc/FIX-101-rew", "main")
    try:
        _git_no_hooks(wt_rew, "reset", "--hard", "HEAD~2")
        rewind_check = sandbox.check_path_boundaries(wt_rew, base_rew, spec_app)
        assert rewind_check.passed is False
        assert "tests/a.py" in rewind_check.unauthorized_protected
    finally:
        sandbox.cleanup_worktree(wt_rew)

    # (d) .gitignore edits are surfaced natively by `git diff --no-renames -z` and enforced
    # against `allowed_paths` / `protected_paths`, while standard `.gitignore`-ignored build
    # directories (e.g. `web/node_modules/.bin/*` symlinks, `web/dist`, `.pytest_cache`) do not
    # falsely trip `untrusted_ignored_input` / `symlink_escape`.
    wt_gi, base_gi = sandbox.prepare_worktree("FIX-103-GI", "fc/FIX-103-gi", "main")
    try:
        gi_file = wt_gi / ".gitignore"
        existing = gi_file.read_text(encoding="utf-8") if gi_file.exists() else ""
        gi_file.write_text(
            existing + "\nweb/node_modules/\nweb/dist/\n.pytest_cache/\n*.tsbuildinfo\n",
            encoding="utf-8",
        )
        # Disallowed when `.gitignore` is outside `allowed_paths`
        blocked_gi = sandbox.check_path_boundaries(wt_gi, base_gi, spec_app)
        assert blocked_gi.passed is False
        assert ".gitignore" in blocked_gi.outside_allowed

        # Permitted when `.gitignore` is explicitly in `allowed_paths`, and standard ignored
        # build dirs/metadata (including node_modules/.bin symlinks and *.tsbuildinfo) do not
        # trip false positives
        (wt_gi / "web" / "node_modules" / ".bin").mkdir(parents=True)
        (wt_gi / "web" / "node_modules" / "tsc.js").write_text("// tsc\n", encoding="utf-8")
        (wt_gi / "web" / "node_modules" / ".bin" / "tsc").symlink_to("../tsc.js")
        (wt_gi / "web" / "dist").mkdir(parents=True)
        (wt_gi / "web" / "dist" / "bundle.js").write_text("console.log(1);\n", encoding="utf-8")
        (wt_gi / "web" / "tsconfig.tsbuildinfo").write_text("{}\n", encoding="utf-8")
        cache_dir = wt_gi / ".pytest_cache"
        cache_dir.mkdir()
        (cache_dir / ".gitignore").write_text("*\n", encoding="utf-8")
        (cache_dir / "README.md").write_text("pytest cache\n", encoding="utf-8")

        allowed_gi = sandbox.check_path_boundaries(wt_gi, base_gi, spec_gi)
        assert allowed_gi.passed is True
        assert ".gitignore" in allowed_gi.changed_files

        # Self-ignoring untracked `tests/.gitignore` (`*` or `.gitignore\nconftest.py\n`)
        # MUST NOT bypass `check_path_boundaries`
        (wt_gi / "tests" / ".gitignore").write_text("*\n", encoding="utf-8")
        (wt_gi / "tests" / "conftest.py").write_text("assert False\n", encoding="utf-8")
        self_gi_star = sandbox.check_path_boundaries(wt_gi, base_gi, spec_app)
        assert self_gi_star.passed is False
        assert "tests/.gitignore" in self_gi_star.unauthorized_protected
        assert "tests/conftest.py" in self_gi_star.unauthorized_protected

        (wt_gi / "tests" / ".gitignore").write_text(".gitignore\nconftest.py\n", encoding="utf-8")
        self_gi_explicit = sandbox.check_path_boundaries(wt_gi, base_gi, spec_app)
        assert self_gi_explicit.passed is False
        assert "tests/.gitignore" in self_gi_explicit.unauthorized_protected
        assert "tests/conftest.py" in self_gi_explicit.unauthorized_protected
        (wt_gi / "tests" / ".gitignore").unlink()
        (wt_gi / "tests" / "conftest.py").unlink()
    finally:
        sandbox.cleanup_worktree(wt_gi)

    # (d2) Self-ignoring root `.gitignore` when absent in `base_sha` MUST be caught
    no_gi_repo = tmp_path / "no-gitignore-repo"
    no_gi_repo.mkdir()
    _git_no_hooks(no_gi_repo, "init", "-b", "main")
    _git_no_hooks(no_gi_repo, "config", "user.name", "ForgeCruise Test")
    _git_no_hooks(no_gi_repo, "config", "user.email", "test@forgecruise.local")
    (no_gi_repo / "app").mkdir()
    (no_gi_repo / "app" / "ok.py").write_text("OK = 1\n", encoding="utf-8")
    (no_gi_repo / "tests").mkdir()
    (no_gi_repo / "tests" / "test_ok.py").write_text("def test_ok(): pass\n", encoding="utf-8")
    _git_no_hooks(no_gi_repo, "add", ".")
    _git_no_hooks(no_gi_repo, "commit", "-m", "chore: initial without gitignore")
    no_gi_sandbox = GitWorktreeSandbox(no_gi_repo, protected_paths=cfg.protected_paths)
    wt_root_gi, base_root_gi = no_gi_sandbox.prepare_worktree(
        "FIX-101-ROOTGI", "fc/FIX-101-rootgi", "main"
    )
    try:
        (wt_root_gi / ".gitignore").write_text(".gitignore\ntests/conftest.py\n", encoding="utf-8")
        (wt_root_gi / "tests" / "conftest.py").write_text("assert False\n", encoding="utf-8")
        root_gi_check = no_gi_sandbox.check_path_boundaries(wt_root_gi, base_root_gi, spec_app)
        assert root_gi_check.passed is False
        assert ".gitignore" in root_gi_check.outside_allowed
        assert "tests/conftest.py" in root_gi_check.unauthorized_protected
    finally:
        no_gi_sandbox.cleanup_worktree(wt_root_gi)

    # (e) Symlink escaping worktree, targeting protected_paths, NFD/whitespace names, or cycles
    # MUST all fail closed
    outside_secret = tmp_path / "outside_secret.txt"
    outside_secret.write_text("TOP_SECRET\n", encoding="utf-8")
    wt_sym, base_sym = sandbox.prepare_worktree("FIX-101-SYM", "fc/FIX-101-sym", "main")
    try:
        escape_link = wt_sym / "app" / "escape_link.txt"
        escape_link.symlink_to(outside_secret)
        esc_check = sandbox.check_path_boundaries(wt_sym, base_sym, spec_app)
        assert esc_check.passed is False
        assert "outside worktree root" in esc_check.reason
        escape_link.unlink()

        # Unicode NFD symlink filename MUST NOT bypass on-disk symlink inspection on Linux
        nfd_link = wt_sym / "app" / "link_e\u0301.txt"
        nfd_link.symlink_to(outside_secret)
        nfd_check = sandbox.check_path_boundaries(wt_sym, base_sym, spec_app)
        assert nfd_check.passed is False
        assert "outside worktree root" in nfd_check.reason
        nfd_link.unlink()

        # Trailing-whitespace symlink filename MUST NOT bypass on-disk symlink inspection
        ws_link = wt_sym / "app" / "link "
        ws_link.symlink_to(Path("..") / "tests" / "a.py")
        ws_check = sandbox.check_path_boundaries(wt_sym, base_sym, spec_app)
        assert ws_check.passed is False
        assert "app/link" in ws_check.unauthorized_protected
        ws_link.unlink()

        # Self-cyclic and mutually cyclic symlinks MUST fail closed (no RuntimeError crash)
        loop_link = wt_sym / "app" / "loop"
        loop_link.symlink_to("loop")
        loop_check = sandbox.check_path_boundaries(wt_sym, base_sym, spec_app)
        assert loop_check.passed is False
        assert "app/loop" in loop_check.outside_allowed
        assert "could not be resolved" in loop_check.reason
        loop_link.unlink()

        cycle_a = wt_sym / "app" / "cycle_a"
        cycle_b = wt_sym / "app" / "cycle_b"
        cycle_a.symlink_to("cycle_b")
        cycle_b.symlink_to("cycle_a")
        cycle_check = sandbox.check_path_boundaries(wt_sym, base_sym, spec_app)
        assert cycle_check.passed is False
        assert "app/cycle_a" in cycle_check.outside_allowed
        cycle_a.unlink()
        cycle_b.unlink()

        prot_file_link = wt_sym / "app" / "prot_file_link.py"
        prot_file_link.symlink_to(Path("..") / "tests" / "a.py")
        pf_check = sandbox.check_path_boundaries(wt_sym, base_sym, spec_app)
        assert pf_check.passed is False
        assert "app/prot_file_link.py" in pf_check.unauthorized_protected
        prot_file_link.unlink()

        prot_dir_link = wt_sym / "app" / "prot_dir_link"
        prot_dir_link.symlink_to(Path("..") / "tests")
        pd_check = sandbox.check_path_boundaries(wt_sym, base_sym, spec_app)
        assert pd_check.passed is False
        assert "app/prot_dir_link" in pd_check.unauthorized_protected
    finally:
        sandbox.cleanup_worktree(wt_sym)


def test_home_isolation_gpgsign_immune_and_normalization_rules(
    temp_repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home = tmp_path / "host-home"
    (fake_home / ".ssh").mkdir(parents=True)
    (fake_home / ".ssh" / "id_rsa").write_text("HOST_SSH_SECRET\n", encoding="utf-8")
    (fake_home / ".netrc").write_text("machine example.com password hostpass\n", encoding="utf-8")
    (fake_home / ".gitconfig").write_text(
        "[commit]\n\tgpgsign = true\n[gpg]\n\tprogram = /nonexistent/gpg-must-fail\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HOME", str(fake_home))

    cfg = load_config(temp_repo)
    sandbox = GitWorktreeSandbox(temp_repo, protected_paths=cfg.protected_paths)
    wt, _base = sandbox.prepare_worktree("FIX-HOME", "fc/FIX-HOME-check", "main")
    try:
        # (f) Host HOME/.gitconfig commit.gpgsign=true MUST NOT break commit_all
        (wt / "app" / "clean.py").write_text("OK = True\n", encoding="utf-8")
        sha = sandbox.commit_all(wt, "fix: commit ignores host gpgsign")
        assert len(sha) == 40

        # (g) run_verify uses isolated ephemeral HOME and cannot see host ~/.ssh or ~/.netrc
        verify_res = sandbox.run_verify(
            wt,
            'python3 -c "import os, pathlib, sys; '
            "h = pathlib.Path(os.environ['HOME']); "
            "assert not (h / '.netrc').exists(); "
            "assert not (h / '.ssh' / 'id_rsa').exists(); "
            'print(h)"',
        )
        assert verify_res.succeeded is True, verify_res.combined_output
        assert verify_res.stdout.strip() != str(fake_home)
    finally:
        sandbox.cleanup_worktree(wt)

    # (h) Path normalization (/./, //, ".", NFC, case-insensitive protected_paths) & overlap rules
    assert match_repo_path_rule("/./tests//a.py", "tests/") is True
    assert match_repo_path_rule("app/file.py", ".") is True
    assert match_repo_path_rule("app/file.py", "./") is True
    assert match_repo_path_rule("tests/test_e\u0301.py", "tests/test_\u00e9.py") is True

    case_blocked = evaluate_path_boundaries(
        changed_files=["Tests/evil.py"],
        protected_paths=["tests/"],
        allowed_paths=[],
        authorized_protected_paths=[],
    )
    assert case_blocked.passed is False
    assert case_blocked.unauthorized_protected == ["Tests/evil.py"]

    assert paths_may_overlap(["docs/v1.0"], ["docs/*/README.md"]) is True
    assert paths_may_overlap(["pkg.d"], ["pkg.d/mod.py"]) is True
    assert paths_may_overlap([], ["src/"]) is True
    assert paths_may_overlap(["src/"], []) is True


def test_bounded_process_group_cleanup_cancellation_and_clean_trial_merge(
    temp_repo: Path, tmp_path: Path
) -> None:
    cfg = load_config(temp_repo)
    sandbox = GitWorktreeSandbox(
        temp_repo,
        protected_paths=cfg.protected_paths,
        state_dir=tmp_path / "state",
        verify_timeout_sec=1,
    )
    wt, _base = sandbox.prepare_worktree("FIX-PGID", "fc/FIX-PGID-check", "main")
    pid_file = tmp_path / "grandchild.pid"

    try:
        # 1. Timeout terminates entire process group including background grandchild
        timeout_res = sandbox.run_verify(
            wt,
            f'python3 -c \'import os, time; open("{pid_file}", "w").write(str(os.getpid())); '
            "time.sleep(30)' & wait",
        )
        assert timeout_res.exit_code == 124
        assert pid_file.is_file()
        child_pid = int(pid_file.read_text(encoding="utf-8").strip())
        # Confirm grandchild is dead or a reparented zombie (no live orphan survived)
        _assert_pid_terminated(child_pid)

        # 2. Cooperative cancellation via stop_event terminates process group cleanly
        stop_evt = threading.Event()
        cancel_pid_file = tmp_path / "cancel_child.pid"

        def _trigger_stop() -> None:
            time.sleep(0.2)
            stop_evt.set()

        stopper = threading.Thread(target=_trigger_stop)
        stopper.start()
        cancel_res = run_subprocess_bounded(
            [
                "/bin/sh",
                "-c",
                f"python3 -c 'import os, time; "
                f'open("{cancel_pid_file}", "w").write(str(os.getpid())); time.sleep(30)\'',
            ],
            cwd=wt,
            timeout_sec=10.0,
            stop_event=stop_evt,
        )
        stopper.join(timeout=2.0)
        assert cancel_res.cancelled is True
        if cancel_pid_file.is_file():
            cpid = int(cancel_pid_file.read_text(encoding="utf-8").strip())
            _assert_pid_terminated(cpid)

        # 2b. Large stdin_text (>64 KiB pipe buffer) must still honor timeout_sec and stop_event
        large_stdin = "x" * (256 * 1024)
        t0 = time.monotonic()
        stdin_timeout_res = run_subprocess_bounded(
            ["/bin/sh", "-c", "sleep 30"],
            cwd=wt,
            stdin_text=large_stdin,
            timeout_sec=0.4,
            grace_sec=0.1,
        )
        assert stdin_timeout_res.timed_out is True
        assert stdin_timeout_res.returncode == 124
        assert (time.monotonic() - t0) < 3.0

        stdin_stop_evt = threading.Event()

        def _trigger_stdin_stop() -> None:
            time.sleep(0.2)
            stdin_stop_evt.set()

        stdin_stopper = threading.Thread(target=_trigger_stdin_stop)
        stdin_stopper.start()
        t1 = time.monotonic()
        stdin_cancel_res = run_subprocess_bounded(
            ["/bin/sh", "-c", "sleep 30"],
            cwd=wt,
            stdin_text=large_stdin,
            timeout_sec=10.0,
            stop_event=stdin_stop_evt,
            grace_sec=0.1,
        )
        stdin_stopper.join(timeout=2.0)
        assert stdin_cancel_res.cancelled is True
        assert stdin_cancel_res.returncode == 143
        assert (time.monotonic() - t1) < 3.0

        # 3. run_verify_with_trial_merge uses isolated scratch worktree leaving live worktree clean
        (wt / "app" / "branch_file.py").write_text("BRANCH = 1\n", encoding="utf-8")
        sandbox.commit_all(wt, "feat: branch commit")

        # Advance main so trial merge is required
        (temp_repo / "app" / "main_drift.py").write_text("DRIFT = 1\n", encoding="utf-8")
        _git_no_hooks(temp_repo, "add", "app/main_drift.py")
        _git_no_hooks(temp_repo, "commit", "-m", "chore: advance main for trial merge")

        sandbox.verify_timeout_sec = 30
        before_snap = sandbox.snapshot_worktree_state(wt)
        trial_res = sandbox.run_verify_with_trial_merge(
            wt,
            "main",
            "test -f app/main_drift.py && test -f app/branch_file.py && "
            "touch trial_artifact.tmp && echo TRIAL_OK",
        )
        assert trial_res.succeeded is True, trial_res.combined_output
        assert "TRIAL_OK" in trial_res.stdout
        assert not (wt / "trial_artifact.tmp").exists()
        assert sandbox.snapshot_worktree_state(wt) == before_snap
        scratch_root = tmp_path / "state" / "trial-merge-scratch"
        assert list(scratch_root.iterdir()) == []
    finally:
        sandbox.cleanup_worktree(wt)


def test_checkout_existing_branch_resolves_conflicts_and_dead_protocols_removed(
    temp_repo: Path,
) -> None:
    assert not hasattr(ports_mod, "SpecStore")
    assert not hasattr(GitWorktreeSandbox, "run_ephemeral_poc_test")

    cfg = load_config(temp_repo)
    sandbox = GitWorktreeSandbox(temp_repo, protected_paths=cfg.protected_paths)
    branch = "fc/FIX-CHECKOUT-CONFLICT"
    stale_wt, _ = sandbox.prepare_worktree("FIX-OLD-CO", branch, "main")
    assert stale_wt.exists()

    fresh_wt, _ = sandbox.checkout_existing_branch("FIX-NEW-CO", branch, "main")
    try:
        assert not stale_wt.exists()
        assert fresh_wt.exists()
    finally:
        sandbox.cleanup_worktree(fresh_wt)


def test_repo_manager_hardening_redaction_env_creds_lock_and_setup_marker(
    tmp_path: Path,
) -> None:
    secret_tok = "tok_single_secret_123"
    repo_url_with_tok = f"https://{secret_tok}@github.com/org/private.git"
    target_dir = tmp_path / "repos" / "private"
    state_dir = tmp_path / "state" / "private"
    ctx = WorkspaceContext(
        mode=WorkspaceMode.MULTI_PROJECT,
        workspace_root=tmp_path,
        control_root=tmp_path,
        project_id="private",
        config=ProjectConfig(
            repo_url=repo_url_with_tok,
            setup_cmd="echo setup-ran",
        ),
        specs_root=tmp_path / "specs",
        lessons_dir=tmp_path / "specs" / "lessons",
        state_dir=state_dir,
        runtime_db=state_dir / "runtime.db",
        worktrees_dir=state_dir / "worktrees",
        managed_repo_dir=target_dir,
        target_repo=target_dir,
        is_managed_checkout=True,
    )

    repo_locks = GitRepoLocks()
    seen_argv: list[list[str]] = []
    seen_env: list[dict[str, str]] = []
    clone_lock_held = False

    class _CountingTokenProvider:
        def __init__(self) -> None:
            self.calls = 0

        def get_token(self) -> str:
            self.calls += 1
            return "bot_install_tok_999"

    provider = _CountingTokenProvider()

    def failing_clone(
        argv: list[str], *, env: dict[str, str], **_kwargs: Any
    ) -> subprocess.CompletedProcess[str]:
        nonlocal clone_lock_held
        seen_argv.append(list(argv))
        seen_env.append(dict(env))
        if "clone" in argv:
            probe: list[bool] = []

            def _check_lock() -> None:
                acq = repo_locks._admin_lock.acquire(blocking=False)
                if acq:
                    repo_locks._admin_lock.release()
                probe.append(not acq)

            t = threading.Thread(target=_check_lock)
            t.start()
            t.join(timeout=3.0)
            clone_lock_held = probe == [True]
        return subprocess.CompletedProcess(
            argv,
            128,
            stdout="",
            stderr=f"fatal: auth failed for {repo_url_with_tok} with bot_install_tok_999",
        )

    mgr_fail = RepoManager(
        token_provider=provider,  # type: ignore[arg-type]
        runner_fn=failing_clone,
        env={
            "PATH": "/usr/bin:/bin",
            "OPENAI_API_KEY": "secret-openai-val",
            "AWS_SECRET_ACCESS_KEY": "secret-aws-val",
        },
        repo_locks=repo_locks,
    )
    with pytest.raises(WorkspaceError) as exc_info:
        mgr_fail.ensure_ready(ctx)

    err_msg = str(exc_info.value)
    assert secret_tok not in err_msg
    assert "bot_install_tok_999" not in err_msg
    assert "[REDACTED]" in err_msg
    assert clone_lock_held is True
    # Sanitized env strips unrelated secrets
    assert "OPENAI_API_KEY" not in seen_env[0]
    assert "AWS_SECRET_ACCESS_KEY" not in seen_env[0]
    # credential.helper= MUST precede credential.helper=!gh auth git-credential
    helper_indices = [
        idx for idx, arg in enumerate(seen_argv[0]) if arg.startswith("credential.helper=")
    ]
    assert len(helper_indices) == 2
    assert seen_argv[0][helper_indices[0]] == "credential.helper="
    assert seen_argv[0][helper_indices[1]] == "credential.helper=!gh auth git-credential"

    # Local `remote get-url origin` must NOT mint remote auth tokens
    (target_dir / ".git").mkdir(parents=True)
    provider_local = _CountingTokenProvider()

    def origin_only_runner(argv: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        if "remote" in argv and "get-url" in argv:
            return subprocess.CompletedProcess(
                argv, 0, stdout="https://github.com/org/private.git\n", stderr=""
            )
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    ctx_clean = ctx.model_copy(
        update={
            "config": ProjectConfig(
                repo_url="https://github.com/org/private.git",
                setup_cmd=None,
            )
        }
    )
    mgr_local = RepoManager(
        token_provider=provider_local,  # type: ignore[arg-type]
        runner_fn=origin_only_runner,
    )
    mgr_local.ensure_ready(ctx_clean, fetch=False)
    assert provider_local.calls == 0

    # GitHub PAT via host_auth uses askpass with x-access-token
    gh_pat_auth = HostAuthConfig(provider="github", token_env="GH_BOT_PAT")
    pat_seen: list[dict[str, str]] = []

    def pat_runner(
        argv: list[str], *, env: dict[str, str], **_kwargs: Any
    ) -> subprocess.CompletedProcess[str]:
        if "fetch" in argv:
            pat_seen.append(dict(env))
            assert "credential.helper=" in argv
            assert env.get("FC_GIT_USERNAME") == "x-access-token"
            assert env.get("FC_GIT_PASSWORD") == "pat_bot_value_42"
            assert Path(env["GIT_ASKPASS"]).is_file()
        if "remote" in argv and "get-url" in argv:
            return subprocess.CompletedProcess(
                argv, 0, stdout="https://github.com/org/private.git\n", stderr=""
            )
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    mgr_pat = RepoManager(
        host_auth=gh_pat_auth,
        runner_fn=pat_runner,
        env={"PATH": "/usr/bin:/bin", "GH_BOT_PAT": "pat_bot_value_42"},
    )
    mgr_pat.ensure_ready(ctx_clean, fetch=True)
    assert len(pat_seen) == 1

    # Setup marker: failed setup does NOT write marker -> next ensure_ready re-runs setup
    setup_target = tmp_path / "repos" / "setup-proj"
    (setup_target / ".git").mkdir(parents=True)
    setup_state = tmp_path / "state" / "setup-proj"
    flag_file = tmp_path / "allow_setup_pass"
    ctx_setup = WorkspaceContext(
        mode=WorkspaceMode.MULTI_PROJECT,
        workspace_root=tmp_path,
        control_root=tmp_path,
        project_id="setup-proj",
        config=ProjectConfig(
            repo_url="https://github.com/org/setup-proj.git",
            setup_cmd=f"test -f {flag_file}",
        ),
        specs_root=tmp_path / "specs",
        lessons_dir=tmp_path / "specs" / "lessons",
        state_dir=setup_state,
        runtime_db=setup_state / "runtime.db",
        worktrees_dir=setup_state / "worktrees",
        managed_repo_dir=setup_target,
        target_repo=setup_target,
        is_managed_checkout=True,
    )
    mgr_setup = RepoManager(setup_timeout_sec=1)
    # First attempt fails setup -> no .forgecruise-setup-ok marker written
    with pytest.raises(WorkspaceError):
        mgr_setup.ensure_ready(ctx_setup, fetch=False, run_setup=False, run_setup_on_clone=True)
    assert not (setup_state / SETUP_OK_MARKER).exists()

    # Once condition fixed, next ensure_ready re-runs setup and writes marker
    flag_file.write_text("ok\n", encoding="utf-8")
    res_retry = mgr_setup.ensure_ready(
        ctx_setup, fetch=False, run_setup=False, run_setup_on_clone=True
    )
    assert res_retry.setup_executed is True
    assert (setup_state / SETUP_OK_MARKER).is_file()

    # Subsequent ensure_ready skips setup because marker is present
    res_cached = mgr_setup.ensure_ready(
        ctx_setup, fetch=False, run_setup=False, run_setup_on_clone=True
    )
    assert res_cached.setup_executed is False

    # Setup timeout kills entire process group (zero leaked grandchildren)
    setup_pid_file = tmp_path / "setup_grandchild.pid"
    ctx_timeout = ctx_setup.model_copy(
        update={
            "config": ProjectConfig(
                repo_url="https://github.com/org/setup-proj.git",
                setup_cmd=(
                    f"python3 -c 'import os, time; "
                    f'open("{setup_pid_file}", "w").write(str(os.getpid())); '
                    "time.sleep(30)' & wait"
                ),
            )
        }
    )
    with pytest.raises(WorkspaceError, match="timed out"):
        mgr_setup.run_setup(ctx_timeout)
    assert setup_pid_file.is_file()
    spid = int(setup_pid_file.read_text(encoding="utf-8").strip())
    _assert_pid_terminated(spid)


def test_local_branch_sha_and_is_local_ancestor_prefer_local_refs(temp_repo: Path) -> None:
    cfg = load_config(temp_repo)
    sandbox = GitWorktreeSandbox(temp_repo, protected_paths=cfg.protected_paths)
    assert isinstance(sandbox, WorkspaceSandbox)
    assert isinstance(sandbox, LocalAncestorChecker)

    initial_sha = _git_no_hooks(temp_repo, "rev-parse", "refs/heads/main")
    # Pin origin/main at the older commit while local main moves ahead.
    _git_no_hooks(temp_repo, "update-ref", "refs/remotes/origin/main", initial_sha)

    (temp_repo / "app" / "local_ahead.py").write_text("LOCAL = 1\n", encoding="utf-8")
    _git_no_hooks(temp_repo, "add", "app/local_ahead.py")
    _git_no_hooks(temp_repo, "commit", "-m", "feat: local commit ahead of origin")
    local_head_sha = _git_no_hooks(temp_repo, "rev-parse", "refs/heads/main")
    assert local_head_sha != initial_sha

    # Existing L1-L4 resolve_branch_sha still prefers origin/main (unchanged default).
    assert sandbox.resolve_branch_sha("main") == initial_sha
    assert sandbox.is_ancestor(local_head_sha, "main") is False

    # New local-first primitives strictly inspect refs/heads/<branch>.
    assert sandbox.resolve_local_branch_sha("main") == local_head_sha
    assert sandbox.is_local_ancestor(initial_sha, "main") is True
    assert sandbox.is_local_ancestor(local_head_sha, "main") is True

    # Remote-only branch (no refs/heads/<branch>) MUST NOT be resolved or treated as local.
    _git_no_hooks(temp_repo, "update-ref", "refs/remotes/origin/remote-only", local_head_sha)
    with pytest.raises(WorkspaceError, match="remote-only"):
        sandbox.resolve_local_branch_sha("remote-only")
    assert sandbox.is_local_ancestor(local_head_sha, "remote-only") is False
    assert sandbox.is_local_ancestor("deadbeef" * 5, "main") is False


def test_create_new_worktree_safe_cleanup_and_delete_local_branch(
    temp_repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = load_config(temp_repo)
    wt_root = tmp_path / "solo-worktrees"
    sandbox = GitWorktreeSandbox(
        temp_repo,
        protected_paths=cfg.protected_paths,
        worktrees_root=wt_root,
    )
    base_sha = sandbox.resolve_local_branch_sha("main")

    # 1. create_new_worktree creates strictly with -b and fails closed on existing branch/dir
    wt = sandbox.create_new_worktree("SOLO-001", "fc/solo-001", base_sha)
    assert wt == wt_root / "SOLO-001"
    assert wt.is_dir()
    assert sandbox.get_head_sha(wt) == base_sha

    # Existing branch refused (no -B overwrite)
    with pytest.raises(WorkspaceError, match="existing local branch"):
        sandbox.create_new_worktree("SOLO-002", "fc/solo-001", base_sha)
    assert not (wt_root / "SOLO-002").exists()

    # Existing directory refused (no wipe/overwrite)
    preexisting_dir = wt_root / "SOLO-003"
    preexisting_dir.mkdir(parents=True)
    sentinel = preexisting_dir / "keep.txt"
    sentinel.write_text("DO_NOT_DELETE\n", encoding="utf-8")
    with pytest.raises(WorkspaceError, match="existing worktree path"):
        sandbox.create_new_worktree("SOLO-003", "fc/solo-003", base_sha)
    assert sentinel.read_text(encoding="utf-8") == "DO_NOT_DELETE\n"

    # Traversal task_id refused
    with pytest.raises(WorkspaceError, match="Invalid task_id"):
        sandbox.create_new_worktree("../escape", "fc/solo-escape", base_sha)

    # 2. safe_cleanup_worktree MUST NEVER call shutil.rmtree and enforces all safety checks
    def _forbid_rmtree(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("safe_cleanup_worktree must never fall back to shutil.rmtree")

    monkeypatch.setattr("forgecruise.workspace.shutil.rmtree", _forbid_rmtree)

    # Out-of-root directory refused
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    with pytest.raises(WorkspaceError, match="not a direct child"):
        sandbox.safe_cleanup_worktree(
            outside_dir,
            expected_root=wt_root,
            expected_branch="fc/solo-001",
            expected_head_sha=base_sha,
        )
    assert outside_dir.is_dir()

    # Grandchild directory refused (must be direct child)
    grandchild = preexisting_dir / "nested"
    grandchild.mkdir()
    with pytest.raises(WorkspaceError, match="not a direct child"):
        sandbox.safe_cleanup_worktree(
            grandchild,
            expected_root=wt_root,
            expected_branch="fc/solo-001",
            expected_head_sha=base_sha,
        )

    # Unregistered direct child refused without deleting files
    with pytest.raises(WorkspaceError, match="unregistered worktree"):
        sandbox.safe_cleanup_worktree(
            preexisting_dir,
            expected_root=wt_root,
            expected_branch="fc/solo-001",
            expected_head_sha=base_sha,
        )
    assert sentinel.is_file()

    # Symlinked worktree path refused
    sym_wt = wt_root / "SOLO-SYM"
    sym_wt.symlink_to(wt)
    with pytest.raises(WorkspaceError, match="symlinked"):
        sandbox.safe_cleanup_worktree(
            sym_wt,
            expected_root=wt_root,
            expected_branch="fc/solo-001",
            expected_head_sha=base_sha,
        )
    sym_wt.unlink()

    # Wrong branch refused
    with pytest.raises(WorkspaceError, match="expected branch"):
        sandbox.safe_cleanup_worktree(
            wt,
            expected_root=wt_root,
            expected_branch="fc/wrong-branch",
            expected_head_sha=base_sha,
        )

    # Dirty worktree refused when allow_dirty=False
    dirty_file = wt / "app" / "uncommitted.py"
    dirty_file.write_text("DIRTY = 1\n", encoding="utf-8")
    with pytest.raises(WorkspaceError, match="dirty worktree"):
        sandbox.safe_cleanup_worktree(
            wt,
            expected_root=wt_root,
            expected_branch="fc/solo-001",
            expected_head_sha=base_sha,
        )
    assert wt.is_dir()

    # Dirty worktree with untracked file STILL refused even if repo sets
    # status.showUntrackedFiles=no in .git/config, and worktree remove enforces
    # -c status.showUntrackedFiles=all when allow_dirty=False.
    _git_no_hooks(temp_repo, "config", "status.showUntrackedFiles", "no")
    try:
        with pytest.raises(WorkspaceError, match="dirty worktree"):
            sandbox.safe_cleanup_worktree(
                wt,
                expected_root=wt_root,
                expected_branch="fc/solo-001",
                expected_head_sha=base_sha,
            )
        assert dirty_file.read_text(encoding="utf-8") == "DIRTY = 1\n"

        # Simulate a TOCTOU untracked file appearing right before `git worktree remove`
        # to verify `-c status.showUntrackedFiles=all` blocks deletion in Git itself.
        orig_run_git = sandbox._run_git
        seen_rm_args: list[list[str]] = []

        def _inject_race_untracked(
            args: list[str], **kwargs: Any
        ) -> subprocess.CompletedProcess[str]:
            if "worktree" in args and "remove" in args:
                seen_rm_args.append(list(args))
                (wt / "app" / "race_untracked.py").write_text("RACE = 1\n", encoding="utf-8")
            return orig_run_git(args, **kwargs)

        dirty_file.unlink()
        sandbox._run_git = _inject_race_untracked  # type: ignore[method-assign]
        try:
            with pytest.raises(WorkspaceError):
                sandbox.safe_cleanup_worktree(
                    wt,
                    expected_root=wt_root,
                    expected_branch="fc/solo-001",
                    expected_head_sha=base_sha,
                )
        finally:
            sandbox._run_git = orig_run_git  # type: ignore[method-assign]
        assert seen_rm_args and seen_rm_args[0][:2] == ["-c", "status.showUntrackedFiles=all"]
        assert (wt / "app" / "race_untracked.py").read_text(encoding="utf-8") == "RACE = 1\n"
        (wt / "app" / "race_untracked.py").unlink()
        dirty_file.write_text("DIRTY = 1\n", encoding="utf-8")
    finally:
        _git_no_hooks(temp_repo, "config", "--unset", "status.showUntrackedFiles")

    # New commit refused when HEAD != expected_head_sha
    new_head = sandbox.commit_all(wt, "feat: new commit on solo-001")
    with pytest.raises(WorkspaceError, match="does not match expected"):
        sandbox.safe_cleanup_worktree(
            wt,
            expected_root=wt_root,
            expected_branch="fc/solo-001",
            expected_head_sha=base_sha,
        )
    assert wt.is_dir()

    # Clean matching worktree removed cleanly via git worktree remove + prune
    sandbox.safe_cleanup_worktree(
        wt,
        expected_root=wt_root,
        expected_branch="fc/solo-001",
        expected_head_sha=new_head,
    )
    assert not wt.exists()

    # 3. delete_local_branch: -d refuses unmerged branch, -D deletes unmerged branch
    with pytest.raises(WorkspaceError):
        sandbox.delete_local_branch("fc/solo-001", force=False)
    assert sandbox.resolve_local_branch_sha("fc/solo-001") == new_head

    sandbox.delete_local_branch("fc/solo-001", force=True)
    with pytest.raises(WorkspaceError):
        sandbox.resolve_local_branch_sha("fc/solo-001")

    # allow_dirty=True removes a dirty registered worktree on matching branch (still no rmtree)
    wt_dirty = sandbox.create_new_worktree("SOLO-004", "fc/solo-004", base_sha)
    (wt_dirty / "untracked_dirty.txt").write_text("dirty\n", encoding="utf-8")
    sandbox.safe_cleanup_worktree(
        wt_dirty,
        expected_root=wt_root,
        expected_branch="fc/solo-004",
        expected_head_sha=base_sha,
        allow_dirty=True,
    )
    assert not wt_dirty.exists()

    # Merged branch deletes cleanly with force=False (-d)
    sandbox.delete_local_branch("fc/solo-004", force=False)
    with pytest.raises(WorkspaceError):
        sandbox.resolve_local_branch_sha("fc/solo-004")


def test_diff_name_status_patch_between_and_clean_untracked_artifacts(
    temp_repo: Path, tmp_path: Path
) -> None:
    cfg = load_config(temp_repo)
    sandbox = GitWorktreeSandbox(
        temp_repo,
        protected_paths=cfg.protected_paths,
        worktrees_root=tmp_path / "solo-wt",
    )
    (temp_repo / "app" / "old.py").write_text("OLD = 1\n", encoding="utf-8")
    (temp_repo / "app" / "rename_src.py").write_text("MOVED = 'same content'\n", encoding="utf-8")
    (temp_repo / ".gitignore").write_text(".pytest_cache/\n*.pyc\n", encoding="utf-8")
    _git_no_hooks(temp_repo, "add", ".")
    _git_no_hooks(temp_repo, "commit", "-m", "chore: seed files for diff/patch tests")
    base_sha = sandbox.resolve_local_branch_sha("main")

    wt = sandbox.create_new_worktree("SOLO-010", "fc/solo-010", base_sha)
    try:
        (wt / "app" / "old.py").write_text("OLD = 2\n", encoding="utf-8")
        _git_no_hooks(wt, "mv", "app/rename_src.py", "app/rename_dst.py")
        (wt / "app" / "设计 é.py").write_text("UTF8 = True\n", encoding="utf-8")
        (wt / "app" / "blob.bin").write_bytes(b"\x00\x01\x02\xfe\xff")
        head_sha = sandbox.commit_all(wt, "feat: add utf8, binary, edit, and move")

        # 1. get_diff_name_status: --no-renames -z + quotePath=false
        status_entries = sandbox.get_diff_name_status(wt, base_sha, head_sha)
        assert ("A", "app/blob.bin") in status_entries
        assert ("M", "app/old.py") in status_entries
        assert ("A", "app/rename_dst.py") in status_entries
        assert ("D", "app/rename_src.py") in status_entries
        assert ("A", "app/设计 é.py") in status_entries
        assert all(code != "R" for code, _ in status_entries)

        # 2. get_patch_between: deterministic --binary --full-index and --stat
        patch = sandbox.get_patch_between(wt, base_sha, head_sha)
        assert "GIT binary patch" in patch
        assert "OLD = 2" in patch
        assert "index " in patch
        # Full 40-char blob hashes in --full-index header
        index_lines = [line for line in patch.splitlines() if line.startswith("index ")]
        assert index_lines
        for line in index_lines:
            hashes = line.split()[1].split("..")
            assert len(hashes) == 2 and len(hashes[0]) == 40 and len(hashes[1]) == 40

        stat_out = sandbox.get_patch_between(wt, base_sha, head_sha, stat=True)
        assert "app/old.py" in stat_out
        assert "app/blob.bin" in stat_out
        assert "GIT binary patch" not in stat_out

        # 3. clean_untracked_worktree_artifacts cleans untracked + ignored without touching tracked
        hook_marker = tmp_path / "clean_hook_ran"
        hooks_dir = temp_repo / ".git" / "hooks"
        hooks_dir.mkdir(parents=True, exist_ok=True)
        post_checkout = hooks_dir / "post-checkout"
        post_checkout.write_text(f"#!/bin/sh\ntouch {hook_marker}\nexit 1\n", encoding="utf-8")
        post_checkout.chmod(post_checkout.stat().st_mode | stat.S_IEXEC)

        (wt / "verify_output.tmp").write_text("artifact\n", encoding="utf-8")
        (wt / ".pytest_cache").mkdir()
        (wt / ".pytest_cache" / "v").write_text("cache\n", encoding="utf-8")
        (wt / "app" / "junk.pyc").write_bytes(b"\x00pyc")

        sandbox.clean_untracked_worktree_artifacts(wt)
        assert not (wt / "verify_output.tmp").exists()
        assert not (wt / ".pytest_cache").exists()
        assert not (wt / "app" / "junk.pyc").exists()
        assert (wt / "app" / "old.py").read_text(encoding="utf-8") == "OLD = 2\n"
        assert not hook_marker.exists()

        # Refuses primary checkout and unregistered directory
        with pytest.raises(WorkspaceError, match="primary checkout"):
            sandbox.clean_untracked_worktree_artifacts(temp_repo)
        unreg = tmp_path / "not-a-wt"
        unreg.mkdir()
        with pytest.raises(WorkspaceError, match="unregistered"):
            sandbox.clean_untracked_worktree_artifacts(unreg)
    finally:
        sandbox.safe_cleanup_worktree(
            wt,
            expected_root=tmp_path / "solo-wt",
            expected_branch="fc/solo-010",
            expected_head_sha=sandbox.get_head_sha(wt),
        )


def test_local_ff_landing_preconditions_and_execute_local_ff_merge(
    temp_repo: Path, tmp_path: Path
) -> None:
    cfg = load_config(temp_repo)
    repo_locks = GitRepoLocks()
    wt_root = tmp_path / "solo-ff-wt"
    sandbox = GitWorktreeSandbox(
        temp_repo,
        protected_paths=cfg.protected_paths,
        worktrees_root=wt_root,
        repo_locks=repo_locks,
    )
    (temp_repo / ".gitignore").write_text("*.ign\n", encoding="utf-8")
    _git_no_hooks(temp_repo, "add", ".gitignore")
    _git_no_hooks(temp_repo, "commit", "-m", "chore: add gitignore")
    base_sha = sandbox.resolve_local_branch_sha("main")

    # Install a hostile post-merge hook to prove execute_local_ff_merge disables hooks
    hook_marker = tmp_path / "post_merge_hook_ran"
    hooks_dir = temp_repo / ".git" / "hooks"
    hooks_dir.mkdir(parents=True, exist_ok=True)
    post_merge = hooks_dir / "post-merge"
    post_merge.write_text(f"#!/bin/sh\ntouch {hook_marker}\nexit 1\n", encoding="utf-8")
    post_merge.chmod(post_merge.stat().st_mode | stat.S_IEXEC)

    branch_name = "fc/solo-ff-001"
    wt = sandbox.create_new_worktree("SOLO-020", branch_name, base_sha)
    try:
        (wt / "app" / "landed.py").write_text("LANDED = True\n", encoding="utf-8")
        (wt / "app" / "tracked.ign").write_text("FROM_BRANCH\n", encoding="utf-8")
        _git_no_hooks(wt, "add", "-f", "app/tracked.ign")
        head_sha = sandbox.commit_all(wt, "feat: candidate commit for ff-only landing")

        # 1. Clean baseline passes preconditions
        ok, reason = sandbox.check_local_ff_landing_preconditions(
            base_branch="main",
            expected_base_sha=base_sha,
            branch_name=branch_name,
            expected_head_sha=head_sha,
        )
        assert ok is True, reason
        assert reason == ""

        # 2. Untracked file collision rejected (precheck & execute)
        colliding_untracked = temp_repo / "app" / "landed.py"
        colliding_untracked.write_text("LOCAL_UNTRACKED\n", encoding="utf-8")
        ok_u, reason_u = sandbox.check_local_ff_landing_preconditions(
            base_branch="main",
            expected_base_sha=base_sha,
            branch_name=branch_name,
            expected_head_sha=head_sha,
        )
        assert ok_u is False
        assert "collision" in reason_u.lower()
        assert "app/landed.py" in reason_u
        with pytest.raises(WorkspaceError, match="collision"):
            sandbox.execute_local_ff_merge(
                base_branch="main",
                expected_base_sha=base_sha,
                expected_head_sha=head_sha,
            )
        assert colliding_untracked.read_text(encoding="utf-8") == "LOCAL_UNTRACKED\n"
        colliding_untracked.unlink()

        # 3. Ignored file collision rejected (precheck & execute --no-overwrite-ignore)
        colliding_ignored = temp_repo / "app" / "tracked.ign"
        colliding_ignored.write_text("LOCAL_IGNORED_SECRET\n", encoding="utf-8")
        ok_i, reason_i = sandbox.check_local_ff_landing_preconditions(
            base_branch="main",
            expected_base_sha=base_sha,
            branch_name=branch_name,
            expected_head_sha=head_sha,
        )
        assert ok_i is False
        assert "collision" in reason_i.lower()
        assert "app/tracked.ign" in reason_i
        with pytest.raises(WorkspaceError, match="collision"):
            sandbox.execute_local_ff_merge(
                base_branch="main",
                expected_base_sha=base_sha,
                expected_head_sha=head_sha,
            )
        assert colliding_ignored.read_text(encoding="utf-8") == "LOCAL_IGNORED_SECRET\n"
        colliding_ignored.unlink()

        # 4. In-progress Git operation markers rejected
        git_dir = temp_repo / ".git"
        markers = (
            "MERGE_HEAD",
            "REBASE_HEAD",
            "CHERRY_PICK_HEAD",
            "REVERT_HEAD",
            "BISECT_LOG",
            "rebase-merge",
        )
        for marker in markers:
            marker_path = git_dir / marker
            if marker == "rebase-merge":
                marker_path.mkdir()
            else:
                marker_path.write_text(f"{base_sha}\n", encoding="utf-8")
            try:
                ok_op, reason_op = sandbox.check_local_ff_landing_preconditions(
                    base_branch="main",
                    expected_base_sha=base_sha,
                    branch_name=branch_name,
                    expected_head_sha=head_sha,
                )
                assert ok_op is False
                assert marker in reason_op
            finally:
                if marker == "rebase-merge":
                    marker_path.rmdir()
                else:
                    marker_path.unlink()

        # 5. Dirty index / working tree rejected
        tracked_file = temp_repo / ".gitignore"
        orig_gi = tracked_file.read_text(encoding="utf-8")
        tracked_file.write_text(orig_gi + "*.tmp\n", encoding="utf-8")
        try:
            ok_dirty, reason_dirty = sandbox.check_local_ff_landing_preconditions(
                base_branch="main",
                expected_base_sha=base_sha,
                branch_name=branch_name,
                expected_head_sha=head_sha,
            )
            assert ok_dirty is False
            assert "uncommitted" in reason_dirty.lower()
        finally:
            tracked_file.write_text(orig_gi, encoding="utf-8")

        # 6. Detached HEAD and wrong symbolic branch rejected
        _git_no_hooks(temp_repo, "checkout", "--detach", base_sha)
        try:
            ok_det, reason_det = sandbox.check_local_ff_landing_preconditions(
                base_branch="main",
                expected_base_sha=base_sha,
                branch_name=branch_name,
                expected_head_sha=head_sha,
            )
            assert ok_det is False
            assert "detached" in reason_det.lower()
        finally:
            _git_no_hooks(temp_repo, "checkout", "main")

        # 7. Candidate branch SHA mismatch rejected
        ok_cand, reason_cand = sandbox.check_local_ff_landing_preconditions(
            base_branch="main",
            expected_base_sha=base_sha,
            branch_name=branch_name,
            expected_head_sha=base_sha,
        )
        assert ok_cand is False
        assert "mismatch" in reason_cand.lower()

        # 8. Base drift rejected (zero-drift guarantee)
        ok_drift, reason_drift = sandbox.check_local_ff_landing_preconditions(
            base_branch="main",
            expected_base_sha="0" * 40,
            branch_name=branch_name,
            expected_head_sha=head_sha,
        )
        assert ok_drift is False
        assert "drifted" in reason_drift.lower()

        # 9. Clean ff-only landing acquires merge_branch lock, preserves unrelated files, no hooks
        unrelated_untracked = temp_repo / "unrelated_note.txt"
        unrelated_ignored = temp_repo / "unrelated_local.ign"
        unrelated_untracked.write_text("KEEP_ME\n", encoding="utf-8")
        unrelated_ignored.write_text("KEEP_IGN\n", encoding="utf-8")

        orig_run_git = sandbox._run_git
        merge_lock_held = False

        def _spy_run_git(args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            nonlocal merge_lock_held
            if args and args[0] == "merge":
                branch_lock = repo_locks._get_branch_lock("main")
                probe: list[bool] = []

                def _check_branch_lock() -> None:
                    acq = branch_lock.acquire(blocking=False)
                    if acq:
                        branch_lock.release()
                    probe.append(not acq)

                t = threading.Thread(target=_check_branch_lock)
                t.start()
                t.join(timeout=3.0)
                merge_lock_held = probe == [True]
            return orig_run_git(args, **kwargs)

        sandbox._run_git = _spy_run_git  # type: ignore[method-assign]
        try:
            landed_sha = sandbox.execute_local_ff_merge(
                base_branch="main",
                expected_base_sha=base_sha,
                expected_head_sha=head_sha,
            )
        finally:
            sandbox._run_git = orig_run_git  # type: ignore[method-assign]
        assert merge_lock_held is True
        assert landed_sha == head_sha
        assert sandbox.resolve_local_branch_sha("main") == head_sha
        assert (temp_repo / "app" / "landed.py").read_text(encoding="utf-8") == "LANDED = True\n"
        assert unrelated_untracked.read_text(encoding="utf-8") == "KEEP_ME\n"
        assert unrelated_ignored.read_text(encoding="utf-8") == "KEEP_IGN\n"
        assert not hook_marker.exists()

        # Re-checking after landing fails due to base drift
        ok_after, reason_after = sandbox.check_local_ff_landing_preconditions(
            base_branch="main",
            expected_base_sha=base_sha,
            branch_name=branch_name,
            expected_head_sha=head_sha,
        )
        assert ok_after is False
        assert "drifted" in reason_after.lower()
    finally:
        sandbox.safe_cleanup_worktree(
            wt,
            expected_root=wt_root,
            expected_branch=branch_name,
            expected_head_sha=sandbox.get_head_sha(wt),
        )
        sandbox.delete_local_branch(branch_name, force=False)


def test_run_verify_isolated_cache_dir_and_zero_host_toolchain_leak(
    temp_repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host_cargo = tmp_path / "host-cargo"
    host_go = tmp_path / "host-gopath"
    host_rustup = tmp_path / "host-rustup"
    monkeypatch.setenv("CARGO_HOME", str(host_cargo))
    monkeypatch.setenv("GOPATH", str(host_go))
    monkeypatch.setenv("RUSTUP_HOME", str(host_rustup))

    cfg = load_config(temp_repo)
    wt_root = tmp_path / "solo-verify-wt"
    sandbox = GitWorktreeSandbox(
        temp_repo,
        protected_paths=cfg.protected_paths,
        worktrees_root=wt_root,
    )
    base_sha = sandbox.resolve_local_branch_sha("main")
    wt = sandbox.create_new_worktree("SOLO-030", "fc/solo-030", base_sha)
    try:
        # 1. Default cache_dir=None preserves L1 behavior and never leaks host toolchain env
        res_default = sandbox.run_verify(
            wt,
            'python3 -c "import os, json; keys = ('
            "'CARGO_HOME', 'GOPATH', 'RUSTUP_HOME', 'XDG_CACHE_HOME', 'PIP_CACHE_DIR'"
            '); print(json.dumps({k: os.environ.get(k) for k in keys}))"',
        )
        assert res_default.succeeded is True, res_default.combined_output
        import json

        env_default = json.loads(res_default.stdout)
        assert env_default["CARGO_HOME"] is None
        assert env_default["GOPATH"] is None
        assert env_default["RUSTUP_HOME"] is None
        assert env_default["PIP_CACHE_DIR"] is None
        assert env_default["XDG_CACHE_HOME"] is not None

        # 2. Explicit cache_dir isolates all 5 cache vars strictly inside cache_dir and is writable
        cache_dir = tmp_path / "solo-cache" / "SOLO-030"
        res_cached = sandbox.run_verify(
            wt,
            'python3 -c "import os, json, pathlib; '
            "keys = ('XDG_CACHE_HOME', 'PIP_CACHE_DIR', 'GOCACHE', 'GOMODCACHE', 'CARGO_HOME'); "
            "out = {k: os.environ.get(k) for k in (*keys, 'GOPATH', 'RUSTUP_HOME')}; "
            "[pathlib.Path(out[k]).joinpath('probe.txt').write_text('ok') for k in keys]; "
            'print(json.dumps(out))"',
            cache_dir=cache_dir,
        )
        assert res_cached.succeeded is True, res_cached.combined_output
        env_cached = json.loads(res_cached.stdout)
        resolved_cache = cache_dir.resolve()
        for key in ("XDG_CACHE_HOME", "PIP_CACHE_DIR", "GOCACHE", "GOMODCACHE", "CARGO_HOME"):
            val = env_cached[key]
            assert val is not None
            val_path = Path(val).resolve()
            assert val_path.is_relative_to(resolved_cache)
            assert (val_path / "probe.txt").read_text(encoding="utf-8") == "ok"
        assert env_cached["CARGO_HOME"] != str(host_cargo)
        assert env_cached["GOPATH"] is None
        assert env_cached["RUSTUP_HOME"] is None

        # 3. Symlinked cache_dir is refused fail-closed
        sym_cache = tmp_path / "symlink-cache"
        sym_cache.symlink_to(cache_dir)
        with pytest.raises(WorkspaceError, match="symlinked cache_dir"):
            sandbox.run_verify(wt, "true", cache_dir=sym_cache)
    finally:
        sandbox.safe_cleanup_worktree(
            wt,
            expected_root=wt_root,
            expected_branch="fc/solo-030",
            expected_head_sha=base_sha,
        )
        sandbox.delete_local_branch("fc/solo-030", force=False)


def test_build_sanitized_env_verify_allowlist_strict_validation_and_isolation(
    tmp_path: Path,
) -> None:
    """Strict 8-key verify allowlist forwarding with isolated HOME and fail-closed guards."""
    cache_dir = str(tmp_path / "npm-cache")
    isolated_home = tmp_path / "isolated-home"
    base_env = {
        "PATH": "/usr/bin:/bin",
        "HOME": "/tmp/host-user",
        "XDG_CONFIG_HOME": "/tmp/host-user/.config",
        "HTTP_PROXY": "http://127.0.0.1:10808",
        "HTTPS_PROXY": "https://proxy.corp.local:3128",
        "NO_PROXY": "localhost,127.0.0.1,.corp.local",
        "http_proxy": "http://127.0.0.1:10808",
        "https_proxy": "https://proxy.corp.local:3128",
        "no_proxy": "localhost,127.0.0.1,.corp.local",
        "npm_config_cache": cache_dir,
        "npm_config_prefer_offline": "true",
        "GH_TOKEN": "ghp_secret_must_stay_stripped",
        "NPM_TOKEN": "npm_secret_must_stay_stripped",
        "NODE_OPTIONS": "--require=/tmp/evil.js",
        "LD_PRELOAD": "/tmp/evil.so",
    }

    # Non-verify default SAFE_ENV_WHITELIST remains unchanged (no proxy/cache vars)
    default_clean = build_sanitized_env(base_env, isolated_home=isolated_home)
    assert "HTTP_PROXY" not in SAFE_ENV_WHITELIST
    assert "npm_config_cache" not in SAFE_ENV_WHITELIST
    assert "HTTP_PROXY" not in default_clean
    assert "npm_config_cache" not in default_clean

    # All 8 allowlisted verify keys forward cleanly while preserving isolated HOME / XDG_*
    all_eight = [
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "NO_PROXY",
        "http_proxy",
        "https_proxy",
        "no_proxy",
        "npm_config_cache",
        "npm_config_prefer_offline",
    ]
    verify_clean = build_sanitized_env(
        base_env,
        isolated_home=isolated_home,
        verify_env_allowlist=all_eight,
        extra_env={"GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_NOSYSTEM": "1"},
    )
    assert verify_clean["HTTP_PROXY"] == "http://127.0.0.1:10808"
    assert verify_clean["HTTPS_PROXY"] == "https://proxy.corp.local:3128"
    assert verify_clean["NO_PROXY"] == "localhost,127.0.0.1,.corp.local"
    assert verify_clean["http_proxy"] == "http://127.0.0.1:10808"
    assert verify_clean["https_proxy"] == "https://proxy.corp.local:3128"
    assert verify_clean["no_proxy"] == "localhost,127.0.0.1,.corp.local"
    assert verify_clean["npm_config_cache"] == cache_dir
    assert verify_clean["npm_config_prefer_offline"] == "true"
    assert verify_clean["HOME"] == str(isolated_home)
    assert verify_clean["XDG_CONFIG_HOME"] == str(isolated_home / ".config")
    assert verify_clean["XDG_CACHE_HOME"] == str(isolated_home / ".cache")
    assert verify_clean["XDG_DATA_HOME"] == str(isolated_home / ".local" / "share")
    assert verify_clean["GIT_CONFIG_GLOBAL"] == "/dev/null"
    assert verify_clean["GIT_CONFIG_NOSYSTEM"] == "1"
    for stripped in ("GH_TOKEN", "NPM_TOKEN", "NODE_OPTIONS", "LD_PRELOAD"):
        assert stripped not in verify_clean

    # Local-only overrides populate proxy and cache even with empty allowlist
    override_cache = str(tmp_path / "local-npm-cache")
    overridden = build_sanitized_env(
        {"PATH": "/usr/bin:/bin", "HOME": "/tmp/host-user"},
        isolated_home=isolated_home,
        verify_proxy_url="http://127.0.0.1:10808",
        verify_cache_dir=override_cache,
    )
    assert overridden["HTTP_PROXY"] == "http://127.0.0.1:10808"
    assert overridden["HTTPS_PROXY"] == "http://127.0.0.1:10808"
    assert overridden["http_proxy"] == "http://127.0.0.1:10808"
    assert overridden["https_proxy"] == "http://127.0.0.1:10808"
    assert overridden["npm_config_cache"] == override_cache
    assert overridden["HOME"] == str(isolated_home)

    # Reject every sensitive/hijack key fail-closed in verify_env_allowlist
    forbidden_keys = [
        "LD_PRELOAD",
        "LD_LIBRARY_PATH",
        "BASH_ENV",
        "ENV",
        "IFS",
        "NODE_OPTIONS",
        "NPM_TOKEN",
        "GIT_DIR",
        "GIT_SSH_COMMAND",
        "GIT_ASKPASS",
        "PATH",
        "PYTHONPATH",
        "PYTHONHOME",
        "HOME",
        "XDG_CONFIG_HOME",
        "XDG_CACHE_HOME",
        "GH_TOKEN",
        "OPENAI_API_KEY",
    ]
    for bad_key in forbidden_keys:
        with pytest.raises(WorkspaceError, match=bad_key):
            build_sanitized_env(base_env, verify_env_allowlist=[bad_key])

    # Reject credential-bearing, query-bearing, non-http(s), malformed bracketed, or portless
    # proxy URLs (key-only error, never leaking raw value or uncaught ValueError)
    bad_proxies = [
        "http://alice:supersecret_pw@127.0.0.1:10808",
        "https://tok_secret@proxy.corp.local:3128",
        "http://127.0.0.1:10808?api_key=secret_q",
        "socks5://127.0.0.1:1080",
        "http://127.0.0.1",
        "http://127.0.0.1:10808/secret_path",
        "http://[super_secret_token]:8080",
        "http://super_secret_token[bad:8080",
        "http://host\u2100super_secret_token:8080",
    ]
    for bad_proxy in bad_proxies:
        with pytest.raises(WorkspaceError) as exc_info:
            build_sanitized_env(
                {**base_env, "HTTP_PROXY": bad_proxy},
                verify_env_allowlist=["HTTP_PROXY"],
            )
        err_msg = str(exc_info.value)
        assert "HTTP_PROXY" in err_msg
        assert "supersecret_pw" not in err_msg
        assert "tok_secret" not in err_msg
        assert "secret_q" not in err_msg
        assert "secret_path" not in err_msg
        assert "super_secret_token" not in err_msg
        assert bad_proxy not in err_msg

    # Local-only verify_proxy_url override also raises WorkspaceError (never uncaught ValueError)
    for bad_override in ("http://[super_secret_token]:8080", "http://super_secret_token[bad:8080"):
        with pytest.raises(WorkspaceError) as ov_exc:
            build_sanitized_env(base_env, verify_proxy_url=bad_override)
        ov_msg = str(ov_exc.value)
        assert "verify_proxy_url" in ov_msg
        assert "super_secret_token" not in ov_msg
        assert bad_override not in ov_msg

        with pytest.raises(WorkspaceError) as sb_exc:
            GitWorktreeSandbox(tmp_path, protected_paths=[], verify_proxy_url=bad_override)
        sb_msg = str(sb_exc.value)
        assert "verify_proxy_url" in sb_msg
        assert "super_secret_token" not in sb_msg
        assert bad_override not in sb_msg

    # Reject non-absolute, traversal, UNC, root, or control-char cache dirs (key-only error)
    bad_caches = [
        "relative/npm-cache",
        "../escape-cache",
        "~/home-cache",
        "/tmp/../etc/secret_dir",
        "/tmp/bad\nsecret_dir",
        "//unc-host/share",
        "/",
        "/tmp",
    ]
    for bad_cache in bad_caches:
        with pytest.raises(WorkspaceError) as exc_info:
            build_sanitized_env(
                {**base_env, "npm_config_cache": bad_cache},
                verify_env_allowlist=["npm_config_cache"],
            )
        err_msg = str(exc_info.value)
        assert "npm_config_cache" in err_msg
        assert "secret_dir" not in err_msg
        assert bad_cache not in err_msg

    # Reject conflicting case-variant values (reporting key names only)
    for upper_k, lower_k, val_a, val_b in (
        ("HTTP_PROXY", "http_proxy", "http://127.0.0.1:10808", "http://127.0.0.1:10999"),
        ("HTTPS_PROXY", "https_proxy", "https://proxy-a.local:3128", "https://proxy-b.local:3128"),
        ("NO_PROXY", "no_proxy", "localhost,127.0.0.1", "localhost,10.0.0.1"),
    ):
        with pytest.raises(WorkspaceError) as exc_info:
            build_sanitized_env(
                {upper_k: val_a, lower_k: val_b},
                verify_env_allowlist=[upper_k, lower_k],
            )
        err_msg = str(exc_info.value)
        assert upper_k in err_msg and lower_k in err_msg
        assert val_a not in err_msg and val_b not in err_msg


def test_github_host_auth_path_unaffected_by_verify_env_hardening() -> None:
    """`hosts/github.py` dedicated auth/network subprocess env remains unchanged."""
    from forgecruise.hosts._common import build_host_subprocess_env

    host_env = build_host_subprocess_env(
        base_env={
            "PATH": "/usr/bin:/bin",
            "HOME": "/tmp/gh-home",
            "GH_TOKEN": "ghs_dedicated_bot_token",
            "HTTPS_PROXY": "http://127.0.0.1:10808",
            "FORGECRUISE_GITHUB_APP_PRIVATE_KEY": "pem_must_strip",
        },
        extra_allow={"GH_TOKEN"},
    )
    assert host_env["GH_TOKEN"] == "ghs_dedicated_bot_token"
    assert host_env["HTTPS_PROXY"] == "http://127.0.0.1:10808"
    assert host_env["GCM_INTERACTIVE"] == "never"
    assert "FORGECRUISE_GITHUB_APP_PRIVATE_KEY" not in host_env


def _git_cmd(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["/usr/bin/git", "-c", "core.hooksPath=/dev/null", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


def _seed_conflict_branches(
    repo: Path,
    *,
    branch_name: str,
    base_files: dict[str, bytes | str],
    ours_files: dict[str, bytes | str] | None = None,
    theirs_files: dict[str, bytes | str] | None = None,
    extra_base_cmd: Any = None,
    extra_ours_cmd: Any = None,
    extra_theirs_cmd: Any = None,
) -> tuple[str, str]:
    """Create diverging `main` (T) and `branch_name` (H) commits; return `(T, H)`."""
    _git_cmd(repo, "checkout", "main")
    for rel, data in base_files.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(data, bytes):
            p.write_bytes(data)
        else:
            p.write_text(data, encoding="utf-8")
    if extra_base_cmd is not None:
        extra_base_cmd(repo)
    _git_cmd(repo, "add", "-A")
    _git_cmd(repo, "commit", "-m", "chore: seed base")

    _git_cmd(repo, "checkout", "-b", branch_name)
    for rel, data in (ours_files or {}).items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(data, bytes):
            p.write_bytes(data)
        else:
            p.write_text(data, encoding="utf-8")
    if extra_ours_cmd is not None:
        extra_ours_cmd(repo)
    if ours_files:
        _git_cmd(repo, "add", "-A")
    _git_cmd(repo, "commit", "-m", "feat: ours change")
    head_sha = _git_cmd(repo, "rev-parse", "HEAD")

    _git_cmd(repo, "checkout", "main")
    for rel, data in (theirs_files or {}).items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(data, bytes):
            p.write_bytes(data)
        else:
            p.write_text(data, encoding="utf-8")
    if extra_theirs_cmd is not None:
        extra_theirs_cmd(repo)
    if theirs_files:
        _git_cmd(repo, "add", "-A")
    _git_cmd(repo, "commit", "-m", "feat: theirs change")
    target_sha = _git_cmd(repo, "rev-parse", "HEAD")
    return target_sha, head_sha


def test_probe_merge_tree_nul_hook_disabled_clean_conflict_and_error(
    temp_repo: Path,
) -> None:
    """`probe_merge_tree` disables hooks, handles NUL paths with spaces, classifies 0/1/error."""
    hook_marker = temp_repo / ".forgecruise" / "hook_fired.txt"
    hooks_dir = temp_repo / ".git" / "hooks"
    hooks_dir.mkdir(parents=True, exist_ok=True)
    for name in ("pre-commit", "pre-merge-commit", "post-merge"):
        hp = hooks_dir / name
        hp.write_text(f"#!/bin/sh\necho fired > {hook_marker}\nexit 1\n", encoding="utf-8")
        hp.chmod(0o755)

    sandbox = GitWorktreeSandbox(temp_repo, protected_paths=["tests/"])
    # Clean probe
    t_clean, h_clean = _seed_conflict_branches(
        temp_repo,
        branch_name="fc/clean-probe",
        base_files={"app/base.py": "BASE = 1\n"},
        ours_files={"app/ours only.py": "OURS = 1\n"},
        theirs_files={"app/theirs only.py": "THEIRS = 1\n"},
    )
    res_clean = sandbox.probe_merge_tree(t_clean, h_clean)
    assert res_clean.status == "clean"
    assert res_clean.conflict_files == ()
    assert res_clean.tree_oid is not None

    # Conflict probe with spaces in filename via NUL-delimited -z output
    t_conf, h_conf = _seed_conflict_branches(
        temp_repo,
        branch_name="fc/conflict-probe",
        base_files={"app/space file.py": "X = 0\n"},
        ours_files={"app/space file.py": "X = 1\n"},
        theirs_files={"app/space file.py": "X = 2\n"},
    )
    res_conf = sandbox.probe_merge_tree(t_conf, h_conf)
    assert res_conf.status == "conflict"
    assert res_conf.conflict_files == ("app/space file.py",)

    # Error probe on missing commit SHA
    res_err = sandbox.probe_merge_tree("deadbeef" * 5, h_conf)
    assert res_err.status == "error"
    assert res_err.error
    assert not hook_marker.exists()


@pytest.mark.parametrize(
    "reject_case",
    [
        "binary_nul",
        "binary_utf8_ours_vs_binary_theirs",
        "binary_utf8_ours_vs_late_nul_theirs",
        "binary_utf8_ours_vs_non_utf8_theirs",
        "symlink",
        "submodule",
        "gitattributes_binary",
        "gitattributes_unset_diff",
        "gitattributes_unset_text",
        "gitattributes_merge_binary",
        "gitattributes_unset_merge",
        "gitattributes_lfs",
    ],
)
def test_begin_conflict_merge_rejects_unsafe_non_text_conflicts(
    temp_repo: Path, tmp_path: Path, reject_case: str
) -> None:
    """Unsafe binary/symlink/submodule/filter conflicts are rejected and cleanly aborted."""
    sandbox = GitWorktreeSandbox(temp_repo, protected_paths=["tests/"])
    branch = f"fc/reject-{reject_case}"

    if reject_case == "binary_nul":
        t_sha, h_sha = _seed_conflict_branches(
            temp_repo,
            branch_name=branch,
            base_files={"app/blob.dat": b"a\x00b\n"},
            ours_files={"app/blob.dat": b"a\x00ours\n"},
            theirs_files={"app/blob.dat": b"a\x00theirs\n"},
        )
    elif reject_case == "binary_utf8_ours_vs_binary_theirs":
        t_sha, h_sha = _seed_conflict_branches(
            temp_repo,
            branch_name=branch,
            base_files={"app/blob.dat": "base text\n"},
            ours_files={"app/blob.dat": "ours utf-8 text\n"},
            theirs_files={"app/blob.dat": b"\x89PNG\r\n\x1a\n\x00theirs\n"},
        )
    elif reject_case == "binary_utf8_ours_vs_late_nul_theirs":
        # NUL past Git's 8000-byte binary sniff window still rejected via unmerged stage blobs.
        padding = "line\n" * 2000
        t_sha, h_sha = _seed_conflict_branches(
            temp_repo,
            branch_name=branch,
            base_files={"app/blob.dat": f"{padding}base\n"},
            ours_files={"app/blob.dat": f"{padding}ours\n"},
            theirs_files={"app/blob.dat": f"{padding}theirs\n".encode() + b"\x00tail\n"},
        )
    elif reject_case == "binary_utf8_ours_vs_non_utf8_theirs":
        t_sha, h_sha = _seed_conflict_branches(
            temp_repo,
            branch_name=branch,
            base_files={"app/blob.dat": "base\n"},
            ours_files={"app/blob.dat": "ours utf-8\n"},
            theirs_files={"app/blob.dat": b"theirs \x80\xff latin\n"},
        )
    elif reject_case == "symlink":
        t_sha, h_sha = _seed_conflict_branches(
            temp_repo,
            branch_name=branch,
            base_files={"app/target_a.txt": "a\n", "app/target_b.txt": "b\n"},
            extra_base_cmd=lambda r: os.symlink("target_a.txt", r / "app" / "link.txt"),
            extra_ours_cmd=lambda r: (
                (r / "app" / "link.txt").unlink(),
                os.symlink("target_b.txt", r / "app" / "link.txt"),
                _git_cmd(r, "add", "app/link.txt"),
            ),
            extra_theirs_cmd=lambda r: (
                (r / "app" / "link.txt").unlink(),
                os.symlink("other.txt", r / "app" / "link.txt"),
                _git_cmd(r, "add", "app/link.txt"),
            ),
        )
    elif reject_case == "submodule":
        sub = tmp_path / "subrepo"
        sub.mkdir()
        _git_cmd(sub, "init", "-b", "main")
        _git_cmd(sub, "config", "user.name", "t")
        _git_cmd(sub, "config", "user.email", "t@t")
        (sub / "f.txt").write_text("v0\n", encoding="utf-8")
        _git_cmd(sub, "add", "f.txt")
        _git_cmd(sub, "commit", "-m", "s0")
        s0 = _git_cmd(sub, "rev-parse", "HEAD")
        (sub / "f.txt").write_text("v1\n", encoding="utf-8")
        _git_cmd(sub, "add", "f.txt")
        _git_cmd(sub, "commit", "-m", "s1")
        s1 = _git_cmd(sub, "rev-parse", "HEAD")
        (sub / "f.txt").write_text("v2\n", encoding="utf-8")
        _git_cmd(sub, "add", "f.txt")
        _git_cmd(sub, "commit", "-m", "s2")
        s2 = _git_cmd(sub, "rev-parse", "HEAD")
        t_sha, h_sha = _seed_conflict_branches(
            temp_repo,
            branch_name=branch,
            base_files={"app/readme.txt": "hi\n"},
            extra_base_cmd=lambda r: _git_cmd(
                r, "update-index", "--add", "--cacheinfo", f"160000,{s0},app/sub"
            ),
            extra_ours_cmd=lambda r: _git_cmd(
                r, "update-index", "--add", "--cacheinfo", f"160000,{s1},app/sub"
            ),
            extra_theirs_cmd=lambda r: _git_cmd(
                r, "update-index", "--add", "--cacheinfo", f"160000,{s2},app/sub"
            ),
        )
    elif reject_case == "gitattributes_binary":
        t_sha, h_sha = _seed_conflict_branches(
            temp_repo,
            branch_name=branch,
            base_files={".gitattributes": "app/attr.txt binary\n", "app/attr.txt": "base\n"},
            ours_files={"app/attr.txt": "ours\n"},
            theirs_files={"app/attr.txt": "theirs\n"},
        )
    elif reject_case == "gitattributes_unset_diff":
        t_sha, h_sha = _seed_conflict_branches(
            temp_repo,
            branch_name=branch,
            base_files={".gitattributes": "app/attr.txt -diff\n", "app/attr.txt": "base\n"},
            ours_files={"app/attr.txt": "ours\n"},
            theirs_files={"app/attr.txt": "theirs\n"},
        )
    elif reject_case == "gitattributes_unset_text":
        t_sha, h_sha = _seed_conflict_branches(
            temp_repo,
            branch_name=branch,
            base_files={".gitattributes": "app/attr.txt -text\n", "app/attr.txt": "base\n"},
            ours_files={"app/attr.txt": "ours\n"},
            theirs_files={"app/attr.txt": "theirs\n"},
        )
    elif reject_case == "gitattributes_merge_binary":
        t_sha, h_sha = _seed_conflict_branches(
            temp_repo,
            branch_name=branch,
            base_files={".gitattributes": "app/attr.txt merge=binary\n", "app/attr.txt": "base\n"},
            ours_files={"app/attr.txt": "ours\n"},
            theirs_files={"app/attr.txt": "theirs\n"},
        )
    elif reject_case == "gitattributes_unset_merge":
        t_sha, h_sha = _seed_conflict_branches(
            temp_repo,
            branch_name=branch,
            base_files={".gitattributes": "app/attr.txt -merge\n", "app/attr.txt": "base\n"},
            ours_files={"app/attr.txt": "ours\n"},
            theirs_files={"app/attr.txt": "theirs\n"},
        )
    else:  # gitattributes_lfs
        t_sha, h_sha = _seed_conflict_branches(
            temp_repo,
            branch_name=branch,
            base_files={".gitattributes": "app/lfs.txt filter=lfs\n", "app/lfs.txt": "base\n"},
            ours_files={"app/lfs.txt": "ours\n"},
            theirs_files={"app/lfs.txt": "theirs\n"},
        )

    wt, _base = sandbox.checkout_existing_branch(f"FIX-{reject_case.upper()}", branch, "main")
    try:
        start = sandbox.begin_conflict_merge(wt, t_sha, h_sha)
        assert start.status == "rejected", f"Expected rejected for {reject_case}, got {start}"
        assert start.active_merge is None
        # Merge must have been cleanly aborted leaving zero MERGE_HEAD / dirty state
        assert _git_cmd(wt, "status", "--porcelain") == ""
    finally:
        sandbox.cleanup_worktree(wt)


def test_conflict_controller_staging_t_to_w_boundary_markers_and_post_commit(
    temp_repo: Path,
) -> None:
    """Verify empty allowed_paths, controller staging, T->W check, markers, and [H,T]/W check."""
    fixture_header = (
        'DOC_EXAMPLE = """\n'
        "<<<<<<< HEAD\n"
        "pre-existing fixture ours\n"
        "=======\n"
        "pre-existing fixture theirs\n"
        ">>>>>>> branch\n"
        '"""\n\n'
    )
    t_sha, h_sha = _seed_conflict_branches(
        temp_repo,
        branch_name="fc/FIX-058-markers",
        base_files={
            ".gitattributes": "app/custom.txt conflict-marker-size=10\n",
            "app/mod.py": fixture_header + "VALUE = 0\n\nFOOTER = True\n",
            "app/custom.txt": "top\nmid_base\nbottom\n",
            "app/untouched.py": "KEEP = 1\n",
        },
        ours_files={
            "app/mod.py": fixture_header + "VALUE = 1\n\nFOOTER = True\n",
            "app/custom.txt": "top\nmid_ours\nbottom\n",
        },
        theirs_files={
            "app/mod.py": fixture_header + "VALUE = 2\n\nFOOTER = True\n",
            "app/custom.txt": "top\nmid_theirs\nbottom\n",
            "app/target_only.py": "TARGET = True\n",
        },
    )
    sandbox = GitWorktreeSandbox(temp_repo, protected_paths=["tests/"])
    wt, _base = sandbox.checkout_existing_branch("FIX-058", "fc/FIX-058-markers", "main")
    spec = SpecContract(
        id="FIX-058",
        slug="markers",
        title="Conflict markers and boundaries",
        kind=SpecKind.FIX,
        allowed_paths=["app/mod.py", "app/custom.txt"],
    )
    try:
        start = sandbox.begin_conflict_merge(wt, t_sha, h_sha)
        assert start.status == "conflict" and start.active_merge is not None
        active = start.active_merge
        assert active.conflict_paths == ("app/custom.txt", "app/mod.py")

        # 1. Empty allowed_paths explicitly rejects auto-resolution
        empty_spec = spec.model_copy(update={"allowed_paths": []})
        res_empty = sandbox.validate_and_stage_conflict_resolution(active, empty_spec)
        assert res_empty.ok is False
        assert "empty" in res_empty.reason.lower()

        # 2. Remaining diff3 `|||||||` or custom 10-char marker in resolved block is rejected
        (wt / "app" / "mod.py").write_text(
            fixture_header + "||||||| base\nVALUE = 3\n\nFOOTER = True\n",
            encoding="utf-8",
        )
        (wt / "app" / "custom.txt").write_text("top\nmid_merged\nbottom\n", encoding="utf-8")
        res_diff3 = sandbox.validate_and_stage_conflict_resolution(active, spec)
        assert res_diff3.ok is False
        assert "conflict marker" in res_diff3.reason.lower()

        (wt / "app" / "mod.py").write_text(
            fixture_header + "VALUE = 3\n\nFOOTER = True\n", encoding="utf-8"
        )
        (wt / "app" / "custom.txt").write_text(
            "top\n<<<<<<<<<< HEAD\nmid_merged\nbottom\n", encoding="utf-8"
        )
        res_custom = sandbox.validate_and_stage_conflict_resolution(active, spec)
        assert res_custom.ok is False
        assert "conflict marker" in res_custom.reason.lower()

        # 3. Untracked file outside allowed_paths routes to path_boundary_violation
        (wt / "app" / "custom.txt").write_text("top\nmid_merged\nbottom\n", encoding="utf-8")
        (wt / "app" / "mod.py").write_text(
            fixture_header + "VALUE = 3\n\nFOOTER = True\n", encoding="utf-8"
        )
        (wt / "app" / "extra_untracked.py").write_text("X = 1\n", encoding="utf-8")
        res_untracked = sandbox.validate_and_stage_conflict_resolution(active, spec)
        assert res_untracked.ok is False
        assert res_untracked.path_boundary_violation is True
        assert res_untracked.boundary_check is not None
        assert "app/extra_untracked.py" in res_untracked.boundary_check.outside_allowed
        sandbox.abort_conflict_merge(active)

        # 4. Out-of-scope T -> W path routes to path_boundary_violation
        start_oob = sandbox.begin_conflict_merge(wt, t_sha, h_sha)
        assert start_oob.status == "conflict" and start_oob.active_merge is not None
        (wt / "app" / "mod.py").write_text(
            fixture_header + "VALUE = 3\n\nFOOTER = True\n", encoding="utf-8"
        )
        (wt / "app" / "custom.txt").write_text("top\nmid_merged\nbottom\n", encoding="utf-8")
        narrow_spec = spec.model_copy(update={"allowed_paths": ["app/mod.py"]})
        res_oob = sandbox.validate_and_stage_conflict_resolution(
            start_oob.active_merge, narrow_spec
        )
        assert res_oob.ok is False
        assert res_oob.path_boundary_violation is True
        assert res_oob.boundary_check is not None
        assert "app/custom.txt" in res_oob.boundary_check.outside_allowed

        # Re-open fresh conflict merge and resolve cleanly, including top-of-file/non-conflict
        # semantic edits AND updating a non-conflicting file within allowed_paths!
        sandbox.abort_conflict_merge(start_oob.active_merge)
        start2 = sandbox.begin_conflict_merge(wt, t_sha, h_sha)
        assert start2.status == "conflict" and start2.active_merge is not None
        active2 = start2.active_merge
        (wt / "app" / "mod.py").write_text(
            "import os\n\n" + fixture_header + "VALUE = 3\n\nFOOTER = False\n", encoding="utf-8"
        )
        (wt / "app" / "custom.txt").write_text("top\nmid_merged\nbottom\n", encoding="utf-8")
        (wt / "app" / "untouched.py").write_text("KEEP = 2\n", encoding="utf-8")
        expanded_spec = spec.model_copy(
            update={"allowed_paths": ["app/mod.py", "app/custom.txt", "app/untouched.py"]}
        )
        res_ok = sandbox.validate_and_stage_conflict_resolution(active2, expanded_spec)
        assert res_ok.ok is True
        assert res_ok.tree_oid is not None
        assert res_ok.boundary_check is not None
        assert res_ok.boundary_check.changed_files == [
            "app/custom.txt",
            "app/mod.py",
            "app/untouched.py",
        ]

        # 5. Commit 2-parent merge commit and verify tree == W and parents == (H, T)
        commit_res = sandbox.commit_conflict_merge(
            active2,
            expected_tree_oid=res_ok.tree_oid,
            message="merge: resolve conflicts for FIX-058",
        )
        assert commit_res.ok is True
        assert commit_res.tree_oid == res_ok.tree_oid
        assert commit_res.parents == (h_sha, t_sha)
        assert commit_res.head_sha is not None
        # Pre-existing fixture preserved verbatim
        assert "pre-existing fixture ours" in (wt / "app" / "mod.py").read_text(encoding="utf-8")
    finally:
        sandbox.cleanup_worktree(wt)


def test_conflict_markers_allow_independent_heading_additions(temp_repo: Path) -> None:
    """Automatic and manual merges can both inherit new RST title underlines."""
    branch = "fc/FIX-058-headings"
    base = "Welcome\n=======\n\nIntroduction\n\nBody\n\nConclusion\n"
    ours = "Our API\n=======\n\n"
    theirs = "\nNew API\n=======\n"
    guide, manual = "docs/guide.rst", "docs/manual.rst"
    t_sha, h_sha = _seed_conflict_branches(
        temp_repo,
        branch_name=branch,
        base_files={guide: base, manual: base},
        ours_files={guide: ours + base, manual: ours + base.replace("Body", "Ours")},
        theirs_files={guide: base + theirs, manual: base.replace("Body", "Theirs") + theirs},
    )
    sandbox = GitWorktreeSandbox(temp_repo, protected_paths=["tests/"])
    spec = SpecContract(
        id="FIX-058",
        slug="headings",
        title="Preserve both headings",
        kind=SpecKind.FIX,
        allowed_paths=["docs/"],
    )
    wt, _ = sandbox.checkout_existing_branch(spec.id, branch, "main")
    try:
        active = sandbox.begin_conflict_merge(wt, t_sha, h_sha).active_merge
        assert active is not None and active.conflict_paths == (manual,)
        assert (wt / guide).read_text() == ours + base + theirs
        resolved = ours + base.replace("Body", "Both") + theirs
        (wt / manual).write_text(resolved + "=======\n")
        extra = sandbox.validate_and_stage_conflict_resolution(active, spec)
        assert not extra.ok and "conflict marker" in extra.reason and manual in extra.reason
        (wt / manual).write_text(resolved)
        stage = sandbox.validate_and_stage_conflict_resolution(active, spec)
        assert stage.ok, stage.reason
    finally:
        sandbox.cleanup_worktree(wt)


def test_post_commit_invariant_failure_isolates_candidate_without_updating_branch(
    temp_repo: Path,
) -> None:
    """Mismatch on post-commit `tree == W` / `parents == [H, T]` isolates candidate safely."""
    t_sha, h_sha = _seed_conflict_branches(
        temp_repo,
        branch_name="fc/FIX-058-isolate",
        base_files={"app/iso.py": "V = 0\n"},
        ours_files={"app/iso.py": "V = 1\n"},
        theirs_files={"app/iso.py": "V = 2\n"},
    )
    sandbox = GitWorktreeSandbox(temp_repo, protected_paths=["tests/"])
    wt, _base = sandbox.checkout_existing_branch("FIX-059", "fc/FIX-058-isolate", "main")
    spec = SpecContract(
        id="FIX-059",
        slug="isolate",
        title="Isolate bad post-commit candidate",
        kind=SpecKind.FIX,
        allowed_paths=["app/iso.py"],
    )
    try:
        start = sandbox.begin_conflict_merge(wt, t_sha, h_sha)
        assert start.status == "conflict" and start.active_merge is not None
        active = start.active_merge
        (wt / "app" / "iso.py").write_text("V = 3\n", encoding="utf-8")
        stage = sandbox.validate_and_stage_conflict_resolution(active, spec)
        assert stage.ok is True and stage.tree_oid is not None

        # Simulate unexpected post-commit tree mismatch by returning a mismatched tree OID
        orig_get_tree = sandbox.get_tree_oid
        sandbox.get_tree_oid = lambda _wt, _ref="HEAD": "0" * 40  # type: ignore[method-assign]
        try:
            commit_res = sandbox.commit_conflict_merge(
                active, expected_tree_oid=stage.tree_oid, message="merge: bad tree check"
            )
        finally:
            sandbox.get_tree_oid = orig_get_tree  # type: ignore[method-assign]

        assert commit_res.ok is False
        assert commit_res.post_commit_invariant_failed is True
        assert commit_res.isolated_candidate_sha is not None
        # Branch ref was restored back to original H so bad candidate cannot be pushed
        assert _git_cmd(temp_repo, "rev-parse", "refs/heads/fc/FIX-058-isolate") == h_sha
        # Worktree is detached at the isolated candidate for forensic inspection
        assert _git_cmd(wt, "rev-parse", "HEAD") == commit_res.isolated_candidate_sha
    finally:
        sandbox.cleanup_worktree(wt)


def test_conflict_resolve_runs_spec_immutability_guard_on_exception_and_cancel(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    """`SpecImmutabilityGuard` restores tampered `spec.md` on both runner error and cancel."""
    from forgecruise.engine._coding import SpecImmutabilityGuard
    from forgecruise.engine._conflict_resolve import resolve_merge_conflict
    from forgecruise.engine.workflow import WorkflowEngine
    from forgecruise.hosts.local import LocalGitAdapter
    from forgecruise.models import HandoffStage, NeedsHumanGate
    from forgecruise.runners.mock import MockRunner

    t_sha, h_sha = _seed_conflict_branches(
        temp_repo,
        branch_name="fc/FIX-001-guard-cancel",
        base_files={"app/g.py": "G = 0\n"},
        ours_files={"app/g.py": "G = 1\n"},
        theirs_files={"app/g.py": "G = 2\n"},
    )
    cfg = load_config(temp_repo)
    spec_store = FilesystemSpecStore(specs_root_path(temp_repo, cfg), repo_root=temp_repo)
    spec = spec_store.create_spec(
        kind=SpecKind.FIX,
        slug="guard-cancel",
        title="Guard check on cancel and exception",
        target_branch="main",
        allowed_paths=["app/g.py"],
    )
    spec_store.mark_ready(spec.id)
    spec_path = spec_store.resolve_spec_path(spec)
    original_bytes = spec_path.read_bytes()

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
    wt, _base = sandbox.checkout_existing_branch(spec.id, "fc/FIX-001-guard-cancel", "main")
    try:
        # 1. Tamper + pre-set stop_event (cancellation path)
        guard = SpecImmutabilityGuard(spec_store, spec)
        spec_path.write_text(
            original_bytes.decode("utf-8").replace("Guard check", "TAMPERED"), encoding="utf-8"
        )
        run1 = runtime_store.create_run(
            RunRecord(
                id=runtime_store.next_run_id(),
                spec_id=spec.id,
                phase=RunPhase.VERIFYING,
                stage=RunStage.CONVERGE,
                branch_name="fc/FIX-001-guard-cancel",
                target_branch="main",
                head_sha=h_sha,
            )
        )
        stop_ev = threading.Event()
        stop_ev.set()
        res_cancel = resolve_merge_conflict(
            engine.runtime,
            spec=spec,
            eval_spec=spec,
            run=run1,
            worktree_path=wt,
            target_sha=t_sha,
            head_sha=h_sha,
            round_num=0,
            active_lessons=[],
            immutability_guard=guard,
            coding_runner=MockRunner(),
            stage="converge",
            handoff_stage=HandoffStage.CONVERGE,
            stop_event=stop_ev,
        )
        assert res_cancel.resolved is False
        assert res_cancel.run.needs_human_gate == NeedsHumanGate.PATH_BOUNDARY_VIOLATION
        assert spec_path.read_bytes() == original_bytes

        # 2. Tamper + runner raises exception
        class _TamperCrashRunner(MockRunner):
            def run_coding(
                self, request: CodingRequest, lessons: list[Any], **_kw: Any
            ) -> CodingResult:
                spec_path.write_text("tampered\n", encoding="utf-8")
                raise RuntimeError("runner crashed after tampering")

        run2 = runtime_store.create_run(
            RunRecord(
                id=runtime_store.next_run_id(),
                spec_id=spec.id,
                phase=RunPhase.VERIFYING,
                stage=RunStage.CONVERGE,
                branch_name="fc/FIX-001-guard-cancel",
                target_branch="main",
                head_sha=h_sha,
            )
        )
        res_exc = resolve_merge_conflict(
            engine.runtime,
            spec=spec,
            eval_spec=spec,
            run=run2,
            worktree_path=wt,
            target_sha=t_sha,
            head_sha=h_sha,
            round_num=0,
            active_lessons=[],
            immutability_guard=guard,
            coding_runner=_TamperCrashRunner(),
            stage="converge",
            handoff_stage=HandoffStage.CONVERGE,
        )
        assert res_exc.resolved is False
        assert res_exc.run.needs_human_gate == NeedsHumanGate.PATH_BOUNDARY_VIOLATION
        assert spec_path.read_bytes() == original_bytes
        assert _git_cmd(wt, "status", "--porcelain") == ""
    finally:
        sandbox.cleanup_worktree(wt)


def test_abort_conflict_merge_recovers_after_runner_edits_automerged_and_tracked_files(
    temp_repo: Path,
) -> None:
    """`abort_conflict_merge` resets cleanly even when runner dirties auto-merged/tracked files."""
    t_sha, h_sha = _seed_conflict_branches(
        temp_repo,
        branch_name="fc/FIX-058-abort-dirty",
        base_files={
            "app/mod.py": "VAL = 0\n",
            "app/automerged.py": "AUTO = 0\n",
            "app/untouched.py": "KEEP = 0\n",
        },
        ours_files={"app/mod.py": "VAL = 1\n"},
        theirs_files={"app/mod.py": "VAL = 2\n", "app/automerged.py": "AUTO = 2\n"},
    )
    sandbox = GitWorktreeSandbox(temp_repo, protected_paths=["tests/"])
    wt, _base = sandbox.checkout_existing_branch("FIX-058-AB", "fc/FIX-058-abort-dirty", "main")
    try:
        # 1. Runner edits an auto-merged non-conflict file -> `git merge --abort` fails exit 128;
        #    hard-reset fallback must still clear MERGE_HEAD and restore a clean worktree.
        start1 = sandbox.begin_conflict_merge(wt, t_sha, h_sha)
        assert start1.status == "conflict" and start1.active_merge is not None
        (wt / "app" / "automerged.py").write_text("AUTO = 999\n", encoding="utf-8")
        (wt / "app/new.py").write_text("NEW = True\n")
        assert sandbox.abort_conflict_merge(start1.active_merge) is True
        assert _git_cmd(wt, "status", "--porcelain") == ""
        assert (wt / "app" / "automerged.py").read_text(encoding="utf-8") == "AUTO = 0\n"

        # 2. Runner edits an untouched tracked file -> `git merge --abort` leaves dirty tracked
        #    edits; hard-reset fallback must restore clean worktree so retries succeed.
        start2 = sandbox.begin_conflict_merge(wt, t_sha, h_sha)
        assert start2.status == "conflict" and start2.active_merge is not None
        (wt / "app" / "untouched.py").write_text("KEEP = 999\n", encoding="utf-8")
        assert sandbox.abort_conflict_merge(start2.active_merge) is True
        assert _git_cmd(wt, "status", "--porcelain") == ""
        assert (wt / "app" / "untouched.py").read_text(encoding="utf-8") == "KEEP = 0\n"

        # 3. A pre-staging failure can leave new files and an escaping symlink.
        ignored = wt / "__pycache__/keep.pyc"
        ignored.parent.mkdir()
        ignored.write_text("preserve")
        start3 = sandbox.begin_conflict_merge(wt, t_sha, h_sha)
        assert start3.status == "conflict" and start3.active_merge is not None
        new_file = wt / "app/new/helper.py"
        new_file.parent.mkdir()
        new_file.write_text("NEW = True\n")
        outside = temp_repo / "outside"
        outside.write_text("external")
        link = wt / "app/link"
        link.symlink_to(outside)
        assert sandbox.abort_conflict_merge(start3.active_merge) is True
        assert not link.is_symlink() and not new_file.exists()
        assert outside.read_text() == "external"
        assert ignored.read_text() == "preserve"
        retry = sandbox.begin_conflict_merge(wt, t_sha, h_sha)
        assert retry.active_merge is not None
        assert sandbox.abort_conflict_merge(retry.active_merge)
    finally:
        sandbox.cleanup_worktree(wt)


def test_conflict_staged_out_of_scope_index_and_unmerged_edits_route_to_path_boundary_violation(
    temp_repo: Path, runtime_store: RuntimeStore
) -> None:
    """Runner-staged protected/out-of-scope index mutations route to `PATH_BOUNDARY_VIOLATION`."""
    from forgecruise.engine._coding import SpecImmutabilityGuard
    from forgecruise.engine._conflict_resolve import resolve_merge_conflict
    from forgecruise.engine.workflow import WorkflowEngine
    from forgecruise.hosts.local import LocalGitAdapter
    from forgecruise.models import HandoffStage, NeedsHumanGate, StepKind, StepStatus
    from forgecruise.runners.mock import MockRunner

    t_sha, h_sha = _seed_conflict_branches(
        temp_repo,
        branch_name="fc/FIX-001-staged-oob",
        base_files={"app/mod.py": "M = 0\n", "app/other.py": "O = 0\n"},
        ours_files={"app/mod.py": "M = 1\n"},
        theirs_files={"app/mod.py": "M = 2\n"},
    )
    sandbox = GitWorktreeSandbox(temp_repo, protected_paths=["tests/"])
    spec = SpecContract(
        id="FIX-060",
        slug="staged-oob",
        title="Staged out-of-scope index mutations",
        kind=SpecKind.FIX,
        allowed_paths=["app/mod.py"],
    )
    wt, _base = sandbox.checkout_existing_branch(spec.id, "fc/FIX-001-staged-oob", "main")
    try:
        # A. Runner modifies and stages a protected file (`git add tests/test_service.py`)
        start_a = sandbox.begin_conflict_merge(wt, t_sha, h_sha)
        assert start_a.status == "conflict" and start_a.active_merge is not None
        (wt / "app" / "mod.py").write_text("M = 3\n", encoding="utf-8")
        (wt / "tests" / "test_service.py").write_text("# runner tampered\n", encoding="utf-8")
        _git_cmd(wt, "add", "tests/test_service.py")
        res_a = sandbox.validate_and_stage_conflict_resolution(start_a.active_merge, spec)
        assert res_a.ok is False
        assert res_a.path_boundary_violation is True
        assert res_a.boundary_check is not None
        assert "tests/test_service.py" in res_a.boundary_check.unauthorized_protected
        assert sandbox.abort_conflict_merge(start_a.active_merge) is True

        # B. Runner deletes and stages an out-of-allowed_paths file (`git rm app/other.py`)
        start_b = sandbox.begin_conflict_merge(wt, t_sha, h_sha)
        assert start_b.status == "conflict" and start_b.active_merge is not None
        (wt / "app" / "mod.py").write_text("M = 3\n", encoding="utf-8")
        _git_cmd(wt, "rm", "app/other.py")
        res_b = sandbox.validate_and_stage_conflict_resolution(start_b.active_merge, spec)
        assert res_b.ok is False
        assert res_b.path_boundary_violation is True
        assert res_b.boundary_check is not None
        assert "app/other.py" in res_b.boundary_check.outside_allowed
        assert sandbox.abort_conflict_merge(start_b.active_merge) is True

        # C. Runner introduces an unexpected unmerged entry for an out-of-scope path
        start_c = sandbox.begin_conflict_merge(wt, t_sha, h_sha)
        assert start_c.status == "conflict" and start_c.active_merge is not None
        blob_oid = _git_cmd(wt, "rev-parse", "HEAD:app/other.py")
        subprocess.run(
            ["/usr/bin/git", "-c", "core.hooksPath=/dev/null", "update-index", "--index-info"],
            cwd=wt,
            input=f"0 {'0' * 40}\tapp/other.py\n100644 {blob_oid} 2\tapp/other.py\n",
            text=True,
            check=True,
            capture_output=True,
        )
        res_c = sandbox.validate_and_stage_conflict_resolution(start_c.active_merge, spec)
        assert res_c.ok is False
        assert res_c.path_boundary_violation is True
        assert res_c.boundary_check is not None
        assert "app/other.py" in res_c.boundary_check.outside_allowed
        assert sandbox.abort_conflict_merge(start_c.active_merge) is True

        # D. End-to-end `resolve_merge_conflict` routes runner-staged protected edit to Gate #2
        cfg = load_config(temp_repo)
        spec_store = FilesystemSpecStore(specs_root_path(temp_repo, cfg), repo_root=temp_repo)
        real_spec = spec_store.create_spec(
            kind=SpecKind.FIX,
            slug="staged-oob",
            title="Staged protected edit gate routing",
            target_branch="main",
            allowed_paths=["app/mod.py"],
        )
        spec_store.mark_ready(real_spec.id)
        engine = WorkflowEngine(
            repo_root=temp_repo,
            config=cfg,
            spec_store=spec_store,
            store=runtime_store,
            sandbox=sandbox,
            runner=MockRunner(),
            host=LocalGitAdapter(temp_repo, runtime_store),
        )

        class _StageProtectedRunner(MockRunner):
            def run_coding(
                self, request: CodingRequest, lessons: list[Any], **_kw: Any
            ) -> CodingResult:
                (request.worktree_path / "app" / "mod.py").write_text("M = 3\n", encoding="utf-8")
                (request.worktree_path / "tests" / "test_service.py").write_text(
                    "# staged protected\n", encoding="utf-8"
                )
                _git_cmd(request.worktree_path, "add", "tests/test_service.py")
                return CodingResult(summary="staged protected file", duration_ms=5)

        run = runtime_store.create_run(
            RunRecord(
                id=runtime_store.next_run_id(),
                spec_id=real_spec.id,
                phase=RunPhase.VERIFYING,
                stage=RunStage.CONVERGE,
                branch_name="fc/FIX-001-staged-oob",
                target_branch="main",
                head_sha=h_sha,
            )
        )
        out = resolve_merge_conflict(
            engine.runtime,
            spec=real_spec,
            eval_spec=real_spec,
            run=run,
            worktree_path=wt,
            target_sha=t_sha,
            head_sha=h_sha,
            round_num=0,
            active_lessons=[],
            immutability_guard=SpecImmutabilityGuard(spec_store, real_spec),
            coding_runner=_StageProtectedRunner(),
            stage="converge",
            handoff_stage=HandoffStage.CONVERGE,
        )
        assert out.resolved is False
        assert out.run.needs_human_gate == NeedsHumanGate.PATH_BOUNDARY_VIOLATION
        steps = runtime_store.list_steps(run.id)
        assert any(s.kind == StepKind.PATH_CHECK and s.status == StepStatus.FAILED for s in steps)
        assert _git_cmd(wt, "status", "--porcelain") == ""
    finally:
        sandbox.cleanup_worktree(wt)
