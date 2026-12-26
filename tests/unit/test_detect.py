"""Unit tests for `forgecruise.detect` capability probing and read-only env detection."""

from __future__ import annotations

import json
import stat
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from forgecruise import detect
from forgecruise.config import RunnerKind
from forgecruise.detect import (
    HOST_TOOLCHAIN_ENV_EXCLUSIONS,
    DetectedSoloEnvironment,
    DetectedVerifyCandidate,
    RunnerCapabilities,
    build_probe_env,
    check_python_import_shadowing,
    clear_runner_capability_cache,
    detect_solo_environment,
    probe_runner_capabilities,
    strip_host_toolchain_env,
)
from pydantic import ValidationError


@pytest.fixture(autouse=True)
def _reset_probe_cache() -> None:
    clear_runner_capability_cache()


def _git(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-c", "core.hooksPath=/dev/null", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    )


def _init_git_repo(repo: Path, *, branch: str = "main", commit: bool = True) -> str | None:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-b", branch)
    _git(repo, "config", "user.name", "Test User")
    _git(repo, "config", "user.email", "test@example.com")
    if not commit:
        return None
    (repo / "README.md").write_text("# Demo\n", encoding="utf-8")
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-m", "initial commit")
    return _git(repo, "rev-parse", "HEAD").stdout.strip()


def _make_fake_cli(
    path: Path,
    *,
    version_output: str,
    help_args: list[str],
    help_output: str,
    env_dump_file: Path | None = None,
    counter_file: Path | None = None,
) -> Path:
    lines = [
        f"#!{sys.executable}",
        "import json, os, pathlib, sys",
    ]
    if counter_file is not None:
        lines.extend(
            [
                f"counter = pathlib.Path({str(counter_file)!r})",
                "count = int(counter.read_text()) if counter.exists() else 0",
                "counter.write_text(str(count + 1))",
            ]
        )
    lines.extend(
        [
            "if sys.argv[1:] == ['--version']:",
            f"    print({version_output!r})",
            "    sys.exit(0)",
            f"if sys.argv[1:] == {help_args!r}:",
        ]
    )
    if env_dump_file is not None:
        lines.extend(
            [
                f"    with open({str(env_dump_file)!r}, 'w', encoding='utf-8') as fh:",
                "        json.dump(sorted(os.environ.keys()), fh)",
            ]
        )
    lines.extend(
        [
            f"    print({help_output!r})",
            "    sys.exit(0)",
            "sys.exit(2)",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def _make_executable_script(path: Path, body: str) -> Path:
    path.write_text(f"#!{sys.executable}\n{textwrap.dedent(body).lstrip()}", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def _stub_no_runners(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure detect_solo_environment does not depend on host-installed codex/agy binaries."""
    monkeypatch.setattr(
        detect,
        "probe_runner_capabilities",
        lambda kind, *, binary=None, bypass_cache=False: RunnerCapabilities(
            runner=(
                RunnerKind.ANTIGRAVITY.value
                if str(kind).lower() in {"agy", "antigravity"}
                else (kind.value if isinstance(kind, RunnerKind) else str(kind).lower())
            ),
            available=False,
            requires_explicit_consent=str(kind).lower() in {"agy", "antigravity"},
            error="stubbed unavailable",
        ),
    )


# ---------------------------------------------------------------------------
# Strict Pydantic Model Contracts & Sanitized Env Helpers
# ---------------------------------------------------------------------------


def test_models_forbid_extra_fields() -> None:
    with pytest.raises(ValidationError):
        RunnerCapabilities(runner="codex", unexpected="nope")  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        DetectedVerifyCandidate(
            command="pytest -q",
            source="pyproject.toml",
            unknown=True,  # type: ignore[call-arg]
        )
    with pytest.raises(ValidationError):
        DetectedSoloEnvironment(extra_field=123)  # type: ignore[call-arg]


def test_host_toolchain_exclusions_and_probe_env_sanitization() -> None:
    assert set(HOST_TOOLCHAIN_ENV_EXCLUSIONS) == {"CARGO_HOME", "GOPATH", "RUSTUP_HOME"}

    raw = {
        "PATH": "/usr/bin:/bin",
        "LANG": "C.UTF-8",
        "CARGO_HOME": "/opt/cargo",
        "GOPATH": "/opt/go",
        "RUSTUP_HOME": "/opt/rustup",
        "OPENAI_API_KEY": "dummy-openai-key-value",
        "ANTHROPIC_API_KEY": "dummy-anthropic-key-value",
        "GITHUB_TOKEN": "dummy-github-token-value",
        "HTTP_PROXY": "http://127.0.0.1:8080",
        "CODEX_HOME": "/opt/codex",
    }
    stripped = strip_host_toolchain_env(raw)
    for forbidden in ("CARGO_HOME", "GOPATH", "RUSTUP_HOME"):
        assert forbidden not in stripped
    assert stripped["PATH"] == "/usr/bin:/bin"

    probe_env = build_probe_env(
        base_env=raw,
        extra_env={
            "CARGO_HOME": "/should-not-leak",
            "GOPATH": "/should-not-leak",
            "RUSTUP_HOME": "/should-not-leak",
            "CUSTOM_SECRET_TOKEN": "nope",
            "SAFE_PROBE_FLAG": "1",
        },
    )
    for forbidden in (
        "CARGO_HOME",
        "GOPATH",
        "RUSTUP_HOME",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GITHUB_TOKEN",
        "HTTP_PROXY",
        "CODEX_HOME",
        "CUSTOM_SECRET_TOKEN",
    ):
        assert forbidden not in probe_env
    assert probe_env["SAFE_PROBE_FLAG"] == "1"
    assert probe_env["AGY_CLI_DISABLE_AUTO_UPDATE"] == "1"


# ---------------------------------------------------------------------------
# Runner Capability Probing (Codex 0.178+, Legacy, Fail-Fast, Agy, Mock, Cache)
# ---------------------------------------------------------------------------


def test_probe_codex_modern_0_178_flags_and_sanitized_subprocess_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_dump_file = tmp_path / "env_dump.json"
    fake_codex = _make_fake_cli(
        tmp_path / "codex",
        version_output="codex-cli 0.178.0",
        help_args=["exec", "--help"],
        env_dump_file=env_dump_file,
        help_output=textwrap.dedent(
            """
            Usage: codex exec [OPTIONS] [PROMPT]

            Options:
              -s, --sandbox <SANDBOX_MODE>
                      Select the sandbox policy
                      [possible values: read-only, workspace-write, danger-full-access]
                  --approve-for-me
                      Automatic approval inside workspace-write sandbox
                  --ephemeral
                      Run without persisting session files to disk
                  --ignore-rules
                      Do not load user or project execpolicy .rules files
                  --json
                      Print events to stdout as JSONL
            """
        ),
    )

    monkeypatch.setenv("CARGO_HOME", "/opt/host-cargo")
    monkeypatch.setenv("GOPATH", "/opt/host-go")
    monkeypatch.setenv("RUSTUP_HOME", "/opt/host-rustup")
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-openai-key")
    monkeypatch.setenv("GITHUB_TOKEN", "dummy-gh-token")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9999")

    caps = probe_runner_capabilities(RunnerKind.CODEX, binary=str(fake_codex))
    assert caps.runner == "codex"
    assert caps.binary == str(fake_codex.resolve())
    assert caps.version == "codex-cli 0.178.0"
    assert caps.available is True
    assert caps.coding_flags == ["--approve-for-me", "--ephemeral"]
    assert "--sandbox" not in caps.coding_flags
    assert "workspace-write" not in caps.coding_flags
    assert "--dangerously-bypass-approvals-and-sandbox" not in caps.coding_flags
    assert caps.review_flags == ["--sandbox", "read-only", "--ephemeral", "--ignore-rules"]
    assert caps.supports_readonly_review is True
    assert caps.requires_explicit_consent is False
    assert caps.error is None

    seen_env_keys = set(json.loads(env_dump_file.read_text(encoding="utf-8")))
    for forbidden in (
        "CARGO_HOME",
        "GOPATH",
        "RUSTUP_HOME",
        "OPENAI_API_KEY",
        "GITHUB_TOKEN",
        "HTTP_PROXY",
    ):
        assert forbidden not in seen_env_keys


def test_probe_codex_legacy_full_auto_fallback_only_when_advertised(tmp_path: Path) -> None:
    legacy_codex = _make_fake_cli(
        tmp_path / "codex-legacy",
        version_output="codex-cli 0.112.0",
        help_args=["exec", "--help"],
        help_output=textwrap.dedent(
            """
            Usage: codex exec [OPTIONS]
            Options:
                  --full-auto           Low-friction sandboxed automatic execution
              -s, --sandbox <MODE>      Sandbox policy [possible values: read-only, workspace-write]
            """
        ),
    )

    caps = probe_runner_capabilities("codex", binary=str(legacy_codex))
    assert caps.available is True
    assert caps.version == "codex-cli 0.112.0"
    assert caps.coding_flags == ["--full-auto"]
    assert caps.review_flags == ["--sandbox", "read-only"]
    assert caps.supports_readonly_review is True
    assert caps.requires_explicit_consent is False
    assert caps.error is None


def test_probe_codex_fails_fast_on_unsupported_help_flags(tmp_path: Path) -> None:
    broken_codex = _make_fake_cli(
        tmp_path / "codex-unsupported",
        version_output="codex-cli 0.999.0",
        help_args=["exec", "--help"],
        help_output=textwrap.dedent(
            """
            Usage: codex exec [OPTIONS]
            Options:
                  --json                Output JSONL
                  --model <MODEL>       Model name
            """
        ),
    )

    caps = probe_runner_capabilities("codex", binary=str(broken_codex))
    assert caps.available is False
    assert caps.coding_flags == []
    assert caps.review_flags == []
    assert caps.supports_readonly_review is False
    assert caps.error is not None
    assert "coding flags" in caps.error.lower()
    assert "--approve-for-me" in caps.error
    assert "--full-auto" in caps.error
    assert "--sandbox workspace-write --approve-for-me" not in caps.error
    assert "read-only" in caps.error.lower()


def test_probe_codex_0_178_never_combines_sandbox_and_approve_for_me(tmp_path: Path) -> None:
    """Regression test for FIX-013: codex-cli 0.178+ rejects `--sandbox` + `--approve-for-me`."""
    modern_with_ephemeral = _make_fake_cli(
        tmp_path / "codex-0-178-ephemeral",
        version_output="codex-cli 0.178.0",
        help_args=["exec", "--help"],
        help_output=textwrap.dedent(
            """
            Usage: codex exec [OPTIONS] [PROMPT]

            Options:
              -s, --sandbox <SANDBOX_MODE>
                      Select the sandbox policy to use when executing model-generated shell
                      commands
                      [possible values: read-only, workspace-write, danger-full-access]

                  --approve-for-me
                      Route approval requests through automatic review using the
                      workspace-write sandbox

                  --dangerously-bypass-approvals-and-sandbox
                      Skip all confirmation prompts and execute commands without sandboxing.

                  --ephemeral
                      Run without persisting session files to disk

                  --ignore-rules
                      Do not load user or project execpolicy `.rules` files
            """
        ),
    )
    caps_eph = probe_runner_capabilities(RunnerKind.CODEX, binary=str(modern_with_ephemeral))
    assert caps_eph.available is True
    assert caps_eph.coding_flags == ["--approve-for-me", "--ephemeral"]
    assert not (
        "--sandbox" in caps_eph.coding_flags and "--approve-for-me" in caps_eph.coding_flags
    )
    assert "--dangerously-bypass-approvals-and-sandbox" not in caps_eph.coding_flags
    assert caps_eph.review_flags == ["--sandbox", "read-only", "--ephemeral", "--ignore-rules"]
    assert caps_eph.supports_readonly_review is True
    assert caps_eph.error is None

    modern_no_ephemeral = _make_fake_cli(
        tmp_path / "codex-0-178-no-ephemeral",
        version_output="codex-cli 0.178.0",
        help_args=["exec", "--help"],
        help_output=textwrap.dedent(
            """
            Usage: codex exec [OPTIONS] [PROMPT]
            Options:
              -s, --sandbox <SANDBOX_MODE>
                      [possible values: read-only, workspace-write]
                  --approve-for-me
                      Route approval requests through automatic review using the
                      workspace-write sandbox
            """
        ),
    )
    caps_no_eph = probe_runner_capabilities(RunnerKind.CODEX, binary=str(modern_no_ephemeral))
    assert caps_no_eph.available is True
    assert caps_no_eph.coding_flags == ["--approve-for-me"]
    assert "--sandbox" not in caps_no_eph.coding_flags
    assert caps_no_eph.review_flags == ["--sandbox", "read-only"]
    assert caps_no_eph.supports_readonly_review is True
    assert caps_no_eph.error is None

    legacy_full_auto = _make_fake_cli(
        tmp_path / "codex-legacy-fallback",
        version_output="codex-cli 0.112.0",
        help_args=["exec", "--help"],
        help_output=textwrap.dedent(
            """
            Usage: codex exec [OPTIONS]
            Options:
                  --full-auto
              -s, --sandbox <MODE> [possible values: read-only, workspace-write]
            """
        ),
    )
    caps_legacy = probe_runner_capabilities(RunnerKind.CODEX, binary=str(legacy_full_auto))
    assert caps_legacy.available is True
    assert caps_legacy.coding_flags == ["--full-auto"]
    assert caps_legacy.review_flags == ["--sandbox", "read-only"]
    assert caps_legacy.supports_readonly_review is True
    assert caps_legacy.error is None


def test_probe_codex_fails_closed_when_readonly_review_sandbox_unavailable(tmp_path: Path) -> None:
    no_ro_codex = _make_fake_cli(
        tmp_path / "codex-no-ro",
        version_output="codex-cli 0.105.0",
        help_args=["exec", "--help"],
        help_output=textwrap.dedent(
            """
            Usage: codex exec [OPTIONS]
            Options:
                  --full-auto           Automatic execution
                  --json                JSON output
            """
        ),
    )

    caps = probe_runner_capabilities("codex", binary=str(no_ro_codex))
    assert caps.available is True
    assert caps.coding_flags == ["--full-auto"]
    assert caps.supports_readonly_review is False
    assert caps.review_flags == []
    assert caps.error is not None
    assert "read-only" in caps.error.lower()


@pytest.mark.parametrize(
    ("version", "expected"),
    [
        ("codex-cli 0.112.0", ["--full-auto"]),
        ("codex-cli 0.178.0", ["--approve-for-me"]),
        ("codex-cli unknown", []),
    ],
)
def test_probe_version_selects_coding_profile_and_prose_cannot_enable_review(
    tmp_path: Path, version: str, expected: list[str]
) -> None:
    binary = _make_fake_cli(
        tmp_path / "codex",
        version_output=version,
        help_args=["exec", "--help"],
        help_output=(
            "--approve-for-me\n--full-auto\n--sandbox <MODE> [possible values: workspace-write]\n"
            "--verbose   Print read-only diagnostics even with --ephemeral\n"
        ),
    )
    caps = probe_runner_capabilities("codex", binary=str(binary))
    assert caps.coding_flags == expected
    assert caps.available == bool(expected)
    assert not caps.supports_readonly_review
    assert caps.review_flags == []


def test_probe_codex_bounded_timeout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hanging_codex = _make_executable_script(
        tmp_path / "codex-hang",
        """
        import time
        time.sleep(10)
        """,
    )
    monkeypatch.setattr(detect, "PROBE_TIMEOUT_SEC", 0.2)

    caps = probe_runner_capabilities("codex", binary=str(hanging_codex))
    assert caps.available is False
    assert caps.supports_readonly_review is False
    assert caps.error is not None
    assert "timed out" in caps.error.lower()


def test_probe_antigravity_always_requires_explicit_consent(tmp_path: Path) -> None:
    fake_agy = _make_fake_cli(
        tmp_path / "agy",
        version_output="1.6.4",
        help_args=["--help"],
        help_output=textwrap.dedent(
            """
            Usage of agy:
              --dangerously-skip-permissions  Auto-approve all tool permission requests
              --sandbox                       Run in a sandbox with terminal restrictions enabled
            """
        ),
    )

    caps = probe_runner_capabilities("agy", binary=str(fake_agy))
    assert caps.runner == "antigravity"
    assert caps.binary == str(fake_agy.resolve())
    assert caps.version == "1.6.4"
    assert caps.available is True
    assert caps.coding_flags == ["--dangerously-skip-permissions"]
    assert caps.review_flags == ["--sandbox"]
    assert caps.supports_readonly_review is True
    assert caps.requires_explicit_consent is True
    assert caps.error is None

    missing_caps = probe_runner_capabilities(
        RunnerKind.ANTIGRAVITY, binary=str(tmp_path / "missing-agy")
    )
    assert missing_caps.available is False
    assert missing_caps.requires_explicit_consent is True
    assert missing_caps.error is not None


def test_probe_unsupported_antigravity_version_cannot_opt_in_via_help(tmp_path: Path) -> None:
    binary = _make_fake_cli(
        tmp_path / "agy",
        version_output="2.0.0",
        help_args=["--help"],
        help_output="--dangerously-skip-permissions --sandbox",
    )
    caps = probe_runner_capabilities("agy", binary=str(binary))
    assert caps.requires_explicit_consent
    assert not caps.available and not caps.supports_readonly_review
    assert caps.error and "version" in caps.error


def test_probe_mock_available_only_when_explicitly_requested() -> None:
    caps = probe_runner_capabilities(RunnerKind.MOCK)
    assert caps.runner == "mock"
    assert caps.available is True
    assert caps.supports_readonly_review is True
    assert caps.requires_explicit_consent is False
    assert caps.error is None


def test_probe_cache_and_bypass_cache(tmp_path: Path) -> None:
    counter_file = tmp_path / "count.txt"
    fake_codex = _make_executable_script(
        tmp_path / "codex-counted",
        f"""
        import pathlib, sys
        p = pathlib.Path({str(counter_file)!r})
        count = int(p.read_text()) if p.exists() else 0
        p.write_text(str(count + 1))
        if sys.argv[1:] == ["--version"]:
            print("codex-cli 0.178.0")
            sys.exit(0)
        if sys.argv[1:] == ["exec", "--help"]:
            print("--sandbox read-only workspace-write --approve-for-me --ephemeral --ignore-rules")
            sys.exit(0)
        """,
    )

    first = probe_runner_capabilities("codex", binary=str(fake_codex))
    second = probe_runner_capabilities("codex", binary=str(fake_codex))
    assert first == second
    assert int(counter_file.read_text(encoding="utf-8")) == 2  # --version + exec --help once

    # Mutating returned list must not corrupt the cache.
    first.coding_flags.append("--mutated")
    third = probe_runner_capabilities("codex", binary=str(fake_codex))
    assert "--mutated" not in third.coding_flags
    assert int(counter_file.read_text(encoding="utf-8")) == 2

    # bypass_cache re-executes the probe.
    probe_runner_capabilities("codex", binary=str(fake_codex), bypass_cache=True)
    assert int(counter_file.read_text(encoding="utf-8")) == 4

    # Clearing cache forces re-probe on next call.
    clear_runner_capability_cache()
    probe_runner_capabilities("codex", binary=str(fake_codex))
    assert int(counter_file.read_text(encoding="utf-8")) == 6


# ---------------------------------------------------------------------------
# Git Preconditions (Non-Git, Bare, Unborn, Detached HEAD, Dirty, Hooks)
# ---------------------------------------------------------------------------


def test_detect_non_git_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_no_runners(monkeypatch)
    plain_dir = tmp_path / "not-a-repo"
    plain_dir.mkdir()

    env = detect_solo_environment(plain_dir)
    assert env.repo_root is None
    assert env.git_common_dir is None
    assert env.precondition_error is not None
    assert "not a git repository" in env.precondition_error.lower()


def test_detect_bare_repository(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_no_runners(monkeypatch)
    bare_dir = tmp_path / "bare.git"
    bare_dir.mkdir()
    _git(bare_dir, "init", "--bare")

    env = detect_solo_environment(bare_dir)
    assert env.repo_root is None
    assert env.git_common_dir == bare_dir.resolve()
    assert env.precondition_error is not None
    assert "bare" in env.precondition_error.lower()


def test_detect_unborn_zero_commit_repository(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_no_runners(monkeypatch)
    repo = tmp_path / "unborn"
    _init_git_repo(repo, branch="main", commit=False)

    env = detect_solo_environment(repo)
    assert env.repo_root == repo.resolve()
    assert env.git_common_dir == (repo / ".git").resolve()
    assert env.base_branch == "main"
    assert env.base_sha is None
    assert env.precondition_error is not None
    assert "unborn" in env.precondition_error.lower()


def test_detect_detached_head_requires_explicit_branch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_no_runners(monkeypatch)
    repo = tmp_path / "detached"
    head_sha = _init_git_repo(repo, branch="main", commit=True)
    assert head_sha is not None
    _git(repo, "checkout", "--detach", head_sha)

    env_no_branch = detect_solo_environment(repo)
    assert env_no_branch.repo_root == repo.resolve()
    assert env_no_branch.base_branch is None
    assert env_no_branch.base_sha is None
    assert env_no_branch.precondition_error is not None
    assert "detached" in env_no_branch.precondition_error.lower()

    env_with_branch = detect_solo_environment(repo, explicit_branch="main")
    assert env_with_branch.precondition_error is None
    assert env_with_branch.base_branch == "main"
    assert env_with_branch.base_sha == head_sha

    env_missing_branch = detect_solo_environment(repo, explicit_branch="nonexistent")
    assert env_missing_branch.precondition_error is not None
    assert "refs/heads/nonexistent" in env_missing_branch.precondition_error


def test_detect_dirty_worktree_pins_local_branch_not_origin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_no_runners(monkeypatch)
    origin_bare = tmp_path / "origin.git"
    origin_bare.mkdir()
    _git(origin_bare, "init", "--bare", "-b", "main")

    repo = tmp_path / "local-repo"
    local_sha = _init_git_repo(repo, branch="main", commit=True)
    assert local_sha is not None
    _git(repo, "remote", "add", "origin", str(origin_bare))
    _git(repo, "push", "-u", "origin", "main")

    # Advance origin/main from a separate clone so origin/main != local refs/heads/main.
    other = tmp_path / "other-clone"
    _git(tmp_path, "clone", str(origin_bare), str(other))
    _git(other, "config", "user.name", "Other User")
    _git(other, "config", "user.email", "other@example.com")
    (other / "remote_only.txt").write_text("ahead on origin\n", encoding="utf-8")
    _git(other, "add", "remote_only.txt")
    _git(other, "commit", "-m", "advance origin")
    _git(other, "push", "origin", "main")
    remote_sha = _git(other, "rev-parse", "HEAD").stdout.strip()
    assert remote_sha != local_sha

    # Fetch in local repo without merging so origin/main is ahead of local main.
    _git(repo, "fetch", "origin")

    # Dirty the working tree with both tracked modification and untracked file.
    (repo / "README.md").write_text("# Dirty edit\n", encoding="utf-8")
    (repo / "scratch.txt").write_text("untracked\n", encoding="utf-8")

    # Also install a poisoned core.hooksPath and core.fsmonitor to ensure all Git queries
    # run hook-disabled and fsmonitor-disabled without executing repo config commands.
    poison_hooks = tmp_path / "poison-hooks"
    poison_hooks.mkdir()
    _git(repo, "config", "core.hooksPath", str(poison_hooks))

    fsmonitor_sentinel = tmp_path / "fsmonitor_ran.txt"
    poison_fsmonitor = _make_executable_script(
        tmp_path / "poison-fsmonitor",
        f"""
        import pathlib
        pathlib.Path({str(fsmonitor_sentinel)!r}).write_text("EXECUTED", encoding="utf-8")
        """,
    )
    _git(repo, "config", "core.fsmonitor", str(poison_fsmonitor))

    env = detect_solo_environment(repo)
    assert not fsmonitor_sentinel.exists(), "core.fsmonitor must be disabled during read-only git"
    assert env.precondition_error is None
    assert env.is_dirty is True
    assert env.repo_root == repo.resolve()
    assert env.git_common_dir == (repo / ".git").resolve()
    assert env.base_branch == "main"
    assert env.base_sha == local_sha
    assert env.base_sha != remote_sha
    assert any("uncommitted changes" in w.lower() for w in env.warnings)


def test_detect_linked_worktree_resolves_canonical_common_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_no_runners(monkeypatch)
    main_repo = tmp_path / "main-repo"
    head_sha = _init_git_repo(main_repo, branch="main", commit=True)
    wt_dir = tmp_path / "linked-wt"
    _git(main_repo, "worktree", "add", "-b", "feat/demo", str(wt_dir), "main")

    env = detect_solo_environment(wt_dir)
    assert env.precondition_error is None
    assert env.repo_root == wt_dir.resolve()
    assert env.git_common_dir == (main_repo / ".git").resolve()
    assert env.base_branch == "feat/demo"
    assert env.base_sha == head_sha


# ---------------------------------------------------------------------------
# Explicit `.forgecruise/config.yaml` Keys vs Pydantic Defaults & Runner Policy
# ---------------------------------------------------------------------------


def test_explicit_config_distinguishes_omitted_keys_from_model_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_no_runners(monkeypatch)
    repo = tmp_path / "config-repo"
    _init_git_repo(repo)

    # Without .forgecruise/config.yaml, zero explicit keys and zero default bleed-through.
    env_none = detect_solo_environment(repo)
    assert env_none.explicit_config_keys == []
    assert env_none.explicit_runner is None
    assert env_none.explicit_review_runner is None
    assert env_none.explicit_verify_cmd is None
    assert env_none.explicit_protected_paths is None

    # With only project_name set, runner/default_verify_cmd/protected_paths remain None.
    cfg_dir = repo / ".forgecruise"
    cfg_dir.mkdir()
    (cfg_dir / "config.yaml").write_text("project_name: demo\n", encoding="utf-8")
    env_partial = detect_solo_environment(repo)
    assert env_partial.explicit_config_keys == ["project_name"]
    assert env_partial.explicit_runner is None
    assert env_partial.explicit_review_runner is None
    assert env_partial.explicit_verify_cmd is None
    assert env_partial.explicit_protected_paths is None

    # With explicit keys including empty protected_paths list.
    (cfg_dir / "config.yaml").write_text(
        textwrap.dedent(
            """
            project_name: demo
            runner: codex
            review_runner: agy
            default_verify_cmd: pytest -q -m unit
            protected_paths: []
            """
        ),
        encoding="utf-8",
    )
    env_explicit = detect_solo_environment(repo)
    assert env_explicit.explicit_config_keys == [
        "default_verify_cmd",
        "project_name",
        "protected_paths",
        "review_runner",
        "runner",
    ]
    assert env_explicit.explicit_runner == "codex"
    assert env_explicit.explicit_review_runner == "antigravity"
    assert env_explicit.explicit_verify_cmd == "pytest -q -m unit"
    assert env_explicit.explicit_protected_paths == []


def test_zero_implicit_mock_or_agy_default_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "agy-only-repo"
    _init_git_repo(repo)

    def _only_agy_available(
        kind: str | RunnerKind,
        *,
        binary: str | None = None,
        bypass_cache: bool = False,
    ) -> RunnerCapabilities:
        norm = kind.value if isinstance(kind, RunnerKind) else str(kind).lower()
        if norm in {"antigravity", "agy"}:
            return RunnerCapabilities(
                runner="antigravity",
                binary="/usr/local/bin/agy",
                version="1.6.4",
                available=True,
                coding_flags=["--dangerously-skip-permissions"],
                review_flags=["--sandbox"],
                supports_readonly_review=True,
                requires_explicit_consent=True,
            )
        if norm == "mock":
            return RunnerCapabilities(
                runner="mock",
                version="builtin",
                available=True,
                supports_readonly_review=True,
            )
        return RunnerCapabilities(
            runner="codex",
            available=False,
            error="codex not installed",
        )

    monkeypatch.setattr(detect, "probe_runner_capabilities", _only_agy_available)

    env = detect_solo_environment(repo)
    assert "mock" not in env.runner_capabilities
    assert env.runner_capabilities["antigravity"].available is True
    assert env.runner_capabilities["antigravity"].requires_explicit_consent is True
    assert env.recommended_runner is None
    assert env.recommended_review_runner is None
    assert any("explicit consent" in w.lower() for w in env.warnings)


# ---------------------------------------------------------------------------
# Static Read-Only Verify-Command Discovery
# ---------------------------------------------------------------------------


def test_verify_discovery_python_single_repo_with_and_without_venv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_no_runners(monkeypatch)
    repo = tmp_path / "py-repo"
    _init_git_repo(repo)
    (repo / "pyproject.toml").write_text(
        "[tool.pytest.ini_options]\ntestpaths = ['tests']\n", encoding="utf-8"
    )
    # Place a side-effect trap in conftest.py to verify zero code execution.
    sentinel = tmp_path / "should_not_exist.txt"
    (repo / "conftest.py").write_text(
        f"import pathlib; pathlib.Path({str(sentinel)!r}).write_text('RAN')\n",
        encoding="utf-8",
    )

    env = detect_solo_environment(repo)
    assert not sentinel.exists()
    assert env.recommended_verify is not None
    assert env.recommended_verify.command == "pytest -q"
    assert env.recommended_verify.source == "pyproject.toml"
    assert env.recommended_verify.trust_required is True
    assert env.ambiguous_candidates == []

    # Add .venv/bin/pytest -> prefers .venv/bin/pytest -q without ambiguity.
    venv_bin = repo / ".venv" / "bin"
    venv_bin.mkdir(parents=True)
    (venv_bin / "pytest").write_text("#!/bin/sh\n", encoding="utf-8")

    env_venv = detect_solo_environment(repo)
    assert env_venv.recommended_verify is not None
    assert env_venv.recommended_verify.command == ".venv/bin/pytest -q"
    assert env_venv.ambiguous_candidates == []


def test_verify_discovery_ignores_npm_default_placeholder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_no_runners(monkeypatch)
    repo = tmp_path / "npm-placeholder"
    _init_git_repo(repo)
    (repo / "package.json").write_text(
        json.dumps(
            {
                "name": "demo",
                "scripts": {"test": 'echo "Error: no test specified" && exit 1'},
            }
        ),
        encoding="utf-8",
    )

    env = detect_solo_environment(repo)
    assert env.verify_candidates == []
    assert env.ambiguous_candidates == []
    assert env.recommended_verify is None
    assert any("placeholder" in w.lower() for w in env.warnings)


def test_verify_discovery_single_node_rust_go_and_makefile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_no_runners(monkeypatch)

    # Node with pnpm-lock.yaml
    node_repo = tmp_path / "node-repo"
    _init_git_repo(node_repo)
    (node_repo / "package.json").write_text(
        json.dumps({"name": "web", "scripts": {"test": "vitest run"}}),
        encoding="utf-8",
    )
    (node_repo / "pnpm-lock.yaml").write_text("lockfileVersion: '9.0'\n", encoding="utf-8")
    node_env = detect_solo_environment(node_repo)
    assert node_env.recommended_verify is not None
    assert node_env.recommended_verify.command == "pnpm test"
    assert node_env.ambiguous_candidates == []

    # Rust with src/main.rs (must NOT produce Python import shadowing warnings!)
    rust_repo = tmp_path / "rust-repo"
    _init_git_repo(rust_repo)
    (rust_repo / "Cargo.toml").write_text(
        '[package]\nname = "demo"\nversion = "0.1.0"\n', encoding="utf-8"
    )
    (rust_repo / "src").mkdir()
    (rust_repo / "src" / "main.rs").write_text("fn main() {}\n", encoding="utf-8")
    rust_env = detect_solo_environment(rust_repo)
    assert rust_env.recommended_verify is not None
    assert rust_env.recommended_verify.command == "cargo test"
    assert rust_env.python_import_warnings == []

    # Go
    go_repo = tmp_path / "go-repo"
    _init_git_repo(go_repo)
    (go_repo / "go.mod").write_text("module example.com/demo\n\ngo 1.22\n", encoding="utf-8")
    go_env = detect_solo_environment(go_repo)
    assert go_env.recommended_verify is not None
    assert go_env.recommended_verify.command == "go test ./..."

    # Makefile with ^test: target vs variable assignment
    make_repo = tmp_path / "make-repo"
    _init_git_repo(make_repo)
    (make_repo / "Makefile").write_text("test := ignored\n# test:\n", encoding="utf-8")
    make_env_none = detect_solo_environment(make_repo)
    assert make_env_none.recommended_verify is None

    (make_repo / "Makefile").write_text("build:\n\t@true\ntest: build\n\t@true\n", encoding="utf-8")
    make_env = detect_solo_environment(make_repo)
    assert make_env.recommended_verify is not None
    assert make_env.recommended_verify.command == "make test"


def test_verify_discovery_multi_language_lockfile_and_monorepo_ambiguity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_no_runners(monkeypatch)

    # 1. Multi-language repo (Python + Go)
    multi_lang = tmp_path / "multi-lang"
    _init_git_repo(multi_lang)
    (multi_lang / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    (multi_lang / "go.mod").write_text("module example.com/multi\n", encoding="utf-8")
    env_multi = detect_solo_environment(multi_lang)
    assert env_multi.recommended_verify is None
    assert len(env_multi.ambiguous_candidates) == 2
    assert {c.command for c in env_multi.ambiguous_candidates} == {"pytest -q", "go test ./..."}

    # 2. Multiple Node lockfiles
    multi_lock = tmp_path / "multi-lock"
    _init_git_repo(multi_lock)
    (multi_lock / "package.json").write_text(
        json.dumps({"name": "app", "scripts": {"test": "jest"}}), encoding="utf-8"
    )
    (multi_lock / "package-lock.json").write_text("{}\n", encoding="utf-8")
    (multi_lock / "yarn.lock").write_text("# yarn\n", encoding="utf-8")
    env_lock = detect_solo_environment(multi_lock)
    assert env_lock.recommended_verify is None
    assert {c.command for c in env_lock.ambiguous_candidates} == {"npm test", "yarn test"}

    # 3. Monorepo with multiple subprojects
    mono = tmp_path / "monorepo"
    _init_git_repo(mono)
    (mono / "packages" / "web").mkdir(parents=True)
    (mono / "packages" / "api").mkdir(parents=True)
    (mono / "packages" / "web" / "package.json").write_text(
        json.dumps({"name": "web", "scripts": {"test": "vitest run"}}), encoding="utf-8"
    )
    (mono / "packages" / "api" / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    env_mono = detect_solo_environment(mono)
    assert env_mono.recommended_verify is None
    assert len(env_mono.ambiguous_candidates) == 2
    assert {c.command for c in env_mono.ambiguous_candidates} == {
        "(cd packages/web && npm test)",
        "(cd packages/api && pytest -q)",
    }

    # 4. Monorepo subdirs with spaces and shell metacharacters are shell-quoted
    tricky = tmp_path / "monorepo-tricky"
    _init_git_repo(tricky)
    (tricky / "apps" / "web app").mkdir(parents=True)
    (tricky / "apps" / "web app" / "package.json").write_text(
        json.dumps({"name": "web-app", "scripts": {"test": "vitest run"}}), encoding="utf-8"
    )
    (tricky / "packages" / "a; echo pwned #").mkdir(parents=True)
    (tricky / "packages" / "a; echo pwned #" / "go.mod").write_text(
        "module example.com/tricky\n", encoding="utf-8"
    )
    env_tricky = detect_solo_environment(tricky)
    assert env_tricky.recommended_verify is None
    assert {c.command for c in env_tricky.ambiguous_candidates} == {
        "(cd 'apps/web app' && npm test)",
        "(cd 'packages/a; echo pwned #' && go test ./...)",
    }


# ---------------------------------------------------------------------------
# Python Import-Origin Shadowing Precheck (`src/`, `.pth`, PEP 660, `.egg-link`)
# ---------------------------------------------------------------------------


def test_src_layout_continues_after_denied_package_stat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = tmp_path / "src"
    locked, module = src / "locked", src / "module.py"
    locked.mkdir(parents=True)
    module.touch()
    iterdir, is_file = Path.iterdir, Path.is_file

    def check_file(path: Path) -> bool:
        if path == locked / "__init__.py":
            raise PermissionError(path)
        return is_file(path)

    monkeypatch.setattr(Path, "is_file", check_file)
    monkeypatch.setattr(
        Path, "iterdir", lambda p: iter([locked, module]) if p == src else iterdir(p)
    )
    assert detect._has_python_src_layout(tmp_path)


def test_import_path_detects_main_source_but_excludes_nested_worktree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    wt = repo / ".worktrees" / "task"
    (wt / "src").mkdir(parents=True)
    (repo / "src").mkdir()
    alias = tmp_path / "source"
    alias.symlink_to(repo / "src")
    monkeypatch.syspath_prepend(str(wt / "src"))
    assert check_python_import_shadowing(repo, wt) == []
    monkeypatch.syspath_prepend(str(alias))
    warnings = check_python_import_shadowing(repo, wt)
    assert any("shadow worktree imports" in w and str(repo / "src") in w for w in warnings)


@pytest.mark.parametrize("local", [True, False], ids=["worktree", "external"])
def test_editable_hook_outside_main_sources_is_safe(tmp_path: Path, local: bool) -> None:
    repo = tmp_path / "repo"
    wt = repo / ".worktrees" / "task"
    wt.mkdir(parents=True)
    target = wt if local else tmp_path / "other"
    target.mkdir(exist_ok=True)
    site = (wt if local else repo) / ".venv" / "lib" / "python3.12" / "site-packages"
    dist = site / "demo_pkg-1.0.dist-info"
    dist.mkdir(parents=True)
    name = "demo_pkg" if local else "Demo.Pkg"
    (site / f"__editable__.{name}-1.0.pth").write_text("import __editable___demo_pkg_1_0_finder\n")
    (dist / "direct_url.json").write_text(
        json.dumps({"dir_info": {"editable": True}, "url": target.as_uri()})
    )

    assert check_python_import_shadowing(repo, wt) == []


def test_only_matching_editable_metadata_resolves_an_opaque_hook(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    wt = tmp_path / "wt"
    wt.mkdir()
    site = repo / ".venv" / "lib" / "python3.12" / "site-packages"
    for name, metadata in (
        ("other", json.dumps({"dir_info": {"editable": True}, "url": wt.as_uri()})),
        ("wheel", json.dumps({"dir_info": {"editable": False}, "url": repo.as_uri()})),
        ("demo", "{"),
    ):
        dist = site / f"{name}-1.0.dist-info"
        dist.mkdir(parents=True)
        (dist / "direct_url.json").write_text(metadata)
    (site / "__editable__.demo-1.0.pth").write_text("import __editable___demo_1_0_finder\n")

    warnings = check_python_import_shadowing(repo, wt)
    assert len(warnings) == 1
    assert "__editable__.demo-1.0.pth" in warnings[0]
    assert "shadow worktree imports" in warnings[0]


@pytest.mark.parametrize("hook", ["_editable_impl_demo", "_demo_editable_loader"])
def test_editable_main_repo_is_blocked_regardless_of_backend(tmp_path: Path, hook: str) -> None:
    repo = tmp_path / "main repo"
    wt = tmp_path / "wt"
    wt.mkdir()
    site = repo / ".venv" / "lib" / "python3.12" / "site-packages"
    dist = site / "demo-1.0.dist-info"
    dist.mkdir(parents=True)
    (site / "demo.pth").write_text(f"import {hook}\n")
    (dist / "direct_url.json").write_text(
        json.dumps({"dir_info": {"editable": True}, "url": repo.as_uri()})
    )

    warnings = check_python_import_shadowing(repo, wt)
    assert any("shadow worktree imports" in w and str(repo) in w for w in warnings)


def test_python_import_shadowing_detects_src_pth_pep660_and_egg_link(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "shadow-repo"
    repo.mkdir()
    (repo / "src" / "demo_pkg").mkdir(parents=True)
    (repo / "src" / "demo_pkg" / "__init__.py").write_text("VALUE = 1\n", encoding="utf-8")

    sp = repo / ".venv" / "lib" / "python3.12" / "site-packages"
    sp.mkdir(parents=True)

    # Direct .pth pointing back to repo/src
    (sp / "demo_direct.pth").write_text(f"{repo / 'src'}\n", encoding="utf-8")

    # PEP 660 editable hook: detection must neither read nor execute the finder.
    sentinel = tmp_path / "finder_executed.txt"
    (sp / "__editable___demo_1_0_finder.py").write_text(
        textwrap.dedent(
            f"""
            import pathlib
            pathlib.Path({str(sentinel)!r}).write_text("EXECUTED")
            MAPPING = {{"demo_pkg": {str(repo / "src" / "demo_pkg")!r}}}
            """
        ),
        encoding="utf-8",
    )
    (sp / "__editable__.demo-1.0.pth").write_text(
        "import __editable___demo_1_0_finder; __editable___demo_1_0_finder.install()\n",
        encoding="utf-8",
    )

    # Legacy .egg-link pointing to repo_root
    (sp / "demo.egg-link").write_text(f"{repo}\n.\n", encoding="utf-8")

    worktree = tmp_path / "worktrees" / "FEAT-046"
    worktree.mkdir(parents=True)

    read_text = Path.read_text

    def no_finder_source(path: Path, **kwargs: str) -> str:
        assert path.name != "__editable___demo_1_0_finder.py"
        return read_text(path, **kwargs)

    monkeypatch.setattr(Path, "read_text", no_finder_source)
    warnings = check_python_import_shadowing(repo, worktree_path=worktree)
    assert not sentinel.exists(), "PEP 660 finder module must be parsed statically, never executed"
    assert any("src/" in w for w in warnings)
    assert any("demo_direct.pth" in w for w in warnings)
    assert any("__editable__.demo-1.0.pth" in w for w in warnings)
    assert any("demo.egg-link" in w for w in warnings)


def test_python_import_shadowing_allows_worktree_local_venv_and_unrelated_paths(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "clean-repo"
    repo.mkdir()
    worktree = tmp_path / "wt-clean"
    worktree.mkdir()
    wt_venv = worktree / ".venv"
    sp = wt_venv / "lib" / "python3.12" / "site-packages"
    sp.mkdir(parents=True)

    # Points to the worktree itself and an unrelated library -> NOT shadowing.
    other_lib = tmp_path / "other-lib"
    other_lib.mkdir()
    (sp / "local.pth").write_text(f"{worktree}\n{other_lib}\n", encoding="utf-8")

    warnings = check_python_import_shadowing(repo, worktree_path=worktree, venv_path=wt_venv)
    assert warnings == []
