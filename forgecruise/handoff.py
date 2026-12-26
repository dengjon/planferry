"""Platform-agnostic `fc/state` Git handoff channel and control-plane sync helpers."""

from __future__ import annotations

import contextlib
import fcntl
import json
import logging
import os
import shutil
import subprocess
import threading
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from forgecruise._safe_files import read_checked, replace_checked
from forgecruise.config import state_dir_path
from forgecruise.models import (
    HandoffEnvelope,
    HandoffStage,
    HandoffState,
    NeedsHumanGate,
    SpecContract,
    SpecStatus,
    compute_spec_sha,
)
from forgecruise.projections import parse_iso_utc, redact_handoff_envelope
from forgecruise.specs import FilesystemSpecStore, SpecNotFoundError
from forgecruise.workspace import build_sanitized_env, run_subprocess_bounded

logger = logging.getLogger(__name__)

DEFAULT_GIT_TIMEOUT_SEC = 60

_ORPHAN_ROOT_ENV: dict[str, str] = {
    "GIT_AUTHOR_NAME": "ForgeCruise State",
    "GIT_AUTHOR_EMAIL": "state@forgecruise.local",
    "GIT_AUTHOR_DATE": "1970-01-01T00:00:00Z",
    "GIT_COMMITTER_NAME": "ForgeCruise State",
    "GIT_COMMITTER_EMAIL": "state@forgecruise.local",
    "GIT_COMMITTER_DATE": "1970-01-01T00:00:00Z",
}

_HANDOFF_GIT_EXTRA_ENV_KEYS: frozenset[str] = frozenset(
    {
        "ALL_PROXY",
        "GH_CONFIG_DIR",
        "GIT_ASKPASS",
        "GIT_CONFIG_GLOBAL",
        "GIT_CONFIG_NOSYSTEM",
        "GIT_SSH",
        "GIT_SSH_COMMAND",
        "GIT_SSL_CAINFO",
        "HTTPS_PROXY",
        "HTTP_PROXY",
        "NO_PROXY",
        "REQUESTS_CA_BUNDLE",
        "SSH_AGENT_PID",
        "SSH_AUTH_SOCK",
        "SSL_CERT_FILE",
        "XDG_CONFIG_HOME",
        "all_proxy",
        "http_proxy",
        "https_proxy",
        "no_proxy",
    }
)

_ACTIVE_CLAIM_STATES: frozenset[HandoffState] = frozenset(
    {
        HandoffState.CLAIMING,
        HandoffState.RUNNING,
        HandoffState.CONVERGING,
        HandoffState.READY_FOR_CONVERGE,
    }
)

_STAGE_ORDER: dict[HandoffStage, int] = {
    HandoffStage.DISPATCH: 0,
    HandoffStage.HANDOFF: 1,
    HandoffStage.CONVERGE: 2,
    HandoffStage.DONE: 3,
}

_UNSET: Any = object()


class HandoffError(RuntimeError):
    """Raised when `fc/state` handoff operations or control-plane Git sync fail."""


def _envelope_for_write(envelope: HandoffEnvelope) -> HandoffEnvelope:
    """Never persist a secret or substitute a shared redaction marker for a CAS owner."""
    safe = redact_handoff_envelope(envelope)
    if safe.executor_host != envelope.executor_host:
        raise HandoffError("Sensitive executor_host rejected. Configure a non-secret host_id.")
    return safe


class ClaimConflictError(HandoffError):
    """Raised when another active owner or stale CAS predicate rejects a Spec state write."""

    def __init__(
        self,
        message: str,
        *,
        spec_id: str | None = None,
        existing_envelope: HandoffEnvelope | None = None,
        owner_host: str | None = None,
    ) -> None:
        super().__init__(message)
        self.spec_id = spec_id
        self.existing_envelope = existing_envelope
        self.owner_host = owner_host or (
            existing_envelope.executor_host if existing_envelope is not None else None
        )


class ArchiveVersionMismatchError(HandoffError):
    """Raised when remote spec content diverges from the expected version during archival."""


class ControlPlaneSyncResult(BaseModel):
    """Structured outcome returned by `ControlPlaneSyncer.sync_specs_branch`."""

    model_config = ConfigDict(extra="forbid")

    status: Literal[
        "updated",
        "up_to_date",
        "skipped_no_remote",
        "skipped_dirty",
        "skipped_detached",
        "skipped_diverged",
    ]
    branch: str | None = None
    before_sha: str | None = None
    after_sha: str | None = None
    reason: str = ""


class ArchivePushResult(BaseModel):
    """Structured outcome returned by `ControlPlaneSyncer` archival operations."""

    model_config = ConfigDict(extra="forbid")

    spec_id: str
    committed: bool
    pushed: bool
    commit_sha: str | None = None
    staged_paths: list[str] = Field(default_factory=list)
    reason: str = ""


def handoff_worktree_path(control_root: Path) -> Path:
    """Return the dedicated gitignored worktree path `.forgecruise/state/handoff-worktree`."""
    return state_dir_path(control_root) / "handoff-worktree"


def handoff_lock_path(control_root: Path) -> Path:
    """Return the OS-level flock path `.forgecruise/state/handoff.lock`."""
    return state_dir_path(control_root) / "handoff.lock"


def _run_handoff_git_text(
    git_bin: str,
    args: list[str],
    *,
    cwd: Path,
    timeout_sec: int,
    label: str,
    check: bool = True,
    extra_env: dict[str, str] | None = None,
    input_text: str | None = None,
    quote_path_false: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Run a bounded non-interactive Git subprocess with hook isolation and clean erroring."""
    cmd = [
        git_bin,
        *_SAFE_GIT,
        *(["-c", "core.quotePath=false"] if quote_path_false else []),
        *args,
    ]
    effective_timeout = max(1, int(timeout_sec))
    res = run_subprocess_bounded(
        cmd,
        cwd=cwd,
        env=_git_subprocess_env(extra_env),
        timeout_sec=float(effective_timeout),
        stdin_text=input_text,
        filesystem_io=quote_path_false,
        preserve_newlines=True,
        supervise=False,
    )
    if res.timed_out:
        raise HandoffError(f"{label} timed out after {effective_timeout}s ({' '.join(args[:3])})")
    if check and res.returncode != 0:
        detail = res.stderr.strip() or res.stdout.strip() or f"exit {res.returncode}"
        raise HandoffError(f"{label} failed ({' '.join(args[:3])}): {detail}")
    return subprocess.CompletedProcess(cmd, res.returncode, res.stdout, res.stderr)


def _git_subprocess_env(extra_env: dict[str, str] | None = None) -> dict[str, str]:
    """Build a sanitized non-interactive Git environment preserving explicit Git auth vars."""
    merged_extra: dict[str, str] = {
        "GIT_TERMINAL_PROMPT": "0",
        "LANG": "C.UTF-8",
    }
    extra_allow = set(_HANDOFF_GIT_EXTRA_ENV_KEYS) | set(merged_extra)
    source_env = os.environ if not extra_env else {**os.environ, **extra_env}
    raw_config_count = source_env.get("GIT_CONFIG_COUNT")
    if raw_config_count is not None:
        try:
            config_count = int(raw_config_count.strip())
        except ValueError:
            config_count = -1
        if 0 <= config_count <= 1024 and all(
            f"GIT_CONFIG_KEY_{idx}" in source_env and f"GIT_CONFIG_VALUE_{idx}" in source_env
            for idx in range(config_count)
        ):
            extra_allow.add("GIT_CONFIG_COUNT")
            for idx in range(config_count):
                extra_allow.add(f"GIT_CONFIG_KEY_{idx}")
                extra_allow.add(f"GIT_CONFIG_VALUE_{idx}")
    if extra_env:
        merged_extra.update(extra_env)
        extra_allow |= set(extra_env)
    return build_sanitized_env(
        extra_allow=extra_allow,
        extra_env=merged_extra,
        include_engine_python=False,
    )


def _validate_path_component(value: str, *, field_name: str) -> str:
    cleaned = value.strip()
    if (
        not cleaned
        or cleaned in {".", ".."}
        or "/" in cleaned
        or "\\" in cleaned
        or ".." in cleaned
        or "\x00" in cleaned
    ):
        raise HandoffError(f"Invalid {field_name} for handoff path: {value!r}")
    return cleaned


def _is_envelope_expired(
    envelope: HandoffEnvelope,
    *,
    stale_after_sec: int,
    now: datetime | None = None,
) -> bool:
    if stale_after_sec <= 0:
        return True
    updated_dt = parse_iso_utc(envelope.updated_at)
    if updated_dt is None:
        return True
    current = now if now is not None else datetime.now(UTC)
    return (current - updated_dt).total_seconds() >= stale_after_sec


def _envelopes_semantically_equal(
    existing: HandoffEnvelope,
    incoming: HandoffEnvelope,
) -> bool:
    """Return True when two envelopes match on all substantive state fields."""
    a = existing.model_dump(mode="json")
    b = incoming.model_dump(mode="json")
    a.pop("updated_at", None)
    b.pop("updated_at", None)
    return a == b


def _is_converge_takeover(
    existing: HandoffEnvelope,
    incoming: HandoffEnvelope,
) -> bool:
    """Return True only when `incoming` is a valid Converge/Done takeover of READY_FOR_CONVERGE."""
    if existing.state != HandoffState.READY_FOR_CONVERGE:
        return False
    if incoming.stage not in {HandoffStage.CONVERGE, HandoffStage.DONE}:
        return False
    return not (existing.spec_sha and incoming.spec_sha and existing.spec_sha != incoming.spec_sha)


def _can_claim_over(
    existing: HandoffEnvelope | None,
    incoming: HandoffEnvelope,
    *,
    stale_after_sec: int,
    allow_same_host_reclaim: bool,
    existing_execution_id: str | None = None,
    incoming_execution_id: str | None = None,
    now: datetime | None = None,
) -> bool:
    """Return True if `incoming` is permitted to claim over `existing`."""
    if existing is None:
        return True
    if existing.state == HandoffState.MERGED:
        return False
    if existing.state not in _ACTIVE_CLAIM_STATES:
        return True
    if (
        existing.state == HandoffState.READY_FOR_CONVERGE
        and incoming.stage == HandoffStage.CONVERGE
        and not (existing.spec_sha and incoming.spec_sha and existing.spec_sha != incoming.spec_sha)
    ):
        return True
    if _is_envelope_expired(existing, stale_after_sec=stale_after_sec, now=now):
        return True
    if not allow_same_host_reclaim or existing.executor_host != incoming.executor_host:
        return False
    if existing.owner != incoming.owner:
        return False
    if existing.spec_sha and incoming.spec_sha and existing.spec_sha != incoming.spec_sha:
        return False
    if (
        incoming_execution_id is not None
        and existing_execution_id is not None
        and existing_execution_id != incoming_execution_id
    ):
        return False
    # Never allow same-host reclaim to regress an active CONVERGE/DONE claim back to DISPATCH
    return _STAGE_ORDER[incoming.stage] >= _STAGE_ORDER[existing.stage]


def _can_publish_over(
    existing: HandoffEnvelope | None,
    incoming: HandoffEnvelope,
    *,
    existing_execution_id: str | None = None,
    incoming_execution_id: str | None = None,
    expected_owner: str | None = None,
    expected_spec_sha: str | None = None,
    expected_stage: HandoffStage | None = None,
    expected_state: HandoffState | None = None,
    expected_gate: NeedsHumanGate | None = None,
    expected_head_sha: str | None = None,
    expected_executor_host: str | None = None,
    concurrent_change: bool = False,
) -> bool:
    """Strict ownership-enforcing publish predicate without unsafe same-host overwrite."""
    expected_pairs: tuple[tuple[Any, Any], ...] = (
        (expected_owner, existing.owner if existing else None),
        (expected_spec_sha, existing.spec_sha if existing else None),
        (expected_stage, existing.stage if existing else None),
        (expected_state, existing.state if existing else None),
        (expected_gate, existing.gate if existing else None),
        (expected_head_sha, existing.head_sha if existing else None),
        (expected_executor_host, existing.executor_host if existing else None),
    )
    if existing is None:
        return not concurrent_change and all(exp is None for exp, _ in expected_pairs)
    if existing.state == HandoffState.MERGED and incoming.state != HandoffState.MERGED:
        return False
    if not all(exp is None or actual == exp for exp, actual in expected_pairs):
        return False

    if _is_converge_takeover(existing, incoming):
        return True
    if existing.executor_host != incoming.executor_host or concurrent_change:
        return False
    if existing.owner != incoming.owner:
        return False
    if existing.spec_sha and incoming.spec_sha and existing.spec_sha != incoming.spec_sha:
        return False
    if (
        incoming_execution_id is not None
        and existing_execution_id is not None
        and existing_execution_id != incoming_execution_id
    ):
        return False
    if _STAGE_ORDER[incoming.stage] < _STAGE_ORDER[existing.stage]:
        return False
    return not (
        existing.state == HandoffState.READY_FOR_CONVERGE
        and incoming.stage == HandoffStage.DISPATCH
    )


def _render_envelope_json(envelope: HandoffEnvelope) -> str:
    payload = envelope.model_dump(mode="json")
    return json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def _parse_envelope_json(raw: str, *, source: str) -> HandoffEnvelope:
    try:
        return HandoffEnvelope.model_validate_json(raw)
    except (ValidationError, ValueError) as exc:
        raise HandoffError(f"Invalid handoff envelope JSON at {source}: {exc}") from exc


def _matches_spec_dir_name(dir_name: str, spec_id: str) -> bool:
    upper_name = dir_name.upper()
    return upper_name == spec_id or upper_name.startswith(f"{spec_id}-")


def _spec_matches_expected_sha(
    spec: SpecContract,
    expected_spec_sha: str,
    *,
    archived: bool,
) -> bool:
    if compute_spec_sha(spec) == expected_spec_sha:
        return True
    if not archived:
        return False
    for status in (SpecStatus.MERGED, SpecStatus.READY, SpecStatus.ACTIVE, SpecStatus.NEEDS_HUMAN):
        candidate = spec.model_copy(update={"status": status})
        if compute_spec_sha(candidate) == expected_spec_sha:
            return True
    return False


_SAFE_GIT = [
    "-c",
    "core.hooksPath=/dev/null",
    "-c",
    "commit.gpgsign=false",
    "-c",
    "core.fsmonitor=false",
    "-c",
    "gc.auto=0",
    "-c",
    "protocol.ext.allow=never",
]


class _ReentrantFlock:
    """Per-control-root reentrant thread + OS `fcntl.flock` guard (never unlinks lock inode)."""

    def __init__(self, lock_path: Path) -> None:
        self.lock_path = lock_path
        self._thread_lock = threading.RLock()
        self._depth = 0
        self._fd: int | None = None

    @contextlib.contextmanager
    def acquire(self) -> Iterator[None]:
        with self._thread_lock:
            if self._depth == 0:
                self.lock_path.parent.mkdir(parents=True, exist_ok=True)
                flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_CLOEXEC", 0)
                fd = os.open(self.lock_path, flags, 0o644)
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX)
                except BaseException:
                    os.close(fd)
                    raise
                self._fd = fd
            self._depth += 1
            try:
                yield
            finally:
                self._depth -= 1
                if self._depth == 0:
                    cur_fd = self._fd
                    self._fd = None
                    if cur_fd is not None:
                        try:
                            with contextlib.suppress(OSError):
                                fcntl.flock(cur_fd, fcntl.LOCK_UN)
                        finally:
                            os.close(cur_fd)


_FLOCK_REGISTRY_LOCK = threading.Lock()
_FLOCK_BY_PATH: dict[Path, _ReentrantFlock] = {}


def _get_control_flock(control_root: Path) -> _ReentrantFlock:
    lock_file = handoff_lock_path(control_root.resolve())
    with _FLOCK_REGISTRY_LOCK:
        guard = _FLOCK_BY_PATH.get(lock_file)
        if guard is None:
            guard = _ReentrantFlock(lock_file)
            _FLOCK_BY_PATH[lock_file] = guard
        return guard


class GitStateChannel:
    """Platform-agnostic `fc/state` orphan-branch handoff channel backed by an isolated worktree."""

    def __init__(
        self,
        control_root: Path,
        *,
        handoff_branch: str = "fc/state",
        remote_name: str = "origin",
        worktree_path: Path | None = None,
        single_repo: bool = False,
        git_bin: str = "git",
        author_name: str = "ForgeCruise State",
        author_email: str = "state@forgecruise.local",
        max_retries: int = 3,
        timeout_sec: int = DEFAULT_GIT_TIMEOUT_SEC,
    ) -> None:
        self.control_root = control_root.resolve()
        self.handoff_branch = handoff_branch.strip()
        if not self.handoff_branch:
            raise HandoffError("handoff_branch cannot be empty")
        self.remote_name = remote_name.strip() or "origin"
        self.worktree_path = (
            worktree_path.resolve()
            if worktree_path is not None
            else handoff_worktree_path(self.control_root)
        )
        self.single_repo = single_repo
        self.git_bin = shutil.which(git_bin) or "/usr/bin/git"
        self.author_name = author_name
        self.author_email = author_email
        self.max_retries = max(0, max_retries)
        self.timeout_sec = max(1, int(timeout_sec))
        self.lock_path = handoff_lock_path(self.control_root)
        self._flock = _get_control_flock(self.control_root)

    def _run_git(
        self,
        args: list[str],
        *,
        cwd: Path | None = None,
        check: bool = True,
        extra_env: dict[str, str] | None = None,
        input_text: str | None = None,
        timeout_sec: int | None = None,
    ) -> subprocess.CompletedProcess[str]:
        return _run_handoff_git_text(
            self.git_bin,
            args,
            cwd=cwd or self.control_root,
            timeout_sec=self.timeout_sec if timeout_sec is None else timeout_sec,
            label="Git handoff command",
            check=check,
            extra_env=extra_env,
            input_text=input_text,
        )

    def _run_git_bytes(
        self,
        args: list[str],
        *,
        cwd: Path | None = None,
        input_bytes: bytes | None = None,
        timeout_sec: int | None = None,
    ) -> subprocess.CompletedProcess[bytes]:
        cmd = [self.git_bin, *_SAFE_GIT, *args]
        effective_timeout = self.timeout_sec if timeout_sec is None else max(1, int(timeout_sec))
        try:
            return subprocess.run(
                cmd,
                cwd=cwd or self.control_root,
                env=_git_subprocess_env(),
                input=input_bytes,
                capture_output=True,
                timeout=effective_timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise HandoffError(
                f"Git handoff command timed out after {effective_timeout}s ({' '.join(args[:3])})"
            ) from exc

    def _has_remote(self) -> bool:
        proc = self._run_git(["remote", "get-url", self.remote_name], check=False)
        return proc.returncode == 0 and bool(proc.stdout.strip())

    def _remote_ref(self) -> str:
        return f"refs/remotes/{self.remote_name}/{self.handoff_branch}"

    def _local_ref(self) -> str:
        return f"refs/heads/{self.handoff_branch}"

    def _ref_exists(self, ref: str) -> bool:
        return self._run_git(["rev-parse", "--verify", ref], check=False).returncode == 0

    def _fetch_remote_branch(self) -> bool:
        """Fetch `handoff_branch` from remote if it exists; return False when absent."""
        if not self._has_remote():
            return False
        ls_proc = self._run_git(
            ["ls-remote", "--heads", self.remote_name, f"refs/heads/{self.handoff_branch}"],
            check=False,
        )
        if ls_proc.returncode != 0:
            detail = (
                ls_proc.stderr.strip() or ls_proc.stdout.strip() or f"exit {ls_proc.returncode}"
            )
            raise HandoffError(f"Failed to query remote {self.remote_name!r}: {detail}")
        if not ls_proc.stdout.strip():
            return False
        self._run_git(
            [
                "fetch",
                self.remote_name,
                f"+refs/heads/{self.handoff_branch}:{self._remote_ref()}",
            ],
            check=True,
        )
        return True

    def _create_empty_orphan_branch(self) -> str:
        """Create deterministic empty-tree orphan root commit without touching main/master."""
        empty_tree = self._run_git(["mktree"], input_text="", check=True).stdout.strip()
        root_sha = self._run_git(
            [
                "commit-tree",
                empty_tree,
                "-m",
                f"chore({self.handoff_branch}): initialize handoff state branch",
            ],
            extra_env=_ORPHAN_ROOT_ENV,
            check=True,
        ).stdout.strip()
        self._run_git(["update-ref", self._local_ref(), root_sha], check=True)
        return root_sha

    def _is_valid_worktree(self) -> bool:
        if not self.worktree_path.is_dir() or not (self.worktree_path / ".git").exists():
            return False
        proc = self._run_git(
            ["rev-parse", "--abbrev-ref", "HEAD"],
            cwd=self.worktree_path,
            check=False,
        )
        return proc.returncode == 0 and proc.stdout.strip() == self.handoff_branch

    def _ensure_worktree_locked(self, *, fetch: bool = True) -> Path:
        if self._is_valid_worktree():
            return self.worktree_path

        self.worktree_path.parent.mkdir(parents=True, exist_ok=True)
        if self.worktree_path.exists():
            self._run_git(
                ["worktree", "remove", "--force", str(self.worktree_path)],
                check=False,
            )
            if self.worktree_path.exists():
                shutil.rmtree(self.worktree_path, ignore_errors=True)
        self._run_git(["worktree", "prune"], check=False)

        remote_exists = (
            self._fetch_remote_branch() if fetch else self._ref_exists(self._remote_ref())
        )
        local_exists = self._ref_exists(self._local_ref())

        if local_exists:
            self._run_git(
                ["worktree", "add", str(self.worktree_path), self.handoff_branch],
                check=True,
            )
        elif remote_exists:
            self._run_git(
                [
                    "worktree",
                    "add",
                    "-B",
                    self.handoff_branch,
                    str(self.worktree_path),
                    self._remote_ref(),
                ],
                check=True,
            )
        else:
            self._create_empty_orphan_branch()
            self._run_git(
                ["worktree", "add", str(self.worktree_path), self.handoff_branch],
                check=True,
            )

        return self.worktree_path

    def ensure_worktree(self, *, fetch: bool = True) -> Path:
        """Ensure the isolated `.forgecruise/state/handoff-worktree` exists on `handoff_branch`."""
        with self._flock.acquire():
            return self._ensure_worktree_locked(fetch=fetch)

    def envelope_rel_path(self, project_id: str | None, spec_id: str) -> Path:
        """Return deterministic JSON relative path for `(project_id, spec_id)` inside `fc/state`."""
        clean_spec = _validate_path_component(spec_id.upper(), field_name="spec_id")
        clean_project = (project_id or "").strip()
        if self.single_repo or not clean_project:
            return Path("specs") / f"{clean_spec}.json"
        validated_project = _validate_path_component(clean_project, field_name="project_id")
        return Path("projects") / validated_project / "specs" / f"{clean_spec}.json"

    def _pull_locked(self) -> bool:
        self._ensure_worktree_locked(fetch=False)
        if not self._has_remote() or not self._fetch_remote_branch():
            return False

        remote_ref = self._remote_ref()
        self._run_git(["rebase", "--abort"], cwd=self.worktree_path, check=False)
        local_sha = self._head_sha()
        remote_sha = self._run_git(
            ["rev-parse", remote_ref], cwd=self.worktree_path, check=True
        ).stdout.strip()
        if local_sha == remote_sha:
            if self._run_git(
                ["status", "--porcelain"], cwd=self.worktree_path, check=False
            ).stdout.strip():
                self._reset_worktree_to_remote()
            return True

        is_anc = self._run_git(
            ["merge-base", "--is-ancestor", local_sha, remote_sha],
            cwd=self.worktree_path,
            check=False,
        )
        if is_anc.returncode != 0:
            logger.warning(
                "Resetting diverged unpushed local %s worktree (%s) to authoritative %s (%s).",
                self.handoff_branch,
                local_sha[:8],
                remote_ref,
                remote_sha[:8],
            )
        self._reset_worktree_to_remote()
        return True

    def pull(self) -> bool:
        """Fetch and synchronize the isolated `fc/state` worktree from `origin` under `flock`."""
        with self._flock.acquire():
            return self._pull_locked()

    def _read_worktree_envelope(self, rel_path: Path) -> HandoffEnvelope | None:
        abs_path = self.worktree_path / rel_path
        try:
            raw = read_checked(self.worktree_path, rel_path)
            return None if raw is None else _parse_envelope_json(raw.decode(), source=str(abs_path))
        except (OSError, UnicodeError) as exc:
            raise HandoffError(f"Cannot safely read {rel_path}: {exc}") from exc

    def _read_blob_oid_locked(self, rel_path: Path) -> str | None:
        proc = self._run_git(
            ["rev-parse", "--verify", f"HEAD:{rel_path.as_posix()}"],
            cwd=self.worktree_path,
            check=False,
        )
        if proc.returncode != 0:
            return None
        return proc.stdout.strip() or None

    def _read_execution_id_locked(self, rel_path: Path) -> str | None:
        proc = self._run_git(
            [
                "log",
                "-n",
                "1",
                "--format=%(trailers:key=Execution-Id,valueonly)",
                "HEAD",
                "--",
                rel_path.as_posix(),
            ],
            cwd=self.worktree_path,
            check=False,
        )
        if proc.returncode != 0:
            return None
        for line in proc.stdout.splitlines():
            cleaned = line.strip()
            if cleaned:
                return cleaned
        return None

    def _resolve_snapshot_oid(self) -> str | None:
        """Resolve the latest synced `fc/state` ref to a single pinned commit OID (lock-free)."""
        local_ref = self._local_ref()
        remote_ref = self._remote_ref()
        local_proc = self._run_git(
            ["rev-parse", "--verify", f"{local_ref}^{{commit}}"], check=False
        )
        remote_proc = self._run_git(
            ["rev-parse", "--verify", f"{remote_ref}^{{commit}}"], check=False
        )
        local_oid = local_proc.stdout.strip() if local_proc.returncode == 0 else None
        remote_oid = remote_proc.stdout.strip() if remote_proc.returncode == 0 else None

        if remote_oid and local_oid:
            if remote_oid == local_oid:
                return local_oid
            # Prefer whichever tip is strictly ahead; otherwise prefer authoritative remote ref
            anc = self._run_git(["merge-base", "--is-ancestor", remote_oid, local_oid], check=False)
            if anc.returncode == 0:
                return local_oid
            return remote_oid
        return local_oid or remote_oid

    def _matches_project_filter(self, posix_path: str, project_id: str | None) -> bool:
        if not posix_path.endswith(".json"):
            return False
        parts = Path(posix_path).parts
        if self.single_repo:
            return len(parts) == 2 and parts[0] == "specs"
        clean_project = (project_id or "").strip()
        if clean_project:
            return (
                len(parts) == 4
                and parts[0] == "projects"
                and parts[1] == clean_project
                and parts[2] == "specs"
            )
        return (len(parts) == 2 and parts[0] == "specs") or (
            len(parts) == 4 and parts[0] == "projects" and parts[2] == "specs"
        )

    def read_envelopes_snapshot(
        self,
        project_id: str | None = None,
    ) -> list[HandoffEnvelope]:
        """Lock-free, read-only pinned-OID snapshot reader using `ls-tree` + `cat-file --batch`.

        Never acquires `handoff.lock`, never touches `handoff-worktree` or `.git/index`,
        and never runs `git fetch`. Isolates malformed/forward-incompatible JSON entries.
        """
        validated_project: str | None = None
        if project_id is not None and project_id.strip():
            validated_project = _validate_path_component(project_id, field_name="project_id")

        pinned_oid = self._resolve_snapshot_oid()
        if pinned_oid is None:
            return []

        tree_proc = self._run_git(["ls-tree", "-r", "-z", pinned_oid], check=False)
        if tree_proc.returncode != 0:
            return []

        blob_entries: list[tuple[str, str]] = []
        for entry in tree_proc.stdout.split("\x00"):
            if not entry or "\t" not in entry:
                continue
            meta, rel_posix = entry.split("\t", 1)
            meta_parts = meta.split()
            if len(meta_parts) < 3 or meta_parts[1] != "blob":
                continue
            blob_oid = meta_parts[2]
            if not self._matches_project_filter(rel_posix, validated_project):
                continue
            blob_entries.append((blob_oid, rel_posix))

        if not blob_entries:
            return []

        batch_input = "".join(f"{blob_oid}\n" for blob_oid, _ in blob_entries).encode("utf-8")
        batch_proc = self._run_git_bytes(["cat-file", "--batch"], input_bytes=batch_input)
        if batch_proc.returncode != 0:
            return []

        raw_out = batch_proc.stdout
        offset = 0
        envelopes: list[HandoffEnvelope] = []
        for expected_oid, rel_posix in blob_entries:
            nl_idx = raw_out.find(b"\n", offset)
            if nl_idx == -1:
                break
            header = raw_out[offset:nl_idx].decode("utf-8", errors="replace").strip()
            offset = nl_idx + 1
            parts = header.split()
            if len(parts) < 3 or parts[1] == "missing":
                continue
            try:
                size = int(parts[2])
            except ValueError:
                break
            content_bytes = raw_out[offset : offset + size]
            offset += size + 1  # skip trailing newline after object contents
            try:
                raw_text = content_bytes.decode("utf-8")
                envelopes.append(
                    _parse_envelope_json(
                        raw_text, source=f"{pinned_oid[:8]}:{rel_posix} ({expected_oid[:8]})"
                    )
                )
            except (HandoffError, UnicodeDecodeError) as exc:
                logger.warning(
                    "Skipping malformed handoff envelope %s at %s: %s",
                    rel_posix,
                    pinned_oid[:8],
                    exc,
                )

        envelopes.sort(key=lambda item: (item.project_id, item.spec_id))
        return envelopes

    def list_envelopes(
        self,
        project_id: str | None = None,
        *,
        pull_first: bool = False,
    ) -> list[HandoffEnvelope]:
        """List envelopes from local `fc/state` (strictly read-only unless `pull_first=True`)."""
        validated_project: str | None = None
        if project_id is not None and project_id.strip():
            validated_project = _validate_path_component(project_id, field_name="project_id")

        if not pull_first and not self._is_valid_worktree():
            return self.read_envelopes_snapshot(project_id=validated_project)

        with self._flock.acquire():
            if pull_first:
                self._pull_locked()

            if not self._is_valid_worktree():
                return self.read_envelopes_snapshot(project_id=validated_project)

            spec_dirs = (
                [self.worktree_path / "specs"]
                if self.single_repo
                else (
                    [self.worktree_path / "projects" / validated_project / "specs"]
                    if validated_project is not None
                    else [
                        self.worktree_path / "specs",
                        *(
                            proj_dir / "specs"
                            for proj_dir in (
                                sorted(
                                    (self.worktree_path / "projects").iterdir(),
                                    key=lambda p: p.name,
                                )
                                if (self.worktree_path / "projects").is_dir()
                                else ()
                            )
                        ),
                    ]
                )
            )
            candidate_files = [f for d in spec_dirs if d.is_dir() for f in sorted(d.glob("*.json"))]

            envelopes: list[HandoffEnvelope] = []
            for file_path in candidate_files:
                try:
                    envelope = self._read_worktree_envelope(
                        file_path.relative_to(self.worktree_path)
                    )
                    if envelope is not None:
                        envelopes.append(envelope)
                except (HandoffError, UnicodeDecodeError, OSError) as exc:
                    logger.warning("Skipping malformed handoff envelope %s: %s", file_path, exc)

            envelopes.sort(key=lambda item: (item.project_id, item.spec_id))
            return envelopes

    def _read_snapshot_envelope_with_oid(
        self, rel_path: Path
    ) -> tuple[HandoffEnvelope | None, str | None]:
        pinned_oid = self._resolve_snapshot_oid()
        if pinned_oid is None:
            return None, None
        oid_proc = self._run_git(
            ["rev-parse", "--verify", f"{pinned_oid}:{rel_path.as_posix()}"], check=False
        )
        if oid_proc.returncode != 0:
            return None, None
        blob_oid = oid_proc.stdout.strip()
        blob_proc = self._run_git(["cat-file", "-p", blob_oid], check=False)
        if blob_proc.returncode != 0:
            return None, None
        return (
            _parse_envelope_json(
                blob_proc.stdout, source=f"{pinned_oid[:8]}:{rel_path.as_posix()}"
            ),
            blob_oid,
        )

    def get_envelope_with_oid(
        self,
        project_id: str | None,
        spec_id: str,
        *,
        pull_first: bool = False,
    ) -> tuple[HandoffEnvelope | None, str | None]:
        """Read `(envelope, blob_oid)` for `(project_id, spec_id)`; raises on corrupt JSON."""
        rel_path = self.envelope_rel_path(project_id, spec_id)
        if not pull_first and not self._is_valid_worktree():
            return self._read_snapshot_envelope_with_oid(rel_path)

        with self._flock.acquire():
            if pull_first:
                self._pull_locked()
            if self._is_valid_worktree():
                env = self._read_worktree_envelope(rel_path)
                return env, (self._read_blob_oid_locked(rel_path) if env is not None else None)
            return self._read_snapshot_envelope_with_oid(rel_path)

    def get_envelope(
        self,
        project_id: str | None,
        spec_id: str,
        *,
        pull_first: bool = False,
    ) -> HandoffEnvelope | None:
        """Read a single `HandoffEnvelope` (strictly read-only unless `pull_first=True`)."""
        envelope, _oid = self.get_envelope_with_oid(project_id, spec_id, pull_first=pull_first)
        return envelope

    def _commit_rel_path(
        self,
        rel_path: Path,
        message: str,
        *,
        removed: bool = False,
        execution_id: str | None = None,
    ) -> bool:
        """Stage and commit `rel_path` strictly via `git commit --only -- <rel_path>`."""
        rel_posix = rel_path.as_posix()
        if removed:
            self._run_git(
                ["rm", "-f", "--ignore-unmatch", "--", rel_posix],
                cwd=self.worktree_path,
                check=True,
            )
            abs_path = self.worktree_path / rel_path
            if abs_path.exists():
                abs_path.unlink()
        else:
            self._run_git(["add", "--", rel_posix], cwd=self.worktree_path, check=True)

        diff_proc = self._run_git(
            ["diff", "--cached", "--quiet", "--", rel_posix],
            cwd=self.worktree_path,
            check=False,
        )
        if diff_proc.returncode == 0:
            return False

        full_message = (
            f"{message}\n\nExecution-Id: {execution_id.strip()}"
            if execution_id and execution_id.strip()
            else message
        )
        self._run_git(
            [
                "-c",
                f"user.name={self.author_name}",
                "-c",
                f"user.email={self.author_email}",
                "commit",
                "--only",
                "-m",
                full_message,
                "--",
                rel_posix,
            ],
            cwd=self.worktree_path,
            check=True,
        )
        return True

    def _write_and_commit_envelope(
        self,
        rel_path: Path,
        envelope: HandoffEnvelope,
        message: str,
        *,
        execution_id: str | None = None,
    ) -> bool:
        try:
            replace_checked(self.worktree_path, rel_path, _render_envelope_json(envelope).encode())
        except OSError as exc:
            raise HandoffError(f"Cannot safely write {rel_path}: {exc}") from exc
        return self._commit_rel_path(rel_path, message, removed=False, execution_id=execution_id)

    def _push_once(self) -> subprocess.CompletedProcess[str]:
        return self._run_git(
            [
                "push",
                self.remote_name,
                f"HEAD:refs/heads/{self.handoff_branch}",
            ],
            cwd=self.worktree_path,
            check=False,
        )

    def _reset_worktree_to_remote(self, *, fallback_sha: str | None = None) -> None:
        self._run_git(["rebase", "--abort"], cwd=self.worktree_path, check=False)
        target = next(
            (ref for ref in (self._remote_ref(), fallback_sha) if ref and self._ref_exists(ref)),
            None,
        )
        if target is not None:
            self._run_git(["reset", "--hard", target], cwd=self.worktree_path, check=True)
            self._run_git(["clean", "-fd"], cwd=self.worktree_path, check=False)

    def _head_sha(self) -> str:
        return self._run_git(
            ["rev-parse", "HEAD"], cwd=self.worktree_path, check=True
        ).stdout.strip()

    def _cas_update_envelope(
        self,
        *,
        rel_path: Path,
        op_label: str,
        spec_id: str,
        evaluate: Callable[
            [HandoffEnvelope | None, str | None, str | None, str | None, bool],
            tuple[Literal["noop", "write", "delete"], Any, str, str | None],
        ],
    ) -> Any:
        """Single OS-locked CAS primitive backing claim, publish, and clear with remote re-fetch."""
        with self._flock.acquire():
            self._ensure_worktree_locked(fetch=False)
            has_remote = self._has_remote()
            if has_remote:
                self._pull_locked()

            base_sha = self._head_sha()
            initial_blob_oid: str | None = None
            completed = False
            last_error = ""
            try:
                for attempt in range(self.max_retries + 1):
                    is_retry = attempt > 0
                    cur_existing = self._read_worktree_envelope(rel_path)
                    cur_blob_oid = (
                        self._read_blob_oid_locked(rel_path) if cur_existing is not None else None
                    )
                    cur_exec_id = (
                        self._read_execution_id_locked(rel_path)
                        if cur_existing is not None
                        else None
                    )
                    if not is_retry:
                        initial_blob_oid = cur_blob_oid

                    action, result_val, commit_msg, exec_id = evaluate(
                        cur_existing, cur_blob_oid, cur_exec_id, initial_blob_oid, is_retry
                    )
                    if action == "noop":
                        completed = True
                        return result_val

                    if action == "write":
                        assert isinstance(result_val, HandoffEnvelope)
                        committed = self._write_and_commit_envelope(
                            rel_path, result_val, commit_msg, execution_id=exec_id
                        )
                    else:
                        committed = self._commit_rel_path(
                            rel_path, commit_msg, removed=True, execution_id=exec_id
                        )

                    if not is_retry and not committed:
                        completed = True
                        return result_val if action == "write" else False
                    if not has_remote:
                        completed = True
                        return result_val

                    push_proc = self._push_once()
                    if push_proc.returncode == 0:
                        self._run_git(
                            ["update-ref", self._remote_ref(), self._head_sha()], check=False
                        )
                        completed = True
                        return result_val

                    last_error = (
                        push_proc.stderr.strip()
                        or push_proc.stdout.strip()
                        or f"exit {push_proc.returncode}"
                    )
                    if attempt >= self.max_retries:
                        break
                    if not self._fetch_remote_branch():
                        raise HandoffError(
                            f"Failed to push {op_label} for {spec_id} to "
                            f"{self.remote_name}/{self.handoff_branch}: {last_error}"
                        )
                    self._reset_worktree_to_remote()
                    base_sha = self._head_sha()

                raise HandoffError(
                    f"Exhausted {self.max_retries} retries pushing {op_label} for "
                    f"{spec_id}: {last_error}"
                )
            finally:
                if not completed:
                    self._reset_worktree_to_remote(fallback_sha=base_sha)

    def claim_spec(
        self,
        envelope: HandoffEnvelope,
        *,
        stale_after_sec: int = 7200,
        allow_same_host_reclaim: bool = False,
        expected_blob_oid: str | None = _UNSET,
        execution_id: str | None = None,
    ) -> HandoffEnvelope:
        """Atomically claim a Spec on `fc/state` using OS-locked ownership-enforcing CAS."""
        envelope = _envelope_for_write(envelope)
        rel_path = self.envelope_rel_path(envelope.project_id, envelope.spec_id)
        commit_msg = (
            f"fc(state): claim {envelope.spec_id} by {envelope.executor_host} "
            f"({envelope.stage.value}/{envelope.state.value})"
        )
        clean_exec_id = execution_id.strip() if execution_id and execution_id.strip() else None

        def _eval_claim(
            existing: HandoffEnvelope | None,
            blob_oid: str | None,
            existing_exec_id: str | None,
            _initial_blob_oid: str | None,
            _is_retry: bool,
        ) -> tuple[Literal["noop", "write", "delete"], Any, str, str | None]:
            # Identical replay by the same execution_id is idempotent success
            if (
                existing is not None
                and clean_exec_id is not None
                and existing_exec_id == clean_exec_id
                and _envelopes_semantically_equal(existing, envelope)
            ):
                return ("noop", existing, commit_msg, clean_exec_id)

            if expected_blob_oid is not _UNSET and blob_oid != expected_blob_oid:
                raise ClaimConflictError(
                    f"CAS blob mismatch claiming {envelope.spec_id}: "
                    f"expected {expected_blob_oid!r}, found {blob_oid!r}",
                    spec_id=envelope.spec_id,
                    existing_envelope=existing,
                )

            if not _can_claim_over(
                existing,
                envelope,
                stale_after_sec=stale_after_sec,
                allow_same_host_reclaim=allow_same_host_reclaim,
                existing_execution_id=existing_exec_id,
                incoming_execution_id=clean_exec_id,
            ):
                assert existing is not None
                raise ClaimConflictError(
                    f"Spec {envelope.spec_id} is already owned by {existing.executor_host!r} "
                    f"(state={existing.state.value}, updated_at={existing.updated_at})",
                    spec_id=envelope.spec_id,
                    existing_envelope=existing,
                )
            return ("write", envelope, commit_msg, clean_exec_id)

        result: HandoffEnvelope = self._cas_update_envelope(
            rel_path=rel_path,
            op_label="claim",
            spec_id=envelope.spec_id,
            evaluate=_eval_claim,
        )
        return result

    def publish_envelope(
        self,
        envelope: HandoffEnvelope,
        *,
        expected_blob_oid: str | None = _UNSET,
        expected_owner: str | None = None,
        execution_id: str | None = None,
        expected_spec_sha: str | None = None,
        expected_stage: HandoffStage | None = None,
        expected_state: HandoffState | None = None,
        expected_gate: NeedsHumanGate | None = None,
        expected_head_sha: str | None = None,
        expected_executor_host: str | None = None,
    ) -> HandoffEnvelope:
        """Publish an updated envelope to `fc/state` with strict ownership & CAS checks."""
        envelope = _envelope_for_write(envelope)
        rel_path = self.envelope_rel_path(envelope.project_id, envelope.spec_id)
        commit_msg = (
            f"fc(state): {envelope.spec_id} -> {envelope.stage.value}/{envelope.state.value} "
            f"({envelope.executor_host})"
        )
        clean_exec_id = execution_id.strip() if execution_id and execution_id.strip() else None

        def _eval_publish(
            existing: HandoffEnvelope | None,
            blob_oid: str | None,
            existing_exec_id: str | None,
            initial_blob_oid: str | None,
            is_retry: bool,
        ) -> tuple[Literal["noop", "write", "delete"], Any, str, str | None]:
            # Identical replay (same substantive payload and compatible execution_id) is idempotent
            if (
                existing is not None
                and _envelopes_semantically_equal(existing, envelope)
                and (
                    clean_exec_id is None
                    or existing_exec_id is None
                    or existing_exec_id == clean_exec_id
                )
            ):
                return ("noop", existing, commit_msg, clean_exec_id)

            if expected_blob_oid is not _UNSET and blob_oid != expected_blob_oid:
                raise ClaimConflictError(
                    f"CAS blob mismatch publishing {envelope.spec_id}: "
                    f"expected {expected_blob_oid!r}, found {blob_oid!r}",
                    spec_id=envelope.spec_id,
                    existing_envelope=existing,
                )

            concurrent_change = is_retry and blob_oid != initial_blob_oid
            if not _can_publish_over(
                existing,
                envelope,
                existing_execution_id=existing_exec_id,
                incoming_execution_id=clean_exec_id,
                expected_owner=expected_owner,
                expected_spec_sha=expected_spec_sha,
                expected_stage=expected_stage,
                expected_state=expected_state,
                expected_gate=expected_gate,
                expected_head_sha=expected_head_sha,
                expected_executor_host=expected_executor_host,
                concurrent_change=concurrent_change,
            ):
                owner_label = existing.executor_host if existing is not None else "unknown"
                raise ClaimConflictError(
                    f"Publish ownership/CAS conflict for {envelope.spec_id}; "
                    f"current owner={owner_label!r}, "
                    f"state={existing.state.value if existing else 'none'}",
                    spec_id=envelope.spec_id,
                    existing_envelope=existing,
                )
            return ("write", envelope, commit_msg, clean_exec_id)

        result: HandoffEnvelope = self._cas_update_envelope(
            rel_path=rel_path,
            op_label="envelope",
            spec_id=envelope.spec_id,
            evaluate=_eval_publish,
        )
        return result

    def clear_envelope(
        self,
        project_id: str | None,
        spec_id: str,
        *,
        expected_blob_oid: str | None = _UNSET,
        expected_owner: str | None = None,
        expected_host: str | None = None,
        execution_id: str | None = None,
        expected_spec_sha: str | None = None,
        expected_stage: HandoffStage | None = None,
        expected_state: HandoffState | None = None,
    ) -> bool:
        """Remove an obsolete envelope file with ownership & CAS checks; return True if removed."""
        clean_spec = _validate_path_component(spec_id.upper(), field_name="spec_id")
        rel_path = self.envelope_rel_path(project_id, clean_spec)
        commit_msg = f"fc(state): clear {clean_spec}"
        clean_exec_id = execution_id.strip() if execution_id and execution_id.strip() else None

        def _eval_clear(
            existing: HandoffEnvelope | None,
            blob_oid: str | None,
            existing_exec_id: str | None,
            initial_blob_oid: str | None,
            is_retry: bool,
        ) -> tuple[Literal["noop", "write", "delete"], Any, str, str | None]:
            if existing is None:
                if expected_blob_oid is not _UNSET and expected_blob_oid is not None:
                    raise ClaimConflictError(
                        f"CAS blob mismatch clearing {clean_spec}: "
                        f"expected {expected_blob_oid!r}, envelope already absent",
                        spec_id=clean_spec,
                    )
                # Absent on retry means another worker already cleared it (idempotent True);
                # absent before our call means nothing to remove (False).
                return ("noop", is_retry, commit_msg, clean_exec_id)

            if expected_blob_oid is not _UNSET and blob_oid != expected_blob_oid:
                raise ClaimConflictError(
                    f"CAS blob mismatch clearing {clean_spec}: "
                    f"expected {expected_blob_oid!r}, found {blob_oid!r}",
                    spec_id=clean_spec,
                    existing_envelope=existing,
                )

            if is_retry and blob_oid != initial_blob_oid:
                raise ClaimConflictError(
                    f"Concurrent modification detected while clearing {clean_spec}; "
                    f"refusing to delete updated envelope owned by {existing.executor_host!r}",
                    spec_id=clean_spec,
                    existing_envelope=existing,
                )

            for expected_val, actual_val, msg in (
                (
                    expected_host,
                    existing.executor_host,
                    f"Clear ownership conflict for {clean_spec}: "
                    f"expected host {expected_host!r}, found {existing.executor_host!r}",
                ),
                (
                    expected_owner,
                    existing.owner,
                    f"Clear ownership conflict for {clean_spec}: "
                    f"expected owner {expected_owner!r}, found {existing.owner!r}",
                ),
                (expected_spec_sha, existing.spec_sha, f"Clear spec_sha mismatch for {clean_spec}"),
                (
                    expected_stage,
                    existing.stage,
                    f"Clear stage mismatch for {clean_spec}: "
                    f"expected {expected_stage.value if expected_stage else None!r}, "
                    f"found {existing.stage.value!r}",
                ),
                (
                    expected_state,
                    existing.state,
                    f"Clear state mismatch for {clean_spec}: "
                    f"expected {expected_state.value if expected_state else None!r}, "
                    f"found {existing.state.value!r}",
                ),
            ):
                if expected_val is not None and actual_val != expected_val:
                    raise ClaimConflictError(msg, spec_id=clean_spec, existing_envelope=existing)
            if (
                clean_exec_id is not None
                and existing_exec_id is not None
                and existing_exec_id != clean_exec_id
            ):
                raise ClaimConflictError(
                    f"Clear execution_id mismatch for {clean_spec}: "
                    f"expected {clean_exec_id!r}, found {existing_exec_id!r}",
                    spec_id=clean_spec,
                    existing_envelope=existing,
                )

            return ("delete", True, commit_msg, clean_exec_id)

        removed: bool = self._cas_update_envelope(
            rel_path=rel_path,
            op_label="envelope clear",
            spec_id=clean_spec,
            evaluate=_eval_clear,
        )
        return removed


class ControlPlaneSyncer:
    """Safe control-plane fast-forward sync and ephemeral-worktree Spec archival helper."""

    def __init__(
        self,
        control_root: Path,
        *,
        specs_root: Path | None = None,
        remote_name: str = "origin",
        branch: str | None = None,
        git_bin: str = "git",
        author_name: str = "ForgeCruise Sync",
        author_email: str = "sync@forgecruise.local",
        max_retries: int = 3,
        timeout_sec: int = DEFAULT_GIT_TIMEOUT_SEC,
    ) -> None:
        self.control_root = control_root.resolve()
        self._lexical_root = control_root.absolute()
        self.specs_root = self._canonical_specs_root(specs_root or self.control_root / "specs")
        self.remote_name = remote_name.strip() or "origin"
        self.branch = branch.strip() if branch and branch.strip() else None
        self.git_bin = shutil.which(git_bin) or "/usr/bin/git"
        self.author_name = author_name
        self.author_email = author_email
        self.max_retries = max(0, max_retries)
        self.timeout_sec = max(1, int(timeout_sec))
        self._flock = _get_control_flock(self.control_root)

    def _run_git(
        self,
        args: list[str],
        *,
        cwd: Path | None = None,
        check: bool = True,
        timeout_sec: int | None = None,
    ) -> subprocess.CompletedProcess[str]:
        return _run_handoff_git_text(
            self.git_bin,
            args,
            cwd=cwd or self.control_root,
            timeout_sec=self.timeout_sec if timeout_sec is None else timeout_sec,
            label="Control-plane Git command",
            check=check,
            quote_path_false=True,
        )

    def has_remote(self) -> bool:
        """Return True if `self.remote_name` is configured on `self.control_root`."""
        proc = self._run_git(["remote", "get-url", self.remote_name], check=False)
        return proc.returncode == 0 and bool(proc.stdout.strip())

    def _has_remote(self) -> bool:
        return self.has_remote()

    def _current_branch(self) -> str | None:
        proc = self._run_git(["symbolic-ref", "--short", "HEAD"], check=False)
        if proc.returncode != 0:
            return None
        name = proc.stdout.strip()
        return name or None

    def _remote_default_branch(self) -> str | None:
        proc = self._run_git(
            ["symbolic-ref", "--short", f"refs/remotes/{self.remote_name}/HEAD"],
            check=False,
        )
        if proc.returncode == 0:
            raw = proc.stdout.strip()
            prefix = f"{self.remote_name}/"
            if raw.startswith(prefix):
                return raw[len(prefix) :] or None
            if raw:
                return raw
        for candidate in ("main", "master"):
            ls_proc = self._run_git(
                ["ls-remote", "--heads", self.remote_name, f"refs/heads/{candidate}"],
                check=False,
            )
            if ls_proc.returncode == 0 and ls_proc.stdout.strip():
                return candidate
        return None

    def _head_sha(self, *, cwd: Path | None = None) -> str | None:
        proc = self._run_git(["rev-parse", "HEAD"], cwd=cwd, check=False)
        if proc.returncode != 0:
            return None
        sha = proc.stdout.strip()
        return sha or None

    def _dirty_entries(self) -> list[str]:
        proc = self._run_git(["status", "--porcelain"], check=True)
        dirty: list[str] = []
        for raw_line in proc.stdout.splitlines():
            if not raw_line.strip():
                continue
            status_code = raw_line[:2]
            path_part = raw_line[3:].strip()
            if status_code == "??" and (
                path_part == ".forgecruise/state/"
                or path_part.startswith(".forgecruise/state/")
                or path_part == ".forgecruise/"
            ):
                if path_part == ".forgecruise/":
                    fc_dir = self.control_root / ".forgecruise"
                    non_state = (
                        [p for p in fc_dir.iterdir() if p.name != "state"]
                        if fc_dir.is_dir()
                        else []
                    )
                    if not non_state:
                        continue
                else:
                    continue
            dirty.append(raw_line)
        return dirty

    def _sync_specs_branch_locked(self, *, branch: str | None = None) -> ControlPlaneSyncResult:
        before_sha = self._head_sha()
        current_branch = self._current_branch()
        target_branch = (branch.strip() if branch and branch.strip() else None) or self.branch

        if not self._has_remote():
            return ControlPlaneSyncResult(
                status="skipped_no_remote",
                branch=target_branch or current_branch,
                before_sha=before_sha,
                after_sha=before_sha,
                reason=f"No remote {self.remote_name!r} configured.",
            )

        if current_branch is None:
            return ControlPlaneSyncResult(
                status="skipped_detached",
                branch=target_branch,
                before_sha=before_sha,
                after_sha=before_sha,
                reason="Control-plane repository is in detached HEAD state; skipping pull.",
            )

        effective_branch = target_branch or current_branch
        if effective_branch != current_branch:
            return ControlPlaneSyncResult(
                status="skipped_dirty",
                branch=current_branch,
                before_sha=before_sha,
                after_sha=before_sha,
                reason=(
                    f"Checked-out branch {current_branch!r} differs from target "
                    f"{effective_branch!r}; skipping pull."
                ),
            )

        dirty = self._dirty_entries()
        if dirty:
            return ControlPlaneSyncResult(
                status="skipped_dirty",
                branch=effective_branch,
                before_sha=before_sha,
                after_sha=before_sha,
                reason="Control-plane working tree has uncommitted changes; skipping pull.",
            )

        ls_proc = self._run_git(
            ["ls-remote", "--heads", self.remote_name, f"refs/heads/{effective_branch}"],
            check=False,
        )
        if ls_proc.returncode != 0:
            detail = (
                ls_proc.stderr.strip() or ls_proc.stdout.strip() or f"exit {ls_proc.returncode}"
            )
            raise HandoffError(f"Failed to query remote {self.remote_name!r}: {detail}")
        if not ls_proc.stdout.strip():
            return ControlPlaneSyncResult(
                status="up_to_date",
                branch=effective_branch,
                before_sha=before_sha,
                after_sha=before_sha,
                reason=f"Remote branch {self.remote_name}/{effective_branch} does not exist.",
            )

        remote_ref = f"refs/remotes/{self.remote_name}/{effective_branch}"
        self._run_git(
            [
                "fetch",
                self.remote_name,
                f"+refs/heads/{effective_branch}:{remote_ref}",
            ],
            check=True,
        )
        remote_sha = self._run_git(["rev-parse", remote_ref], check=True).stdout.strip()
        if before_sha == remote_sha:
            return ControlPlaneSyncResult(
                status="up_to_date",
                branch=effective_branch,
                before_sha=before_sha,
                after_sha=before_sha,
                reason="Control-plane branch is already up to date.",
            )

        merge_proc = self._run_git(["merge", "--ff-only", remote_ref], check=False)
        if merge_proc.returncode == 0:
            after_sha = self._head_sha()
            return ControlPlaneSyncResult(
                status="updated",
                branch=effective_branch,
                before_sha=before_sha,
                after_sha=after_sha,
                reason=f"Fast-forwarded {effective_branch} to {(after_sha or '')[:8]}.",
            )

        if before_sha is not None:
            is_ahead = self._run_git(
                ["merge-base", "--is-ancestor", remote_sha, before_sha],
                check=False,
            )
            if is_ahead.returncode == 0:
                return ControlPlaneSyncResult(
                    status="up_to_date",
                    branch=effective_branch,
                    before_sha=before_sha,
                    after_sha=before_sha,
                    reason="Local control-plane branch is ahead of remote.",
                )

        return ControlPlaneSyncResult(
            status="skipped_diverged",
            branch=effective_branch,
            before_sha=before_sha,
            after_sha=before_sha,
            reason=(
                f"Control-plane branch {effective_branch!r} diverged from "
                f"{self.remote_name}/{effective_branch}; skipping fast-forward."
            ),
        )

    def sync_specs_branch(self, *, branch: str | None = None) -> ControlPlaneSyncResult:
        """Safely fast-forward pull the control-plane branch when clean and remote exists."""
        with self._flock.acquire():
            return self._sync_specs_branch_locked(branch=branch)

    def _tracked_active_dirs(self, root: Path, prefix: str, spec_id: str) -> set[str]:
        tracked = self._run_git(["ls-files", "-z", "--", f":(literal){prefix}"], cwd=root)
        dirs = set()
        for path in tracked.stdout.split("\x00"):
            if path.startswith(prefix):
                name = path[len(prefix) :].split("/", 1)[0]
                if _matches_spec_dir_name(name, spec_id):
                    dirs.add(prefix + name)
        return dirs

    def _canonical_specs_root(self, path: Path) -> Path:
        candidate = path.absolute()
        if candidate.is_relative_to(self._lexical_root):
            return self.control_root / candidate.relative_to(self._lexical_root)
        return candidate

    def _collect_archive_pathspecs(
        self,
        spec_id: str,
        effective_specs_root: Path,
        *,
        repo_root: Path | None = None,
    ) -> list[str]:
        base_root = (repo_root or self.control_root).resolve()
        try:
            rel_specs = effective_specs_root.absolute().relative_to(base_root).as_posix()
        except ValueError as exc:
            raise HandoffError(
                f"specs_root {effective_specs_root} is outside control_root {base_root}"
            ) from exc

        FilesystemSpecStore(effective_specs_root, repo_root=base_root).validate_layout()
        active_prefix = f"{rel_specs}/active/"
        archive_prefix = f"{rel_specs}/archive/"
        pathspecs = self._tracked_active_dirs(base_root, active_prefix, spec_id)

        for bucket, prefix in (("active", active_prefix), ("archive", archive_prefix)):
            bucket_dir = effective_specs_root / bucket
            if not bucket_dir.is_dir():
                continue
            for entry in bucket_dir.iterdir():
                if _matches_spec_dir_name(entry.name, spec_id):
                    pathspecs.add(f"{prefix}{entry.name}")

        return [f":(literal){path}" for path in sorted(pathspecs)]

    def _archive_in_ephemeral_worktree_locked(
        self,
        clean_id: str,
        *,
        rel_specs: str,
        target_branch: str,
        expected_spec_sha: str | None,
        commit_message: str,
    ) -> ArchivePushResult:
        """Execute entire remote archive relocation, version check, commit, and FF push
        in an ephemeral detached worktree rooted on `origin/<target_branch>`.
        Never touches the live user checkout or runs `git rebase --autostash`.
        """
        remote_ref = f"refs/remotes/{self.remote_name}/{target_branch}"
        self._run_git(
            ["fetch", self.remote_name, f"+refs/heads/{target_branch}:{remote_ref}"],
            check=True,
        )

        scratch_root = state_dir_path(self.control_root) / "archive-worktrees"
        scratch_root.mkdir(parents=True, exist_ok=True)
        ephemeral_wt = scratch_root / f"{clean_id}-{uuid4().hex[:10]}"

        try:
            self._run_git(
                ["worktree", "add", "--detach", "--", str(ephemeral_wt), remote_ref],
                check=True,
            )

            last_error = ""
            for attempt in range(self.max_retries + 1):
                if attempt > 0:
                    self._run_git(
                        [
                            "fetch",
                            self.remote_name,
                            f"+refs/heads/{target_branch}:{remote_ref}",
                        ],
                        check=True,
                    )
                    self._run_git(["reset", "--hard", remote_ref], cwd=ephemeral_wt, check=True)
                    self._run_git(["clean", "-fd"], cwd=ephemeral_wt, check=True)

                wt_specs_root = ephemeral_wt / rel_specs
                wt_spec_store = FilesystemSpecStore(wt_specs_root, repo_root=ephemeral_wt)

                wt_spec_store.validate_layout()
                try:
                    remote_spec = wt_spec_store.get_spec(clean_id)
                except SpecNotFoundError:
                    return ArchivePushResult(
                        spec_id=clean_id,
                        committed=False,
                        pushed=False,
                        reason=f"No active/archive paths found for {clean_id} on {remote_ref}.",
                    )

                if remote_spec.archived:
                    if expected_spec_sha is not None and not _spec_matches_expected_sha(
                        remote_spec, expected_spec_sha, archived=True
                    ):
                        raise ArchiveVersionMismatchError(
                            f"Remote archived Spec {clean_id} on {self.remote_name}/"
                            f"{target_branch} does not match the merged Spec contract version."
                        )
                    return ArchivePushResult(
                        spec_id=clean_id,
                        committed=False,
                        pushed=True,
                        commit_sha=self._head_sha(cwd=ephemeral_wt),
                        reason=f"Spec {clean_id} is already archived identically on remote.",
                    )

                if expected_spec_sha is not None and not _spec_matches_expected_sha(
                    remote_spec, expected_spec_sha, archived=False
                ):
                    raise ArchiveVersionMismatchError(
                        f"Remote active Spec {clean_id} on {self.remote_name}/{target_branch} "
                        "changed since execution; refusing to archive mismatched version."
                    )

                wt_spec_store.archive_spec(clean_id)
                pathspecs = self._collect_archive_pathspecs(
                    clean_id, wt_specs_root, repo_root=ephemeral_wt
                )
                if not pathspecs:
                    return ArchivePushResult(
                        spec_id=clean_id,
                        committed=False,
                        pushed=False,
                        reason=f"No active/archive paths found for {clean_id}.",
                    )

                staged_paths, commit_sha = self._stage_and_commit_archive_paths(
                    pathspecs,
                    cwd=ephemeral_wt,
                    commit_message=commit_message,
                    active_prefix=f"{rel_specs}/active/",
                    clean_id=clean_id,
                )
                if not staged_paths:
                    return ArchivePushResult(
                        spec_id=clean_id,
                        committed=False,
                        pushed=True,
                        commit_sha=commit_sha,
                        reason=f"No archive relocation changes to commit for {clean_id}.",
                    )

                push_proc = self._run_git(
                    ["push", self.remote_name, f"HEAD:refs/heads/{target_branch}"],
                    cwd=ephemeral_wt,
                    check=False,
                )
                if push_proc.returncode == 0:
                    if commit_sha:
                        self._run_git(["update-ref", remote_ref, commit_sha], check=False)
                    return ArchivePushResult(
                        spec_id=clean_id,
                        committed=True,
                        pushed=True,
                        commit_sha=commit_sha,
                        staged_paths=staged_paths,
                        reason=f"Archived and pushed {clean_id} via ephemeral worktree.",
                    )

                last_error = (
                    push_proc.stderr.strip()
                    or push_proc.stdout.strip()
                    or f"exit {push_proc.returncode}"
                )
                if attempt >= self.max_retries:
                    break

            raise HandoffError(
                f"Exhausted {self.max_retries} retries pushing archive for {clean_id}: {last_error}"
            )
        finally:
            if ephemeral_wt.exists():
                rm_proc = self._run_git(
                    ["worktree", "remove", "--force", str(ephemeral_wt)],
                    check=False,
                )
                if rm_proc.returncode != 0 and ephemeral_wt.exists():
                    shutil.rmtree(ephemeral_wt, ignore_errors=True)
            self._run_git(["worktree", "prune"], check=False)

    def _stage_and_commit_archive_paths(
        self,
        pathspecs: list[str],
        *,
        cwd: Path,
        commit_message: str,
        active_prefix: str | None = None,
        clean_id: str = "",
    ) -> tuple[list[str], str | None]:
        """Stage `pathspecs`, verify no active spec remains when checked, and commit `--only`."""
        self._run_git(["add", "-A", "--", *pathspecs], cwd=cwd, check=True)
        if active_prefix and self._tracked_active_dirs(cwd, active_prefix, clean_id):
            raise HandoffError(f"Active Spec {clean_id} remains staged after archival")
        staged_proc = self._run_git(
            ["diff", "--cached", "--no-renames", "--name-only", "-z", "--", *pathspecs],
            cwd=cwd,
            check=True,
        )
        staged_paths = sorted(filter(None, staged_proc.stdout.split("\x00")))
        if not staged_paths:
            return [], self._head_sha(cwd=cwd)
        self._run_git(
            [
                "-c",
                f"user.name={self.author_name}",
                "-c",
                f"user.email={self.author_email}",
                "commit",
                "--only",
                "-m",
                commit_message,
                "--",
                *pathspecs,
            ],
            cwd=cwd,
            check=True,
        )
        return staged_paths, self._head_sha(cwd=cwd)

    def _archive_remote_and_sync_locked(
        self,
        clean_id: str,
        *,
        effective_specs_root: Path,
        target_branch: str,
        expected_spec_sha: str | None,
        commit_message: str,
    ) -> ArchivePushResult:
        try:
            rel_specs = effective_specs_root.relative_to(self.control_root).as_posix()
        except ValueError as exc:
            raise HandoffError(
                f"specs_root {effective_specs_root} is outside control_root {self.control_root}"
            ) from exc
        result = self._archive_in_ephemeral_worktree_locked(
            clean_id,
            rel_specs=rel_specs,
            target_branch=target_branch,
            expected_spec_sha=expected_spec_sha,
            commit_message=commit_message,
        )
        if result.pushed:
            with contextlib.suppress(HandoffError):
                self._sync_specs_branch_locked(branch=target_branch)
        return result

    def _commit_local_archive_locked(
        self,
        clean_id: str,
        *,
        effective_specs_root: Path,
        commit_message: str,
    ) -> ArchivePushResult:
        pathspecs = self._collect_archive_pathspecs(clean_id, effective_specs_root)
        if not pathspecs:
            return ArchivePushResult(
                spec_id=clean_id,
                committed=False,
                pushed=False,
                reason=f"No active/archive paths found for {clean_id}.",
            )
        staged_paths, commit_sha = self._stage_and_commit_archive_paths(
            pathspecs, cwd=self.control_root, commit_message=commit_message
        )
        if not staged_paths:
            return ArchivePushResult(
                spec_id=clean_id,
                committed=False,
                pushed=False,
                reason=f"No archive relocation changes to commit for {clean_id}.",
            )
        return ArchivePushResult(
            spec_id=clean_id,
            committed=True,
            pushed=False,
            commit_sha=commit_sha,
            staged_paths=staged_paths,
            reason=f"Committed archive for {clean_id} locally (no remote configured).",
        )

    def archive_and_push_spec(
        self,
        spec_id: str,
        *,
        expected_spec_sha: str | None = None,
        message: str | None = None,
        specs_root: Path | None = None,
        branch: str | None = None,
    ) -> ArchivePushResult:
        """Archive `spec_id`: ephemeral detached worktree when remote exists, local otherwise."""
        with self._flock.acquire():
            clean_id = _validate_path_component(spec_id.upper(), field_name="spec_id")
            effective_specs_root = self._canonical_specs_root(specs_root or self.specs_root)
            commit_message = (
                message.strip()
                if message and message.strip()
                else f"chore(specs): archive {clean_id}"
            )
            if not self._has_remote():
                local_store = FilesystemSpecStore(effective_specs_root, repo_root=self.control_root)
                local_spec = local_store.get_spec(clean_id)
                if not local_spec.archived:
                    if expected_spec_sha is not None and not _spec_matches_expected_sha(
                        local_spec, expected_spec_sha, archived=False
                    ):
                        raise ArchiveVersionMismatchError(
                            f"Local active Spec {clean_id} changed since execution."
                        )
                    local_store.archive_spec(clean_id)
                return self._commit_local_archive_locked(
                    clean_id,
                    effective_specs_root=effective_specs_root,
                    commit_message=commit_message,
                )

            target_branch = (
                (branch.strip() if branch and branch.strip() else None)
                or self.branch
                or self._current_branch()
                or self._remote_default_branch()
            )
            if not target_branch:
                raise HandoffError(
                    f"Cannot archive {clean_id} remotely: unable to determine specs branch."
                )
            return self._archive_remote_and_sync_locked(
                clean_id,
                effective_specs_root=effective_specs_root,
                target_branch=target_branch,
                expected_spec_sha=expected_spec_sha,
                commit_message=commit_message,
            )

    def commit_and_push_archive(
        self,
        spec_id: str,
        *,
        message: str | None = None,
        specs_root: Path | None = None,
        expected_spec_sha: str | None = None,
    ) -> ArchivePushResult:
        """Archive and push `spec_id` without ever mutating/rebasing a dirty live checkout."""
        with self._flock.acquire():
            clean_id = _validate_path_component(spec_id.upper(), field_name="spec_id")
            has_remote = self._has_remote()
            current_branch = self._current_branch()
            if self.branch is not None:
                if current_branch is None:
                    raise HandoffError(
                        f"Cannot commit archive for {clean_id}: control-plane repository is in "
                        f"detached HEAD state, expected branch {self.branch!r}."
                    )
                if current_branch != self.branch:
                    raise HandoffError(
                        f"Cannot commit archive for {clean_id}: checked-out branch "
                        f"{current_branch!r} differs from target branch {self.branch!r}."
                    )
                target_branch: str | None = self.branch
            else:
                if has_remote and current_branch is None:
                    raise HandoffError(
                        f"Cannot push archive for {clean_id}: detached HEAD and no branch "
                        "configured."
                    )
                target_branch = current_branch

            effective_specs_root = self._canonical_specs_root(specs_root or self.specs_root)
            commit_message = (
                message.strip()
                if message and message.strip()
                else f"chore(specs): archive {clean_id}"
            )
            if not has_remote:
                return self._commit_local_archive_locked(
                    clean_id,
                    effective_specs_root=effective_specs_root,
                    commit_message=commit_message,
                )
            assert target_branch is not None
            return self._archive_remote_and_sync_locked(
                clean_id,
                effective_specs_root=effective_specs_root,
                target_branch=target_branch,
                expected_spec_sha=expected_spec_sha,
                commit_message=commit_message,
            )
