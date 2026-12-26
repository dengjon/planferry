"""Out-of-repo versioned solo state store, OS-flock locking, and Git-truth crash reconciler."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import stat
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from forgecruise._safe_files import (
    atomic_write_bytes_nofollow,
    ensure_private_dir,
    read_bytes_nofollow,
)
from forgecruise.detect import normalize_runner_name
from forgecruise.models import (
    ReviewFinding,
    utc_now_iso,
    validate_git_branch_name,
    validate_relative_repo_path,
)
from forgecruise.scheduler import OrchestratorLockError, ProcessFileLock, ProcessFileLockSet

ENV_SOLO_STATE_DIR = "FORGECRUISE_SOLO_STATE_DIR"
SOLO_SCHEMA_VERSION: Literal[1] = 1
SOLO_DIR_MODE = 0o700
SOLO_FILE_MODE = 0o600
SOLO_TASK_ID_PATTERN = re.compile(r"^SOLO-(\d{3,})$")

_GIT_ENV_STRIP_KEYS: frozenset[str] = frozenset(
    {
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_COMMON_DIR",
        "GIT_CONFIG",
        "GIT_CONFIG_COUNT",
        "GIT_CONFIG_PARAMETERS",
        "GIT_DIR",
        "GIT_INDEX_FILE",
        "GIT_OBJECT_DIRECTORY",
        "GIT_WORK_TREE",
    }
)


class SoloStoreError(ValueError):
    """Raised when solo state resolution, validation, or private persistence fails."""


class SoloTaskStatus(StrEnum):
    """Lifecycle status for a zero-config Solo task persisted outside the target repo."""

    RUNNING = "running"
    READY = "ready"
    READY_UNVERIFIED = "ready_unverified"
    NO_CHANGES = "no_changes"
    SIMULATED = "simulated"
    BOUNDARY_BLOCKED = "boundary_blocked"
    TEST_TAMPER_BLOCKED = "test_tamper_blocked"
    NEEDS_ATTENTION = "needs_attention"
    MERGING = "merging"
    MERGED = "merged"
    DROPPED = "dropped"

    @property
    def is_terminal(self) -> bool:
        """Return True when the task has reached a terminal disposition."""
        return self in TERMINAL_SOLO_TASK_STATUSES

    @property
    def is_active(self) -> bool:
        """Return True when the task is in an active in-flight execution phase."""
        return self in {SoloTaskStatus.RUNNING, SoloTaskStatus.MERGING}


TERMINAL_SOLO_TASK_STATUSES: frozenset[SoloTaskStatus] = frozenset(
    {SoloTaskStatus.MERGED, SoloTaskStatus.DROPPED}
)


class SoloGateStatus(StrEnum):
    """Deterministic control-plane gate outcome bound to a Solo task head SHA."""

    PENDING = "pending"
    PASSED = "passed"
    FAILED = "failed"
    SKIPPED = "skipped"
    BLOCKED = "blocked"


@runtime_checkable
class LocalAncestorChecker(Protocol):
    """Minimal Git-truth ancestry check satisfied by `WorkspaceSandbox`."""

    def is_local_ancestor(self, ancestor_sha: str, base_branch: str) -> bool: ...


def normalize_solo_task_id(task_id: str) -> str:
    """Normalize and strictly validate a Solo task ID (`SOLO-001`) against path traversal."""
    cleaned = task_id.strip().upper()
    if not SOLO_TASK_ID_PATTERN.match(cleaned):
        raise SoloStoreError(f"Invalid Solo task ID {task_id!r}; expected format 'SOLO-001'.")
    return cleaned


def _task_id_sort_key(task_id: str) -> tuple[int, str]:
    match = SOLO_TASK_ID_PATTERN.match(task_id)
    return (int(match.group(1)), task_id) if match is not None else (0, task_id)


def compute_goal_sha256(goal: str) -> str:
    """Compute a stable SHA-256 hex digest for a Solo task goal string."""
    return hashlib.sha256(goal.encode("utf-8")).hexdigest()


def compute_repo_lock_key(canonical_git_common_dir: Path) -> str:
    """Compute the 16-hex-char lock-domain key strictly from canonical `git_common_dir`."""
    return hashlib.sha256(str(canonical_git_common_dir.resolve()).encode("utf-8")).hexdigest()[:16]


class SoloTrustRecord(BaseModel):
    """Versioned out-of-repo trust approval record for Solo execution settings."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = SOLO_SCHEMA_VERSION
    repo_common_dir: str = Field(min_length=1)
    verify_cmd_source: str = Field(default="none", min_length=1)
    verify_cmd: str | None = None
    verify_config_fingerprint: str = Field(default="")
    coding_runner: str = Field(min_length=1)
    review_runner: str | None = None
    approved_at: str = Field(default_factory=utc_now_iso)

    @field_validator("schema_version", mode="before")
    @classmethod
    def _validate_schema_version(cls, value: object) -> Literal[1]:
        if type(value) is not int or value != 1:
            raise ValueError(f"Unsupported solo trust schema_version: {value!r} (expected 1)")
        return 1

    @field_validator("repo_common_dir", "verify_cmd_source", "coding_runner")
    @classmethod
    def _validate_non_empty_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field cannot be empty or whitespace")
        return cleaned

    @field_validator("verify_cmd", "review_runner")
    @classmethod
    def _validate_optional_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return value.strip() or None

    def matches(
        self,
        *,
        repo_common_dir: Path,
        verify_cmd_source: str,
        verify_cmd: str | None,
        verify_config_fingerprint: str,
        coding_runner: str,
        review_runner: str | None,
    ) -> bool:
        """Return True iff this trust record matches all normalized execution settings."""
        try:
            stored_common = Path(self.repo_common_dir).resolve()
            expected_common = repo_common_dir.resolve()
        except OSError:
            return False
        norm_review = (
            normalize_runner_name(self.review_runner) if self.review_runner is not None else None
        )
        expected_review = (
            normalize_runner_name(review_runner) if review_runner is not None else None
        )
        expected_cmd = verify_cmd.strip() or None if verify_cmd is not None else None
        return (
            stored_common == expected_common
            and self.verify_cmd_source == verify_cmd_source.strip()
            and self.verify_cmd == expected_cmd
            and self.verify_config_fingerprint == verify_config_fingerprint
            and normalize_runner_name(self.coding_runner) == normalize_runner_name(coding_runner)
            and norm_review == expected_review
        )


class SoloTaskRecord(BaseModel):
    """Strict `schema_version: 1` durable Solo task receipt stored outside the repository."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = SOLO_SCHEMA_VERSION
    task_id: str
    title: str = Field(min_length=1)
    status: SoloTaskStatus = Field(default=SoloTaskStatus.RUNNING)
    goal_sha256: str = Field(min_length=1)
    base_branch: str = Field(min_length=1)
    base_sha: str = Field(min_length=1)
    branch_name: str = Field(min_length=1)
    head_sha: str | None = None
    worktree_path: str | None = None
    coding_runner: str = Field(min_length=1)
    review_runner: str | None = None
    verify_cmd: str | None = None
    verify_cmd_source: str = Field(default="none")
    verify_config_fingerprint: str = Field(default="")
    allowed_paths: list[str] = Field(default_factory=list)
    protected_paths: list[str] = Field(default_factory=list)
    authorized_protected_paths: list[str] = Field(default_factory=list)
    max_autofix_rounds: int = Field(default=2, ge=0)
    budgets: dict[str, int | float | str | bool | None] = Field(default_factory=dict)

    # Gate fields bound to one pinned `head_sha`
    path_guard_status: SoloGateStatus = Field(default=SoloGateStatus.PENDING)
    existing_test_guard_status: SoloGateStatus = Field(default=SoloGateStatus.PENDING)
    review_status: SoloGateStatus = Field(default=SoloGateStatus.PENDING)
    verify_status: SoloGateStatus = Field(default=SoloGateStatus.PENDING)
    is_simulated: bool = False
    no_changes: bool = False

    # Landing, reconciliation, and summary fields (never raw stdout/stderr blobs)
    landing_intent: str | None = None
    merged_sha: str | None = None
    cleanup_pending: bool = False
    failure_reason: str | None = None
    review_rounds: int = Field(default=0, ge=0)
    autofix_rounds: int = Field(default=0, ge=0)
    changed_files: list[str] = Field(default_factory=list)
    added_test_files: list[str] = Field(default_factory=list)
    touched_existing_test_files: list[str] = Field(default_factory=list)
    verification_control_files: list[str] = Field(default_factory=list)
    remaining_findings: list[ReviewFinding] = Field(default_factory=list)
    duration_ms: int = Field(default=0, ge=0)
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)

    @field_validator("schema_version", mode="before")
    @classmethod
    def _validate_schema_version(cls, value: object) -> Literal[1]:
        if type(value) is not int or value != 1:
            raise ValueError(f"Unsupported solo task schema_version: {value!r} (expected 1)")
        return 1

    @field_validator("task_id")
    @classmethod
    def _validate_task_id(cls, value: str) -> str:
        return normalize_solo_task_id(value)

    @field_validator("title", "goal_sha256", "base_sha", "coding_runner")
    @classmethod
    def _validate_required_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field cannot be empty or whitespace")
        return cleaned

    @field_validator("base_branch")
    @classmethod
    def _validate_base_branch(cls, value: str) -> str:
        return validate_git_branch_name(value, field_name="base_branch")

    @field_validator("branch_name")
    @classmethod
    def _validate_branch_name(cls, value: str) -> str:
        return validate_git_branch_name(value, field_name="branch_name")

    @field_validator("allowed_paths", "protected_paths", "authorized_protected_paths")
    @classmethod
    def _validate_path_rules(cls, values: list[str]) -> list[str]:
        return [validate_relative_repo_path(item) for item in values]


@dataclass(frozen=True)
class ResolvedSoloPaths:
    """Canonical Git repository identity and out-of-repo Solo state directory."""

    repo_root: Path
    git_common_dir: Path
    repo_key: str
    state_dir: Path


def _build_clean_git_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in _GIT_ENV_STRIP_KEYS}
    env["GIT_CONFIG_GLOBAL"] = "/dev/null"
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    return env


def resolve_git_repo_identity(repo_path: Path | str, *, git_bin: str = "git") -> tuple[Path, Path]:
    """Resolve `(canonical_repo_root, canonical_git_common_dir)` using sanitized Git invocation."""
    candidate = Path(repo_path).expanduser()
    if not candidate.exists():
        raise SoloStoreError(f"Repository path does not exist: {repo_path}")
    if not candidate.is_dir():
        raise SoloStoreError(f"Repository path must be a directory: {repo_path}")
    resolved_cwd = candidate.resolve()

    resolved_git = shutil.which(git_bin) or "/usr/bin/git"
    cmd = [
        resolved_git,
        "-c",
        "core.hooksPath=/dev/null",
        "-c",
        "core.fsmonitor=false",
        "-c",
        "protocol.ext.allow=never",
        "-C",
        str(resolved_cwd),
        "rev-parse",
        "--show-toplevel",
        "--git-common-dir",
    ]
    try:
        proc = subprocess.run(
            cmd,
            env=_build_clean_git_env(),
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise SoloStoreError(f"Failed to resolve Git repository at {resolved_cwd}: {exc}") from exc

    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        raise SoloStoreError(f"Not a Git working tree ({resolved_cwd}): {detail}")

    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if len(lines) < 2:
        raise SoloStoreError(f"Unexpected git rev-parse output for {resolved_cwd}: {proc.stdout!r}")

    canonical_repo_root = Path(lines[0]).resolve()
    common_raw = Path(lines[1])
    if not common_raw.is_absolute():
        common_raw = resolved_cwd / common_raw
    return canonical_repo_root, common_raw.resolve()


def _expand_user_path(raw: str, *, env: Mapping[str, str]) -> Path:
    home_override = (env.get("HOME") or "").strip()
    if raw == "~" and home_override:
        return Path(home_override)
    if raw.startswith("~/") and home_override:
        return Path(home_override) / raw[2:]
    return Path(raw).expanduser()


def _assert_outside_repo(
    candidate: Path,
    *,
    canonical_repo_root: Path,
    canonical_git_common_dir: Path,
    label: str,
) -> None:
    forbidden_roots: list[tuple[str, Path]] = [
        ("repo_root", canonical_repo_root),
        ("git_common_dir", canonical_git_common_dir),
    ]
    if canonical_git_common_dir.name == ".git":
        main_root = canonical_git_common_dir.parent.resolve()
        if main_root != canonical_repo_root:
            forbidden_roots.append(("main_repo_root", main_root))

    resolved = candidate.resolve()
    for root_label, root_path in forbidden_roots:
        if resolved.is_relative_to(root_path):
            raise SoloStoreError(
                f"{label} ({resolved}) must be strictly outside {root_label} ({root_path})."
            )


def resolve_solo_state_dir(
    repo_path: Path | str,
    *,
    env: Mapping[str, str] | None = None,
    git_bin: str = "git",
) -> ResolvedSoloPaths:
    """Resolve the out-of-repo Solo state directory keyed by `sha256(git_common_dir)[:16]`."""
    effective_env: Mapping[str, str] = os.environ if env is None else env
    canonical_repo_root, canonical_git_common_dir = resolve_git_repo_identity(
        repo_path, git_bin=git_bin
    )
    repo_key = compute_repo_lock_key(canonical_git_common_dir)

    override_raw = (effective_env.get(ENV_SOLO_STATE_DIR) or "").strip()
    if override_raw:
        base_dir = _expand_user_path(override_raw, env=effective_env).resolve()
        _assert_outside_repo(
            base_dir,
            canonical_repo_root=canonical_repo_root,
            canonical_git_common_dir=canonical_git_common_dir,
            label=ENV_SOLO_STATE_DIR,
        )
    else:
        xdg_raw = (effective_env.get("XDG_STATE_HOME") or "").strip()
        if xdg_raw:
            base_dir = _expand_user_path(xdg_raw, env=effective_env).resolve() / "forgecruise"
        else:
            home_raw = (effective_env.get("HOME") or "").strip()
            home_dir = Path(home_raw).resolve() if home_raw else Path.home().resolve()
            base_dir = home_dir / ".local" / "state" / "forgecruise"

    state_dir = (base_dir / "repos" / repo_key).resolve()
    _assert_outside_repo(
        state_dir,
        canonical_repo_root=canonical_repo_root,
        canonical_git_common_dir=canonical_git_common_dir,
        label="Solo state directory",
    )
    return ResolvedSoloPaths(
        repo_root=canonical_repo_root,
        git_common_dir=canonical_git_common_dir,
        repo_key=repo_key,
        state_dir=state_dir,
    )


def _lstat_or_none(path: Path) -> os.stat_result | None:
    try:
        return os.lstat(path)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise SoloStoreError(f"Failed to inspect path {path}: {exc}") from exc


def _validate_non_symlink_lock_file(
    lock_path: Path,
    *,
    expected_dir: Path,
    expected_name: str,
    label: str,
) -> Path:
    lock_stat = _lstat_or_none(lock_path)
    if lock_stat is not None:
        if stat.S_ISLNK(lock_stat.st_mode):
            raise SoloStoreError(f"Refusing to use symlinked {label}: {lock_path}")
        if not stat.S_ISREG(lock_stat.st_mode):
            raise SoloStoreError(f"Refusing to use non-regular {label}: {lock_path}")
    resolved_lock = lock_path.resolve()
    if resolved_lock != expected_dir / expected_name or not resolved_lock.is_relative_to(
        expected_dir
    ):
        raise SoloStoreError(
            f"{label.capitalize()} {lock_path} resolved outside {expected_dir}: {resolved_lock}"
        )
    return resolved_lock


def _ensure_solo_dir(path: Path) -> None:
    try:
        ensure_private_dir(path, mode=SOLO_DIR_MODE)
    except ValueError as exc:
        raise SoloStoreError(str(exc)) from exc


def _atomic_write_text(path: Path, content: str) -> None:
    try:
        atomic_write_bytes_nofollow(
            path,
            content.encode("utf-8"),
            file_mode=SOLO_FILE_MODE,
            dir_mode=SOLO_DIR_MODE,
            sync_dir=True,
        )
    except ValueError as exc:
        raise SoloStoreError(str(exc)) from exc


def _read_private_text(path: Path) -> str | None:
    raw, _exists, err = read_bytes_nofollow(path)
    if err is not None:
        raise SoloStoreError(f"Refusing to read unsafe state file {path}: {err}")
    if raw is None:
        return None
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SoloStoreError(f"Invalid UTF-8 in solo state file {path}: {exc}") from exc


class SoloStore:
    """Out-of-repo versioned persistence, OS-flock locking, and Git-truth crash reconciler."""

    def __init__(
        self,
        repo_path: Path | str,
        *,
        env: Mapping[str, str] | None = None,
        git_bin: str = "git",
    ) -> None:
        resolved = resolve_solo_state_dir(repo_path, env=env, git_bin=git_bin)
        self.repo_root: Path = resolved.repo_root
        self.repo_common_dir: Path = resolved.git_common_dir
        self.repo_key: str = resolved.repo_key
        self.state_dir: Path = resolved.state_dir

    @property
    def git_common_dir(self) -> Path:
        """Canonical Git common directory defining this store's lock domain."""
        return self.repo_common_dir

    @property
    def tasks_dir(self) -> Path:
        return self.state_dir / "tasks"

    @property
    def locks_dir(self) -> Path:
        return self.state_dir / "locks"

    @property
    def worktrees_dir(self) -> Path:
        return self.state_dir / "worktrees"

    @property
    def caches_dir(self) -> Path:
        return self.state_dir / "caches"

    @property
    def trust_path(self) -> Path:
        return self.state_dir / "trust.json"

    @property
    def repo_lock_path(self) -> Path:
        return self.state_dir / "repo.lock"

    def ensure_layout(self) -> None:
        """Create the private (`0o700`) out-of-repo directory layout on disk."""
        if self.state_dir.is_symlink():
            raise SoloStoreError(f"Refusing to use symlinked state directory: {self.state_dir}")
        self.state_dir.parent.mkdir(parents=True, exist_ok=True)
        for directory in (
            self.state_dir,
            self.tasks_dir,
            self.locks_dir,
            self.worktrees_dir,
            self.caches_dir,
        ):
            _ensure_solo_dir(directory)

    def task_path(self, task_id: str) -> Path:
        return self.tasks_dir / f"{normalize_solo_task_id(task_id)}.json"

    def task_lock_path(self, task_id: str) -> Path:
        return self.locks_dir / f"{normalize_solo_task_id(task_id)}.lock"

    def task_cache_dir(self, task_id: str, *, create: bool = False) -> Path:
        """Return the deterministic per-task cache directory (`caches/<task_id>`)."""
        cache_dir = self.caches_dir / normalize_solo_task_id(task_id)
        if create:
            self.ensure_layout()
            _ensure_solo_dir(cache_dir)
        return cache_dir

    def task_worktree_dir(self, task_id: str) -> Path:
        """Return the deterministic per-task worktree path (`worktrees/<task_id>`)."""
        return self.worktrees_dir / normalize_solo_task_id(task_id)

    def _discover_l1_orchestrator_locks(self) -> list[Path]:
        """Discover existing single-repo L1 `orchestrator.lock` paths without creating repo dirs."""
        candidate_roots: list[Path] = [self.repo_root]
        if self.repo_common_dir.name == ".git":
            main_root = self.repo_common_dir.parent.resolve()
            if main_root != self.repo_root:
                candidate_roots.append(main_root)

        discovered: dict[str, Path] = {}
        for root in candidate_roots:
            resolved_root = root.resolve()
            l1_dir = resolved_root / ".forgecruise"
            l1_dir_stat = _lstat_or_none(l1_dir)
            if l1_dir_stat is None:
                continue
            if stat.S_ISLNK(l1_dir_stat.st_mode):
                raise SoloStoreError(f"Refusing to use symlinked L1 directory: {l1_dir}")
            if not stat.S_ISDIR(l1_dir_stat.st_mode):
                continue

            l1_state_dir = l1_dir / "state"
            l1_state_stat = _lstat_or_none(l1_state_dir)
            if l1_state_stat is None:
                continue
            if stat.S_ISLNK(l1_state_stat.st_mode):
                raise SoloStoreError(
                    f"Refusing to use symlinked L1 state directory: {l1_state_dir}"
                )
            if not stat.S_ISDIR(l1_state_stat.st_mode):
                continue

            resolved_state_dir = l1_state_dir.resolve()
            expected_state_dir = resolved_root / ".forgecruise" / "state"
            if resolved_state_dir != expected_state_dir:
                raise SoloStoreError(
                    f"L1 state directory {l1_state_dir} resolved outside expected directory "
                    f"{expected_state_dir}: {resolved_state_dir}"
                )

            resolved_lock = _validate_non_symlink_lock_file(
                l1_state_dir / "orchestrator.lock",
                expected_dir=resolved_state_dir,
                expected_name="orchestrator.lock",
                label="L1 orchestrator lock",
            )
            discovered[str(resolved_lock)] = resolved_lock
        return [discovered[key] for key in sorted(discovered)]

    def _validated_repo_lock_path(self) -> Path:
        if self.state_dir.is_symlink():
            raise SoloStoreError(f"Refusing to use symlinked state directory: {self.state_dir}")
        return _validate_non_symlink_lock_file(
            self.repo_lock_path,
            expected_dir=self.state_dir.resolve(),
            expected_name="repo.lock",
            label="repo lock",
        )

    def _validated_task_lock_path(self, task_id: str) -> Path:
        normalized = normalize_solo_task_id(task_id)
        if self.state_dir.is_symlink():
            raise SoloStoreError(f"Refusing to use symlinked state directory: {self.state_dir}")
        if self.locks_dir.is_symlink():
            raise SoloStoreError(f"Refusing to use symlinked locks directory: {self.locks_dir}")
        return _validate_non_symlink_lock_file(
            self.task_lock_path(normalized),
            expected_dir=self.state_dir.resolve() / "locks",
            expected_name=f"{normalized}.lock",
            label="task lock",
        )

    def repo_lock_paths(self) -> list[Path]:
        """Return the deterministic sorted lock paths coordinated by `repo_lock()`."""
        all_paths = [self._validated_repo_lock_path(), *self._discover_l1_orchestrator_locks()]
        unique = {str(path): path for path in all_paths}
        return [unique[key] for key in sorted(unique)]

    def repo_lock(
        self,
        *,
        mode: str = "solo",
        skip_if_locked: bool = False,
    ) -> ProcessFileLockSet:
        """Return a deadlock-free `ProcessFileLockSet` coordinating repo and L1 locks."""
        self.ensure_layout()
        return ProcessFileLockSet(
            workspace_lock_path=None,
            project_lock_paths=[(str(path), path) for path in self.repo_lock_paths()],
            mode=mode,
            skip_if_locked=skip_if_locked,
        )

    def task_lock(
        self,
        task_id: str,
        *,
        mode: str = "solo_task",
        skip_if_locked: bool = False,
    ) -> ProcessFileLock:
        """Return a per-task active liveness `ProcessFileLock` (`locks/<task_id>.lock`)."""
        normalized = normalize_solo_task_id(task_id)
        self.ensure_layout()
        return ProcessFileLock(
            self._validated_task_lock_path(normalized),
            mode=mode,
            skip_if_locked=skip_if_locked,
            scope=f"solo-task:{normalized}",
        )

    def is_task_lock_held(self, task_id: str) -> bool:
        """Non-blocking OS-flock liveness probe for `<repo-state>/locks/<task_id>.lock`."""
        normalized = normalize_solo_task_id(task_id)
        lock_path = self._validated_task_lock_path(normalized)
        if not lock_path.exists():
            return False
        probe = ProcessFileLock(
            lock_path,
            mode="solo_probe",
            skip_if_locked=True,
            scope=f"solo-task:{normalized}",
        )
        try:
            probe.acquire()
            return probe.skipped
        finally:
            probe.release()

    def next_task_id(self) -> str:
        """Allocate the next monotonic `SOLO-NNN` task identifier."""
        highest = 0
        scan_specs: tuple[tuple[Path, str | None], ...] = (
            (self.tasks_dir, ".json"),
            (self.locks_dir, ".lock"),
            (self.worktrees_dir, None),
            (self.caches_dir, None),
        )
        for directory, expected_suffix in scan_specs:
            if not directory.is_dir():
                continue
            for entry in directory.iterdir():
                if entry.name.startswith("."):
                    continue
                if expected_suffix is not None:
                    if entry.suffix != expected_suffix:
                        continue
                    stem = entry.stem
                else:
                    stem = entry.name
                match = SOLO_TASK_ID_PATTERN.match(stem)
                if match is not None:
                    highest = max(highest, int(match.group(1)))
        return f"SOLO-{highest + 1:03d}"

    def save_task(
        self,
        task: SoloTaskRecord,
        *,
        touch_updated_at: bool = True,
    ) -> SoloTaskRecord:
        """Atomically persist a validated `SoloTaskRecord` with `0o600` permissions."""
        self.ensure_layout()
        record = task.model_copy(update={"updated_at": utc_now_iso()}) if touch_updated_at else task
        _atomic_write_text(self.task_path(record.task_id), record.model_dump_json(indent=2) + "\n")
        return record

    def get_task(self, task_id: str) -> SoloTaskRecord | None:
        """Load and strictly validate a single `SoloTaskRecord` by ID, or None if missing."""
        normalized = normalize_solo_task_id(task_id)
        path = self.task_path(normalized)
        raw = _read_private_text(path)
        if raw is None:
            return None
        try:
            record = SoloTaskRecord.model_validate_json(raw)
        except ValidationError as exc:
            raise SoloStoreError(f"Invalid solo task record at {path}: {exc}") from exc
        if record.task_id != normalized:
            raise SoloStoreError(
                f"Task ID mismatch in {path}: expected {normalized}, found {record.task_id}"
            )
        return record

    def list_tasks(self, *, include_terminal: bool = True) -> list[SoloTaskRecord]:
        """List persisted `SoloTaskRecord`s in deterministic numeric `SOLO-NNN` order."""
        if not self.tasks_dir.is_dir():
            return []
        task_ids = [
            entry.stem
            for entry in self.tasks_dir.iterdir()
            if not entry.name.startswith(".")
            and entry.suffix == ".json"
            and SOLO_TASK_ID_PATTERN.match(entry.stem)
        ]
        records: list[SoloTaskRecord] = []
        for task_id in sorted(task_ids, key=_task_id_sort_key):
            record = self.get_task(task_id)
            if record is not None and (include_terminal or not record.status.is_terminal):
                records.append(record)
        return records

    def load_trust(self) -> SoloTrustRecord | None:
        """Load and strictly validate `<repo-state>/trust.json`, or None if absent."""
        raw = _read_private_text(self.trust_path)
        if raw is None:
            return None
        try:
            return SoloTrustRecord.model_validate_json(raw)
        except ValidationError as exc:
            raise SoloStoreError(f"Invalid solo trust record at {self.trust_path}: {exc}") from exc

    def save_trust(self, record: SoloTrustRecord) -> SoloTrustRecord:
        """Atomically persist a validated `SoloTrustRecord` for this repository."""
        resolved_record_dir = Path(record.repo_common_dir).resolve()
        if resolved_record_dir != self.repo_common_dir:
            raise SoloStoreError(
                f"Trust record repo_common_dir ({resolved_record_dir}) does not match "
                f"store repo_common_dir ({self.repo_common_dir})."
            )
        self.ensure_layout()
        normalized = record.model_copy(update={"repo_common_dir": str(self.repo_common_dir)})
        _atomic_write_text(self.trust_path, normalized.model_dump_json(indent=2) + "\n")
        return normalized

    def matches_trust(
        self,
        candidate: SoloTrustRecord | None = None,
        *,
        verify_cmd_source: str | None = None,
        verify_cmd: str | None = None,
        verify_config_fingerprint: str | None = None,
        coding_runner: str | None = None,
        review_runner: str | None = None,
        repo_common_dir: str | None = None,
    ) -> bool:
        """Return True iff the persisted trust record matches the proposed execution settings."""
        stored = self.load_trust()
        if stored is None:
            return False
        try:
            if Path(stored.repo_common_dir).resolve() != self.repo_common_dir:
                return False
        except OSError:
            return False

        if candidate is not None:
            expected_common = Path(candidate.repo_common_dir).resolve()
            if expected_common != self.repo_common_dir:
                return False
            return stored.matches(
                repo_common_dir=expected_common,
                verify_cmd_source=candidate.verify_cmd_source,
                verify_cmd=candidate.verify_cmd,
                verify_config_fingerprint=candidate.verify_config_fingerprint,
                coding_runner=candidate.coding_runner,
                review_runner=candidate.review_runner,
            )

        if verify_cmd_source is None or verify_config_fingerprint is None or coding_runner is None:
            raise SoloStoreError(
                "matches_trust requires either a SoloTrustRecord candidate or "
                "verify_cmd_source, verify_config_fingerprint, and coding_runner."
            )
        expected_common = (
            Path(repo_common_dir).resolve() if repo_common_dir is not None else self.repo_common_dir
        )
        if expected_common != self.repo_common_dir:
            return False
        return stored.matches(
            repo_common_dir=expected_common,
            verify_cmd_source=verify_cmd_source,
            verify_cmd=verify_cmd,
            verify_config_fingerprint=verify_config_fingerprint,
            coding_runner=coding_runner,
            review_runner=review_runner,
        )

    @staticmethod
    def _needs_reconciliation(record: SoloTaskRecord) -> bool:
        return record.status in {SoloTaskStatus.RUNNING, SoloTaskStatus.MERGING} or (
            record.status == SoloTaskStatus.MERGED and record.cleanup_pending
        )

    def reconcile_tasks(self, sandbox: LocalAncestorChecker) -> list[SoloTaskRecord]:
        """Reconcile interrupted `RUNNING` and `MERGING`/`cleanup_pending` tasks."""
        reconciled: list[SoloTaskRecord] = []

        for record in self.list_tasks(include_terminal=True):
            if not self._needs_reconciliation(record):
                continue

            with self.task_lock(
                record.task_id,
                mode="solo_reconcile",
                skip_if_locked=True,
            ) as lock:
                if lock.skipped:
                    continue

                fresh = self.get_task(record.task_id)
                if fresh is None or not self._needs_reconciliation(fresh):
                    continue

                if fresh.status == SoloTaskStatus.RUNNING:
                    reconciled.append(
                        self.save_task(
                            fresh.model_copy(
                                update={
                                    "status": SoloTaskStatus.NEEDS_ATTENTION,
                                    "failure_reason": "Interrupted before completion",
                                }
                            )
                        )
                    )
                    continue

                head_sha = (fresh.head_sha or "").strip() or None
                merged_sha = (fresh.merged_sha or "").strip() or None
                if head_sha is not None and sandbox.is_local_ancestor(head_sha, fresh.base_branch):
                    target_merged_sha = (
                        merged_sha
                        if fresh.status == SoloTaskStatus.MERGED and merged_sha is not None
                        else head_sha
                    )
                    if (
                        fresh.status != SoloTaskStatus.MERGED
                        or fresh.merged_sha != target_merged_sha
                        or not fresh.cleanup_pending
                        or fresh.failure_reason is not None
                    ):
                        reconciled.append(
                            self.save_task(
                                fresh.model_copy(
                                    update={
                                        "status": SoloTaskStatus.MERGED,
                                        "merged_sha": target_merged_sha,
                                        "cleanup_pending": True,
                                        "failure_reason": None,
                                    }
                                )
                            )
                        )
                    continue

                if (
                    fresh.status == SoloTaskStatus.MERGED
                    and merged_sha is not None
                    and merged_sha != head_sha
                    and sandbox.is_local_ancestor(merged_sha, fresh.base_branch)
                ):
                    if fresh.failure_reason is not None:
                        reconciled.append(
                            self.save_task(fresh.model_copy(update={"failure_reason": None}))
                        )
                    continue

                if fresh.status == SoloTaskStatus.MERGING:
                    diagnostic = (
                        f"Interrupted during merge before {fresh.base_branch} advanced "
                        f"to {head_sha}; worktree preserved for inspection or retry."
                        if head_sha is not None
                        else f"Interrupted during merge without a pinned head_sha for "
                        f"{fresh.base_branch}; worktree preserved for inspection."
                    )
                else:
                    diagnostic = (
                        f"Cleanup halted: commit is not an ancestor of {fresh.base_branch}; "
                        "worktree preserved for inspection."
                    )

                reconciled.append(
                    self.save_task(
                        fresh.model_copy(
                            update={
                                "status": SoloTaskStatus.NEEDS_ATTENTION,
                                "merged_sha": None,
                                "cleanup_pending": False,
                                "failure_reason": diagnostic,
                            }
                        )
                    )
                )

        return reconciled


__all__ = [
    "ENV_SOLO_STATE_DIR",
    "LocalAncestorChecker",
    "OrchestratorLockError",
    "ResolvedSoloPaths",
    "SOLO_DIR_MODE",
    "SOLO_FILE_MODE",
    "SOLO_SCHEMA_VERSION",
    "SOLO_TASK_ID_PATTERN",
    "SoloGateStatus",
    "SoloStore",
    "SoloStoreError",
    "SoloTaskRecord",
    "SoloTaskStatus",
    "SoloTrustRecord",
    "TERMINAL_SOLO_TASK_STATUSES",
    "compute_goal_sha256",
    "compute_repo_lock_key",
    "normalize_solo_task_id",
    "resolve_git_repo_identity",
    "resolve_solo_state_dir",
]
