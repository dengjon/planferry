"""Unified event-driven `ConcurrentScheduler`, hardened `ProcessFileLock`, and intent runner."""

from __future__ import annotations

import contextlib
import errno
import fcntl
import inspect
import json
import os
import secrets
import selectors
import shutil
import stat
import subprocess
import threading
import time
import weakref
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from forgecruise import __version__
from forgecruise._safe_files import (
    MAX_NOFOLLOW_JSON_BYTES as MAX_NOFOLLOW_JSON_BYTES,
)
from forgecruise._safe_files import (
    atomic_write_json_checked as atomic_write_json_checked,
)
from forgecruise._safe_files import (
    read_json_nofollow,
    validate_state_file_target,
)
from forgecruise.config import WorkerRole
from forgecruise.engine._controls import restore_interrupted_boundary_claim
from forgecruise.engine._helpers import _normalize_worker_role
from forgecruise.engine.planner import RESUME_AFTER_BOUNDARY_APPROVAL
from forgecruise.handoff import ClaimConflictError
from forgecruise.models import (
    ControlIntent,
    ControlIntentKind,
    ControlIntentStatus,
    HandoffStage,
    Lesson,
    NeedsHumanGate,
    RunPhase,
    RunRecord,
    RunStage,
    SpecContract,
    SpecStatus,
    utc_now_iso,
)
from forgecruise.projections import parse_iso_utc
from forgecruise.store import DEFAULT_RUN_LEASE_TTL_SEC, RuntimeStore

if TYPE_CHECKING:
    from forgecruise.engine.workflow import WorkflowEngine


class OrchestratorLockError(RuntimeError):
    """Raised when another ForgeCruise orchestrator already holds the lock."""


_FORK_REGISTRY_LOCK = threading.Lock()
_LIVE_FILE_LOCKS: weakref.WeakSet[ProcessFileLock] = weakref.WeakSet()


def _before_fork() -> None:
    _FORK_REGISTRY_LOCK.acquire()


def _after_fork_parent() -> None:
    _FORK_REGISTRY_LOCK.release()


def _after_fork_child() -> None:
    """In forked child processes, ONLY close inherited lock fds without unlocking parent's flock."""
    try:
        for lock in list(_LIVE_FILE_LOCKS):
            fd = lock._fd
            lock._fd = None
            lock._thread_lock = threading.Lock()
            if fd is not None:
                with contextlib.suppress(OSError):
                    os.close(fd)
    finally:
        _FORK_REGISTRY_LOCK.release()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(
        before=_before_fork,
        after_in_parent=_after_fork_parent,
        after_in_child=_after_fork_child,
    )


def _is_flock_contention(exc: OSError) -> bool:
    """Return True ONLY for non-blocking lock contention (`EAGAIN`/`EWOULDBLOCK`)."""
    return isinstance(exc, BlockingIOError) or exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK)


DAEMON_CONTROL_SPEC_ID = "__DAEMON__"
DAEMON_LOCK_MODES: frozenset[str] = frozenset({"daemon", "workspace_daemon"})


def resolve_engine_commit() -> str | None:
    """Resolve installed `forgecruise` package Git HEAD commit once (`None` for wheel installs)."""
    pkg_root = Path(__file__).resolve().parent.parent
    if not (pkg_root / ".git").exists():
        return None
    git_bin = shutil.which("git")
    if not git_bin:
        return None
    try:
        proc = subprocess.run(
            [
                git_bin,
                "-c",
                "core.hooksPath=/dev/null",
                "-c",
                "core.fsmonitor=false",
                "-C",
                str(pkg_root),
                "rev-parse",
                "HEAD",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    sha = proc.stdout.strip()
    return sha or None


_validate_state_file_target = validate_state_file_target
_read_json_nofollow = read_json_nofollow


def daemon_artifact_paths(state_dir: Path, *, workspace_scope: bool) -> tuple[Path, Path, Path]:
    """Return `(lock_path, state_path, receipt_path)` for the selected launch scope."""
    lock_name = "scheduler.lock" if workspace_scope else "orchestrator.lock"
    return state_dir / lock_name, state_dir / "daemon_state.json", state_dir / "daemon_receipt.json"


class _ApprovePrPrecheckError(RuntimeError):
    """Raised on the worker thread when a live PR check rejects an APPROVE_PR intent."""


def inspect_daemon_status(
    lock_path: Path,
    state_path: Path,
    receipt_path: Path | None = None,
) -> dict[str, Any]:
    """Non-destructive read-only liveness probe using an independent no-create/no-follow FD."""
    resolved_receipt_path = (
        receipt_path if receipt_path is not None else state_path.parent / "daemon_receipt.json"
    )
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)

    lock_held = False
    lock_error: str | None = None
    raw_lock_text: str | None = None
    try:
        fd = os.open(lock_path, flags)
    except FileNotFoundError:
        pass
    except OSError as exc:
        lock_error = (
            f"Refusing to follow symlink lock file: {lock_path}"
            if exc.errno == errno.ELOOP
            else f"Failed to inspect lock file {lock_path}: {exc}"
        )
    else:
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                lock_error = f"Lock path is not a regular file: {lock_path}"
            else:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError as exc:
                    if not _is_flock_contention(exc):
                        lock_error = f"Failed probing lock {lock_path}: {exc}"
                    else:
                        lock_held = True
                        for attempt in range(3):
                            try:
                                os.lseek(fd, 0, os.SEEK_SET)
                                raw_lock_text = (
                                    os.read(fd, 8192).decode("utf-8", errors="replace").strip()
                                )
                            except OSError:
                                raw_lock_text = ""
                            if raw_lock_text or attempt == 2:
                                break
                            time.sleep(0.01)
                else:
                    with contextlib.suppress(OSError):
                        fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

    alive = False
    holder_mode: str | None = None
    lock_holder: dict[str, Any] | None = None
    if lock_error is not None:
        holder_mode = "ambiguous"
    elif lock_held:
        parsed_lock: dict[str, Any] | None = None
        if raw_lock_text:
            with contextlib.suppress(json.JSONDecodeError):
                loaded = json.loads(raw_lock_text)
                if isinstance(loaded, dict):
                    parsed_lock = loaded
        if parsed_lock is None:
            holder_mode = "ambiguous"
        else:
            lock_holder = dict(parsed_lock)
            raw_mode = parsed_lock.get("mode")
            holder_mode = (
                raw_mode.strip().lower()
                if isinstance(raw_mode, str) and raw_mode.strip()
                else "ambiguous"
            )
            raw_pid, raw_nonce = parsed_lock.get("pid"), parsed_lock.get("daemon_nonce")
            pid_ok = isinstance(raw_pid, int) and not isinstance(raw_pid, bool) and raw_pid > 0
            nonce_ok = isinstance(raw_nonce, str) and bool(raw_nonce.strip())
            if holder_mode in DAEMON_LOCK_MODES:
                alive = pid_ok and nonce_ok
                if not alive:
                    holder_mode = "ambiguous"

    state_data, state_exists, _state_err = _read_json_nofollow(state_path)
    valid_heartbeat: dict[str, Any] | None = None
    stale_state_file = not alive and state_exists
    daemon_state: Literal["running", "draining", "stopped"] = "running" if alive else "stopped"
    if alive and lock_holder is not None and state_exists:
        if (
            state_data is not None
            and state_data.get("pid") == lock_holder.get("pid")
            and state_data.get("daemon_nonce") == lock_holder.get("daemon_nonce")
            and str(state_data.get("mode") or "").strip().lower() == holder_mode
        ):
            valid_heartbeat = state_data
            if str(state_data.get("state") or "").strip().lower() == "draining":
                daemon_state = "draining"
        else:
            stale_state_file = True

    last_receipt, _receipt_exists, _receipt_err = _read_json_nofollow(resolved_receipt_path)
    hb = valid_heartbeat or {}
    lh = lock_holder if (alive and lock_holder) else {}
    return {
        "alive": alive,
        "lock_held": lock_held,
        "state": daemon_state,
        "holder_mode": holder_mode,
        "stale_state_file": stale_state_file,
        "lock_path": str(lock_path),
        "state_path": str(state_path),
        "receipt_path": str(resolved_receipt_path),
        "lock_holder": lock_holder,
        "pid": lh.get("pid"),
        "daemon_nonce": lh.get("daemon_nonce"),
        "mode": holder_mode if alive else None,
        "engine_version": hb.get("engine_version"),
        "engine_commit": hb.get("engine_commit"),
        "started_at": hb.get("started_at") or lh.get("started_at"),
        "updated_at": hb.get("updated_at"),
        "in_flight_count": int(hb.get("in_flight_count", 0)) if valid_heartbeat else 0,
        "in_flight_specs": list(hb.get("in_flight_specs", [])) if valid_heartbeat else [],
        "projects": list(hb.get("projects", [])) if valid_heartbeat else [],
        "heartbeat": valid_heartbeat,
        "last_receipt": last_receipt,
        "error": lock_error,
    }


class ProcessFileLock:
    """Thread-safe, fork-safe single-writer OS file lock backed by `fcntl.flock(LOCK_EX|LOCK_NB)`.

    - Preserves the lock file inode (never `os.replace`s or unlinks the lock file itself).
    - Treats ONLY `EAGAIN`/`EWOULDBLOCK` as lock contention (propagating `ENOLCK`/`EACCES`/etc.).
    - Closes inherited fds in forked children without unlocking the parent's flock.
    """

    def __init__(
        self,
        lock_path: Path,
        mode: str = "daemon",
        *,
        skip_if_locked: bool = False,
        scope: str | None = None,
        daemon_nonce: str | None = None,
    ) -> None:
        self.lock_path = lock_path
        self.mode = mode
        self.skip_if_locked = skip_if_locked
        self.scope = scope or str(lock_path)
        if daemon_nonce is not None:
            self.daemon_nonce: str | None = daemon_nonce
        elif mode in DAEMON_LOCK_MODES:
            self.daemon_nonce = secrets.token_hex(16)
        else:
            self.daemon_nonce = None
        self._fd: int | None = None
        self._thread_lock = threading.Lock()
        self.skipped = False
        self.holder_details = ""
        with _FORK_REGISTRY_LOCK:
            _LIVE_FILE_LOCKS.add(self)

    @property
    def locked(self) -> bool:
        """Return True while this lock instance currently holds the OS flock."""
        with self._thread_lock:
            return self._fd is not None

    @staticmethod
    def _read_holder_details(fd: int) -> str:
        try:
            os.lseek(fd, 0, os.SEEK_SET)
            raw = os.read(fd, 4096).decode("utf-8", errors="replace").strip()
        except OSError:
            return ""
        if not raw:
            return ""
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return raw
        if not isinstance(parsed, dict):
            return raw
        parts: list[str] = []
        if parsed.get("pid") is not None:
            parts.append(f"pid={parsed['pid']}")
        if parsed.get("mode"):
            parts.append(f"mode={parsed['mode']}")
        if parsed.get("started_at"):
            parts.append(f"started_at={parsed['started_at']}")
        return ", ".join(parts) if parts else raw

    def acquire(self) -> ProcessFileLock:
        """Acquire an exclusive non-blocking lock, writing JSON holder metadata."""
        with self._thread_lock:
            if self._fd is not None:
                self.skipped = False
                return self

            self.skipped = False
            self.holder_details = ""
            self.lock_path.parent.mkdir(parents=True, exist_ok=True)
            flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_CLOEXEC", 0)
            fd = os.open(self.lock_path, flags, 0o644)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                if _is_flock_contention(exc):
                    holder = self._read_holder_details(fd)
                    os.close(fd)
                    self.holder_details = holder
                    if self.skip_if_locked:
                        self.skipped = True
                        return self
                    detail_suffix = f" ({holder})" if holder else ""
                    raise OrchestratorLockError(
                        f"Another ForgeCruise orchestrator is already running for {self.scope} "
                        f"(lock: {self.lock_path}{detail_suffix})."
                    ) from exc
                os.close(fd)
                raise

            metadata: dict[str, Any] = {
                "pid": os.getpid(),
                "mode": self.mode,
                "scope": self.scope,
                "started_at": utc_now_iso(),
            }
            if self.daemon_nonce:
                metadata["daemon_nonce"] = self.daemon_nonce
            payload = (json.dumps(metadata, sort_keys=True) + "\n").encode("utf-8")
            try:
                os.ftruncate(fd, 0)
                os.lseek(fd, 0, os.SEEK_SET)
                os.write(fd, payload)
                with contextlib.suppress(OSError):
                    os.fsync(fd)
            except Exception:
                with contextlib.suppress(OSError):
                    fcntl.flock(fd, fcntl.LOCK_UN)
                os.close(fd)
                raise

            self._fd = fd
            return self

    def release(self) -> None:
        """Release the OS lock and close its descriptor without unlinking the file inode."""
        with self._thread_lock:
            fd = self._fd
            if fd is None:
                return
            self._fd = None
        try:
            with contextlib.suppress(OSError):
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

    def __enter__(self) -> ProcessFileLock:
        return self.acquire()

    def __exit__(self, *_exc: object) -> None:
        self.release()


class ProcessFileLockSet:
    """Deadlock-free deterministic lock group for `--all-projects` orchestration.

    Acquires the workspace scheduler lock first, followed by per-project `orchestrator.lock`s
    in deterministic sorted order. Releases every acquired lock immediately on skip or failure.
    """

    def __init__(
        self,
        *,
        workspace_lock_path: Path | None = None,
        project_lock_paths: Sequence[tuple[str, Path]] = (),
        mode: str = "workspace_daemon",
        skip_if_locked: bool = False,
        daemon_nonce: str | None = None,
    ) -> None:
        self.mode = mode
        self.skip_if_locked = skip_if_locked
        if daemon_nonce is not None:
            self.daemon_nonce: str | None = daemon_nonce
        elif mode in DAEMON_LOCK_MODES:
            self.daemon_nonce = secrets.token_hex(16)
        else:
            self.daemon_nonce = None
        ordered: list[ProcessFileLock] = []
        if workspace_lock_path is not None:
            ordered.append(
                ProcessFileLock(
                    workspace_lock_path,
                    mode=mode,
                    skip_if_locked=skip_if_locked,
                    scope="workspace",
                    daemon_nonce=self.daemon_nonce,
                )
            )
        for proj_id, path in sorted(project_lock_paths, key=lambda item: item[0]):
            ordered.append(
                ProcessFileLock(
                    path,
                    mode=mode,
                    skip_if_locked=skip_if_locked,
                    scope=f"project:{proj_id}",
                    daemon_nonce=self.daemon_nonce,
                )
            )
        self._locks = ordered
        self._acquired: list[ProcessFileLock] = []
        self.skipped = False
        self.blocked_scope: str | None = None
        self.holder_details: str = ""

    @property
    def locked(self) -> bool:
        return bool(self._acquired) and len(self._acquired) == len(self._locks)

    def acquire(self) -> ProcessFileLockSet:
        self.skipped = False
        self.blocked_scope = None
        self.holder_details = ""
        acquired: list[ProcessFileLock] = []
        try:
            for lock in self._locks:
                lock.acquire()
                if lock.skipped:
                    self.skipped = True
                    self.blocked_scope = lock.scope
                    self.holder_details = lock.holder_details
                    for prev in reversed(acquired):
                        prev.release()
                    self._acquired = []
                    return self
                acquired.append(lock)
        except BaseException:
            for prev in reversed(acquired):
                prev.release()
            self._acquired = []
            raise
        self._acquired = acquired
        return self

    def release(self) -> None:
        acquired = list(self._acquired)
        self._acquired = []
        for lock in reversed(acquired):
            lock.release()

    def __enter__(self) -> ProcessFileLockSet:
        return self.acquire()

    def __exit__(self, *_exc: object) -> None:
        self.release()


@dataclass
class ScheduledProject:
    """Per-project orchestration target scheduled inside the unified `ConcurrentScheduler`."""

    project_id: str
    engine: WorkflowEngine
    worker_role: WorkerRole | str | None = None
    owner_filter: str | None = None
    max_concurrent_runs: int | None = None
    spec_id: str | None = None

    @property
    def effective_cap(self) -> int:
        raw = (
            self.max_concurrent_runs
            if self.max_concurrent_runs is not None
            else self.engine.config.max_concurrent_runs
        )
        return max(1, int(raw))


@dataclass
class SchedulerSummary:
    """Execution summary returned by `ConcurrentScheduler.run_forever`."""

    cycles: int = 0
    executed_runs: int = 0
    interrupted_in_flight: int = 0
    intents_applied: int = 0
    intents_failed: int = 0
    project_errors: dict[str, str] = field(default_factory=dict)
    drained: bool = False
    daemon_nonce: str = ""


class _CooperativeStopEvent(threading.Event):
    """`threading.Event` view whose `is_set()` reflects a lock-free stop predicate."""

    def __init__(self, predicate: Callable[[], bool]) -> None:
        super().__init__()
        self._predicate = predicate

    def is_set(self) -> bool:
        return self._predicate() or super().is_set()


class _WorkerCancellationEvent(threading.Event):
    """Per-worker stop view distinguishing graceful stop from immediate hard cancel."""

    def __init__(
        self,
        *,
        graceful_predicate: Callable[[], bool],
        immediate_predicate: Callable[[], bool],
    ) -> None:
        super().__init__()
        self._graceful_predicate = graceful_predicate
        self.immediate = _CooperativeStopEvent(immediate_predicate)

    def is_set(self) -> bool:
        return self._graceful_predicate() or self.immediate.is_set() or super().is_set()


@dataclass
class _InFlightEntry:
    project: ScheduledProject
    spec: SpecContract
    run: RunRecord
    future: Future[RunRecord | None]
    abort_event: threading.Event
    kind: Literal["spec", "approve_pr"] = "spec"
    intent_id: int | None = None
    last_lease_renew_monotonic: float = field(default_factory=time.monotonic)


class _WakeupPipe:
    """Async-signal-safe and thread-safe wakeup notification backed by a non-blocking pipe."""

    def __init__(self) -> None:
        r_fd, w_fd = os.pipe()
        os.set_blocking(r_fd, False)
        os.set_blocking(w_fd, False)
        self._r_fd: int | None = r_fd
        self._w_fd: int | None = w_fd
        self._selector = selectors.DefaultSelector()
        self._selector.register(r_fd, selectors.EVENT_READ)
        self._close_lock = threading.Lock()

    def notify_from_signal(self) -> None:
        """Wake the scheduler loop without acquiring any lock (async-signal-safe)."""
        fd = self._w_fd
        if fd is None:
            return
        with contextlib.suppress(OSError):
            os.write(fd, b"\x01")

    def notify_from_thread(self) -> None:
        """Wake the scheduler loop safely from a background worker thread."""
        with self._close_lock:
            fd = self._w_fd
            if fd is None:
                return
            with contextlib.suppress(OSError):
                os.write(fd, b"\x01")

    def drain(self) -> None:
        """Consume all pending wakeup bytes on the scheduler thread."""
        fd = self._r_fd
        if fd is None:
            return
        while True:
            try:
                chunk = os.read(fd, 1024)
                if not chunk:
                    break
            except OSError:
                break

    def wait(self, timeout: float) -> bool:
        """Block up to `timeout` seconds until notified or timed out."""
        if self._r_fd is None:
            return False
        try:
            return bool(self._selector.select(timeout=max(0.0, timeout)))
        except OSError:
            return False

    def close(self) -> None:
        """Close the selector and pipe endpoints safely with respect to worker threads."""
        with self._close_lock:
            r_fd = self._r_fd
            w_fd = self._w_fd
            self._r_fd = None
            self._w_fd = None
            with contextlib.suppress(Exception):
                if r_fd is not None:
                    self._selector.unregister(r_fd)
            with contextlib.suppress(Exception):
                self._selector.close()
            if w_fd is not None:
                with contextlib.suppress(OSError):
                    os.close(w_fd)
            if r_fd is not None:
                with contextlib.suppress(OSError):
                    os.close(r_fd)


class ConcurrentScheduler:
    """Unified single- and multi-project scheduler with intent queue and lease renewal."""

    def __init__(
        self,
        engine: WorkflowEngine | None = None,
        *,
        projects: Sequence[ScheduledProject] | None = None,
        global_max_concurrent_runs: int | None = None,
        interval: float = 5.0,
        fetch_fn: Callable[[], None] | None = None,
        worker_role: WorkerRole | str | None = None,
        owner_filter: str | None = None,
        spec_id: str | None = None,
        start_index: int = 0,
        lease_ttl_sec: float = DEFAULT_RUN_LEASE_TTL_SEC,
        lease_renew_interval_sec: float | None = None,
        on_run_complete: Callable[[RunRecord], None] | None = None,
        on_error: Callable[[str], None] | None = None,
        on_project_error: Callable[[str, str], None] | None = None,
        on_draining: Callable[[int, float], None] | None = None,
        stop_event: threading.Event | None = None,
        force_stop_event: threading.Event | None = None,
        managed_stores: Sequence[RuntimeStore] = (),
        managed_lock: ProcessFileLock | ProcessFileLockSet | None = None,
        daemon_nonce: str | None = None,
        daemon_mode: str | None = None,
        state_path: Path | None = None,
        receipt_path: Path | None = None,
        state_dir: Path | None = None,
    ) -> None:
        if projects is not None:
            self._projects = list(projects)
            self._multi_project = True
        elif engine is not None:
            proj_id = (engine.project_id or engine.config.project_name).strip() or "default"
            self._projects = [
                ScheduledProject(
                    project_id=proj_id,
                    engine=engine,
                    worker_role=worker_role,
                    owner_filter=owner_filter,
                    max_concurrent_runs=engine.config.max_concurrent_runs,
                    spec_id=spec_id,
                )
            ]
            self._multi_project = False
        else:
            raise ValueError("ConcurrentScheduler requires either `engine` or `projects`")

        self.engine = self._projects[0].engine if self._projects else engine
        if global_max_concurrent_runs is not None:
            self.global_max_concurrent_runs = max(1, int(global_max_concurrent_runs))
        elif self._projects:
            self.global_max_concurrent_runs = max(1, self._projects[0].effective_cap)
        else:
            self.global_max_concurrent_runs = 1

        self.interval = max(0.05, float(interval))
        self._fetch_fn = fetch_fn
        self._worker_role = worker_role
        self._owner_filter = owner_filter
        self._start_index = max(0, int(start_index))
        self._lease_ttl_sec = max(1.0, float(lease_ttl_sec))
        self._lease_renew_interval_sec = (
            max(0.05, float(lease_renew_interval_sec))
            if lease_renew_interval_sec is not None
            else max(1.0, self._lease_ttl_sec / 3.0)
        )
        self._on_run_complete = on_run_complete
        self._on_error = on_error
        self._on_project_error = on_project_error
        self._on_draining = on_draining
        self._managed_stores = list(managed_stores)
        self._managed_lock = managed_lock

        lock_nonce = getattr(managed_lock, "daemon_nonce", None)
        self.daemon_nonce: str = (
            daemon_nonce
            if isinstance(daemon_nonce, str) and daemon_nonce.strip()
            else (
                lock_nonce
                if isinstance(lock_nonce, str) and lock_nonce.strip()
                else secrets.token_hex(16)
            )
        )
        lock_mode = getattr(managed_lock, "mode", None)
        self.daemon_mode: str = (
            daemon_mode.strip().lower()
            if isinstance(daemon_mode, str) and daemon_mode.strip()
            else (
                lock_mode.strip().lower()
                if isinstance(lock_mode, str) and lock_mode.strip()
                else ("workspace_daemon" if self._multi_project else "daemon")
            )
        )
        self._state_path: Path | None = state_path
        self._receipt_path: Path | None = (
            receipt_path
            if receipt_path is not None
            else (state_path.parent / "daemon_receipt.json" if state_path is not None else None)
        )
        self._state_dir: Path | None = (
            state_dir
            if state_dir is not None
            else (
                state_path.parent
                if state_path is not None
                else (self._receipt_path.parent if self._receipt_path is not None else None)
            )
        )
        self._started_at: str = utc_now_iso()
        self._engine_commit: str | None = (
            resolve_engine_commit() if self._state_path is not None else None
        )
        self._heartbeat_written = False
        self._last_heartbeat_state: str | None = None
        self._clean_drained = False

        self._drain_requested = False
        self._stop_requested = False
        self._force_stop_requested = False
        self._external_stop_provided = stop_event is not None or force_stop_event is not None
        self._stop_event = stop_event if stop_event is not None else threading.Event()
        self._force_stop_event = (
            force_stop_event if force_stop_event is not None else threading.Event()
        )
        self._worker_stop_event = _WorkerCancellationEvent(
            graceful_predicate=self._is_stop_requested,
            immediate_predicate=self._is_force_stop_requested,
        )
        self._wakeup_pipe: _WakeupPipe | None = None
        self._in_flight: dict[tuple[str, str], _InFlightEntry] = {}
        self._admitted_boundary_intents: set[tuple[str, int]] = set()
        self._pending_aborts: dict[tuple[str, str], list[ControlIntent]] = {}
        self._applied_dedupe_keys: set[tuple[str, str, str, str]] = set()
        self._last_fetch_monotonic: float | None = None
        self._last_deferred: dict[tuple[str, str], str] = {}
        self._completed_runs: list[RunRecord] = []
        self._executed_runs = 0
        self._intents_applied = 0
        self._intents_failed = 0
        self._project_errors: dict[str, str] = {}

    @property
    def completed_runs(self) -> list[RunRecord]:
        """Return copies of all `RunRecord` results produced during the latest run."""
        return list(self._completed_runs)

    @property
    def draining(self) -> bool:
        """Return True once non-cancelling graceful drain has been requested."""
        return self._drain_requested

    def _is_drain_requested(self) -> bool:
        return self._drain_requested

    def _is_stop_requested(self) -> bool:
        return self._stop_requested or self._stop_event.is_set()

    def _is_force_stop_requested(self) -> bool:
        return self._force_stop_requested or self._force_stop_event.is_set()

    def _sync_stop_events(self) -> None:
        """Propagate lock-free signal flags to `threading.Event`s outside signal handlers."""
        if self._stop_requested and not self._stop_event.is_set():
            self._stop_event.set()
        if self._force_stop_requested and not self._force_stop_event.is_set():
            self._force_stop_event.set()

    def request_drain(self) -> None:
        """Signal non-cancelling graceful drain using async-signal-safe primitives only."""
        self._drain_requested = True
        pipe = self._wakeup_pipe
        if pipe is not None:
            pipe.notify_from_signal()

    def request_stop(self, force: bool = False) -> None:
        """Signal graceful (or forced) shutdown using async-signal-safe primitives only."""
        self._stop_requested = True
        if force:
            self._force_stop_requested = True
        pipe = self._wakeup_pipe
        if pipe is not None:
            pipe.notify_from_signal()

    def _format_in_flight_specs(self) -> list[str]:
        specs: set[str] = set()
        for entry in self._in_flight.values():
            if self._multi_project:
                specs.add(f"{entry.project.project_id}:{entry.spec.id}")
            else:
                specs.add(entry.spec.id)
        return sorted(specs)

    def _build_heartbeat_payload(
        self, state: Literal["starting", "running", "draining"]
    ) -> dict[str, Any]:
        in_flight_specs = self._format_in_flight_specs()
        projects = sorted({proj.project_id for proj in self._projects})
        return {
            "pid": os.getpid(),
            "daemon_nonce": self.daemon_nonce,
            "mode": self.daemon_mode,
            "state": state,
            "engine_version": __version__,
            "engine_commit": self._engine_commit,
            "started_at": self._started_at,
            "updated_at": utc_now_iso(),
            "in_flight_count": len(self._in_flight),
            "in_flight_specs": in_flight_specs,
            "projects": projects,
        }

    def _write_heartbeat(
        self,
        state: Literal["starting", "running", "draining"] | None = None,
        *,
        strict: bool = False,
    ) -> None:
        if self._state_path is None:
            return
        resolved_state: Literal["starting", "running", "draining"] = (
            state
            if state is not None
            else ("draining" if self._is_drain_requested() else "running")
        )
        payload = self._build_heartbeat_payload(resolved_state)
        try:
            atomic_write_json_checked(self._state_path, payload, state_dir=self._state_dir)
            self._heartbeat_written = True
            self._last_heartbeat_state = resolved_state
        except Exception as exc:
            if strict:
                raise
            self._report_error(f"Failed updating daemon heartbeat {self._state_path}: {exc}")

    def _remove_heartbeat(self) -> None:
        if self._state_path is None or not self._heartbeat_written:
            return
        try:
            safe_target = _validate_state_file_target(self._state_path, state_dir=self._state_dir)
            safe_target.unlink(missing_ok=True)
        except (OSError, ValueError):
            pass
        finally:
            self._heartbeat_written = False
            self._last_heartbeat_state = None

    def _write_drain_receipt(self) -> None:
        if self._receipt_path is None:
            return
        receipt = {
            "daemon_nonce": self.daemon_nonce,
            "pid": os.getpid(),
            "mode": self.daemon_mode,
            "exit_reason": "drained",
            "interrupted_in_flight": 0,
            "finished_at": utc_now_iso(),
        }
        atomic_write_json_checked(self._receipt_path, receipt, state_dir=self._state_dir)

    def _shutdown_grace_sec(self) -> float:
        if not self._projects:
            return 0.0
        return max(0.0, max(float(p.engine.config.shutdown_grace_sec) for p in self._projects))

    def _make_worker_stop_event(self, spec_abort: threading.Event) -> _WorkerCancellationEvent:
        return _WorkerCancellationEvent(
            graceful_predicate=lambda: self._is_stop_requested() or spec_abort.is_set(),
            immediate_predicate=lambda: self._is_force_stop_requested() or spec_abort.is_set(),
        )

    def _record_completed_run(self, project: ScheduledProject, run: RunRecord) -> None:
        tagged = (
            run.model_copy(update={"project_id": project.project_id})
            if self._multi_project and run.project_id != project.project_id
            else run
        )
        self._executed_runs += 1
        self._completed_runs.append(tagged)
        if self._on_run_complete is not None:
            self._on_run_complete(tagged)

    def _report_error(
        self,
        message: str,
        *,
        project: ScheduledProject | None = None,
        spec_id: str | None = None,
        run_id: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> None:
        target_project = project or (self._projects[0] if self._projects else None)
        if target_project is not None:
            with contextlib.suppress(Exception):
                target_project.engine.store.append_event(
                    "daemon.error",
                    message,
                    spec_id=spec_id,
                    run_id=run_id,
                    payload=payload,
                )
            if project is not None:
                self._project_errors[project.project_id] = message
                if self._on_project_error is not None:
                    with contextlib.suppress(Exception):
                        self._on_project_error(project.project_id, message)
        if self._on_error is not None:
            with contextlib.suppress(Exception):
                self._on_error(message)

    def register_recovered_project(self, project: ScheduledProject) -> None:
        """Admit a previously unavailable locked project from the fetch callback."""
        if any(p.project_id == project.project_id for p in self._projects):
            raise ValueError(f"Duplicate project {project.project_id}")
        self._projects.append(project)
        self._managed_stores.append(project.engine.store)
        self._write_heartbeat()

    def _maybe_fetch(self) -> None:
        if self._fetch_fn is None:
            return
        now = time.monotonic()
        if (
            self._last_fetch_monotonic is not None
            and (now - self._last_fetch_monotonic) < self.interval
        ):
            return
        self._last_fetch_monotonic = now
        try:
            self._fetch_fn()
        except Exception as exc:
            self._report_error(f"Daemon fetch error: {exc}")

    def _emit_deferred_events(
        self, project: ScheduledProject, deferred: list[tuple[str, str]]
    ) -> None:
        current_for_proj: dict[tuple[str, str], str] = {}
        for spec_id, reason in deferred:
            key = (project.project_id, spec_id)
            current_for_proj[key] = reason
            if self._last_deferred.get(key) != reason:
                with contextlib.suppress(Exception):
                    project.engine.store.append_event(
                        "scheduler.deferred",
                        reason,
                        spec_id=spec_id,
                        payload={"reason": reason},
                    )
        for existing_key in [k for k in self._last_deferred if k[0] == project.project_id]:
            if existing_key not in current_for_proj:
                self._last_deferred.pop(existing_key, None)
        self._last_deferred.update(current_for_proj)

    def _in_flight_for_project(self, project_id: str) -> list[_InFlightEntry]:
        return [
            entry for entry in self._in_flight.values() if entry.project.project_id == project_id
        ]

    def _in_flight_entry_for_spec(self, project_id: str, spec_id: str) -> _InFlightEntry | None:
        norm = spec_id.strip().upper()
        for entry in self._in_flight.values():
            if entry.project.project_id == project_id and entry.spec.id == norm:
                return entry
        return None

    def _count_live_slots_by_project(self) -> tuple[dict[str, int], int]:
        """Count live slots per project strictly without double-counting in-flight runs."""
        counts: dict[str, int] = {}
        total = 0
        for proj in self._projects:
            in_flight_entries = self._in_flight_for_project(proj.project_id)
            in_flight_run_ids = {entry.run.id for entry in in_flight_entries}
            external_active = 0
            with contextlib.suppress(Exception):
                for active_run in proj.engine.runtime.list_active_runs():
                    if active_run.id in in_flight_run_ids:
                        continue
                    if active_run.stage == RunStage.DISPATCH and active_run.finished_at is not None:
                        continue
                    external_active += 1
            proj_live = len(in_flight_entries) + external_active
            counts[proj.project_id] = proj_live
            total += proj_live
        return counts, total

    def _renew_in_flight_leases(self) -> None:
        now = time.monotonic()
        owner_pid = os.getpid()
        renewed_any = False
        for entry in list(self._in_flight.values()):
            if entry.future.done():
                continue
            if (now - entry.last_lease_renew_monotonic) < self._lease_renew_interval_sec:
                continue
            with contextlib.suppress(Exception):
                renewed = entry.project.engine.store.renew_run_lease(
                    entry.run.id,
                    ttl_sec=self._lease_ttl_sec,
                    owner_pid=owner_pid,
                )
                if renewed is not None:
                    entry.run = renewed
            entry.last_lease_renew_monotonic = now
            renewed_any = True
        if renewed_any:
            self._write_heartbeat()

    def _run_worker(
        self,
        project: ScheduledProject,
        spec: SpecContract,
        run: RunRecord,
        active_lessons: list[Lesson],
        worker_stop: _WorkerCancellationEvent,
    ) -> RunRecord | None:
        effective_role = _normalize_worker_role(
            project.worker_role if project.worker_role is not None else self._worker_role,
            project.engine.config.worker_role,
        )
        try:
            return project.engine.run_claimed_spec(
                spec,
                run,
                active_lessons,
                stop_event=worker_stop,
                worker_role=effective_role,
            )
        except ClaimConflictError:
            return None

    def _run_approve_pr_worker(
        self,
        project: ScheduledProject,
        spec: SpecContract,
        latest: RunRecord,
        approver: str,
        worker_stop: _WorkerCancellationEvent,
        expected_run_id: str,
        expected_head_sha: str,
    ) -> RunRecord | None:
        live_pr = project.engine.runtime.safe_get_pull_request(
            branch_name=latest.branch_name,
            pr_number=latest.pr_number,
            spec_id=spec.id,
            run_id=latest.id,
        )
        if (
            live_pr is None
            or live_pr.target_branch != spec.target_branch
            or live_pr.branch_name != latest.branch_name
        ):
            raise _ApprovePrPrecheckError(
                "Cannot approve PR: live PR unavailable or branches changed"
            )

        live_sha = project.engine.runtime.resolve_live_pr_head_sha(latest.branch_name, live_pr)
        if live_sha != expected_head_sha:
            raise _ApprovePrPrecheckError(
                f"Stale head_sha {expected_head_sha!r}; live PR head is {live_sha!r}."
            )

        approve = project.engine.approve_pr
        pins = {"expected_run_id": expected_run_id, "expected_head_sha": expected_head_sha}
        # Older test doubles wrap approve_pr with only approver and stop_event.
        params = inspect.signature(approve).parameters
        if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            pins = {key: value for key, value in pins.items() if key in params}
        return approve(spec.id, approver=approver, stop_event=worker_stop, **pins)

    def _pause_transient_run(
        self,
        entry: _InFlightEntry,
        *,
        summary_suffix: str,
        message: str,
        error_excerpt: str | None = None,
    ) -> RunRecord:
        engine = entry.project.engine
        with contextlib.suppress(Exception):
            engine.runtime.reconcile_running_steps(entry.run.id, summary_suffix=summary_suffix)
        latest = engine.store.get_run(entry.run.id) or entry.run
        if not latest.phase.is_transient:
            return latest
        h_stage = (
            HandoffStage.DISPATCH if latest.stage == RunStage.DISPATCH else HandoffStage.CONVERGE
        )
        kwargs: dict[str, Any] = {"handoff_stage": h_stage}
        if error_excerpt is not None:
            kwargs["error_excerpt"] = error_excerpt
        return engine.runtime.pause_cb(
            entry.spec,
            latest.model_copy(update={"finished_at": utc_now_iso()}),
            message,
            **kwargs,
        )

    def _handle_worker_crash(self, entry: _InFlightEntry, exc: Exception) -> RunRecord | None:
        err_msg = f"Worker crashed on {entry.spec.id} ({entry.run.id}): {exc}"
        self._report_error(
            err_msg,
            project=entry.project,
            spec_id=entry.spec.id,
            run_id=entry.run.id,
            payload={"error": str(exc), "exception_type": type(exc).__name__},
        )
        try:
            return self._pause_transient_run(
                entry,
                summary_suffix=f" (crashed: {exc})",
                message=err_msg,
                error_excerpt=str(exc),
            )
        except Exception as store_exc:
            self._report_error(
                f"Failed to reconcile crashed worker {entry.spec.id} ({entry.run.id}): {store_exc}",
                project=entry.project,
                spec_id=entry.spec.id,
                run_id=entry.run.id,
            )
            return None

    def _finalize_pending_aborts(
        self,
        entry: _InFlightEntry,
        *,
        preserve_worktree: bool,
        preserve_reason: str = "",
    ) -> None:
        key = (entry.project.project_id, entry.spec.id)
        intents = self._pending_aborts.pop(key, [])
        if not intents:
            return
        engine = entry.project.engine
        if preserve_worktree:
            msg = (
                preserve_reason
                or f"Abort for {entry.spec.id} paused: agent cancellation could not be confirmed; "
                "preserving worktree."
            )
            self._pause_transient_run(
                entry,
                summary_suffix=" (abort paused: cancellation unconfirmed)",
                message=msg,
            )
            for intent in intents:
                self._fail_intent(entry.project, intent, msg)
            return

        abort_err: str | None = None
        try:
            engine.abort_spec(entry.spec.id)
        except Exception as exc:
            abort_err = str(exc)

        for intent in intents:
            if abort_err is None:
                self._apply_intent_done(entry.project, intent)
            else:
                self._fail_intent(entry.project, intent, abort_err)

    def _reap_completed(self) -> int:
        completed_keys = [key for key, entry in self._in_flight.items() if entry.future.done()]
        for key in completed_keys:
            entry = self._in_flight.pop(key)
            engine = entry.project.engine
            preserve_worktree = False
            preserve_reason = ""
            finished: RunRecord | None = None
            try:
                finished = entry.future.result()
            except _ApprovePrPrecheckError as exc:
                if (
                    entry.kind == "approve_pr"
                    and entry.intent_id is not None
                    and engine.store.complete_intent(
                        entry.intent_id, status=ControlIntentStatus.FAILED, error=str(exc)
                    )
                ):
                    self._intents_failed += 1
            except Exception as exc:
                if getattr(exc, "preserve_worktree", False):
                    preserve_worktree = True
                    preserve_reason = str(exc)
                if (
                    entry.kind == "approve_pr"
                    and entry.intent_id is not None
                    and engine.store.complete_intent(
                        entry.intent_id, status=ControlIntentStatus.FAILED, error=str(exc)
                    )
                ):
                    self._intents_failed += 1
                finished = self._handle_worker_crash(entry, exc)
            else:
                if (
                    finished is not None
                    and finished.phase == RunPhase.NEEDS_HUMAN
                    and "cancellation could not be confirmed" in finished.status_reason.lower()
                ):
                    preserve_worktree = True
                    preserve_reason = finished.status_reason
                if entry.kind == "approve_pr" and entry.intent_id is not None:
                    intent_row = engine.store.get_intent(entry.intent_id)
                    if engine.store.complete_intent(
                        entry.intent_id, status=ControlIntentStatus.APPLIED
                    ):
                        self._intents_applied += 1
                        if intent_row is not None:
                            self._remember_dedupe(entry.project.project_id, intent_row)

            if (entry.project.project_id, entry.spec.id) in self._pending_aborts:
                self._finalize_pending_aborts(
                    entry,
                    preserve_worktree=preserve_worktree,
                    preserve_reason=preserve_reason,
                )
            if finished is not None:
                self._record_completed_run(entry.project, finished)
        if completed_keys:
            self._write_heartbeat()
        return len(completed_keys)

    def _dedupe_tuple(
        self, project_id: str, intent: ControlIntent
    ) -> tuple[str, str, str, str] | None:
        raw = intent.payload.get("dedupe_key")
        if isinstance(raw, str) and raw.strip():
            return (project_id, intent.kind.value, intent.spec_id, raw.strip())
        return None

    def _remember_dedupe(self, project_id: str, intent: ControlIntent) -> None:
        key = self._dedupe_tuple(project_id, intent)
        if key is not None:
            self._applied_dedupe_keys.add(key)

    def _fail_intent(self, project: ScheduledProject, intent: ControlIntent, error: str) -> None:
        if project.engine.store.complete_intent(
            intent.id, status=ControlIntentStatus.FAILED, error=error
        ):
            self._intents_failed += 1

    def _apply_intent_done(self, project: ScheduledProject, intent: ControlIntent) -> None:
        if project.engine.store.complete_intent(intent.id, status=ControlIntentStatus.APPLIED):
            self._intents_applied += 1
            self._remember_dedupe(project.project_id, intent)

    def _handle_drain_intent(self, proj: ScheduledProject, intent: ControlIntent) -> None:
        """Validate strict daemon identity and apply or fail a `ControlIntentKind.DRAIN`."""
        payload = intent.payload
        if intent.spec_id != DAEMON_CONTROL_SPEC_ID:
            self._fail_intent(
                proj,
                intent,
                f"Stale/invalid drain intent: spec_id {intent.spec_id!r} "
                f"(expected {DAEMON_CONTROL_SPEC_ID!r}).",
            )
            return

        target_pid = payload.get("target_pid")
        current_pid = os.getpid()
        if (
            not isinstance(target_pid, int)
            or isinstance(target_pid, bool)
            or target_pid != current_pid
        ):
            self._fail_intent(
                proj,
                intent,
                f"Stale drain intent: target_pid {target_pid!r} does not match "
                f"active daemon pid {current_pid}.",
            )
            return

        target_nonce = payload.get("daemon_nonce")
        if (
            not isinstance(target_nonce, str)
            or not target_nonce.strip()
            or not secrets.compare_digest(target_nonce.strip(), self.daemon_nonce)
        ):
            self._fail_intent(
                proj,
                intent,
                f"Stale drain intent: daemon_nonce {target_nonce!r} does not match "
                "active daemon instance.",
            )
            return

        target_mode = payload.get("target_mode")
        normalized_target_mode = target_mode.strip().lower() if isinstance(target_mode, str) else ""
        if not normalized_target_mode or normalized_target_mode != self.daemon_mode.lower():
            self._fail_intent(
                proj,
                intent,
                f"Stale/mismatched drain intent: target_mode {target_mode!r} does not match "
                f"active daemon mode {self.daemon_mode!r}.",
            )
            return

        self._apply_intent_done(proj, intent)
        was_draining = self._drain_requested
        self.request_drain()
        self._write_heartbeat(state="draining")
        if not was_draining:
            with contextlib.suppress(Exception):
                proj.engine.store.append_event(
                    "daemon.draining",
                    f"Graceful drain requested for {self.daemon_mode} (pid={current_pid}).",
                    payload={
                        "pid": current_pid,
                        "daemon_nonce": self.daemon_nonce,
                        "mode": self.daemon_mode,
                        "intent_id": intent.id,
                    },
                )

    def _validate_intent_envelope(
        self, proj: ScheduledProject, intent: ControlIntent, now_dt: datetime
    ) -> bool:
        """Validate `project_id` match and `expires_at` deadline, failing intent on mismatch."""
        payload = intent.payload
        payload_proj = payload.get("project_id")
        if (
            isinstance(payload_proj, str)
            and payload_proj.strip()
            and payload_proj.strip() != proj.project_id
        ):
            self._fail_intent(
                proj,
                intent,
                f"Intent project_id {payload_proj!r} does not match {proj.project_id!r}.",
            )
            return False
        raw_expires = payload.get("expires_at")
        if raw_expires is not None:
            exp_dt = parse_iso_utc(str(raw_expires))
            if exp_dt is None or exp_dt <= now_dt:
                self._fail_intent(proj, intent, f"Intent {intent.id} expired at {raw_expires!r}.")
                return False
        return True

    def _try_converge_duplicate_intent(
        self,
        proj: ScheduledProject,
        intent: ControlIntent,
        spec: SpecContract,
        latest: RunRecord | None,
        in_flight_entry: _InFlightEntry | None,
    ) -> bool:
        """Return True and mark APPLIED if a previously-applied dedupe key has converged."""
        kind = intent.kind
        converged = (
            (
                kind == ControlIntentKind.ABORT
                and (
                    spec.status == SpecStatus.CLOSED
                    or (proj.project_id, spec.id) in self._pending_aborts
                )
            )
            or (kind == ControlIntentKind.RETRY and spec.status == SpecStatus.READY)
            or (
                kind == ControlIntentKind.APPROVE_PR
                and (
                    spec.archived
                    or spec.status == SpecStatus.MERGED
                    or (latest is not None and latest.phase == RunPhase.MERGED)
                    or (in_flight_entry is not None and in_flight_entry.kind == "approve_pr")
                )
            )
            or (
                kind == ControlIntentKind.APPROVE_BOUNDARY
                and latest is not None
                and latest.id == intent.payload.get("run_id")
                and (latest.boundary_approval is not None or latest.phase != RunPhase.NEEDS_HUMAN)
            )
        )
        if converged:
            self._apply_intent_done(proj, intent)
        return converged

    def _handle_abort_intent(
        self,
        proj: ScheduledProject,
        intent: ControlIntent,
        spec: SpecContract,
        latest: RunRecord | None,
        in_flight_entry: _InFlightEntry | None,
    ) -> None:
        if (
            spec.archived
            or spec.status == SpecStatus.MERGED
            or (latest is not None and latest.phase == RunPhase.MERGED)
        ):
            self._fail_intent(proj, intent, f"Cannot abort {spec.id}: Spec is already merged.")
            return
        if spec.status == SpecStatus.CLOSED and in_flight_entry is None:
            self._apply_intent_done(proj, intent)
            return
        if in_flight_entry is not None:
            in_flight_entry.abort_event.set()
            self._pending_aborts.setdefault((proj.project_id, spec.id), []).append(intent)
            return
        try:
            proj.engine.abort_spec(spec.id)
        except Exception as exc:
            self._fail_intent(proj, intent, str(exc))
        else:
            self._apply_intent_done(proj, intent)

    def _handle_retry_intent(
        self,
        proj: ScheduledProject,
        intent: ControlIntent,
        spec: SpecContract,
        latest: RunRecord | None,
        in_flight_entry: _InFlightEntry | None,
    ) -> None:
        if in_flight_entry is not None:
            self._fail_intent(
                proj, intent, f"Cannot retry {spec.id}: an active run is already in flight."
            )
            return
        if (
            spec.archived
            or spec.status in {SpecStatus.MERGED, SpecStatus.CLOSED, SpecStatus.DRAFT}
            or (latest is not None and latest.phase == RunPhase.MERGED)
        ):
            self._fail_intent(
                proj,
                intent,
                f"Cannot retry {spec.id} in terminal/draft state "
                f"(status={spec.status.value}, archived={spec.archived}).",
            )
            return
        try:
            proj.engine.retry_spec(spec.id)
        except Exception as exc:
            self._fail_intent(proj, intent, str(exc))
        else:
            self._apply_intent_done(proj, intent)

    def _handle_approve_boundary_intent(
        self,
        proj: ScheduledProject,
        intent: ControlIntent,
        spec: SpecContract,
        latest: RunRecord | None,
        in_flight_entry: _InFlightEntry | None,
    ) -> None:
        if (
            spec.archived
            or spec.status in {SpecStatus.MERGED, SpecStatus.CLOSED, SpecStatus.DRAFT}
            or (latest is not None and latest.phase == RunPhase.MERGED)
        ):
            self._fail_intent(
                proj, intent, f"Cannot approve boundary for {spec.id}: Spec is terminal/draft."
            )
            return
        payload = intent.payload
        raw_target_run = payload.get("run_id")
        raw_target_rev = payload.get("pause_revision")
        raw_target_sha = payload.get("head_sha")
        if (
            latest is None
            or not isinstance(raw_target_run, str)
            or latest.id != raw_target_run
            or latest.phase != RunPhase.NEEDS_HUMAN
            or latest.needs_human_gate != NeedsHumanGate.PATH_BOUNDARY_VIOLATION
            or not isinstance(raw_target_sha, str)
            or latest.head_sha != raw_target_sha
            or isinstance(raw_target_rev, bool)
            or not isinstance(raw_target_rev, int)
            or latest.pause_revision != raw_target_rev
            or latest.boundary_check is None
            or not latest.boundary_check.waivable
            or bool(latest.boundary_check.nonwaivable_reasons)
        ):
            self._fail_intent(
                proj, intent, f"Stale or non-waivable approve_boundary intent for {spec.id}."
            )
            return
        if in_flight_entry is not None:
            return
        self._admitted_boundary_intents.add((proj.project_id, intent.id))

    def _handle_approve_pr_intent(
        self,
        proj: ScheduledProject,
        intent: ControlIntent,
        spec: SpecContract,
        latest: RunRecord | None,
        in_flight_entry: _InFlightEntry | None,
        executor: ThreadPoolExecutor,
        notify_done: Callable[[Future[RunRecord | None]], None],
    ) -> int:
        if (
            spec.archived
            or spec.status in {SpecStatus.MERGED, SpecStatus.CLOSED}
            or (latest is not None and latest.phase == RunPhase.MERGED)
        ):
            self._fail_intent(
                proj, intent, f"Cannot approve PR for {spec.id}: Spec is already terminal."
            )
            return 0
        if (
            latest is None
            or latest.pr_number is None
            or latest.phase != RunPhase.NEEDS_HUMAN
            or latest.needs_human_gate != NeedsHumanGate.AWAITING_PR_APPROVAL
        ):
            self._fail_intent(
                proj,
                intent,
                f"Cannot approve PR for {spec.id}: run is not at awaiting_pr_approval.",
            )
            return 0
        if in_flight_entry is not None:
            if in_flight_entry.kind == "approve_pr":
                return 0
            self._fail_intent(
                proj, intent, f"Cannot approve PR for {spec.id}: run is already in flight."
            )
            return 0

        payload = intent.payload
        expected_run_id = payload.get("expected_run_id")
        expected_head = payload.get("head_sha")
        if any(
            value is not None and not isinstance(value, str)
            for value in (expected_run_id, expected_head)
        ):
            self._fail_intent(proj, intent, "Cannot approve PR: invalid approval pins")
            return 0
        pinned_run = (expected_run_id or "").strip() or latest.id
        pinned_head = (expected_head or "").strip() or (latest.head_sha or "").strip()
        if not pinned_head:
            self._fail_intent(proj, intent, "Cannot approve PR: missing reviewed head_sha")
            return 0

        approver = str(payload.get("approver") or payload.get("requester") or "engineer")
        spec_abort = threading.Event()
        worker_stop = self._make_worker_stop_event(spec_abort)
        fut = executor.submit(
            self._run_approve_pr_worker,
            proj,
            spec,
            latest,
            approver,
            worker_stop,
            pinned_run,
            pinned_head,
        )
        self._in_flight[(proj.project_id, f"approve-{intent.id}")] = _InFlightEntry(
            project=proj,
            spec=spec,
            run=latest,
            future=fut,
            abort_event=spec_abort,
            kind="approve_pr",
            intent_id=intent.id,
        )
        fut.add_done_callback(notify_done)
        self._write_heartbeat()
        return 1

    def _drain_control_intents(
        self,
        executor: ThreadPoolExecutor,
        notify_done: Callable[[Future[RunRecord | None]], None],
    ) -> int:
        """Drain FIFO `control_intents` per project with expiry/CAS/dedupe/gate validation."""
        dispatched = 0
        now_dt = datetime.now(UTC)
        self._admitted_boundary_intents.clear()

        pending_by_project: list[tuple[ScheduledProject, list[ControlIntent]]] = []
        for proj in self._projects:
            try:
                pending_by_project.append(
                    (proj, proj.engine.store.list_pending_intents(limit=None))
                )
            except Exception as exc:
                self._report_error(
                    f"Failed reading control_intents for {proj.project_id}: {exc}", project=proj
                )

        # Pass 1: DRAIN intents first so a pending drain halts new submissions in the same cycle.
        for proj, pending in pending_by_project:
            for intent in pending:
                if intent.kind != ControlIntentKind.DRAIN:
                    continue
                try:
                    if self._validate_intent_envelope(proj, intent, now_dt):
                        self._handle_drain_intent(proj, intent)
                except Exception as exc:
                    self._report_error(
                        f"Failed processing intent {intent.id}: {exc}",
                        project=proj,
                        spec_id=intent.spec_id,
                    )
                    with contextlib.suppress(Exception):
                        self._fail_intent(proj, intent, str(exc))

        # Pass 2: Non-DRAIN intents in FIFO order per project.
        for proj, pending in pending_by_project:
            for intent in pending:
                if intent.kind == ControlIntentKind.DRAIN:
                    continue
                try:
                    if self._is_drain_requested() and intent.kind in {
                        ControlIntentKind.RETRY,
                        ControlIntentKind.APPROVE_PR,
                        ControlIntentKind.APPROVE_BOUNDARY,
                    }:
                        continue

                    intent_key = (proj.project_id, intent.id)
                    if any(
                        (e.project.project_id, e.intent_id) == intent_key
                        for e in self._in_flight.values()
                    ) or any(
                        (b_proj, p_int.id) == intent_key
                        for (b_proj, _), bucket in self._pending_aborts.items()
                        for p_int in bucket
                    ):
                        continue

                    if (
                        intent.kind == ControlIntentKind.APPROVE_BOUNDARY
                        and not restore_interrupted_boundary_claim(proj.engine.runtime, intent)
                    ):
                        continue

                    if not self._validate_intent_envelope(proj, intent, now_dt):
                        continue

                    try:
                        spec = proj.engine.spec_store.get_spec(intent.spec_id)
                    except Exception as exc:
                        self._fail_intent(
                            proj, intent, f"Target Spec {intent.spec_id} not found: {exc}"
                        )
                        continue

                    latest = proj.engine.store.get_latest_run_for_spec(spec.id)
                    in_flight_entry = self._in_flight_entry_for_spec(proj.project_id, spec.id)

                    if (
                        self._is_drain_requested()
                        and intent.kind == ControlIntentKind.ABORT
                        and in_flight_entry is None
                    ):
                        continue

                    dedupe_key = self._dedupe_tuple(proj.project_id, intent)
                    if (
                        dedupe_key is not None
                        and dedupe_key in self._applied_dedupe_keys
                        and self._try_converge_duplicate_intent(
                            proj, intent, spec, latest, in_flight_entry
                        )
                    ):
                        continue

                    payload = intent.payload
                    expected_run_id = payload.get("expected_run_id")
                    if (
                        isinstance(expected_run_id, str)
                        and expected_run_id.strip()
                        and (latest is None or latest.id != expected_run_id.strip())
                    ):
                        self._fail_intent(
                            proj,
                            intent,
                            f"Stale expected_run_id {expected_run_id!r}; latest run is "
                            f"{latest.id if latest else None!r}.",
                        )
                        continue

                    expected_head = payload.get("head_sha")
                    if (
                        isinstance(expected_head, str)
                        and expected_head.strip()
                        and (latest is None or latest.head_sha != expected_head.strip())
                    ):
                        self._fail_intent(
                            proj,
                            intent,
                            f"Stale head_sha {expected_head!r}; latest run head_sha is "
                            f"{latest.head_sha if latest else None!r}.",
                        )
                        continue

                    if intent.kind == ControlIntentKind.ABORT:
                        self._handle_abort_intent(proj, intent, spec, latest, in_flight_entry)
                    elif intent.kind == ControlIntentKind.RETRY:
                        self._handle_retry_intent(proj, intent, spec, latest, in_flight_entry)
                    elif intent.kind == ControlIntentKind.APPROVE_BOUNDARY:
                        self._handle_approve_boundary_intent(
                            proj, intent, spec, latest, in_flight_entry
                        )
                    elif intent.kind == ControlIntentKind.APPROVE_PR:
                        dispatched += self._handle_approve_pr_intent(
                            proj, intent, spec, latest, in_flight_entry, executor, notify_done
                        )
                except Exception as exc:
                    self._report_error(
                        f"Failed processing intent {intent.id}: {exc}",
                        project=proj,
                        spec_id=intent.spec_id,
                    )
                    with contextlib.suppress(Exception):
                        self._fail_intent(proj, intent, str(exc))
        return dispatched

    def _ordered_projects_for_cycle(self, cycle_idx: int) -> list[ScheduledProject]:
        if not self._projects:
            return []
        offset = (self._start_index + cycle_idx) % len(self._projects)
        return [*self._projects[offset:], *self._projects[:offset]]

    def _wait_step(self, wakeup_pipe: _WakeupPipe, max_timeout: float) -> None:
        """Sleep up to `max_timeout`, waking promptly for external stop_event or lease renewal."""
        deadline = time.monotonic() + max(0.0, max_timeout)
        slice_cap = 0.05 if (self._external_stop_provided or self._in_flight) else 0.25
        while not self._is_stop_requested() and not self._is_drain_requested():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            if self._in_flight:
                self._renew_in_flight_leases()
            woke = wakeup_pipe.wait(timeout=min(slice_cap, remaining))
            if woke:
                return

    def _drain_teardown(
        self,
        executor: ThreadPoolExecutor,
        wakeup_pipe: _WakeupPipe,
        *,
        natural_max_cycles: bool,
    ) -> tuple[int, bool]:
        """Strict teardown: drain/wait -> killpg on force/grace expiry -> join -> reap."""
        interrupted = 0
        clean_drained = False
        pending_exc: BaseException | None = None
        try:
            self._reap_completed()
            if self._is_drain_requested():
                self._write_heartbeat(state="draining")

            if (
                (natural_max_cycles or self._is_drain_requested())
                and self._in_flight
                and not self._is_stop_requested()
            ):
                # Clean drain or max_cycles exit: let already-in-flight workers finish naturally
                # while renewing leases and draining ABORT intents, unless SIGTERM/SIGINT arrives.
                while self._in_flight and not self._is_stop_requested():
                    wakeup_pipe.drain()
                    self._reap_completed()
                    if self._is_drain_requested() and self._last_heartbeat_state != "draining":
                        self._write_heartbeat(state="draining")
                    if not self._in_flight or self._is_stop_requested():
                        break
                    self._renew_in_flight_leases()
                    self._drain_control_intents(
                        executor,
                        lambda _fut: wakeup_pipe.notify_from_thread(),
                    )
                    wakeup_pipe.wait(timeout=0.05)

            self._reap_completed()
            clean_drained = (
                self._is_drain_requested()
                and not self._is_stop_requested()
                and not self._is_force_stop_requested()
                and len(self._in_flight) == 0
            )

            # Signal graceful stop so no new rounds/continuations start
            self._stop_requested = True
            self._sync_stop_events()
            self._reap_completed()

            if self._in_flight:
                grace_sec = self._shutdown_grace_sec()
                if self._on_draining is not None:
                    with contextlib.suppress(Exception):
                        self._on_draining(len(self._in_flight), grace_sec)
                deadline = time.monotonic() + grace_sec
                while self._in_flight and not self._is_force_stop_requested():
                    wakeup_pipe.drain()
                    self._reap_completed()
                    if not self._in_flight or self._is_force_stop_requested():
                        break
                    self._renew_in_flight_leases()
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    wakeup_pipe.wait(timeout=min(0.05, remaining))

            self._reap_completed()
        except BaseException as exc:
            pending_exc = exc
        finally:
            self._stop_requested = True
            interrupted = len(self._in_flight)
            if interrupted > 0 or pending_exc is not None:
                # Force-terminate active child process groups via worker_stop.immediate -> killpg
                self._force_stop_requested = True
                clean_drained = False
            self._sync_stop_events()

            # ALWAYS join ALL worker threads before closing pipe, SQLite stores, or releasing locks!
            while True:
                try:
                    executor.shutdown(wait=True, cancel_futures=True)
                    break
                except KeyboardInterrupt as kb_exc:
                    if pending_exc is None:
                        pending_exc = kb_exc
                    self._stop_requested = True
                    self._force_stop_requested = True
                    clean_drained = False
                    self._sync_stop_events()

            while self._in_flight:
                try:
                    if self._reap_completed() == 0:
                        break
                except BaseException as reap_exc:
                    if pending_exc is None:
                        pending_exc = reap_exc
                    clean_drained = False

        if pending_exc is not None:
            raise pending_exc
        return interrupted, (clean_drained and interrupted == 0)

    def _dispatch_round_robin(
        self,
        *,
        ordered_projects: list[ScheduledProject],
        executor: ThreadPoolExecutor,
        notify_done: Callable[[Future[RunRecord | None]], None],
        remaining_budget: int | None = None,
    ) -> int:
        """Dispatch ready Specs in fair round-robin honoring global and project caps."""
        if self._is_stop_requested() or self._is_drain_requested():
            return 0
        dispatched = 0
        live_by_project, total_live = self._count_live_slots_by_project()
        free_global = max(0, self.global_max_concurrent_runs - total_live)
        if remaining_budget is not None:
            free_global = min(free_global, max(0, remaining_budget))
        if free_global <= 0 or not ordered_projects:
            return 0

        exhausted_projects: set[str] = set()
        unclaimable_by_project: dict[str, set[str]] = {}
        while free_global > 0 and len(exhausted_projects) < len(ordered_projects):
            if self._is_stop_requested() or self._is_drain_requested():
                break
            dispatched_this_pass = 0
            excluded_this_pass = False
            for proj in ordered_projects:
                if free_global <= 0 or self._is_stop_requested() or self._is_drain_requested():
                    break
                if proj.project_id in exhausted_projects:
                    continue
                proj_live = live_by_project.get(proj.project_id, 0)
                free_proj = max(0, proj.effective_cap - proj_live)
                if free_proj <= 0:
                    exhausted_projects.add(proj.project_id)
                    continue

                effective_role = _normalize_worker_role(
                    proj.worker_role if proj.worker_role is not None else self._worker_role,
                    proj.engine.config.worker_role,
                )
                effective_owner = (
                    proj.owner_filter if proj.owner_filter is not None else self._owner_filter
                )
                in_flight_specs = [
                    entry.spec for entry in self._in_flight_for_project(proj.project_id)
                ]
                in_flight_spec_ids = {s.id for s in in_flight_specs}
                # Request 1 slot per round-robin turn in multi-project mode, or all free slots
                # in single-project mode so deferred/exclusivity checks inspect full batch.
                slot_request = 1 if len(ordered_projects) > 1 else min(free_proj, free_global)
                if proj.spec_id is not None:
                    slot_request = 1

                try:
                    planning_stop = _CooperativeStopEvent(
                        lambda: (
                            self._is_stop_requested()
                            or self._is_force_stop_requested()
                            or self._is_drain_requested()
                        )
                    )
                    selected, deferred = proj.engine.select_dispatchable_specs(
                        stop_event=planning_stop,
                        max_slots=slot_request,
                        spec_id=proj.spec_id,
                        in_flight_specs=in_flight_specs,
                        exclude_spec_ids=unclaimable_by_project.get(proj.project_id, ()),
                        worker_role=effective_role,
                        owner_filter=effective_owner,
                    )
                    self._emit_deferred_events(proj, deferred)
                except Exception as exc:
                    self._report_error(
                        f"Daemon selection error ({proj.project_id}): {exc}",
                        project=proj,
                    )
                    exhausted_projects.add(proj.project_id)
                    continue

                if not selected:
                    exhausted_projects.add(proj.project_id)
                    continue

                try:
                    envelopes = proj.engine._read_handoff_envelopes(pull_first=False)
                    claimed_any = False
                    newly_excluded = False
                    for candidate in selected:
                        if (
                            free_global <= 0
                            or self._is_stop_requested()
                            or self._is_drain_requested()
                        ):
                            break
                        if candidate.id in in_flight_spec_ids:
                            continue
                        cached_plan = proj.engine.planner.get_cached_plan(candidate.id)
                        resumed_boundary_intent = (
                            cached_plan.boundary_intent
                            if (
                                cached_plan is not None
                                and cached_plan.action == RESUME_AFTER_BOUNDARY_APPROVAL
                            )
                            else None
                        )
                        if (
                            resumed_boundary_intent is not None
                            and (proj.project_id, resumed_boundary_intent.id)
                            not in self._admitted_boundary_intents
                        ):
                            unclaimable = unclaimable_by_project.setdefault(proj.project_id, set())
                            if candidate.id not in unclaimable:
                                unclaimable.add(candidate.id)
                                newly_excluded = True
                                excluded_this_pass = True
                            continue
                        claim_stage = proj.engine._resolve_claim_stage(
                            candidate,
                            effective_role=effective_role,
                            envelopes_by_id=envelopes,
                        )
                        claim_result = proj.engine.claim_spec_run(
                            candidate, stage=claim_stage, stop_event=planning_stop
                        )
                        if claim_result is None:
                            if resumed_boundary_intent is not None:
                                updated_intent = proj.engine.store.get_intent(
                                    resumed_boundary_intent.id
                                )
                                if (
                                    updated_intent is not None
                                    and updated_intent.status == ControlIntentStatus.FAILED
                                ):
                                    self._intents_failed += 1
                            unclaimable = unclaimable_by_project.setdefault(proj.project_id, set())
                            if candidate.id not in unclaimable:
                                unclaimable.add(candidate.id)
                                newly_excluded = True
                                excluded_this_pass = True
                            continue
                        run_record, active_lessons = claim_result
                        if resumed_boundary_intent is not None:
                            self._intents_applied += 1
                            self._remember_dedupe(proj.project_id, resumed_boundary_intent)
                        spec_abort = threading.Event()
                        worker_stop = self._make_worker_stop_event(spec_abort)
                        fut = executor.submit(
                            self._run_worker,
                            proj,
                            candidate,
                            run_record,
                            active_lessons,
                            worker_stop,
                        )
                        self._in_flight[(proj.project_id, run_record.id)] = _InFlightEntry(
                            project=proj,
                            spec=candidate,
                            run=run_record,
                            future=fut,
                            abort_event=spec_abort,
                            kind="spec",
                        )
                        fut.add_done_callback(notify_done)
                        self._write_heartbeat()
                        in_flight_spec_ids.add(candidate.id)
                        live_by_project[proj.project_id] = (
                            live_by_project.get(proj.project_id, 0) + 1
                        )
                        free_global -= 1
                        dispatched += 1
                        dispatched_this_pass += 1
                        claimed_any = True
                        if proj.spec_id is not None:
                            exhausted_projects.add(proj.project_id)
                            break

                except Exception as exc:
                    self._report_error(
                        f"Daemon claim error ({proj.project_id}): {exc}", project=proj
                    )
                    exhausted_projects.add(proj.project_id)
                    continue
                if not claimed_any and not newly_excluded:
                    exhausted_projects.add(proj.project_id)
            if dispatched_this_pass == 0 and not excluded_this_pass:
                break
        return dispatched

    def run_forever(
        self,
        *,
        max_cycles: int | None = None,
        drain: bool = False,
        wait_in_flight_on_max_cycles: bool = True,
        max_dispatches: int | None = None,
    ) -> SchedulerSummary:
        """Run the unified event-driven scheduling loop with strict teardown ordering."""
        self._executed_runs = 0
        self._completed_runs = []
        self._intents_applied = 0
        self._intents_failed = 0
        self._project_errors = {}
        self._last_deferred = {}
        self._last_fetch_monotonic = None
        self._pending_aborts = {}
        self._clean_drained = False

        # Validate state/receipt targets upfront (reject symlinks / parent traversal) and emit
        # initial heartbeat before entering the scheduling loop. Release managed resources on error.
        try:
            if self._receipt_path is not None:
                _validate_state_file_target(self._receipt_path, state_dir=self._state_dir)
            self._write_heartbeat(state="starting", strict=True)
        except BaseException:
            self._remove_heartbeat()
            for store in self._managed_stores:
                with contextlib.suppress(Exception):
                    store.close()
            if self._managed_lock is not None:
                with contextlib.suppress(Exception):
                    self._managed_lock.release()
            raise

        # Reserve +1 worker thread for async approve_pr control intents so MergeQueue.land()
        # never starves behind full spec slots or stalls sibling lease renewals.
        pool_size = max(1, self.global_max_concurrent_runs) + 1
        executor = ThreadPoolExecutor(
            max_workers=pool_size,
            thread_name_prefix="fc-worker",
        )
        wakeup_pipe = _WakeupPipe()
        self._wakeup_pipe = wakeup_pipe
        cycles = 0
        total_spec_dispatches = 0
        interrupted = 0
        clean_drained = False
        natural_max_cycles = False
        had_exception = False

        def _notify_worker_done(_fut: Future[RunRecord | None]) -> None:
            wakeup_pipe.notify_from_thread()

        try:
            self._write_heartbeat(
                state="draining" if self._is_drain_requested() else "running",
                strict=True,
            )
            while not self._is_stop_requested() and not self._is_drain_requested():
                wakeup_pipe.drain()
                if self._is_stop_requested() or self._is_drain_requested():
                    break

                self._reap_completed()
                self._renew_in_flight_leases()
                self._write_heartbeat()
                if (
                    drain
                    and not self._in_flight
                    and cycles > 0
                    and max_dispatches is not None
                    and total_spec_dispatches >= max_dispatches
                ):
                    break

                approved_runs: list[RunRecord] = []
                dispatched_count = 0
                ordered_projects = self._ordered_projects_for_cycle(cycles)

                try:
                    if not self._is_drain_requested():
                        self._maybe_fetch()
                    dispatched_count += self._drain_control_intents(executor, _notify_worker_done)

                    if not self._is_stop_requested() and not self._is_drain_requested():
                        for proj in ordered_projects:
                            if self._is_stop_requested() or self._is_drain_requested():
                                break
                            effective_role = _normalize_worker_role(
                                proj.worker_role
                                if proj.worker_role is not None
                                else self._worker_role,
                                proj.engine.config.worker_role,
                            )
                            effective_owner = (
                                proj.owner_filter
                                if proj.owner_filter is not None
                                else self._owner_filter
                            )
                            exclude_ids = {
                                entry.spec.id
                                for entry in self._in_flight.values()
                                if entry.project.project_id == proj.project_id
                            }
                            try:
                                proj_approved = proj.engine.poll_approved_prs(
                                    spec_id=proj.spec_id,
                                    exclude_spec_ids=exclude_ids,
                                    worker_role=effective_role,
                                    owner_filter=effective_owner,
                                )
                            except Exception as exc:
                                if drain and not self._multi_project:
                                    raise
                                self._report_error(
                                    f"Daemon poll_approved_prs error ({proj.project_id}): {exc}",
                                    project=proj,
                                )
                                continue
                            for run in proj_approved:
                                approved_runs.append(run)
                                self._record_completed_run(proj, run)

                    if not self._is_stop_requested() and not self._is_drain_requested():
                        remaining_budget = (
                            max(0, max_dispatches - total_spec_dispatches)
                            if max_dispatches is not None
                            else None
                        )
                        spec_dispatched = self._dispatch_round_robin(
                            ordered_projects=ordered_projects,
                            executor=executor,
                            notify_done=_notify_worker_done,
                            remaining_budget=remaining_budget,
                        )
                        total_spec_dispatches += spec_dispatched
                        dispatched_count += spec_dispatched
                except Exception as exc:
                    if drain and not self._multi_project:
                        raise
                    self._report_error(f"Daemon tick error: {exc}")

                cycles += 1
                if max_cycles is not None and cycles >= max_cycles:
                    natural_max_cycles = wait_in_flight_on_max_cycles
                    break
                if self._is_stop_requested() or self._is_drain_requested():
                    break
                if drain and not self._in_flight and dispatched_count == 0:
                    break

                self._write_heartbeat()
                self._wait_step(wakeup_pipe, self.interval)
        except BaseException:
            had_exception = True
            raise
        finally:
            try:
                interrupted, clean_drained = self._drain_teardown(
                    executor,
                    wakeup_pipe,
                    natural_max_cycles=natural_max_cycles,
                )
            finally:
                try:
                    self._wakeup_pipe = None
                    wakeup_pipe.close()
                    self._sync_stop_events()
                    # Strict teardown: workers joined -> pipe closed -> stores closed ->
                    # state removed & drain receipt written -> lock released
                    for store in self._managed_stores:
                        with contextlib.suppress(Exception):
                            store.close()
                    self._remove_heartbeat()
                    if clean_drained and not had_exception and interrupted == 0:
                        self._clean_drained = True
                        self._write_drain_receipt()
                finally:
                    if self._managed_lock is not None:
                        with contextlib.suppress(Exception):
                            self._managed_lock.release()

        return SchedulerSummary(
            cycles=cycles,
            executed_runs=self._executed_runs,
            interrupted_in_flight=interrupted,
            intents_applied=self._intents_applied,
            intents_failed=self._intents_failed,
            project_errors=dict(self._project_errors),
            drained=self._clean_drained,
            daemon_nonce=self.daemon_nonce,
        )
