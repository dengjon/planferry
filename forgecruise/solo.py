"""L0 Solo frozen-commit quality loop (`SoloTaskRunner`) and fail-closed lander (`SoloLander`).

This module implements the pure, zero-pollution, fail-closed L0 Solo core on top of:
- `forgecruise.solo_store` (`SoloStore`, `SoloTaskRecord`, `SoloTrustRecord`)
- `forgecruise.detect` (`detect_solo_environment`, `check_python_import_shadowing`)
- `forgecruise.workspace` (`GitWorktreeSandbox` local-SHA primitives)
- `forgecruise.review` (`ReviewOrchestrator`, `evaluate_convergence_progress`)

Zero mutations are made to L1–L4 SQLite stores, `FilesystemSpecStore`, or `spec.md` files.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import re
import stat
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    from forgecruise.scheduler import ProcessFileLock

from forgecruise.config import ConfigError, ReviewPolicyConfig, RunnerKind
from forgecruise.detect import (
    DetectedSoloEnvironment,
    RunnerCapabilities,
    check_python_import_shadowing,
    detect_solo_environment,
    normalize_runner_name,
)
from forgecruise.engine._helpers import (
    _format_local_verify_failure,
    _normalize_verify_failure_fingerprint,
    call_with_optional_stop_event,
    infer_runner_kind,
)
from forgecruise.factory import build_runner
from forgecruise.models import (
    CodingRequest,
    CodingResult,
    CommandExecutionResult,
    ReasoningEffort,
    ReviewCompletionStatus,
    ReviewFinding,
    ReviewResult,
    SpecContract,
    SpecKind,
    SpecStatus,
    utc_now_iso,
    validate_git_branch_name,
    validate_relative_repo_path,
)
from forgecruise.ports import AgentRunner, WorkspaceSandbox
from forgecruise.review import (
    ReadOnlyReviewViolationError,
    ReviewOrchestrator,
    build_issue_ledger,
    evaluate_convergence_progress,
    normalize_finding_fingerprint,
)
from forgecruise.runners._protocol import (
    DEFAULT_CODING_TIMEOUT_SEC,
    DEFAULT_REVIEW_TIMEOUT_SEC,
    RunnerExecutionError,
    RunnerTimeoutError,
)
from forgecruise.runners.mock import MockRunner
from forgecruise.solo_store import (
    SoloGateStatus,
    SoloStore,
    SoloTaskRecord,
    SoloTaskStatus,
    SoloTrustRecord,
    compute_goal_sha256,
    normalize_solo_task_id,
)
from forgecruise.workspace import (
    GitWorktreeSandbox,
    WorkspaceError,
    combine_stop_events,
    match_repo_path_rule,
)

SOLO_DEFAULT_PROTECTED_PATHS: tuple[str, ...] = (".github/", ".forgecruise/")
DEFAULT_SOLO_VERIFY_TIMEOUT_SEC: float = 300.0
DEFAULT_SOLO_TOTAL_TIMEOUT_SEC: float = 3600.0
DEFAULT_SOLO_MAX_AUTOFIX_ROUNDS: int = 2
DEFAULT_SOLO_HEARTBEAT_SEC: float = 5.0

UNTRUSTED_FREE_VERIFY_SOURCES: frozenset[str] = frozenset({"none", "cli", "user"})
_UNTRUSTED_FREE_VERIFY_SOURCES = UNTRUSTED_FREE_VERIFY_SOURCES
_MAX_FINGERPRINT_READ_BYTES: int = 1024 * 1024

_VERIFICATION_CONTROL_BASENAMES: frozenset[str] = frozenset(
    {
        "pyproject.toml",
        "pytest.ini",
        ".pytest.ini",
        "conftest.py",
        "package.json",
        "makefile",
        "gnumakefile",
        "setup.cfg",
        "tox.ini",
        "noxfile.py",
    }
)
_VERIFICATION_CONTROL_PREFIXES: tuple[str, ...] = ("vitest.config.", "jest.config.")
_TEST_DIRS: frozenset[str] = frozenset({"tests", "test", "__tests__"})
_TEST_FILE_SUFFIXES: tuple[str, ...] = ("_test.py", "_test.go", "_test.rs", "_spec.rb")
_PYTHON_VERIFY_CMD_RE = re.compile(
    r"(?:^|[\s;|&(/])(?:pytest|python\d*(?:\.\d+)*|unittest|py\.test|tox|nox|mypy)(?:\b|$)",
    re.IGNORECASE,
)
_SLUG_SANITIZE_RE = re.compile(r"[^a-z0-9]+")


class SoloError(RuntimeError):
    """Base error raised by L0 Solo execution and landing operations."""


class SoloPreconditionError(SoloError):
    """Raised when repository, branch, or runner preconditions fail closed."""


class SoloTrustError(SoloError):
    """Raised when unapproved repo verify commands or auto-approving providers are rejected."""


class SoloLandingError(SoloError):
    """Raised when `SoloLander` diff, merge, or drop fails closed."""


@dataclass(frozen=True)
class SoloProgressEvent:
    """Thread-safe progress transition or heartbeat emitted by `SoloTaskRunner`."""

    task_id: str
    phase: str
    message: str
    round_num: int = 0
    status: SoloTaskStatus | None = None
    head_sha: str | None = None
    elapsed_ms: int = 0
    is_heartbeat: bool = False
    timestamp: str = field(default_factory=utc_now_iso)


@runtime_checkable
class SoloProgressCallback(Protocol):
    """Optional thread-safe callback receiving Solo phase transitions and heartbeats."""

    def __call__(self, event: SoloProgressEvent) -> None: ...


@dataclass(frozen=True)
class SoloRunOptions:
    """Caller-supplied configuration and budgets for one L0 Solo task execution."""

    goal: str
    title: str | None = None
    branch: str | None = None
    kind: SpecKind = SpecKind.FEAT
    task_id: str | None = None
    branch_name: str | None = None
    coding_runner: RunnerKind | str | None = None
    review_runner: RunnerKind | str | None = None
    coding_model: str | None = None
    coding_effort: ReasoningEffort | None = None
    review_model: str | None = None
    review_effort: ReasoningEffort | None = None
    verify_cmd: str | None = None
    verify_cmd_source: str | None = None
    skip_verify: bool = False
    skip_review: bool = False
    allowed_paths: list[str] = field(default_factory=list)
    protected_paths: list[str] = field(default_factory=list)
    authorized_protected_paths: list[str] = field(default_factory=list)
    authorize_test_tamper: bool = False
    explicit_runner_consent: bool = False
    trust_record: SoloTrustRecord | None = None
    max_autofix_rounds: int = DEFAULT_SOLO_MAX_AUTOFIX_ROUNDS
    coding_timeout_sec: float = float(DEFAULT_CODING_TIMEOUT_SEC)
    review_timeout_sec: float = float(DEFAULT_REVIEW_TIMEOUT_SEC)
    verify_timeout_sec: float = DEFAULT_SOLO_VERIFY_TIMEOUT_SEC
    total_timeout_sec: float = DEFAULT_SOLO_TOTAL_TIMEOUT_SEC
    heartbeat_interval_sec: float | None = DEFAULT_SOLO_HEARTBEAT_SEC
    review_policy: ReviewPolicyConfig | None = None
    allow_python_import_shadowing: bool = False


@dataclass(frozen=True)
class TestTamperEvaluation:
    """Deterministic Step 4 classification over pinned `base_sha..head_sha` name-status diff."""

    passed: bool
    added_test_files: list[str] = field(default_factory=list)
    touched_existing_test_files: list[str] = field(default_factory=list)
    verification_control_files: list[str] = field(default_factory=list)
    unauthorized_existing_test_files: list[str] = field(default_factory=list)
    unauthorized_verification_control_files: list[str] = field(default_factory=list)
    reason: str = ""


def _normalize_rel_path(raw: str) -> str:
    cleaned = raw.strip().replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return "/".join(part for part in cleaned.split("/") if part not in {"", "."})


def is_verification_control_file(rel_path: str) -> bool:
    """Return True when `rel_path` is a verification/test-runner control file."""
    norm = _normalize_rel_path(rel_path).lower()
    if not norm:
        return False
    basename = norm.rsplit("/", 1)[-1]
    return basename in _VERIFICATION_CONTROL_BASENAMES or any(
        basename.startswith(prefix) for prefix in _VERIFICATION_CONTROL_PREFIXES
    )


def is_test_file(rel_path: str) -> bool:
    """Return True when `rel_path` is an ordinary test file (excluding verification controls)."""
    norm = _normalize_rel_path(rel_path).lower()
    if not norm or is_verification_control_file(norm):
        return False
    parts = [part for part in norm.split("/") if part]
    if not parts:
        return False
    basename = parts[-1]
    return (
        any(segment in _TEST_DIRS for segment in parts[:-1])
        or ".test." in basename
        or ".spec." in basename
        or basename.startswith("test_")
        or basename.endswith(_TEST_FILE_SUFFIXES)
    )


def evaluate_test_tamper_guard(
    name_status: Sequence[tuple[str, str]],
    *,
    authorized_protected_paths: Sequence[str] = (),
    authorize_all: bool = False,
) -> TestTamperEvaluation:
    """Evaluate Step 4 operation-aware Existing-Test & Verification-Control Tamper Guard."""
    added_tests: set[str] = set()
    touched_existing_tests: set[str] = set()
    verify_controls: set[str] = set()
    unauthorized_existing: set[str] = set()
    unauthorized_controls: set[str] = set()

    def _is_authorized(rel_path: str) -> bool:
        return authorize_all or any(
            match_repo_path_rule(rel_path, rule) for rule in authorized_protected_paths
        )

    for raw_status, raw_path in name_status:
        status = raw_status.strip().upper()[:1]
        norm = _normalize_rel_path(raw_path)
        if not norm:
            continue
        if is_verification_control_file(norm):
            verify_controls.add(norm)
            if not _is_authorized(norm):
                unauthorized_controls.add(norm)
        elif is_test_file(norm):
            if status == "A":
                added_tests.add(norm)
            else:
                touched_existing_tests.add(norm)
                if not _is_authorized(norm):
                    unauthorized_existing.add(norm)

    unauth_controls_sorted = sorted(unauthorized_controls)
    unauth_existing_sorted = sorted(unauthorized_existing)
    reasons: list[str] = []
    if unauth_controls_sorted:
        reasons.append(
            "Modified or added verification control file(s) without explicit authorization: "
            + ", ".join(unauth_controls_sorted)
        )
    if unauth_existing_sorted:
        reasons.append(
            "Modified or deleted existing test file(s) without explicit authorization: "
            + ", ".join(unauth_existing_sorted)
        )

    passed = not reasons
    reason = (
        ""
        if passed
        else "; ".join(reasons)
        + ". Re-run with `--authorize-protected <path>` to explicitly authorize these files."
    )
    return TestTamperEvaluation(
        passed=passed,
        added_test_files=sorted(added_tests),
        touched_existing_test_files=sorted(touched_existing_tests),
        verification_control_files=sorted(verify_controls),
        unauthorized_existing_test_files=unauth_existing_sorted,
        unauthorized_verification_control_files=unauth_controls_sorted,
        reason=reason,
    )


def compute_verify_config_fingerprint(
    repo_root: Path,
    *,
    verify_cmd_source: str,
    verify_cmd: str | None,
) -> str:
    """Compute a deterministic SHA-256 fingerprint for repo-sourced verification config files."""
    cleaned_source = verify_cmd_source.strip() or "none"
    cleaned_cmd = (verify_cmd or "").strip() or None
    if cleaned_cmd is None or cleaned_source in UNTRUSTED_FREE_VERIFY_SOURCES:
        return ""

    resolved_root = repo_root.expanduser().resolve()
    candidate_rel_paths: set[str] = {".forgecruise/config.yaml"}
    if cleaned_source not in {"config", "auto"}:
        for token in cleaned_source.split(" + "):
            rel = _normalize_rel_path(token)
            if rel and rel != ".":
                candidate_rel_paths.add(rel)

    hasher = hashlib.sha256()
    hasher.update(f"source:{cleaned_source}\0cmd:{cleaned_cmd}\0".encode())

    for rel in sorted(candidate_rel_paths):
        full = resolved_root / rel
        hasher.update(f"file:{rel}\0".encode())
        try:
            if full.is_symlink() or not full.is_file():
                hasher.update(b"ABSENT\0")
                continue
            resolved_file = full.resolve(strict=True)
            if not resolved_file.is_relative_to(resolved_root):
                hasher.update(b"OUTSIDE\0")
                continue
            if resolved_file.stat().st_size > _MAX_FINGERPRINT_READ_BYTES:
                hasher.update(b"TOO_LARGE\0")
                continue
            hasher.update(b"PRESENT\0")
            hasher.update(resolved_file.read_bytes())
            hasher.update(b"\0")
        except OSError:
            hasher.update(b"UNREADABLE\0")

    return hasher.hexdigest()


def resolve_solo_runners(
    *,
    coding_runner: RunnerKind | str | None,
    review_runner: RunnerKind | str | None,
    env: DetectedSoloEnvironment,
    skip_review: bool = False,
    injected_coding_runner: AgentRunner | None = None,
    injected_review_runner: AgentRunner | None = None,
) -> tuple[str, str | None]:
    """Single source of truth for resolving `(coding_runner, review_runner)` in L0 Solo."""
    if coding_runner is not None:
        coding_name = normalize_runner_name(coding_runner)
    elif injected_coding_runner is not None:
        coding_name = normalize_runner_name(infer_runner_kind(injected_coding_runner))
    elif env.recommended_runner is not None:
        coding_name = normalize_runner_name(env.recommended_runner)
    else:
        raise SoloPreconditionError(
            "No available coding runner detected. Pass an explicit runner "
            "(e.g. `codex`, `antigravity`, or `mock`) or install a supported CLI."
        )

    if coding_name == RunnerKind.ORCA.value:
        raise SoloPreconditionError(
            "Orca runner is not supported in L0 Solo mode; choose a headless runner."
        )

    review_name: str | None
    if skip_review:
        review_name = None
    elif review_runner is not None:
        review_name = normalize_runner_name(review_runner)
    elif injected_review_runner is not None:
        review_name = normalize_runner_name(infer_runner_kind(injected_review_runner))
    elif coding_name == RunnerKind.MOCK.value:
        review_name = RunnerKind.MOCK.value
    elif injected_coding_runner is not None:
        review_name = coding_name
    elif env.recommended_review_runner is not None:
        review_name = normalize_runner_name(env.recommended_review_runner)
    else:
        review_name = coding_name

    if review_name == RunnerKind.ORCA.value:
        raise SoloPreconditionError(
            "Independent review cannot use 'orca'; choose a headless review runner."
        )
    return coding_name, review_name


def resolve_solo_verify(
    *,
    verify_cmd: str | None,
    verify_cmd_source: str | None = None,
    skip_verify: bool = False,
    env: DetectedSoloEnvironment,
    reject_blank_explicit: bool = False,
) -> tuple[str | None, str]:
    """Single source of truth for resolving `(verify_cmd, verify_cmd_source)` in L0 Solo."""
    if skip_verify:
        return None, "none"
    if verify_cmd is not None:
        cleaned = verify_cmd.strip() or None
        if cleaned is None:
            if reject_blank_explicit:
                raise SoloPreconditionError(
                    "`--verify` command cannot be empty; use `--no-verify` to skip verification."
                )
            return None, "none"
        source = (verify_cmd_source or "cli").strip() or "cli"
        return cleaned, source
    if env.explicit_verify_cmd:
        return env.explicit_verify_cmd, ".forgecruise/config.yaml"
    if env.recommended_verify is not None:
        return env.recommended_verify.command, env.recommended_verify.source
    return None, "none"


def runner_requires_consent(
    runner_name: str | None,
    capabilities: dict[str, RunnerCapabilities],
    runner_instance: AgentRunner | None = None,
) -> bool:
    """Single source of truth for checking whether a Solo runner requires explicit user consent."""
    if runner_name is None:
        return False
    canonical = normalize_runner_name(runner_name)
    if canonical == RunnerKind.ANTIGRAVITY.value:
        return True
    if runner_instance is not None and getattr(runner_instance, "requires_explicit_consent", False):
        return True
    caps = capabilities.get(canonical)
    return bool(caps is not None and caps.requires_explicit_consent)


@dataclass(frozen=True)
class SoloTrustAssessment:
    """Unified evaluation of Solo trust-record match, repo-verify risk, and runner consent."""

    matched_record: SoloTrustRecord | None
    trust_matched: bool
    is_repo_sourced_verify: bool
    needs_runner_consent: bool


def evaluate_solo_trust_requirement(
    *,
    repo_common_dir: Path,
    trust_record: SoloTrustRecord | None,
    capabilities: dict[str, RunnerCapabilities],
    coding_runner: str,
    review_runner: str | None,
    verify_cmd: str | None,
    verify_cmd_source: str,
    verify_config_fingerprint: str,
    coding_instance: AgentRunner | None = None,
    review_instance: AgentRunner | None = None,
) -> SoloTrustAssessment:
    """Single source of truth for evaluating Solo trust and runner-consent requirements."""
    trust_matched = trust_record is not None and trust_record.matches(
        repo_common_dir=repo_common_dir,
        verify_cmd_source=verify_cmd_source,
        verify_cmd=verify_cmd,
        verify_config_fingerprint=verify_config_fingerprint,
        coding_runner=coding_runner,
        review_runner=review_runner,
    )
    needs_consent = runner_requires_consent(
        coding_runner, capabilities, coding_instance
    ) or runner_requires_consent(review_runner, capabilities, review_instance)
    is_repo_verify = (
        verify_cmd is not None and verify_cmd_source not in UNTRUSTED_FREE_VERIFY_SOURCES
    )
    return SoloTrustAssessment(
        matched_record=trust_record if trust_matched else None,
        trust_matched=trust_matched,
        is_repo_sourced_verify=is_repo_verify,
        needs_runner_consent=needs_consent,
    )


def merge_solo_protected_paths(
    env: DetectedSoloEnvironment,
    extra_protected: Sequence[str] = (),
    *,
    ignore_invalid: bool = False,
) -> list[str]:
    """Combine Solo default protected paths with explicit repo config and CLI overrides."""
    raw_items = [
        *SOLO_DEFAULT_PROTECTED_PATHS,
        *(env.explicit_protected_paths or ()),
        *extra_protected,
    ]
    result: list[str] = []
    seen: set[str] = set()
    for raw in raw_items:
        if not raw or not raw.strip():
            continue
        try:
            validated = validate_relative_repo_path(raw)
        except ValueError:
            if ignore_invalid:
                continue
            raise
        if validated not in seen:
            seen.add(validated)
            result.append(validated)
    return result


def _derive_title_and_slug(goal: str, explicit_title: str | None, task_id: str) -> tuple[str, str]:
    if explicit_title is not None and explicit_title.strip():
        title = explicit_title.strip()
    else:
        first_line = next(
            (line.strip().lstrip("#").strip() for line in goal.splitlines() if line.strip()),
            "",
        )
        title = first_line[:120] if first_line else f"Solo task {task_id}"
    slug = _SLUG_SANITIZE_RE.sub("-", title.lower()).strip("-")[:48] or task_id.lower()
    return title, slug


def _dedupe_validated_paths(paths: Sequence[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for raw in paths:
        if not raw or not raw.strip():
            continue
        validated = validate_relative_repo_path(raw)
        if validated not in seen:
            seen.add(validated)
            result.append(validated)
    return result


def _clamp_request_timeout(timeout_sec: float | None) -> int | None:
    if timeout_sec is None:
        return None
    return max(30, min(7200, int(round(timeout_sec))))


def _is_python_verify_cmd(verify_cmd: str) -> bool:
    return _PYTHON_VERIFY_CMD_RE.search(verify_cmd) is not None


_CODING_ERROR_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "Coding runner authentication error",
        (
            "401",
            "403",
            "unauthorized",
            "forbidden",
            "authentication",
            "invalid api key",
            "bad credentials",
            "login required",
        ),
    ),
    (
        "Coding runner missing dependency or binary",
        (
            "not found in path",
            "no such file or directory",
            "command not found",
            "missing dependency",
        ),
    ),
    (
        "Coding runner CLI incompatibility error",
        (
            "unsupported",
            "unrecognized option",
            "unknown option",
            "invalid option",
            "cli",
            "incompatib",
        ),
    ),
)


def _classify_coding_error(exc: Exception, *, timed_out: bool, cancelled: bool) -> str:
    if cancelled:
        return f"Coding cancelled by stop signal: {exc}"
    if timed_out or isinstance(exc, RunnerTimeoutError):
        return f"Coding timed out: {exc}"
    detail = str(exc).strip() or type(exc).__name__
    lower = detail.lower()
    if isinstance(exc, FileNotFoundError):
        return f"Coding runner missing dependency or binary: {detail}"
    for label, tokens in _CODING_ERROR_PATTERNS:
        if any(tok in lower for tok in tokens):
            return f"{label}: {detail}"
    if isinstance(exc, (RunnerExecutionError, OSError)):
        return f"Coding runner infrastructure error: {detail}"
    return f"Coding runner failed: {detail}"


def _is_worktree_clean(sandbox: WorkspaceSandbox, worktree_path: Path) -> bool:
    if isinstance(sandbox, GitWorktreeSandbox):
        return (
            sandbox._run_git(
                ["status", "--porcelain", "--ignored=matching", "--untracked-files=all"],
                cwd=worktree_path,
                check=True,
            ).stdout
            == ""
        )
    return True


def _run_verify_isolated(
    sandbox: WorkspaceSandbox,
    worktree_path: Path,
    verify_cmd: str,
    *,
    stop_event: threading.Event | None,
    cache_dir: Path,
) -> CommandExecutionResult:
    if isinstance(sandbox, GitWorktreeSandbox):
        return sandbox.run_verify_with_cache(
            worktree_path,
            verify_cmd,
            cache_dir=cache_dir,
            stop_event=stop_event,
        )
    return sandbox.run_verify(worktree_path, verify_cmd, stop_event=stop_event)


def _local_branch_exists(sandbox: WorkspaceSandbox, branch_name: str) -> bool:
    try:
        sandbox.resolve_local_branch_sha(branch_name)
        return True
    except WorkspaceError:
        return False


def _check_worktree_branch_attached(
    sandbox: WorkspaceSandbox,
    worktree_path: Path,
    branch_name: str,
) -> tuple[bool, str]:
    expected_ref = f"refs/heads/{branch_name}"
    if isinstance(sandbox, GitWorktreeSandbox):
        try:
            actual_ref = sandbox.get_symbolic_head_ref(worktree_path)
        except (WorkspaceError, OSError) as exc:
            return False, f"Failed to inspect worktree symbolic HEAD for {expected_ref!r}: {exc}"
        if actual_ref is None:
            return False, f"Worktree HEAD is detached; expected symbolic branch {expected_ref!r}."
        if actual_ref != expected_ref:
            return (
                False,
                f"Worktree switched to {actual_ref!r}; expected symbolic branch {expected_ref!r}.",
            )
    return True, ""


def _check_candidate_commit_integrity(
    sandbox: WorkspaceSandbox,
    worktree_path: Path,
    *,
    branch_name: str,
    base_sha: str,
    expected_head_sha: str | None = None,
) -> tuple[bool, str]:
    attached_ok, attached_reason = _check_worktree_branch_attached(
        sandbox, worktree_path, branch_name
    )
    if not attached_ok:
        return False, attached_reason
    try:
        actual_branch_sha = sandbox.resolve_local_branch_sha(branch_name)
    except (WorkspaceError, OSError) as exc:
        return False, f"Candidate branch {branch_name!r} could not be resolved: {exc}"
    if expected_head_sha is not None and actual_branch_sha != expected_head_sha:
        return (
            False,
            f"Candidate branch {branch_name!r} points to {actual_branch_sha[:12]}, "
            f"expected committed HEAD {expected_head_sha[:12]}.",
        )
    if not sandbox.is_local_ancestor(base_sha, branch_name):
        return (
            False,
            f"Candidate history rewrite detected: base commit {base_sha[:12]} is no longer "
            f"an ancestor of {branch_name!r} ({actual_branch_sha[:12]}).",
        )
    return True, ""


def _ensure_owner_rwx_dir(path: Path) -> None:
    st = os.lstat(path)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        return
    mode = stat.S_IMODE(st.st_mode)
    desired = mode | stat.S_IRWXU
    if desired != mode:
        os.chmod(path, desired)


def _safe_remove_task_cache(store: SoloStore, task_id: str) -> None:
    """Safely remove `<repo-state>/caches/<task_id>` without recursive directory helpers."""
    normalized = normalize_solo_task_id(task_id)
    cache_dir = store.task_cache_dir(normalized, create=False)
    if cache_dir.is_symlink():
        raise SoloLandingError(f"Refusing to remove symlinked task cache directory: {cache_dir}")
    if not cache_dir.exists():
        return

    resolved_caches_root = store.caches_dir.resolve(strict=True)
    resolved_cache = cache_dir.resolve(strict=True)
    if not resolved_cache.is_dir():
        raise SoloLandingError(f"Task cache path is not a directory: {resolved_cache}")
    if resolved_cache.parent != resolved_caches_root:
        raise SoloLandingError(
            f"Refusing to remove task cache {resolved_cache}: not a direct child of "
            f"{resolved_caches_root}"
        )
    if resolved_cache.is_relative_to(store.repo_root.resolve()):
        raise SoloLandingError(f"Refusing to remove task cache inside repository: {resolved_cache}")

    _ensure_owner_rwx_dir(resolved_cache)
    for dirpath, dirnames, _filenames in os.walk(resolved_cache, topdown=True, followlinks=False):
        current = Path(dirpath)
        for dname in dirnames:
            _ensure_owner_rwx_dir(current / dname)

    for dirpath, dirnames, filenames in os.walk(resolved_cache, topdown=False, followlinks=False):
        current = Path(dirpath)
        for fname in filenames:
            os.unlink(current / fname)
        for dname in dirnames:
            sub = current / dname
            if sub.is_symlink():
                os.unlink(sub)
            else:
                os.rmdir(sub)
    os.rmdir(resolved_cache)


def _detect_tree_oid_stagnation(
    *,
    round_num: int,
    current_tree_oid: str,
    base_tree_oid: str,
    last_committed_tree_oid: str | None,
    seen_tree_oids: dict[str, int],
) -> str | None:
    """Return a deterministic stagnation reason if an autofix commit reverted or oscillated."""
    if current_tree_oid == base_tree_oid:
        return (
            f"Stagnation guard tripped: Auto-Fix round {round_num} reverted all changes "
            f"back to base tree {base_tree_oid[:12]}."
        )
    if last_committed_tree_oid is not None and current_tree_oid == last_committed_tree_oid:
        return (
            f"Stagnation guard tripped: Auto-Fix round {round_num} produced an empty or "
            f"tree-equivalent commit (tree OID {current_tree_oid[:12]} unchanged)."
        )
    if current_tree_oid in seen_tree_oids:
        prior_round = seen_tree_oids[current_tree_oid]
        return (
            f"Stagnation guard tripped: Auto-Fix round {round_num} reverted worktree to "
            f"prior tree OID {current_tree_oid[:12]} from round {prior_round} "
            "(A -> B -> A oscillation)."
        )
    return None


def _is_prior_ledger_closed(
    *,
    round_num: int,
    frozen_ledger: Sequence[ReviewFinding],
    blocking: Sequence[ReviewFinding],
    rev_res: ReviewResult,
) -> bool:
    prior_ids = {f.id for f in frozen_ledger} | {
        f.origin_finding_id for f in frozen_ledger if f.origin_finding_id
    }
    prior_fps = {normalize_finding_fingerprint(f) for f in frozen_ledger}
    still_open = any(
        (f.origin_finding_id in prior_ids) or (normalize_finding_fingerprint(f) in prior_fps)
        for f in blocking
    )
    return bool(round_num >= 1 and frozen_ledger and rev_res.ledger_resolutions and not still_open)


class _ProgressEmitter:
    """Thread-safe progress transition and optional background heartbeat dispatcher."""

    def __init__(
        self,
        callback: SoloProgressCallback | None,
        *,
        task_id: str,
        start_monotonic: float,
        heartbeat_interval_sec: float | None,
    ) -> None:
        self._callback = callback
        self._task_id = task_id
        self._start = start_monotonic
        self._heartbeat_sec = (
            heartbeat_interval_sec
            if heartbeat_interval_sec is not None and heartbeat_interval_sec > 0
            else None
        )
        self._lock = threading.Lock()

    def elapsed_ms(self) -> int:
        return max(0, int((time.monotonic() - self._start) * 1000))

    def emit(
        self,
        phase: str,
        message: str,
        *,
        round_num: int = 0,
        status: SoloTaskStatus | None = None,
        head_sha: str | None = None,
        is_heartbeat: bool = False,
    ) -> None:
        if self._callback is None:
            return
        event = SoloProgressEvent(
            task_id=self._task_id,
            phase=phase,
            message=message,
            round_num=round_num,
            status=status,
            head_sha=head_sha,
            elapsed_ms=self.elapsed_ms(),
            is_heartbeat=is_heartbeat,
        )
        with self._lock, contextlib.suppress(Exception):
            self._callback(event)

    @contextlib.contextmanager
    def stage_guard(
        self,
        *,
        phase: str,
        round_num: int,
        head_sha: str | None,
        caller_stop_event: threading.Event | None,
        timeout_sec: float,
    ) -> Iterator[tuple[threading.Event, threading.Event]]:
        stage_timed_out = threading.Event()
        stage_done = threading.Event()
        combined = combine_stop_events(caller_stop_event, stage_timed_out)
        assert combined is not None

        timer: threading.Timer | None = None
        if timeout_sec <= 0:
            stage_timed_out.set()
        else:
            timer = threading.Timer(timeout_sec, stage_timed_out.set)
            timer.daemon = True
            timer.start()

        hb_thread: threading.Thread | None = None
        if self._callback is not None and self._heartbeat_sec is not None:
            interval = self._heartbeat_sec

            def _heartbeat_loop() -> None:
                while not stage_done.wait(interval):
                    self.emit(
                        phase,
                        f"{phase} in progress ({self.elapsed_ms() // 1000}s elapsed)",
                        round_num=round_num,
                        head_sha=head_sha,
                        is_heartbeat=True,
                    )

            hb_thread = threading.Thread(
                target=_heartbeat_loop,
                name=f"solo-hb-{self._task_id}-{phase}",
                daemon=True,
            )
            hb_thread.start()

        try:
            yield combined, stage_timed_out
        finally:
            stage_done.set()
            if timer is not None:
                timer.cancel()
            if hb_thread is not None:
                hb_thread.join(timeout=0.5)


@dataclass
class _SoloLoopState:
    """Mutable execution state carried across Solo frozen-commit loop stages."""

    store: SoloStore
    options: SoloRunOptions
    repo_root: Path
    sandbox: WorkspaceSandbox
    coding_inst: AgentRunner
    review_orchestrator: ReviewOrchestrator | None
    review_policy: ReviewPolicyConfig
    spec: SpecContract
    emitter: _ProgressEmitter
    stop_event: threading.Event | None
    task_id: str
    title: str
    branch_name: str
    base_sha: str
    base_tree_oid: str
    worktree_path: Path
    task_cache_dir: Path
    verify_cmd: str | None
    authorized_protected_paths: list[str]
    is_simulated: bool
    total_deadline: float
    record: SoloTaskRecord

    round_num: int = 0
    head_sha: str = ""
    committed_snapshot: str = ""
    changed_files: list[str] = field(default_factory=list)
    prev_head_sha: str | None = None
    frozen_ledger: list[ReviewFinding] = field(default_factory=list)
    round_blocking_counts: list[int] = field(default_factory=list)
    round_fingerprints: list[set[str]] = field(default_factory=list)
    round_prior_ledger_closed: list[bool] = field(default_factory=list)
    seen_tree_oids: dict[str, int] = field(default_factory=dict)
    last_committed_tree_oid: str | None = None
    last_verify_fp: str | None = None
    coding_session_ref: str | None = None
    prior_findings_for_autofix: list[ReviewFinding] = field(default_factory=list)
    verify_failure_for_autofix: str = ""
    review_rounds: int = 0
    completed_autofix_rounds: int = 0

    def remaining_total_sec(self) -> float:
        return self.total_deadline - time.monotonic()

    def is_stopped(self) -> bool:
        return bool(self.stop_event is not None and self.stop_event.is_set())

    def save(self, **updates: Any) -> SoloTaskRecord:
        updates.setdefault("duration_ms", self.emitter.elapsed_ms())
        self.record = self.store.save_task(self.record.model_copy(update=updates))
        return self.record

    def finish(self, **updates: Any) -> SoloTaskRecord:
        final = self.save(**updates)
        self.emitter.emit(
            "done",
            final.failure_reason or f"Solo task {self.task_id} finished with {final.status.value}.",
            round_num=final.autofix_rounds,
            status=final.status,
            head_sha=final.head_sha,
        )
        return final

    def finish_attention(self, reason: str, **extra: Any) -> SoloTaskRecord:
        updates: dict[str, Any] = {
            "status": SoloTaskStatus.NEEDS_ATTENTION,
            "head_sha": self.head_sha,
            "review_rounds": self.review_rounds,
            "autofix_rounds": self.completed_autofix_rounds,
            "failure_reason": reason,
            **extra,
        }
        return self.finish(**updates)


class SoloTaskRunner:
    """Pure, zero-pollution, fail-closed L0 Solo frozen-commit quality loop runner."""

    def __init__(
        self,
        store: SoloStore,
        *,
        sandbox: WorkspaceSandbox | None = None,
        coding_runner: AgentRunner | None = None,
        review_runner: AgentRunner | None = None,
        progress_callback: SoloProgressCallback | None = None,
        detect_env_fn: Callable[..., DetectedSoloEnvironment] | None = None,
    ) -> None:
        self.store = store
        self._injected_sandbox = sandbox
        self._injected_coding_runner = coding_runner
        self._injected_review_runner = review_runner
        self._progress_callback = progress_callback
        self._detect_env_fn = detect_env_fn or detect_solo_environment

    def _resolve_runner_names(
        self,
        options: SoloRunOptions,
        env: DetectedSoloEnvironment,
    ) -> tuple[str, str | None]:
        return resolve_solo_runners(
            coding_runner=options.coding_runner,
            review_runner=options.review_runner,
            env=env,
            skip_review=options.skip_review,
            injected_coding_runner=self._injected_coding_runner,
            injected_review_runner=self._injected_review_runner,
        )

    def _enforce_trust_gates(
        self,
        *,
        options: SoloRunOptions,
        env: DetectedSoloEnvironment,
        coding_runner_name: str,
        review_runner_name: str | None,
        verify_cmd: str | None,
        verify_cmd_source: str,
        verify_config_fingerprint: str,
    ) -> bool:
        """Fail closed unless providers & repo-sourced verify commands are trusted."""
        assessment = evaluate_solo_trust_requirement(
            repo_common_dir=self.store.repo_common_dir,
            trust_record=(
                options.trust_record
                if options.trust_record is not None
                else self.store.load_trust()
            ),
            capabilities=env.runner_capabilities,
            coding_runner=coding_runner_name,
            review_runner=review_runner_name,
            verify_cmd=verify_cmd,
            verify_cmd_source=verify_cmd_source,
            verify_config_fingerprint=verify_config_fingerprint,
            coding_instance=self._injected_coding_runner,
            review_instance=self._injected_review_runner,
        )
        effective_consent = bool(options.explicit_runner_consent or assessment.trust_matched)
        if assessment.needs_runner_consent and not effective_consent:
            raise SoloTrustError(
                "Refusing to run auto-approving runner without explicit user consent "
                f"(coding_runner={coding_runner_name!r}, review_runner={review_runner_name!r}). "
                "Provide explicit consent or a matching SoloTrustRecord."
            )
        if assessment.is_repo_sourced_verify and not assessment.trust_matched:
            raise SoloTrustError(
                f"Refusing to execute unapproved repo-sourced verify_cmd {verify_cmd!r} "
                f"(source={verify_cmd_source!r}, fingerprint={verify_config_fingerprint[:12]}). "
                "Approve and persist a matching SoloTrustRecord or pass an explicit CLI "
                "verify_cmd / skip_verify=True."
            )
        return effective_consent

    def _instantiate_runners(
        self,
        *,
        options: SoloRunOptions,
        env: DetectedSoloEnvironment,
        coding_runner_name: str,
        review_runner_name: str | None,
        explicit_consent: bool,
    ) -> tuple[AgentRunner, AgentRunner | None]:
        def _build_one(
            name: str, *, for_review: bool, model: str | None, effort: ReasoningEffort | None
        ) -> AgentRunner:
            try:
                kind = RunnerKind(name)
            except ValueError as exc:
                raise SoloPreconditionError(f"Unsupported Solo runner {name!r}") from exc
            caps = env.runner_capabilities.get(kind.value)
            if kind != RunnerKind.MOCK and caps is not None:
                if not for_review and not caps.available:
                    raise SoloPreconditionError(
                        caps.error or f"Coding runner {kind.value!r} is unavailable."
                    )
                if for_review and not caps.supports_readonly_review:
                    raise SoloPreconditionError(
                        caps.error
                        or f"Review runner {kind.value!r} does not support read-only review."
                    )
            try:
                return build_runner(
                    kind,
                    model=model,
                    effort=effort,
                    coding_timeout_sec=_clamp_request_timeout(options.coding_timeout_sec),
                    review_timeout_sec=_clamp_request_timeout(options.review_timeout_sec),
                    capabilities=caps,
                    explicit_consent=explicit_consent,
                )
            except ConfigError as exc:
                raise SoloTrustError(str(exc)) from exc

        coding_inst = self._injected_coding_runner or _build_one(
            coding_runner_name,
            for_review=False,
            model=options.coding_model,
            effort=options.coding_effort,
        )

        review_inst: AgentRunner | None
        if options.skip_review or review_runner_name is None:
            review_inst = None
        elif self._injected_review_runner is not None:
            review_inst = self._injected_review_runner
        elif self._injected_coding_runner is not None and review_runner_name == coding_runner_name:
            review_inst = self._injected_coding_runner
        else:
            review_inst = _build_one(
                review_runner_name,
                for_review=True,
                model=options.review_model,
                effort=options.review_effort,
            )
        return coding_inst, review_inst

    def _run_coding_stage(self, st: _SoloLoopState) -> SoloTaskRecord | None:
        if st.is_stopped():
            return st.finish_attention("Cancelled by stop signal.")
        rem = st.remaining_total_sec()
        if rem <= 0:
            return st.finish_attention(
                f"Total wall-clock budget exhausted ({st.options.total_timeout_sec}s)."
            )

        is_autofix = st.round_num >= 1
        phase_name = "autofix" if is_autofix else "coding"
        before_snapshot: str | None = None
        if is_autofix:
            st.sandbox.clean_untracked_worktree_artifacts(st.worktree_path)
            before_snapshot = st.sandbox.snapshot_worktree_state(st.worktree_path)

        st.emitter.emit(
            phase_name,
            (
                f"Starting Auto-Fix round {st.round_num}/{st.options.max_autofix_rounds}."
                if is_autofix
                else f"Starting initial coding for {st.task_id}."
            ),
            round_num=st.round_num,
            status=SoloTaskStatus.RUNNING,
            head_sha=st.head_sha,
        )

        stage_timeout = min(st.options.coding_timeout_sec, rem)
        req = CodingRequest(
            run_id=st.task_id,
            spec=st.spec,
            worktree_path=st.worktree_path,
            base_sha=st.base_sha,
            round_num=st.round_num,
            is_autofix=is_autofix,
            prior_findings=list(st.prior_findings_for_autofix),
            verify_failure_output=st.verify_failure_for_autofix,
            session_ref=st.coding_session_ref,
            timeout_sec=_clamp_request_timeout(stage_timeout),
            model=st.spec.coding_model,
            effort=st.spec.coding_effort,
        )

        coding_res: CodingResult | None = None
        coding_exc: Exception | None = None
        with st.emitter.stage_guard(
            phase=phase_name,
            round_num=st.round_num,
            head_sha=st.head_sha,
            caller_stop_event=st.stop_event,
            timeout_sec=stage_timeout,
        ) as (stage_stop, stage_timed_out):
            try:
                coding_res = call_with_optional_stop_event(
                    st.coding_inst.run_coding, req, [], stop_event=stage_stop
                )
            except Exception as exc:
                coding_exc = exc

        cancelled = st.is_stopped()
        timed_out = stage_timed_out.is_set()
        if coding_exc is not None or cancelled or timed_out:
            if coding_exc is not None:
                reason = _classify_coding_error(
                    coding_exc, timed_out=timed_out, cancelled=cancelled
                )
            elif cancelled:
                reason = f"Cancelled by stop signal during {phase_name}."
            else:
                reason = (
                    f"{'Auto-Fix' if is_autofix else 'Coding'} stage exceeded "
                    f"wall-clock budget ({stage_timeout:.1f}s)."
                )
            return st.finish_attention(reason)

        assert coding_res is not None
        if coding_res.session_ref:
            st.coding_session_ref = coding_res.session_ref
        if is_autofix:
            st.completed_autofix_rounds = st.round_num

        ok, reason = _check_candidate_commit_integrity(
            st.sandbox, st.worktree_path, branch_name=st.branch_name, base_sha=st.base_sha
        )
        if not ok:
            return st.finish_attention(f"Refusing to commit candidate snapshot: {reason}")

        if (
            is_autofix
            and before_snapshot is not None
            and st.sandbox.snapshot_worktree_state(st.worktree_path) == before_snapshot
        ):
            return st.finish_attention(
                f"Stagnation guard tripped: Auto-Fix round {st.round_num} "
                "made zero worktree changes."
            )
        return None

    def _commit_and_check_stagnation(self, st: _SoloLoopState) -> SoloTaskRecord | None:
        st.emitter.emit(
            "commit",
            f"Committing frozen candidate snapshot (round {st.round_num}).",
            round_num=st.round_num,
            status=SoloTaskStatus.RUNNING,
            head_sha=st.head_sha,
        )
        commit_msg = (
            f"solo: {st.title} ({st.task_id})"
            if st.round_num == 0
            else f"fix: address solo feedback ({st.task_id} round {st.round_num})"
        )
        new_head_sha = st.sandbox.commit_all(st.worktree_path, commit_msg)
        ok, reason = _check_candidate_commit_integrity(
            st.sandbox,
            st.worktree_path,
            branch_name=st.branch_name,
            base_sha=st.base_sha,
            expected_head_sha=new_head_sha,
        )
        if not ok:
            return st.finish_attention(f"Candidate commit integrity check failed: {reason}")

        current_tree_oid = st.sandbox.get_tree_oid(st.worktree_path, "HEAD")
        if st.round_num == 0 and (
            new_head_sha == st.base_sha or current_tree_oid == st.base_tree_oid
        ):
            return st.finish(
                status=SoloTaskStatus.NO_CHANGES,
                no_changes=True,
                head_sha=st.base_sha,
                path_guard_status=SoloGateStatus.SKIPPED,
                existing_test_guard_status=SoloGateStatus.SKIPPED,
                review_status=SoloGateStatus.SKIPPED,
                verify_status=SoloGateStatus.SKIPPED,
                changed_files=[],
                added_test_files=[],
                touched_existing_test_files=[],
                verification_control_files=[],
                remaining_findings=[],
                review_rounds=st.review_rounds,
                autofix_rounds=st.completed_autofix_rounds,
                failure_reason=None,
            )

        if st.round_num >= 1:
            stagnation = _detect_tree_oid_stagnation(
                round_num=st.round_num,
                current_tree_oid=current_tree_oid,
                base_tree_oid=st.base_tree_oid,
                last_committed_tree_oid=st.last_committed_tree_oid,
                seen_tree_oids=st.seen_tree_oids,
            )
            if stagnation is not None:
                return st.finish_attention(stagnation, head_sha=new_head_sha)

        st.seen_tree_oids[current_tree_oid] = st.round_num
        st.last_committed_tree_oid = current_tree_oid
        st.head_sha = new_head_sha
        st.committed_snapshot = st.sandbox.snapshot_worktree_state(st.worktree_path)
        st.save(
            head_sha=st.head_sha,
            path_guard_status=SoloGateStatus.PENDING,
            existing_test_guard_status=SoloGateStatus.PENDING,
            review_status=SoloGateStatus.PENDING,
            verify_status=SoloGateStatus.PENDING,
            autofix_rounds=st.completed_autofix_rounds,
            review_rounds=st.review_rounds,
        )
        return None

    def _run_guards_stage(self, st: _SoloLoopState) -> SoloTaskRecord | None:
        st.emitter.emit(
            "path_guard",
            f"Checking path boundaries on {st.head_sha[:12]}.",
            round_num=st.round_num,
            status=SoloTaskStatus.RUNNING,
            head_sha=st.head_sha,
        )
        boundary = st.sandbox.check_path_boundaries(st.worktree_path, st.base_sha, st.spec)
        changed_files = list(boundary.changed_files)
        if not boundary.passed:
            return st.finish(
                status=SoloTaskStatus.BOUNDARY_BLOCKED,
                head_sha=st.head_sha,
                path_guard_status=SoloGateStatus.BLOCKED,
                existing_test_guard_status=SoloGateStatus.PENDING,
                review_status=SoloGateStatus.PENDING,
                verify_status=SoloGateStatus.PENDING,
                changed_files=changed_files,
                review_rounds=st.review_rounds,
                autofix_rounds=st.completed_autofix_rounds,
                failure_reason=boundary.reason or "Path boundary violation.",
            )

        st.emitter.emit(
            "test_guard",
            f"Inspecting test and verification control changes on {st.head_sha[:12]}.",
            round_num=st.round_num,
            status=SoloTaskStatus.RUNNING,
            head_sha=st.head_sha,
        )
        name_status = st.sandbox.get_diff_name_status(st.worktree_path, st.base_sha, st.head_sha)
        if not changed_files:
            changed_files = sorted({path for _status, path in name_status})
        tamper = evaluate_test_tamper_guard(
            name_status,
            authorized_protected_paths=st.authorized_protected_paths,
            authorize_all=st.options.authorize_test_tamper,
        )
        if not tamper.passed:
            return st.finish(
                status=SoloTaskStatus.TEST_TAMPER_BLOCKED,
                head_sha=st.head_sha,
                path_guard_status=SoloGateStatus.PASSED,
                existing_test_guard_status=SoloGateStatus.BLOCKED,
                review_status=SoloGateStatus.PENDING,
                verify_status=SoloGateStatus.PENDING,
                changed_files=changed_files,
                added_test_files=tamper.added_test_files,
                touched_existing_test_files=tamper.touched_existing_test_files,
                verification_control_files=tamper.verification_control_files,
                review_rounds=st.review_rounds,
                autofix_rounds=st.completed_autofix_rounds,
                failure_reason=tamper.reason,
            )

        st.changed_files = changed_files
        st.save(
            head_sha=st.head_sha,
            path_guard_status=SoloGateStatus.PASSED,
            existing_test_guard_status=SoloGateStatus.PASSED,
            changed_files=changed_files,
            added_test_files=tamper.added_test_files,
            touched_existing_test_files=tamper.touched_existing_test_files,
            verification_control_files=tamper.verification_control_files,
        )
        # Scrub untracked/gitignored files AFTER guards so Review/Verify see only frozen head_sha.
        st.sandbox.clean_untracked_worktree_artifacts(st.worktree_path)
        return None

    def _run_review_stage(self, st: _SoloLoopState) -> tuple[SoloTaskRecord | None, bool]:
        """Run Step 5 review. Returns `(terminal_record, should_continue_autofix)`."""
        if st.review_orchestrator is None:
            st.save(
                review_status=SoloGateStatus.SKIPPED,
                remaining_findings=[],
                review_rounds=st.review_rounds,
                autofix_rounds=st.completed_autofix_rounds,
            )
            return None, False

        if st.is_stopped():
            return st.finish_attention("Cancelled by stop signal before review."), False
        rem = st.remaining_total_sec()
        if rem <= 0:
            return st.finish_attention(
                f"Total wall-clock budget exhausted before review "
                f"({st.options.total_timeout_sec}s)."
            ), False

        st.emitter.emit(
            "review",
            f"Running 0-Lessons independent review on {st.head_sha[:12]} (round {st.round_num}).",
            round_num=st.round_num,
            status=SoloTaskStatus.RUNNING,
            head_sha=st.head_sha,
        )
        diff_text, diff_files = st.sandbox.get_diff_between(
            st.worktree_path, st.base_sha, st.head_sha
        )
        stage_timeout = min(st.options.review_timeout_sec, rem)
        review_spec = st.spec.model_copy(
            update={"review_timeout_sec": _clamp_request_timeout(stage_timeout)}
        )

        rev_res: ReviewResult | None = None
        rev_exc: Exception | None = None
        with st.emitter.stage_guard(
            phase="review",
            round_num=st.round_num,
            head_sha=st.head_sha,
            caller_stop_event=st.stop_event,
            timeout_sec=stage_timeout,
        ) as (review_stop, review_timed_out):
            try:
                rev_res = st.review_orchestrator.execute_review(
                    run_id=st.task_id,
                    spec=review_spec,
                    worktree_path=st.worktree_path,
                    base_sha=st.base_sha,
                    head_sha=st.head_sha,
                    round_num=st.round_num,
                    diff_text=diff_text,
                    changed_files=st.changed_files or diff_files,
                    stage="solo",
                    prev_head_sha=st.prev_head_sha,
                    prior_findings=st.frozen_ledger,
                    stop_event=review_stop,
                )
            except Exception as exc:
                rev_exc = exc

        st.review_rounds += 1
        cancelled = st.is_stopped()
        timed_out = review_timed_out.is_set()
        if rev_exc is not None or cancelled or timed_out:
            if isinstance(rev_exc, ReadOnlyReviewViolationError):
                reason = f"Read-only review violation: {rev_exc}"
            elif rev_exc is not None:
                reason = f"Independent review failed: {rev_exc}"
            elif cancelled:
                reason = "Independent review cancelled by stop signal."
            else:
                reason = f"Independent review exceeded wall-clock budget ({stage_timeout:.1f}s)."
            return st.finish_attention(reason, review_status=SoloGateStatus.FAILED), False

        assert rev_res is not None
        if rev_res.completion_status != ReviewCompletionStatus.COMPLETE:
            diag = (
                rev_res.incomplete_reason
                or rev_res.summary
                or (
                    f"Independent review returned non-complete status "
                    f"'{rev_res.completion_status.value}'."
                )
            )
            return st.finish_attention(
                diag,
                review_status=SoloGateStatus.FAILED,
                remaining_findings=list(rev_res.findings),
            ), False

        blocking = build_issue_ledger(rev_res.findings)
        prior_closed = _is_prior_ledger_closed(
            round_num=st.round_num,
            frozen_ledger=st.frozen_ledger,
            blocking=blocking,
            rev_res=rev_res,
        )
        st.prev_head_sha = st.head_sha
        st.frozen_ledger = blocking
        st.round_blocking_counts.append(len(blocking))
        st.round_fingerprints.append({normalize_finding_fingerprint(f) for f in blocking})
        st.round_prior_ledger_closed.append(prior_closed)

        if blocking:
            if st.review_policy.enforce_monotonic_convergence:
                prog_ok, prog_reason = evaluate_convergence_progress(
                    st.round_blocking_counts,
                    st.round_fingerprints,
                    max_stagnant_rounds=st.review_policy.max_stagnant_rounds,
                    round_prior_ledger_closed=st.round_prior_ledger_closed,
                )
                if not prog_ok:
                    return st.finish_attention(
                        prog_reason,
                        review_status=SoloGateStatus.FAILED,
                        remaining_findings=blocking,
                    ), False

            if st.round_num >= st.options.max_autofix_rounds:
                titles = ", ".join(f.title for f in blocking[:3])
                return st.finish_attention(
                    f"Circuit breaker tripped after {st.round_num} autofix "
                    f"round(s); unresolved review findings: {titles}",
                    review_status=SoloGateStatus.FAILED,
                    remaining_findings=blocking,
                ), False

            if st.is_stopped():
                return st.finish_attention(
                    "Cancelled by stop signal before starting Auto-Fix.",
                    review_status=SoloGateStatus.FAILED,
                    remaining_findings=blocking,
                ), False

            st.prior_findings_for_autofix = blocking
            st.verify_failure_for_autofix = ""
            st.round_num += 1
            st.save(
                review_status=SoloGateStatus.FAILED,
                remaining_findings=blocking,
                review_rounds=st.review_rounds,
                autofix_rounds=st.completed_autofix_rounds,
            )
            return None, True

        st.save(
            review_status=SoloGateStatus.PASSED,
            remaining_findings=[],
            review_rounds=st.review_rounds,
            autofix_rounds=st.completed_autofix_rounds,
        )
        return None, False

    def _assert_branch_integrity(
        self, st: _SoloLoopState, *, expect_head: bool = True
    ) -> tuple[bool, str]:
        return _check_candidate_commit_integrity(
            st.sandbox,
            st.worktree_path,
            branch_name=st.branch_name,
            base_sha=st.base_sha,
            expected_head_sha=st.head_sha if expect_head else None,
        )

    def _run_verify_stage(self, st: _SoloLoopState) -> SoloTaskRecord | None:
        """Run Step 6 verification. Returns terminal record or None to continue Auto-Fix."""
        ok, reason = self._assert_branch_integrity(st)
        if st.verify_cmd is None:
            if not ok:
                return st.finish_attention(
                    f"Worktree branch integrity check failed before completion: {reason}",
                    verify_status=SoloGateStatus.SKIPPED,
                )
            return st.finish(
                status=SoloTaskStatus.SIMULATED
                if st.is_simulated
                else SoloTaskStatus.READY_UNVERIFIED,
                verify_status=SoloGateStatus.SKIPPED,
                failure_reason=None,
            )

        # 6a. Worktree cleanliness & frozen HEAD precheck
        if not ok:
            return st.finish_attention(
                f"Worktree cleanliness precheck failed before verify on "
                f"{st.head_sha[:12]}: {reason}",
                verify_status=SoloGateStatus.BLOCKED,
            )
        actual_head = st.sandbox.get_head_sha(st.worktree_path)
        if (
            actual_head != st.head_sha
            or st.sandbox.snapshot_worktree_state(st.worktree_path) != st.committed_snapshot
            or not _is_worktree_clean(st.sandbox, st.worktree_path)
        ):
            return st.finish_attention(
                f"Worktree cleanliness precheck failed before verify on "
                f"{st.head_sha[:12]} (actual HEAD {actual_head[:12]}).",
                verify_status=SoloGateStatus.BLOCKED,
            )

        # 6b. Python import-origin precheck (when applicable)
        if _is_python_verify_cmd(st.verify_cmd) and not st.options.allow_python_import_shadowing:
            hard_shadow = [
                w
                for w in check_python_import_shadowing(st.repo_root, worktree_path=st.worktree_path)
                if "shadow worktree imports" in w
            ]
            if hard_shadow:
                return st.finish_attention(
                    "Python import-origin precheck failed: " + "; ".join(hard_shadow),
                    verify_status=SoloGateStatus.BLOCKED,
                )

        if st.is_stopped():
            return st.finish_attention("Cancelled by stop signal before verification.")
        rem = st.remaining_total_sec()
        if rem <= 0:
            return st.finish_attention(
                f"Total wall-clock budget exhausted before verification "
                f"({st.options.total_timeout_sec}s)."
            )

        st.emitter.emit(
            "verify",
            f"Executing verification on frozen {st.head_sha[:12]}: {st.verify_cmd}",
            round_num=st.round_num,
            status=SoloTaskStatus.RUNNING,
            head_sha=st.head_sha,
        )
        stage_timeout = min(st.options.verify_timeout_sec, rem)
        cmd_res: CommandExecutionResult | None = None
        verify_exc: Exception | None = None
        with st.emitter.stage_guard(
            phase="verify",
            round_num=st.round_num,
            head_sha=st.head_sha,
            caller_stop_event=st.stop_event,
            timeout_sec=stage_timeout,
        ) as (verify_stop, verify_timed_out):
            try:
                cmd_res = _run_verify_isolated(
                    st.sandbox,
                    st.worktree_path,
                    st.verify_cmd,
                    stop_event=verify_stop,
                    cache_dir=st.task_cache_dir,
                )
            except Exception as exc:
                verify_exc = exc

        if verify_exc is not None:
            return st.finish_attention(
                f"Verification execution error: {verify_exc}", verify_status=SoloGateStatus.FAILED
            )

        assert cmd_res is not None
        cancelled, timed_out = st.is_stopped(), verify_timed_out.is_set()
        if cmd_res.succeeded and not cancelled and not timed_out:
            # Clean untracked verify artifacts without EVER calling commit_all().
            st.sandbox.clean_untracked_worktree_artifacts(st.worktree_path)
            post_ok, post_reason = self._assert_branch_integrity(st)
            if not post_ok:
                return st.finish_attention(
                    f"Verification mutated worktree branch or HEAD: {post_reason} "
                    "Refusing to mark candidate ready.",
                    verify_status=SoloGateStatus.FAILED,
                )
            if (
                st.sandbox.get_head_sha(st.worktree_path) != st.head_sha
                or st.sandbox.snapshot_worktree_state(st.worktree_path) != st.committed_snapshot
            ):
                return st.finish_attention(
                    "Verification mutated tracked files or HEAD in worktree; "
                    "refusing to mark candidate ready.",
                    verify_status=SoloGateStatus.FAILED,
                )
            return st.finish(
                status=SoloTaskStatus.SIMULATED if st.is_simulated else SoloTaskStatus.READY,
                verify_status=SoloGateStatus.PASSED,
                failure_reason=None,
            )

        if cancelled:
            return st.finish_attention(
                "Verification cancelled by stop signal.", verify_status=SoloGateStatus.FAILED
            )
        if timed_out or cmd_res.exit_code == 124:
            return st.finish_attention(
                f"Verification timed out ({stage_timeout:.1f}s): {st.verify_cmd}",
                verify_status=SoloGateStatus.FAILED,
            )

        failure_log = _format_local_verify_failure(cmd_res)
        verify_fp = _normalize_verify_failure_fingerprint(failure_log)
        if verify_fp and st.last_verify_fp is not None and verify_fp == st.last_verify_fp:
            return st.finish_attention(
                f"Verify stagnation guard tripped: identical verification failure repeated "
                f"across consecutive rounds (round {st.round_num}, fingerprint={verify_fp[:12]}).",
                verify_status=SoloGateStatus.FAILED,
            )
        st.last_verify_fp = verify_fp or None

        if st.round_num >= st.options.max_autofix_rounds:
            return st.finish_attention(
                f"Circuit breaker tripped: verification failed after {st.round_num} autofix "
                f"round(s) ({st.verify_cmd}, exit={cmd_res.exit_code}).",
                verify_status=SoloGateStatus.FAILED,
            )

        st.prior_findings_for_autofix = []
        st.verify_failure_for_autofix = failure_log
        st.round_num += 1
        st.save(verify_status=SoloGateStatus.FAILED)
        return None

    def run(
        self,
        options: SoloRunOptions,
        *,
        stop_event: threading.Event | None = None,
    ) -> SoloTaskRecord:
        """Execute the frozen-commit L0 Solo quality loop and return the persisted receipt."""
        start_monotonic = time.monotonic()
        cleaned_goal = options.goal.strip()
        if not cleaned_goal:
            raise SoloPreconditionError("Solo goal prompt cannot be empty.")
        if options.max_autofix_rounds < 0:
            raise SoloPreconditionError("max_autofix_rounds must be >= 0.")

        env = self._detect_env_fn(self.store.repo_root, explicit_branch=options.branch)
        if env.precondition_error is not None:
            raise SoloPreconditionError(env.precondition_error)
        if env.repo_root is None or env.base_branch is None or env.base_sha is None:
            raise SoloPreconditionError(
                f"Failed to resolve Git repository preconditions for {self.store.repo_root}."
            )

        repo_root = env.repo_root.resolve()
        base_branch = validate_git_branch_name(env.base_branch, field_name="base_branch")
        coding_runner_name, review_runner_name = self._resolve_runner_names(options, env)
        verify_cmd, verify_cmd_source = resolve_solo_verify(
            verify_cmd=options.verify_cmd,
            verify_cmd_source=options.verify_cmd_source,
            skip_verify=options.skip_verify,
            env=env,
        )
        verify_fp = compute_verify_config_fingerprint(
            repo_root, verify_cmd_source=verify_cmd_source, verify_cmd=verify_cmd
        )
        explicit_consent = self._enforce_trust_gates(
            options=options,
            env=env,
            coding_runner_name=coding_runner_name,
            review_runner_name=review_runner_name,
            verify_cmd=verify_cmd,
            verify_cmd_source=verify_cmd_source,
            verify_config_fingerprint=verify_fp,
        )
        coding_inst, review_inst = self._instantiate_runners(
            options=options,
            env=env,
            coding_runner_name=coding_runner_name,
            review_runner_name=review_runner_name,
            explicit_consent=explicit_consent,
        )
        is_simulated = (
            isinstance(coding_inst, MockRunner)
            or isinstance(review_inst, MockRunner)
            or coding_runner_name == RunnerKind.MOCK.value
            or review_runner_name == RunnerKind.MOCK.value
        )

        effective_protected_paths = merge_solo_protected_paths(env, options.protected_paths)
        allowed_paths = _dedupe_validated_paths(options.allowed_paths)
        authorized_protected_paths = _dedupe_validated_paths(options.authorized_protected_paths)

        sandbox: WorkspaceSandbox = self._injected_sandbox or GitWorktreeSandbox(
            repo_root,
            protected_paths=effective_protected_paths,
            worktrees_root=self.store.worktrees_dir,
            state_dir=self.store.state_dir,
            prepend_worktree_pythonpath=True,
            verify_timeout_sec=max(1, int(round(options.verify_timeout_sec))),
        )
        budgets: dict[str, int | float | str | bool | None] = {
            "coding_timeout_sec": options.coding_timeout_sec,
            "review_timeout_sec": options.review_timeout_sec,
            "verify_timeout_sec": options.verify_timeout_sec,
            "total_timeout_sec": options.total_timeout_sec,
        }

        task_lock: ProcessFileLock | None = None
        active_task_id: str | None = None
        try:
            with self.store.repo_lock(mode="solo_init"):
                base_sha = sandbox.resolve_local_branch_sha(base_branch)
                task_id = (
                    normalize_solo_task_id(options.task_id)
                    if options.task_id is not None
                    else self.store.next_task_id()
                )
                existing = self.store.get_task(task_id)
                if existing is not None:
                    raise SoloPreconditionError(
                        f"Solo task {task_id} already exists "
                        f"(status={existing.status.value!r}); refusing to overwrite existing "
                        "task receipt."
                    )
                title, slug = _derive_title_and_slug(cleaned_goal, options.title, task_id)
                branch_name = validate_git_branch_name(
                    options.branch_name or f"solo/{task_id.lower()}", field_name="branch_name"
                )
                candidate_lock = self.store.task_lock(task_id, mode="solo_run", skip_if_locked=True)
                candidate_lock.acquire()
                if candidate_lock.skipped:
                    raise SoloPreconditionError(
                        f"Solo task {task_id} lock is already held by another worker."
                    )
                task_lock = candidate_lock
                worktree_path = sandbox.create_new_worktree(task_id, branch_name, base_sha)
                record = self.store.save_task(
                    SoloTaskRecord(
                        task_id=task_id,
                        title=title,
                        status=SoloTaskStatus.RUNNING,
                        goal_sha256=compute_goal_sha256(cleaned_goal),
                        base_branch=base_branch,
                        base_sha=base_sha,
                        branch_name=branch_name,
                        head_sha=base_sha,
                        worktree_path=str(worktree_path),
                        coding_runner=coding_runner_name,
                        review_runner=review_runner_name,
                        verify_cmd=verify_cmd,
                        verify_cmd_source=verify_cmd_source,
                        verify_config_fingerprint=verify_fp,
                        allowed_paths=allowed_paths,
                        protected_paths=effective_protected_paths,
                        authorized_protected_paths=authorized_protected_paths,
                        max_autofix_rounds=options.max_autofix_rounds,
                        budgets=budgets,
                        is_simulated=is_simulated,
                    )
                )
                active_task_id = task_id

            emitter = _ProgressEmitter(
                self._progress_callback,
                task_id=task_id,
                start_monotonic=start_monotonic,
                heartbeat_interval_sec=options.heartbeat_interval_sec,
            )
            emitter.emit(
                "init",
                f"Prepared isolated worktree for {task_id} off {base_branch} ({base_sha[:12]}).",
                round_num=0,
                status=SoloTaskStatus.RUNNING,
                head_sha=base_sha,
            )

            spec = SpecContract(
                id=task_id,
                title=title,
                kind=options.kind,
                status=SpecStatus.ACTIVE,
                target_branch=base_branch,
                spec_review=False,
                spec_approved=True,
                allowed_paths=list(allowed_paths),
                authorized_protected_paths=list(authorized_protected_paths),
                verify_cmd=verify_cmd,
                coding_timeout_sec=_clamp_request_timeout(options.coding_timeout_sec),
                review_timeout_sec=_clamp_request_timeout(options.review_timeout_sec),
                coding_model=options.coding_model,
                coding_effort=options.coding_effort,
                review_model=options.review_model,
                review_effort=options.review_effort,
                slug=slug,
                body_markdown=cleaned_goal,
                file_path="",
            )
            review_policy = options.review_policy or ReviewPolicyConfig()
            review_orchestrator = (
                ReviewOrchestrator(
                    sandbox=sandbox,
                    runner=review_inst,
                    policy=review_policy,
                    review_timeout_sec=_clamp_request_timeout(options.review_timeout_sec),
                )
                if review_inst is not None
                else None
            )
            state = _SoloLoopState(
                store=self.store,
                options=options,
                repo_root=repo_root,
                sandbox=sandbox,
                coding_inst=coding_inst,
                review_orchestrator=review_orchestrator,
                review_policy=review_policy,
                spec=spec,
                emitter=emitter,
                stop_event=stop_event,
                task_id=task_id,
                title=title,
                branch_name=branch_name,
                base_sha=base_sha,
                base_tree_oid=sandbox.get_tree_oid(worktree_path, base_sha),
                worktree_path=worktree_path,
                task_cache_dir=self.store.task_cache_dir(task_id, create=True),
                verify_cmd=verify_cmd,
                authorized_protected_paths=authorized_protected_paths,
                is_simulated=is_simulated,
                total_deadline=(
                    start_monotonic + options.total_timeout_sec
                    if options.total_timeout_sec > 0
                    else start_monotonic
                ),
                record=record,
                head_sha=base_sha,
            )

            while True:
                if (res := self._run_coding_stage(state)) is not None:
                    return res
                if (res := self._commit_and_check_stagnation(state)) is not None:
                    return res
                if (res := self._run_guards_stage(state)) is not None:
                    return res
                res, continue_autofix = self._run_review_stage(state)
                if res is not None:
                    return res
                if continue_autofix:
                    continue
                if (res := self._run_verify_stage(state)) is not None:
                    return res
        except BaseException:
            if active_task_id is not None:
                with contextlib.suppress(Exception):
                    fresh = self.store.get_task(active_task_id)
                    if fresh is not None and fresh.status == SoloTaskStatus.RUNNING:
                        self.store.save_task(
                            fresh.model_copy(
                                update={
                                    "status": SoloTaskStatus.NEEDS_ATTENTION,
                                    "failure_reason": "Interrupted before completion",
                                    "duration_ms": max(
                                        0, int((time.monotonic() - start_monotonic) * 1000)
                                    ),
                                }
                            )
                        )
            raise
        finally:
            if task_lock is not None:
                task_lock.release()


class SoloLander:
    """Read-only diff inspection, fail-closed zero-drift ff-only landing, and safe drop."""

    def __init__(
        self,
        store: SoloStore,
        *,
        sandbox: WorkspaceSandbox | None = None,
    ) -> None:
        self.store = store
        self.sandbox: WorkspaceSandbox = sandbox or GitWorktreeSandbox(
            store.repo_root,
            protected_paths=list(SOLO_DEFAULT_PROTECTED_PATHS),
            worktrees_root=store.worktrees_dir,
            state_dir=store.state_dir,
        )

    def _cleanup_task_artifacts(
        self,
        record: SoloTaskRecord,
        *,
        expected_head_sha: str,
        allow_dirty: bool,
        force_branch_delete: bool,
    ) -> None:
        wt_path = (
            Path(record.worktree_path)
            if record.worktree_path
            else self.store.task_worktree_dir(record.task_id)
        )
        if wt_path.is_symlink() or wt_path.exists():
            self.sandbox.safe_cleanup_worktree(
                wt_path,
                expected_root=self.store.worktrees_dir,
                expected_branch=record.branch_name,
                expected_head_sha=expected_head_sha,
                allow_dirty=allow_dirty,
            )
        if _local_branch_exists(self.sandbox, record.branch_name):
            self.sandbox.delete_local_branch(record.branch_name, force=force_branch_delete)
        _safe_remove_task_cache(self.store, record.task_id)

    def diff(self, task_id: str, *, stat: bool = False) -> str:
        """Return read-only deterministic patch (or `--stat`) strictly on `base_sha..head_sha`."""
        normalized = normalize_solo_task_id(task_id)
        task = self.store.get_task(normalized)
        if task is None:
            raise SoloLandingError(f"Solo task {normalized} not found.")
        if task.no_changes or not task.head_sha or task.head_sha == task.base_sha:
            return ""

        diff_cwd = (
            Path(task.worktree_path)
            if task.worktree_path and Path(task.worktree_path).is_dir()
            else self.store.repo_root
        )
        try:
            return self.sandbox.get_patch_between(diff_cwd, task.base_sha, task.head_sha, stat=stat)
        except WorkspaceError as exc:
            raise SoloLandingError(
                f"Failed to compute diff for {normalized} "
                f"({task.base_sha[:12]}..{task.head_sha[:12]}): {exc}"
            ) from exc

    def _complete_post_merge_cleanup(self, record: SoloTaskRecord) -> SoloTaskRecord:
        """Idempotently clean worktree, temp branch, and task cache for a `MERGED` task."""
        target_sha = (record.merged_sha or record.head_sha or "").strip()
        if not target_sha or not self.sandbox.is_local_ancestor(target_sha, record.base_branch):
            raise SoloLandingError(
                f"Refusing cleanup for {record.task_id}: commit {target_sha!r} is not an "
                f"ancestor of local branch {record.base_branch!r}; worktree preserved."
            )

        try:
            self._cleanup_task_artifacts(
                record,
                expected_head_sha=target_sha,
                allow_dirty=False,
                force_branch_delete=False,
            )
        except (WorkspaceError, SoloLandingError, OSError) as exc:
            self.store.save_task(
                record.model_copy(
                    update={
                        "status": SoloTaskStatus.MERGED,
                        "merged_sha": target_sha,
                        "cleanup_pending": True,
                        "failure_reason": (
                            f"Merged at {target_sha[:12]}, but post-merge cleanup failed: {exc}. "
                            f"Re-run merge({record.task_id!r}) to finish cleanup."
                        ),
                    }
                )
            )
            raise SoloLandingError(
                f"Task {record.task_id} merged at {target_sha}, but post-merge cleanup failed: "
                f"{exc}. Re-run merge to complete cleanup."
            ) from exc

        return self.store.save_task(
            record.model_copy(
                update={
                    "status": SoloTaskStatus.MERGED,
                    "merged_sha": target_sha,
                    "cleanup_pending": False,
                    "failure_reason": None,
                }
            )
        )

    def merge(
        self,
        task_id: str,
        *,
        accept_unverified: bool = False,
    ) -> SoloTaskRecord:
        """Fail-closed zero-drift `ff-only` landing with two-phase `MERGING -> MERGED` recovery."""
        normalized = normalize_solo_task_id(task_id)
        with self.store.repo_lock(mode="solo_merge"):
            task = self.store.get_task(normalized)
            if task is None:
                raise SoloLandingError(f"Solo task {normalized} not found.")
            if self.store.is_task_lock_held(normalized):
                raise SoloLandingError(
                    f"Refusing to merge active task {normalized}: per-task lock is held."
                )

            if task.status == SoloTaskStatus.MERGED and task.cleanup_pending:
                with self.store.task_lock(
                    normalized, mode="solo_merge_cleanup", skip_if_locked=True
                ) as cleanup_lock:
                    if cleanup_lock.skipped:
                        raise SoloLandingError(
                            f"Refusing cleanup for {normalized}: per-task lock is held."
                        )
                    return self._complete_post_merge_cleanup(task)

            if task.is_simulated or task.status == SoloTaskStatus.SIMULATED:
                raise SoloLandingError(
                    f"Refusing to merge simulated task {normalized}: MockRunner runs are never "
                    "mergeable."
                )
            if task.status == SoloTaskStatus.READY_UNVERIFIED:
                if not accept_unverified:
                    raise SoloLandingError(
                        f"Refusing to merge unverified task {normalized}: verification was "
                        "skipped. Pass accept_unverified=True (`--accept-unverified`) to land."
                    )
            elif task.status != SoloTaskStatus.READY:
                raise SoloLandingError(
                    f"Refusing to merge task {normalized} in status '{task.status.value}': "
                    "only 'ready' (or 'ready_unverified' with accept_unverified=True) can be "
                    "landed."
                )

            if task.no_changes or not task.head_sha or task.head_sha == task.base_sha:
                raise SoloLandingError(
                    f"Refusing to merge task {normalized}: no committed changes to land."
                )
            gate_checks: tuple[tuple[str, SoloGateStatus, set[SoloGateStatus]], ...] = (
                ("path guard", task.path_guard_status, {SoloGateStatus.PASSED}),
                ("existing-test guard", task.existing_test_guard_status, {SoloGateStatus.PASSED}),
                ("review", task.review_status, {SoloGateStatus.PASSED, SoloGateStatus.SKIPPED}),
            )
            for label, gate_val, allowed in gate_checks:
                if gate_val not in allowed:
                    raise SoloLandingError(
                        f"Refusing to merge task {normalized}: {label} status is "
                        f"'{gate_val.value}'."
                    )
            if task.status == SoloTaskStatus.READY and task.verify_status != SoloGateStatus.PASSED:
                raise SoloLandingError(
                    f"Refusing to merge task {normalized}: verify status is "
                    f"'{task.verify_status.value}'."
                )

            ok, reason = self.sandbox.check_local_ff_landing_preconditions(
                base_branch=task.base_branch,
                expected_base_sha=task.base_sha,
                branch_name=task.branch_name,
                expected_head_sha=task.head_sha,
            )
            if not ok:
                raise SoloLandingError(
                    f"Cannot fast-forward land {normalized} onto {task.base_branch!r}: {reason} "
                    f"Worktree and branch {task.branch_name!r} remain intact."
                )

            with self.store.task_lock(
                normalized, mode="solo_merge", skip_if_locked=True
            ) as merge_lock:
                if merge_lock.skipped:
                    raise SoloLandingError(
                        f"Refusing to merge active task {normalized}: per-task lock is held."
                    )

                merging = self.store.save_task(
                    task.model_copy(
                        update={
                            "status": SoloTaskStatus.MERGING,
                            "landing_intent": "ff-only",
                            "failure_reason": None,
                        }
                    )
                )
                try:
                    landed_sha = self.sandbox.execute_local_ff_merge(
                        base_branch=task.base_branch,
                        expected_base_sha=task.base_sha,
                        expected_head_sha=task.head_sha,
                    )
                except Exception as exc:
                    if self.sandbox.is_local_ancestor(task.head_sha, task.base_branch):
                        self.store.save_task(
                            merging.model_copy(
                                update={
                                    "status": SoloTaskStatus.MERGED,
                                    "merged_sha": task.head_sha,
                                    "cleanup_pending": True,
                                    "failure_reason": (
                                        f"Branch {task.base_branch!r} advanced to "
                                        f"{task.head_sha[:12]} before error: {exc}"
                                    ),
                                }
                            )
                        )
                    else:
                        self.store.save_task(
                            task.model_copy(update={"status": task.status, "landing_intent": None})
                        )
                    raise SoloLandingError(
                        f"Fast-forward landing failed for {normalized}: {exc} "
                        f"Worktree and branch {task.branch_name!r} remain intact."
                    ) from exc

                merged = self.store.save_task(
                    merging.model_copy(
                        update={
                            "status": SoloTaskStatus.MERGED,
                            "merged_sha": landed_sha,
                            "cleanup_pending": True,
                            "failure_reason": None,
                        }
                    )
                )
                return self._complete_post_merge_cleanup(merged)

    def drop(self, task_id: str, *, force: bool = False) -> SoloTaskRecord:
        """Safely discard a non-active Solo task worktree, temp branch, and isolated cache."""
        normalized = normalize_solo_task_id(task_id)
        with self.store.repo_lock(mode="solo_drop"):
            task = self.store.get_task(normalized)
            if task is None:
                raise SoloLandingError(f"Solo task {normalized} not found.")
            if task.status == SoloTaskStatus.MERGED:
                raise SoloLandingError(
                    f"Refusing to drop already-merged task {normalized}. "
                    "Use merge() to finish any pending cleanup."
                )
            if task.status == SoloTaskStatus.DROPPED:
                return task
            if self.store.is_task_lock_held(normalized):
                raise SoloLandingError(
                    f"Refusing to drop active task {normalized}: per-task lock is held by a "
                    "live worker."
                )

            with self.store.task_lock(
                normalized, mode="solo_drop", skip_if_locked=True
            ) as drop_lock:
                if drop_lock.skipped:
                    raise SoloLandingError(
                        f"Refusing to drop active task {normalized}: per-task lock is held by a "
                        "live worker."
                    )
                if (
                    task.status == SoloTaskStatus.MERGING
                    and task.head_sha
                    and self.sandbox.is_local_ancestor(task.head_sha, task.base_branch)
                ):
                    raise SoloLandingError(
                        f"Refusing to drop {normalized}: commit {task.head_sha[:12]} is already "
                        f"merged into {task.base_branch!r}. Run reconcile/merge cleanup instead."
                    )

                try:
                    self._cleanup_task_artifacts(
                        task,
                        expected_head_sha=task.head_sha or task.base_sha,
                        allow_dirty=force,
                        force_branch_delete=True,
                    )
                except (WorkspaceError, SoloLandingError, OSError) as exc:
                    raise SoloLandingError(f"Refusing to drop task {normalized}: {exc}") from exc

                return self.store.save_task(
                    task.model_copy(
                        update={"status": SoloTaskStatus.DROPPED, "cleanup_pending": False}
                    )
                )


__all__ = [
    "DEFAULT_SOLO_HEARTBEAT_SEC",
    "DEFAULT_SOLO_MAX_AUTOFIX_ROUNDS",
    "DEFAULT_SOLO_TOTAL_TIMEOUT_SEC",
    "DEFAULT_SOLO_VERIFY_TIMEOUT_SEC",
    "SOLO_DEFAULT_PROTECTED_PATHS",
    "UNTRUSTED_FREE_VERIFY_SOURCES",
    "SoloError",
    "SoloLander",
    "SoloLandingError",
    "SoloPreconditionError",
    "SoloProgressCallback",
    "SoloProgressEvent",
    "SoloRunOptions",
    "SoloTaskRunner",
    "SoloTrustError",
    "TestTamperEvaluation",
    "compute_verify_config_fingerprint",
    "evaluate_test_tamper_guard",
    "is_test_file",
    "is_verification_control_file",
    "merge_solo_protected_paths",
    "resolve_solo_runners",
    "resolve_solo_verify",
    "runner_requires_consent",
]
