"""Read-only Harness evaluation brief compiler and engine commit drift classifier."""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from forgecruise._safe_files import read_json_nofollow as _read_json_nofollow
from forgecruise.config import WorkspaceContext, WorkspaceMode, state_dir_path
from forgecruise.harness.lessons import FilesystemLessonStore
from forgecruise.models import (
    FailureCluster,
    FindingDisposition,
    LessonStatus,
    NeedsHumanGate,
    ReviewFinding,
    RunPhase,
    RunRecord,
    SpecContract,
    SpecKind,
    SpecStatus,
    StepKind,
    StepOutcomeCode,
    StepStatus,
    SuggestionSeverity,
    TelemetryReport,
    TimelineStep,
    utc_now_iso,
    validate_git_branch_name,
)
from forgecruise.projections import (
    open_readonly_runtime_store,
    query_project_harness_snapshot,
    redact_text,
)
from forgecruise.runners._protocol import is_transient_runner_error
from forgecruise.scheduler import daemon_artifact_paths, inspect_daemon_status
from forgecruise.specs import FilesystemSpecStore
from forgecruise.workspace import match_repo_path_rule

DEFAULT_MAX_FINDINGS = 20
DEFAULT_MAX_EXCERPT_CHARS = 240
DEFAULT_MAX_BRIEF_BYTES = 32 * 1024
DEFAULT_GIT_TIMEOUT_SEC = 15.0

_TRANSIENT_OUTCOME_CODES: frozenset[str] = frozenset(
    {
        StepOutcomeCode.CODING_TIMEOUT.value,
        StepOutcomeCode.CODING_INTERRUPTED.value,
        StepOutcomeCode.REVIEW_TIMEOUT.value,
        StepOutcomeCode.REVIEW_INTERRUPTED.value,
        StepOutcomeCode.VERIFY_TRANSIENT_INFRA.value,
        StepOutcomeCode.MERGE_CANCELLED.value,
        StepOutcomeCode.INTERRUPTED_RECOVERY.value,
        "cancelled",
        "canceled",
        "interrupted",
        "timeout",
        "runner_timeout",
        "network_timeout",
        "network_error",
        "transient_error",
        "drained",
    }
)

GitRunnerFn = Callable[[list[str], Path, float], subprocess.CompletedProcess[str]]

_AMBIENT_GIT_OVERRIDE_KEYS: frozenset[str] = frozenset(
    {
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_COMMON_DIR",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_NAMESPACE",
        "GIT_SUPER_PREFIX",
        "GIT_PREFIX",
        "GIT_CONFIG",
    }
)


class BriefInputError(RuntimeError):
    """Fail-closed error raised when required read-only inputs are missing or unreadable."""


class ServeMode(StrEnum):
    """Ownership mode for `forgecruise serve` during self-hosted upgrades."""

    MANAGED = "managed"
    EXTERNAL = "external"
    NONE = "none"


class RestartScope(StrEnum):
    """Classified restart scope for engine repository commit drift."""

    NONE = "none"
    SERVE_ONLY = "serve_only"
    FULL_RESTART = "full_restart"


class ActiveRunSummary(BaseModel):
    """Compact summary of an active in-flight run (`phase.is_transient`)."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    spec_id: str
    phase: RunPhase
    autofix_round: int = Field(default=0, ge=0)
    started_at: str
    updated_at: str


class TransientInterruptionSummary(BaseModel):
    """Aborted run classified as a transient cancellation, interruption, or network timeout."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    spec_id: str
    outcome_code: str = "unknown"
    failed_step_kind: StepKind | None = None
    reason_excerpt: str = ""
    updated_at: str


class ConvergenceFailureSummary(BaseModel):
    """True non-transient convergence failure or boundary violation."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    spec_id: str
    phase: RunPhase
    gate: NeedsHumanGate | None = None
    autofix_round: int = Field(default=0, ge=0)
    failed_step_kind: StepKind | None = None
    outcome_code: str = "unknown"
    reason_excerpt: str = ""
    updated_at: str


class DeNoisedFindingGroup(BaseModel):
    """Deduplicated round-0 blocking review findings grouped by `(category, file_path)`."""

    model_config = ConfigDict(extra="forbid")

    category: str
    file_path: str | None = None
    count: int = Field(ge=1)
    severities: list[str] = Field(default_factory=list)
    affected_specs: list[str] = Field(default_factory=list)
    affected_runs: list[str] = Field(default_factory=list)
    sample_title: str
    sample_excerpt: str = ""


class ActiveSpecSummary(BaseModel):
    """Compact index entry for a non-archived Spec under `specs/active/`."""

    model_config = ConfigDict(extra="forbid")

    id: str
    slug: str = ""
    status: SpecStatus
    kind: SpecKind
    title: str
    target_branch: str
    depends_on: list[str] = Field(default_factory=list)
    allowed_paths: list[str] = Field(default_factory=list)
    spec_approved: bool = False


class LessonGlobAudit(BaseModel):
    """Metadata-only Lesson glob audit entry (strictly excludes cue/guidance/counterexample)."""

    model_config = ConfigDict(extra="forbid")

    id: str
    status: LessonStatus
    title: str
    path_globs: list[str] = Field(default_factory=list)
    matched_files_count: int = Field(default=0, ge=0)
    stale: bool = False
    unmatched_globs: list[str] = Field(default_factory=list)


class SuggestionSummary(BaseModel):
    """Whitelisted read-only Harness suggestion summary without executable CLI snippets."""

    model_config = ConfigDict(extra="forbid")

    id: str
    category: str
    severity: SuggestionSeverity
    title: str
    evidence: str
    action_hint: str
    resolved: bool = False


class EngineDriftStatus(BaseModel):
    """Commit drift and classified restart scope between running services and watch branch."""

    model_config = ConfigDict(extra="forbid")

    watch_branch: str
    remote_ref: str
    remote_head_sha: str | None = None
    daemon_commit: str | None = None
    serve_commit: str | None = None
    daemon_commits_behind: int = Field(default=0, ge=0)
    serve_commits_behind: int = Field(default=0, ge=0)
    daemon_changed_files: list[str] = Field(default_factory=list)
    serve_changed_files: list[str] = Field(default_factory=list)
    changed_files: list[str] = Field(default_factory=list)
    web_changed: bool = False
    pyproject_changed: bool = False
    daemon_restart_scope: RestartScope = RestartScope.NONE
    serve_restart_scope: RestartScope = RestartScope.NONE
    restart_scope: RestartScope = RestartScope.NONE
    daemon_alive: bool = False
    daemon_state: str = "stopped"
    daemon_in_flight_count: int = Field(default=0, ge=0)


class HarnessEvaluationBrief(BaseModel):
    """Strictly read-only, redacted, field-whitelisted Harness evaluation packet."""

    model_config = ConfigDict(extra="forbid")

    generated_at: str = Field(default_factory=utc_now_iso)
    project_id: str
    telemetry: TelemetryReport
    latest_run_id: str | None = None
    merged_runs_count: int = Field(default=0, ge=0)
    active_runs: list[ActiveRunSummary] = Field(default_factory=list)
    transient_interruptions: list[TransientInterruptionSummary] = Field(default_factory=list)
    convergence_failures: list[ConvergenceFailureSummary] = Field(default_factory=list)
    finding_groups: list[DeNoisedFindingGroup] = Field(default_factory=list)
    failure_clusters: list[FailureCluster] = Field(default_factory=list)
    suggestions: list[SuggestionSummary] = Field(default_factory=list)
    active_specs: list[ActiveSpecSummary] = Field(default_factory=list)
    lesson_audits: list[LessonGlobAudit] = Field(default_factory=list)
    stale_active_lesson_ids: list[str] = Field(default_factory=list)
    partially_stale_active_lesson_ids: list[str] = Field(default_factory=list)
    engine_drift: EngineDriftStatus
    truncated: bool = False


def _truncate_excerpt(raw: str, max_chars: int) -> str:
    """Redact, single-line normalize, and bound an excerpt to `max_chars` characters."""
    cleaned = " ".join(redact_text(raw).split())
    if max_chars <= 0:
        return ""
    if len(cleaned) <= max_chars:
        return cleaned
    if max_chars <= 3:
        return cleaned[:max_chars]
    return f"{cleaned[: max_chars - 3].rstrip()}..."


def _step_outcome_code(step: TimelineStep) -> str:
    """Defensively read optional structured `outcome_code`, normalizing absent to `'unknown'`."""
    raw = getattr(step, "outcome_code", None)
    if raw is None:
        return "unknown"
    text = str(raw).strip().lower()
    return text or "unknown"


def _is_transient_interruption(
    run: RunRecord,
    failed_steps: Sequence[TimelineStep],
    *,
    run_steps: Sequence[TimelineStep] = (),
) -> bool:
    """Return True when an `ABORTED` run reflects structured transient codes or transport faults."""
    if run.phase != RunPhase.ABORTED:
        return False
    if any(
        _step_outcome_code(step) in _TRANSIENT_OUTCOME_CODES
        or is_transient_runner_error(step.output_excerpt)
        for step in failed_steps
    ):
        return True
    return not failed_steps and any(
        step.kind == StepKind.RECOVERY and step.status == StepStatus.PASSED for step in run_steps
    )


def _normalize_changed_path(raw: str) -> str:
    cleaned = raw.strip().replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned.lstrip("/")


def _is_doc_or_test_path(rel_path: str) -> bool:
    lower = rel_path.lower()
    return (
        lower.startswith("docs/")
        or lower.startswith("tests/")
        or lower in {"readme.md", "agents.md"}
        or lower.endswith(".md")
    )


def _is_serve_only_path(rel_path: str) -> bool:
    return rel_path.startswith("forgecruise/api/") or rel_path.startswith("web/")


def classify_restart_scope(changed_files: Sequence[str]) -> RestartScope:
    """Deterministically classify engine repository file changes into a `RestartScope`.

    - `none`: no changed files, or all changes are strictly docs/tests/Markdown
      (`docs/**`, `tests/**`, `README.md`, `AGENTS.md`, `*.md`).
    - `serve_only`: remaining non-doc/non-test changes are strictly under
      `forgecruise/api/**` and/or `web/**`.
    - `full_restart`: any change touching `forgecruise/` runtime code outside
      `forgecruise/api/`, `forgecruise/models.py`, `pyproject.toml`, `scripts/`,
      or any other non-doc/non-test runtime file.
    """
    normalized = [_normalize_changed_path(item) for item in changed_files]
    non_empty = [item for item in normalized if item]
    if not non_empty:
        return RestartScope.NONE

    runtime_files = [path for path in non_empty if not _is_doc_or_test_path(path)]
    if not runtime_files:
        return RestartScope.NONE

    if all(_is_serve_only_path(path) for path in runtime_files):
        return RestartScope.SERVE_ONLY

    return RestartScope.FULL_RESTART


def _build_git_clean_env(base_env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Build a non-interactive Git env stripping ambient `GIT_DIR`/`GIT_CONFIG_*` overrides.

    Preserves configured non-interactive credentials, HOME, proxy, and SSH agent variables
    needed for trusted `origin` fetches while disabling terminal prompts.
    """
    source = os.environ if base_env is None else base_env
    clean: dict[str, str] = {}
    for key, value in source.items():
        if key in _AMBIENT_GIT_OVERRIDE_KEYS or key.startswith("GIT_CONFIG_"):
            continue
        clean[key] = value
    clean["GIT_TERMINAL_PROMPT"] = "0"
    return clean


def _run_git_cmd(
    args: list[str],
    repo_dir: Path,
    timeout_sec: float,
    *,
    no_optional_locks: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Execute a hook- and fsmonitor-disabled Git command with sanitized env."""
    git_bin = shutil.which("git")
    if not git_bin:
        raise BriefInputError("`git` binary not found in PATH")
    argv = [
        git_bin,
        *(["--no-optional-locks"] if no_optional_locks else []),
        "-c",
        "core.hooksPath=/dev/null",
        "-c",
        "core.fsmonitor=false",
        "-C",
        str(repo_dir),
        *args,
    ]
    try:
        return subprocess.run(
            argv,
            env=_build_git_clean_env(),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise BriefInputError(f"Git command failed in {repo_dir}: {redact_text(str(exc))}") from exc


def _default_git_runner(
    args: list[str],
    repo_dir: Path,
    timeout_sec: float,
) -> subprocess.CompletedProcess[str]:
    """Execute a read-only Git command with optional locks, hooks, and fsmonitor disabled."""
    return _run_git_cmd(args, repo_dir, timeout_sec, no_optional_locks=True)


def fetch_remote_watch_branch(
    engine_repo: Path,
    watch_branch: str,
    *,
    git_runner: GitRunnerFn | None = None,
    timeout_sec: float = DEFAULT_GIT_TIMEOUT_SEC,
) -> str:
    """Fetch `refs/heads/<watch_branch>` into `refs/remotes/origin/<watch_branch>` safely."""
    clean_branch = validate_git_branch_name(watch_branch, field_name="watch_branch")
    if not engine_repo.is_dir():
        raise BriefInputError(f"Engine repository directory does not exist: {engine_repo}")

    remote_ref = f"refs/remotes/origin/{clean_branch}"
    fetch_args = ["fetch", "--no-tags", "--", "origin", f"refs/heads/{clean_branch}:{remote_ref}"]
    proc = (
        git_runner(fetch_args, engine_repo, timeout_sec)
        if git_runner is not None
        else _run_git_cmd(fetch_args, engine_repo, timeout_sec, no_optional_locks=False)
    )
    if proc.returncode != 0:
        detail = redact_text(
            proc.stderr.strip() or proc.stdout.strip() or f"exit {proc.returncode}"
        )
        raise BriefInputError(
            f"Failed to fetch remote watch branch {clean_branch!r} in {engine_repo}: {detail}"
        )
    return remote_ref


def _list_tracked_repo_files(
    repo_dir: Path,
    *,
    git_runner: GitRunnerFn | None = None,
    timeout_sec: float = DEFAULT_GIT_TIMEOUT_SEC,
) -> list[str]:
    """List tracked repository files using hook- and fsmonitor-disabled `git ls-files`."""
    if not repo_dir.is_dir():
        raise BriefInputError(f"Target repository directory does not exist: {repo_dir}")
    runner = git_runner or _default_git_runner
    proc = runner(["ls-files", "-z"], repo_dir, timeout_sec)
    if proc.returncode != 0:
        detail = redact_text(
            proc.stderr.strip() or proc.stdout.strip() or f"exit {proc.returncode}"
        )
        raise BriefInputError(f"Failed to list tracked files in {repo_dir}: {detail}")
    return [_normalize_changed_path(entry) for entry in proc.stdout.split("\0") if entry.strip()]


def _audit_lessons_against_tracked_files(
    ctx: WorkspaceContext,
    tracked_files: Sequence[str],
) -> tuple[list[LessonGlobAudit], list[str], list[str]]:
    """Audit Lesson metadata (`id`, `status`, `title`, `path_globs` ONLY) against tracked files."""
    lesson_store = FilesystemLessonStore(ctx.lessons_dir)
    lessons, lesson_errors = lesson_store.list_lessons_with_errors()
    if lesson_errors:
        raise BriefInputError(
            f"Unreadable or invalid lesson YAML under {ctx.lessons_dir}: "
            f"{redact_text('; '.join(lesson_errors))}"
        )

    audits: list[LessonGlobAudit] = []
    stale_active_ids: list[str] = []
    partially_stale_active_ids: list[str] = []
    for lesson in lessons:
        clean_globs = [g.strip() for g in lesson.path_globs if g.strip()]
        matched_files: set[str] = set()
        unmatched_globs: list[str] = []
        for glob in clean_globs:
            glob_matched = False
            for rel_file in tracked_files:
                if match_repo_path_rule(rel_file, glob):
                    matched_files.add(rel_file)
                    glob_matched = True
            if not glob_matched:
                unmatched_globs.append(glob)

        is_stale = lesson.status == LessonStatus.ACTIVE and len(matched_files) == 0
        if is_stale:
            stale_active_ids.append(lesson.id)
        elif (
            lesson.status == LessonStatus.ACTIVE
            and len(matched_files) > 0
            and bool(unmatched_globs)
        ):
            partially_stale_active_ids.append(lesson.id)
        audits.append(
            LessonGlobAudit(
                id=lesson.id,
                status=lesson.status,
                title=redact_text(lesson.title),
                path_globs=clean_globs,
                matched_files_count=len(matched_files),
                stale=is_stale,
                unmatched_globs=unmatched_globs,
            )
        )
    return audits, stale_active_ids, partially_stale_active_ids


def _git_diff_against_remote(
    engine_repo: Path,
    base_commit: str,
    remote_sha: str,
    *,
    git_runner: GitRunnerFn,
    timeout_sec: float,
) -> tuple[int, list[str]]:
    """Return `(commits_behind, changed_files)` between `base_commit` and `remote_sha`."""
    if base_commit == remote_sha:
        return 0, []

    count_proc = git_runner(
        ["rev-list", "--count", f"{base_commit}..{remote_sha}"],
        engine_repo,
        timeout_sec,
    )
    if count_proc.returncode != 0:
        detail = redact_text(
            count_proc.stderr.strip()
            or count_proc.stdout.strip()
            or f"exit {count_proc.returncode}"
        )
        raise BriefInputError(
            f"Failed computing rev-list count {base_commit}..{remote_sha}: {detail}"
        )
    try:
        commits_behind = max(0, int(count_proc.stdout.strip()))
    except ValueError as exc:
        raise BriefInputError(f"Unexpected rev-list count output: {count_proc.stdout!r}") from exc

    if commits_behind == 0:
        return 0, []

    diff_proc = git_runner(
        ["diff", "--name-only", f"{base_commit}..{remote_sha}"],
        engine_repo,
        timeout_sec,
    )
    if diff_proc.returncode != 0:
        detail = redact_text(
            diff_proc.stderr.strip() or diff_proc.stdout.strip() or f"exit {diff_proc.returncode}"
        )
        raise BriefInputError(
            f"Failed computing diff --name-only {base_commit}..{remote_sha}: {detail}"
        )
    changed_files = sorted(
        {
            _normalize_changed_path(line)
            for line in diff_proc.stdout.splitlines()
            if _normalize_changed_path(line)
        }
    )
    return commits_behind, changed_files


def _load_tracked_release_commits(
    self_evolve_state_path: Path | None,
) -> tuple[str | None, str | None]:
    """Read optional `(daemon_commit, serve_commit)` from `self_evolve/state.json` safely."""
    if self_evolve_state_path is None:
        return None, None
    data, exists, err = _read_json_nofollow(self_evolve_state_path)
    if not exists:
        return None, None
    if err is not None or data is None:
        raise BriefInputError(
            f"Cannot read self-evolve state file {self_evolve_state_path}: {redact_text(err or '')}"
        )

    def _extract_commit(section: Any) -> str | None:
        if not isinstance(section, Mapping):
            return None
        raw = section.get("commit")
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
        return None

    return _extract_commit(data.get("daemon_release")), _extract_commit(data.get("serve_release"))


def compute_engine_drift(
    *,
    engine_repo: Path,
    watch_branch: str,
    daemon_status: Mapping[str, Any] | None = None,
    self_evolve_state_path: Path | None = None,
    git_runner: GitRunnerFn | None = None,
    timeout_sec: float = DEFAULT_GIT_TIMEOUT_SEC,
    fetch_remote: bool = False,
    serve_mode: ServeMode | str = ServeMode.MANAGED,
) -> EngineDriftStatus:
    """Compare tracked `daemon` and `serve` commits against `refs/remotes/origin/<watch_branch>`."""
    clean_branch = validate_git_branch_name(watch_branch, field_name="watch_branch")
    effective_serve_mode = ServeMode(serve_mode)
    remote_ref = f"refs/remotes/origin/{clean_branch}"
    if not engine_repo.is_dir():
        raise BriefInputError(f"Engine repository directory does not exist: {engine_repo}")

    if fetch_remote:
        fetch_remote_watch_branch(
            engine_repo,
            clean_branch,
            git_runner=git_runner,
            timeout_sec=timeout_sec,
        )

    runner = git_runner or _default_git_runner

    def _rev_parse(ref: str, label: str) -> str:
        proc = runner(["rev-parse", "--verify", f"{ref}^{{commit}}"], engine_repo, timeout_sec)
        if proc.returncode != 0:
            detail = redact_text(
                proc.stderr.strip() or proc.stdout.strip() or f"exit {proc.returncode}"
            )
            raise BriefInputError(f"Cannot resolve {label} in {engine_repo}: {detail}")
        return proc.stdout.strip()

    remote_head_sha = _rev_parse(remote_ref, f"fetched remote ref {remote_ref!r}")
    if not remote_head_sha:
        raise BriefInputError(f"Empty commit SHA returned for {remote_ref!r}")

    state_daemon_commit, state_serve_commit = _load_tracked_release_commits(self_evolve_state_path)
    ds = daemon_status or {}
    daemon_alive = bool(ds.get("alive"))
    daemon_state = str(ds.get("state") or "stopped")
    raw_in_flight = ds.get("in_flight_count", 0)
    daemon_in_flight = int(raw_in_flight) if isinstance(raw_in_flight, int) else 0
    raw_dc = ds.get("engine_commit")
    live_daemon_commit = raw_dc.strip() if isinstance(raw_dc, str) and raw_dc.strip() else None

    daemon_commit = live_daemon_commit or state_daemon_commit
    daemon_commit_known = daemon_commit is not None
    # When serve is external or disabled, ignore any stale serve_release baseline from state.json.
    serve_commit = state_serve_commit if effective_serve_mode == ServeMode.MANAGED else None
    if daemon_commit is None:
        daemon_commit = _rev_parse("HEAD", "HEAD") or None

    def _diff_scope(base: str | None) -> tuple[int, list[str], RestartScope]:
        if base is None:
            return 0, [], RestartScope.NONE
        behind, changed = _git_diff_against_remote(
            engine_repo, base, remote_head_sha, git_runner=runner, timeout_sec=timeout_sec
        )
        return behind, changed, classify_restart_scope(changed)

    daemon_behind, daemon_changed, daemon_scope = _diff_scope(daemon_commit)
    serve_behind, serve_changed, serve_scope = _diff_scope(serve_commit)

    if effective_serve_mode in {ServeMode.EXTERNAL, ServeMode.NONE}:
        overall_scope = (
            RestartScope.FULL_RESTART
            if daemon_scope == RestartScope.FULL_RESTART
            else RestartScope.NONE
        )
        effective_changed = daemon_changed
    elif daemon_scope == RestartScope.FULL_RESTART:
        overall_scope, effective_changed = RestartScope.FULL_RESTART, daemon_changed
    elif not daemon_commit_known and serve_scope == RestartScope.FULL_RESTART:
        overall_scope, effective_changed = RestartScope.FULL_RESTART, serve_changed
    elif serve_commit is not None:
        overall_scope = (
            RestartScope.SERVE_ONLY if serve_scope != RestartScope.NONE else RestartScope.NONE
        )
        effective_changed = serve_changed
    else:
        overall_scope = (
            RestartScope.SERVE_ONLY
            if daemon_scope == RestartScope.SERVE_ONLY
            else RestartScope.NONE
        )
        effective_changed = daemon_changed

    web_changed = any(f.startswith("web/") for f in effective_changed)
    pyproject_changed = any(f == "pyproject.toml" for f in effective_changed)

    return EngineDriftStatus(
        watch_branch=clean_branch,
        remote_ref=remote_ref,
        remote_head_sha=remote_head_sha,
        daemon_commit=daemon_commit,
        serve_commit=serve_commit,
        daemon_commits_behind=daemon_behind,
        serve_commits_behind=serve_behind,
        daemon_changed_files=daemon_changed,
        serve_changed_files=serve_changed,
        changed_files=effective_changed,
        web_changed=web_changed,
        pyproject_changed=pyproject_changed,
        daemon_restart_scope=daemon_scope,
        serve_restart_scope=serve_scope,
        restart_scope=overall_scope,
        daemon_alive=daemon_alive,
        daemon_state=daemon_state,
        daemon_in_flight_count=daemon_in_flight,
    )


def _inspect_effective_daemon_status(
    ctx: WorkspaceContext,
    *,
    all_projects: bool = False,
) -> dict[str, Any]:
    """Read daemon liveness strictly read-only, failing closed on lock inspection errors."""
    if all_projects or ctx.mode == WorkspaceMode.MULTI_PROJECT:
        ws_status = inspect_daemon_status(
            *daemon_artifact_paths(state_dir_path(ctx.workspace_root), workspace_scope=True)
        )
        if ws_status.get("error"):
            raise BriefInputError(
                f"Failed inspecting workspace daemon status: {redact_text(str(ws_status['error']))}"
            )
        if ws_status.get("alive") or all_projects:
            return ws_status

    proj_status = inspect_daemon_status(
        *daemon_artifact_paths(ctx.state_dir, workspace_scope=False)
    )
    if proj_status.get("error"):
        raise BriefInputError(
            f"Failed inspecting daemon status: {redact_text(str(proj_status['error']))}"
        )
    return proj_status


def _group_round0_blocking_findings(
    *,
    runs: Sequence[RunRecord],
    findings: Sequence[ReviewFinding],
    excluded_run_ids: set[str],
    max_findings: int,
    max_excerpt_chars: int,
) -> list[DeNoisedFindingGroup]:
    """Deduplicate round-0 blocking review findings and group by `(category, file_path)`."""
    run_by_id = {run.id: run for run in runs}
    seen_origins: set[tuple[str, str]] = set()

    grouped: dict[tuple[str, str | None], list[ReviewFinding]] = defaultdict(list)
    for finding in findings:
        if finding.run_id in excluded_run_ids or finding.run_id not in run_by_id:
            continue
        if finding.round_num != 0:
            continue
        if finding.disposition != FindingDisposition.ACTIVE or not finding.severity.blocks_merge:
            continue
        origin_key = (finding.run_id, (finding.origin_finding_id or finding.id).strip())
        if origin_key in seen_origins:
            continue
        seen_origins.add(origin_key)

        norm_path = (
            _normalize_changed_path(finding.file_path)
            if finding.file_path and finding.file_path.strip()
            else None
        )
        grouped[(finding.category.strip() or "correctness", norm_path)].append(finding)

    results: list[DeNoisedFindingGroup] = []
    for (category, file_path), items in grouped.items():
        severities = sorted({item.severity.value for item in items})
        affected_runs = sorted({item.run_id for item in items})
        affected_specs = sorted(
            {run_by_id[item.run_id].spec_id for item in items if item.run_id in run_by_id}
        )
        sample = items[0]
        raw_excerpt = sample.detail.strip() or sample.evidence_trace.strip() or sample.title
        results.append(
            DeNoisedFindingGroup(
                category=category,
                file_path=file_path,
                count=len(items),
                severities=severities,
                affected_specs=affected_specs,
                affected_runs=affected_runs,
                sample_title=_truncate_excerpt(sample.title, max_excerpt_chars),
                sample_excerpt=_truncate_excerpt(raw_excerpt, max_excerpt_chars),
            )
        )

    results.sort(key=lambda item: (-item.count, item.category, item.file_path or ""))
    return results[: max(0, max_findings)]


def _json_byte_len(obj: Any) -> int:
    return len(json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def _serialized_size_bytes(brief: HarnessEvaluationBrief) -> int:
    return _json_byte_len(brief.model_dump(mode="json"))


def _evict_in_order(items: list[Any], drop_order: Sequence[int], excess: int) -> int:
    """Drop elements from `items` in `drop_order` until `excess <= 0`; return remaining excess."""
    to_remove: set[int] = set()
    remaining_count = len(items)
    for idx in drop_order:
        if excess <= 0:
            break
        to_remove.add(idx)
        remaining_count -= 1
        # Removing an item saves its compact JSON length plus 1 comma (except the very last item).
        excess -= _json_byte_len(items[idx]) + (1 if remaining_count > 0 else 0)
    if to_remove:
        items[:] = [item for i, item in enumerate(items) if i not in to_remove]
    return excess


def _enforce_brief_byte_budget(
    brief: HarnessEvaluationBrief,
    *,
    max_brief_bytes: int,
) -> HarnessEvaluationBrief:
    """Deterministically bound serialized UTF-8 JSON size of `brief` in a single O(N) pass.

    Preserves high-signal round-0 `finding_groups` and immutable `web_changed`/`pyproject_changed`
    build flags ahead of low-signal historical bloat.
    """
    if max_brief_bytes <= 0:
        return brief
    data = brief.model_dump(mode="json")
    if _json_byte_len(data) <= max_brief_bytes:
        return brief

    data["truncated"] = True
    excess = _json_byte_len(data) - max_brief_bytes

    def _drop_list(container: dict[str, Any], key: str, order: Sequence[int]) -> None:
        nonlocal excess
        lst = container[key]
        if excess > 0 and lst:
            excess = _evict_in_order(lst, order, excess)

    def _lowest_count_order(lst: list[dict[str, Any]]) -> list[int]:
        return sorted(range(len(lst)), key=lambda i: (int(lst[i].get("count", 0)), -i))

    # 1. transient_interruptions (tail) -> 2. failure_clusters (lowest-count tail)
    _drop_list(
        data, "transient_interruptions", range(len(data["transient_interruptions"]) - 1, -1, -1)
    )
    _drop_list(data, "failure_clusters", _lowest_count_order(data["failure_clusters"]))
    # 3. convergence_failures (tail)
    _drop_list(data, "convergence_failures", range(len(data["convergence_failures"]) - 1, -1, -1))
    # 4. suggestions (resolved=True tail first, then unresolved tail)
    sugs: list[dict[str, Any]] = data["suggestions"]
    sug_order = [i for i in range(len(sugs) - 1, -1, -1) if sugs[i].get("resolved")] + [
        i for i in range(len(sugs) - 1, -1, -1) if not sugs[i].get("resolved")
    ]
    _drop_list(data, "suggestions", sug_order)

    # 5. compact active_specs[i].allowed_paths (longest first) before dropping active_specs
    specs: list[dict[str, Any]] = data["active_specs"]
    while excess > 0 and specs:
        longest = max(specs, key=lambda sp: len(sp["allowed_paths"]))
        paths: list[str] = longest["allowed_paths"]
        if not paths:
            break
        removed = paths.pop()
        excess -= _json_byte_len(removed) + (1 if paths else 0)
    _drop_list(data, "active_specs", range(len(specs) - 1, -1, -1))

    # 6. lesson_audits (tail) -> 7. finding_groups (lowest-count tail) -> 8. active_runs (tail)
    _drop_list(data, "lesson_audits", range(len(data["lesson_audits"]) - 1, -1, -1))
    _drop_list(data, "finding_groups", _lowest_count_order(data["finding_groups"]))
    _drop_list(data, "active_runs", range(len(data["active_runs"]) - 1, -1, -1))

    # 9. drift file lists (preserving web_changed/pyproject_changed) -> 10. stale lesson IDs
    drift = data["engine_drift"]
    for list_name in ("daemon_changed_files", "serve_changed_files", "changed_files"):
        _drop_list(drift, list_name, range(len(drift[list_name]) - 1, -1, -1))
    for id_field in ("partially_stale_active_lesson_ids", "stale_active_lesson_ids"):
        _drop_list(data, id_field, range(len(data[id_field]) - 1, -1, -1))

    return HarnessEvaluationBrief.model_validate(data)


def build_harness_evaluation_brief(
    ctx: WorkspaceContext,
    *,
    engine_repo: Path,
    watch_branch: str,
    all_projects: bool = False,
    self_evolve_state_path: Path | None = None,
    max_findings: int = DEFAULT_MAX_FINDINGS,
    max_excerpt_chars: int = DEFAULT_MAX_EXCERPT_CHARS,
    max_brief_bytes: int = DEFAULT_MAX_BRIEF_BYTES,
    git_runner: GitRunnerFn | None = None,
    daemon_status: Mapping[str, Any] | None = None,
    fetch_remote: bool = False,
    serve_mode: ServeMode | str = ServeMode.MANAGED,
) -> HarnessEvaluationBrief:
    """Compile a strictly read-only, redacted, field-whitelisted `HarnessEvaluationBrief`.

    Fails closed by raising `BriefInputError` whenever `runtime.db` cannot be opened/queried
    cleanly in `mode=ro` or required workspace/repository metadata is unreadable.
    """
    store_res = open_readonly_runtime_store(ctx.runtime_db)
    if store_res.status != "ok" or store_res.store is None:
        detail = redact_text(store_res.error or f"runtime store status={store_res.status}")
        raise BriefInputError(
            f"Cannot open runtime database read-only at {ctx.runtime_db}: {detail}"
        )

    store = store_res.store
    try:
        try:
            runs = store.list_runs()
            steps = store.list_all_steps()
            findings = store.list_all_findings()
        except (sqlite3.Error, OSError, ValueError, TypeError, KeyError, IndexError) as exc:
            raise BriefInputError(
                f"Failed querying runtime database {ctx.runtime_db}: {redact_text(str(exc))}"
            ) from exc

        try:
            spec_store = FilesystemSpecStore(ctx.specs_root, repo_root=ctx.control_root)
            all_specs: list[SpecContract] = spec_store.list_specs(include_archived=True)
        except (OSError, ValueError) as exc:
            raise BriefInputError(
                f"Failed reading Spec contracts under {ctx.specs_root}: {redact_text(str(exc))}"
            ) from exc

        snapshot = query_project_harness_snapshot(
            ctx,
            specs=all_specs,
            store=store,
            redact=True,
        )
    finally:
        store.close()

    tracked_files = _list_tracked_repo_files(ctx.target_repo, git_runner=git_runner)
    lesson_audits, stale_active_lesson_ids, partially_stale_active_lesson_ids = (
        _audit_lessons_against_tracked_files(ctx, tracked_files)
    )

    effective_daemon_status = (
        dict(daemon_status)
        if daemon_status is not None
        else _inspect_effective_daemon_status(ctx, all_projects=all_projects)
    )
    resolved_state_path = (
        self_evolve_state_path
        if self_evolve_state_path is not None
        else state_dir_path(ctx.workspace_root) / "self_evolve" / "state.json"
    )
    engine_drift = compute_engine_drift(
        engine_repo=engine_repo,
        watch_branch=watch_branch,
        daemon_status=effective_daemon_status,
        self_evolve_state_path=resolved_state_path,
        git_runner=git_runner,
        fetch_remote=fetch_remote,
        serve_mode=serve_mode,
    )

    steps_by_run: dict[str, list[TimelineStep]] = defaultdict(list)
    for step in steps:
        steps_by_run[step.run_id].append(step)

    active_runs: list[ActiveRunSummary] = []
    transient_interruptions: list[TransientInterruptionSummary] = []
    convergence_failures: list[ConvergenceFailureSummary] = []
    excluded_from_blockers: set[str] = set()

    for run in runs:
        run_steps = steps_by_run.get(run.id, [])
        failed_steps = [step for step in run_steps if step.status == StepStatus.FAILED]
        last_failed = failed_steps[-1] if failed_steps else None

        if run.phase.is_transient:
            excluded_from_blockers.add(run.id)
            active_runs.append(
                ActiveRunSummary(
                    run_id=run.id,
                    spec_id=run.spec_id,
                    phase=run.phase,
                    autofix_round=run.autofix_round,
                    started_at=run.started_at,
                    updated_at=run.updated_at,
                )
            )
            continue

        if _is_transient_interruption(run, failed_steps, run_steps=run_steps):
            excluded_from_blockers.add(run.id)
            raw_reason = (
                (last_failed.summary if last_failed is not None else "")
                or run.status_reason
                or "Transient runner interruption"
            )
            inferred_code = (
                _step_outcome_code(last_failed)
                if last_failed is not None
                else (
                    StepOutcomeCode.INTERRUPTED_RECOVERY.value
                    if any(
                        step.kind == StepKind.RECOVERY and step.status == StepStatus.PASSED
                        for step in run_steps
                    )
                    else "unknown"
                )
            )
            transient_interruptions.append(
                TransientInterruptionSummary(
                    run_id=run.id,
                    spec_id=run.spec_id,
                    outcome_code=inferred_code,
                    failed_step_kind=last_failed.kind if last_failed else None,
                    reason_excerpt=_truncate_excerpt(raw_reason, max_excerpt_chars),
                    updated_at=run.updated_at,
                )
            )
            continue

        is_failure_gate = run.phase == RunPhase.NEEDS_HUMAN and run.needs_human_gate not in {
            NeedsHumanGate.AWAITING_PR_APPROVAL,
            NeedsHumanGate.SPEC_REVIEW_REQUIRED,
        }
        if is_failure_gate or run.phase == RunPhase.ABORTED:
            raw_reason = (
                run.status_reason
                or (last_failed.summary if last_failed is not None else "")
                or f"Run ended in {run.phase.value}"
            )
            convergence_failures.append(
                ConvergenceFailureSummary(
                    run_id=run.id,
                    spec_id=run.spec_id,
                    phase=run.phase,
                    gate=run.needs_human_gate,
                    autofix_round=run.autofix_round,
                    failed_step_kind=last_failed.kind if last_failed else None,
                    outcome_code=_step_outcome_code(last_failed) if last_failed else "unknown",
                    reason_excerpt=_truncate_excerpt(raw_reason, max_excerpt_chars),
                    updated_at=run.updated_at,
                )
            )

    finding_groups = _group_round0_blocking_findings(
        runs=runs,
        findings=findings,
        excluded_run_ids=excluded_from_blockers,
        max_findings=max_findings,
        max_excerpt_chars=max_excerpt_chars,
    )

    active_specs = [
        ActiveSpecSummary(
            id=spec.id,
            slug=spec.slug,
            status=spec.status,
            kind=spec.kind,
            title=redact_text(spec.title),
            target_branch=spec.target_branch,
            depends_on=list(spec.depends_on),
            allowed_paths=list(spec.allowed_paths),
            spec_approved=spec.spec_approved,
        )
        for spec in all_specs
        if not spec.archived
    ]

    # Strict whitelist from HarnessSnapshot: NEVER forward `snapshot.lessons` guidance body!
    suggestions = [
        SuggestionSummary(
            id=sug.id,
            category=sug.category,
            severity=sug.severity,
            title=redact_text(sug.title),
            evidence=_truncate_excerpt(sug.evidence, max_excerpt_chars),
            action_hint=_truncate_excerpt(sug.action_hint, max_excerpt_chars),
            resolved=sug.resolved,
        )
        for sug in snapshot.suggestions
    ]
    bounded_clusters = [
        cluster.model_copy(
            update={
                "sample_title": _truncate_excerpt(cluster.sample_title, max_excerpt_chars),
                "sample_reason": _truncate_excerpt(cluster.sample_reason, max_excerpt_chars),
            }
        )
        for cluster in snapshot.clusters
    ]

    latest_run_id = runs[0].id if runs else None
    merged_runs_count = sum(1 for run in runs if run.phase == RunPhase.MERGED)

    brief = HarnessEvaluationBrief(
        project_id=ctx.project_id or ctx.config.project_name,
        telemetry=snapshot.telemetry,
        latest_run_id=latest_run_id,
        merged_runs_count=merged_runs_count,
        active_runs=active_runs,
        transient_interruptions=transient_interruptions,
        convergence_failures=convergence_failures,
        finding_groups=finding_groups,
        failure_clusters=bounded_clusters,
        suggestions=suggestions,
        active_specs=active_specs,
        lesson_audits=lesson_audits,
        stale_active_lesson_ids=stale_active_lesson_ids,
        partially_stale_active_lesson_ids=partially_stale_active_lesson_ids,
        engine_drift=engine_drift,
    )
    return _enforce_brief_byte_budget(brief, max_brief_bytes=max_brief_bytes)
