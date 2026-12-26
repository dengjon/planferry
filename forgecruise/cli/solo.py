"""Minimal zero-config L0 Solo CLI (`do`, `tasks`, `diff`, `merge`, `drop`)."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import signal
import stat
import sys
import threading
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Annotated, Any, TextIO

import typer
from rich.console import Console
from rich.live import Live
from rich.markup import escape as rich_escape
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from forgecruise.config import ConfigError, RunnerKind
from forgecruise.detect import (
    DetectedSoloEnvironment,
    build_probe_env,
    detect_solo_environment,
    normalize_runner_name,
)
from forgecruise.models import ReasoningEffort, validate_relative_repo_path
from forgecruise.projections import redact_payload, redact_text
from forgecruise.runners._protocol import (
    DEFAULT_CODING_TIMEOUT_SEC,
    DEFAULT_REVIEW_TIMEOUT_SEC,
    RunnerExecutionError,
)
from forgecruise.solo import (
    DEFAULT_SOLO_MAX_AUTOFIX_ROUNDS,
    DEFAULT_SOLO_TOTAL_TIMEOUT_SEC,
    DEFAULT_SOLO_VERIFY_TIMEOUT_SEC,
    SOLO_DEFAULT_PROTECTED_PATHS,
    SoloError,
    SoloLander,
    SoloLandingError,
    SoloPreconditionError,
    SoloProgressEvent,
    SoloRunOptions,
    SoloTaskRunner,
    SoloTrustError,
    compute_verify_config_fingerprint,
    evaluate_solo_trust_requirement,
    merge_solo_protected_paths,
    resolve_solo_runners,
    resolve_solo_verify,
)
from forgecruise.solo_store import (
    OrchestratorLockError,
    SoloGateStatus,
    SoloStore,
    SoloStoreError,
    SoloTaskRecord,
    SoloTaskStatus,
    SoloTrustRecord,
)
from forgecruise.workspace import GitWorktreeSandbox, WorkspaceError, run_subprocess_bounded

PANEL_CORE_SOLO = "Core Solo (Zero-Config)"

DEFAULT_HEARTBEAT_TICK_SEC: float = 1.5
_MAX_GOAL_FILE_BYTES: int = 2 * 1024 * 1024
_SUPPORTED_SOLO_RUNNERS: frozenset[str] = frozenset(
    {RunnerKind.CODEX.value, RunnerKind.ANTIGRAVITY.value, RunnerKind.MOCK.value}
)
_SUCCESS_SOLO_STATUSES: frozenset[SoloTaskStatus] = frozenset(
    {
        SoloTaskStatus.READY,
        SoloTaskStatus.READY_UNVERIFIED,
        SoloTaskStatus.NO_CHANGES,
        SoloTaskStatus.SIMULATED,
    }
)

console = Console()
err_console = Console(stderr=True)

SoloRepoPathOpt = Annotated[
    Path | None,
    typer.Option(
        "--path",
        help="Target Git repository directory (defaults to current working directory).",
    ),
]
SoloJsonOpt = Annotated[
    bool,
    typer.Option(
        "--json",
        help="Emit strictly one deterministic, redacted JSON object on stdout.",
    ),
]


def _emit_json(payload: Any) -> None:
    """Emit strictly one redacted JSON object to stdout."""
    typer.echo(json.dumps(redact_payload(payload), indent=2, ensure_ascii=False))


def _fail(
    message: str,
    *,
    json_mode: bool,
    exit_code: int = 1,
    error_code: str | None = None,
    details: dict[str, Any] | None = None,
) -> None:
    """Emit a redacted failure (single JSON object in `--json` mode, stderr otherwise) and exit."""
    clean = redact_text(message)
    if json_mode:
        payload: dict[str, Any] = {"ok": False, "error": clean, "exit_code": exit_code}
        if error_code is not None:
            payload["error_code"] = error_code
        if details:
            payload["details"] = details
        _emit_json(payload)
    else:
        err_console.print(f"[bold red]Error:[/bold red] {rich_escape(clean)}")
    raise typer.Exit(code=exit_code)


def _is_interactive_tty(*, json_mode: bool) -> bool:
    """Return True only when both stdin and stderr are interactive TTYs and not in `--json` mode."""
    if json_mode:
        return False
    try:
        return bool(sys.stdin.isatty() and sys.stderr.isatty())
    except (AttributeError, ValueError, OSError):
        return False


def _is_stderr_tty(*, json_mode: bool) -> bool:
    """Return True when stderr supports Rich Live refresh and we are not in `--json` mode."""
    if json_mode:
        return False
    try:
        return bool(sys.stderr.isatty())
    except (AttributeError, ValueError, OSError):
        return False


def _normalize_runner_option(raw: str | None, *, flag_name: str) -> str | None:
    """Normalize and strictly validate a Solo `--agent` / `--reviewer` runner option."""
    if raw is None:
        return None
    cleaned = normalize_runner_name(raw)
    if not cleaned:
        raise SoloPreconditionError(f"{flag_name} cannot be empty.")
    if cleaned == RunnerKind.ORCA.value:
        raise SoloPreconditionError(
            f"`orca` is not supported for {flag_name} in L0 Solo mode; "
            "choose a headless runner (`codex`, `antigravity`/`agy`, or `mock`)."
        )
    if cleaned not in _SUPPORTED_SOLO_RUNNERS:
        allowed = ", ".join(sorted(_SUPPORTED_SOLO_RUNNERS))
        raise SoloPreconditionError(
            f"Unsupported runner {raw!r} for {flag_name}; expected one of: {allowed} (or `agy`)."
        )
    return cleaned


def _read_goal_from_file(file_path: Path) -> str:
    """Safely read raw task text from `--file` without ever parsing or executing commands."""
    expanded = file_path.expanduser()
    try:
        st = os.stat(expanded)
    except FileNotFoundError as exc:
        raise SoloPreconditionError(f"Goal file not found: {expanded}") from exc
    except OSError as exc:
        raise SoloPreconditionError(f"Cannot access goal file {expanded}: {exc}") from exc

    if not stat.S_ISREG(st.st_mode):
        raise SoloPreconditionError(f"Goal file must be a regular file: {expanded}")
    if st.st_size > _MAX_GOAL_FILE_BYTES:
        raise SoloPreconditionError(
            f"Goal file {expanded} exceeds maximum allowed size ({_MAX_GOAL_FILE_BYTES} bytes)."
        )
    try:
        cleaned = expanded.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError) as exc:
        raise SoloPreconditionError(f"Failed to read UTF-8 goal file {expanded}: {exc}") from exc
    if not cleaned:
        raise SoloPreconditionError(f"Goal file is empty: {expanded}")
    return cleaned


def _validate_path_rules(values: Sequence[str] | None, *, flag_name: str) -> list[str]:
    """Validate and deduplicate repeatable path guard options."""
    result: list[str] = []
    seen: set[str] = set()
    for raw in values or ():
        try:
            validated = validate_relative_repo_path(raw)
        except ValueError as exc:
            raise SoloPreconditionError(f"Invalid {flag_name} path {raw!r}: {exc}") from exc
        if validated not in seen:
            seen.add(validated)
            result.append(validated)
    return result


def _format_list(items: Sequence[str], *, empty_label: str = "none", limit: int = 8) -> str:
    if not items:
        return empty_label
    if len(items) <= limit:
        return ", ".join(items)
    return f"{', '.join(items[:limit])} (+{len(items) - limit} more)"


def _emit_startup_summary(
    *,
    repo_root: Path,
    base_branch: str,
    base_sha: str,
    is_dirty: bool,
    coding_runner: str,
    review_runner: str,
    verify_cmd: str | None,
    verify_cmd_source: str,
    allowed_paths: Sequence[str],
    protected_paths: Sequence[str],
    authorized_protected_paths: Sequence[str],
    json_mode: bool,
) -> None:
    """Emit the upfront 3-line transparent startup summary strictly on `stderr`."""
    dirty_notice = (
        " [dirty main worktree: branching cleanly from committed HEAD]" if is_dirty else ""
    )
    redacted_verify = redact_text(verify_cmd) if verify_cmd else "none (unverified)"
    lines = (
        redact_text(f"Solo repo: {repo_root.name} @ {base_branch} ({base_sha[:12]}){dirty_notice}"),
        redact_text(
            f"Runners: coding={coding_runner}, review={review_runner} | "
            f"Verify: {redacted_verify} (source: {verify_cmd_source})"
        ),
        redact_text(
            f"Guards: allow={_format_list(allowed_paths, empty_label='* (unrestricted)', limit=4)} "
            f"| protect={_format_list(protected_paths, limit=4)} "
            f"| authorize-protected={_format_list(authorized_protected_paths, limit=4)}"
        ),
    )

    if _is_stderr_tty(json_mode=json_mode):
        err_console.print(f"[bold cyan]{rich_escape(lines[0])}[/bold cyan]")
        err_console.print(f"[dim]{rich_escape(lines[1])}[/dim]")
        err_console.print(f"[dim]{rich_escape(lines[2])}[/dim]")
    else:
        sys.stderr.write("\n".join(lines) + "\n")
        sys.stderr.flush()


def _enforce_cli_trust_gate(
    *,
    store: SoloStore,
    env: DetectedSoloEnvironment,
    coding_runner: str,
    review_runner: str,
    verify_cmd: str | None,
    verify_cmd_source: str,
    verify_config_fingerprint: str,
    trust_repo: bool,
    explicit_agent_flag: bool,
    explicit_verify_flag: bool,
    json_mode: bool,
) -> tuple[SoloTrustRecord | None, bool]:
    """Evaluate trust/consent transparently on TTY and fail closed on non-TTY/CI."""
    assessment = evaluate_solo_trust_requirement(
        repo_common_dir=store.repo_common_dir,
        trust_record=store.load_trust(),
        capabilities=env.runner_capabilities,
        coding_runner=coding_runner,
        review_runner=review_runner,
        verify_cmd=verify_cmd,
        verify_cmd_source=verify_cmd_source,
        verify_config_fingerprint=verify_config_fingerprint,
    )
    if assessment.trust_matched:
        return assessment.matched_record, True

    candidate = SoloTrustRecord(
        repo_common_dir=str(store.repo_common_dir),
        verify_cmd_source=verify_cmd_source,
        verify_cmd=verify_cmd,
        verify_config_fingerprint=verify_config_fingerprint,
        coding_runner=coding_runner,
        review_runner=review_runner,
    )
    if trust_repo:
        return store.save_trust(candidate), True

    is_repo_sourced_verify = assessment.is_repo_sourced_verify
    needs_runner_consent = assessment.needs_runner_consent
    uses_external_provider = (
        coding_runner != RunnerKind.MOCK.value or review_runner != RunnerKind.MOCK.value
    )
    if not (
        is_repo_sourced_verify
        or needs_runner_consent
        or (uses_external_provider and not (explicit_agent_flag and explicit_verify_flag))
    ):
        return None, False

    redacted_cmd = redact_text(verify_cmd) if verify_cmd else "(none)"
    providers = (
        coding_runner
        if coding_runner == review_runner
        else f"coding={coding_runner}, review={review_runner}"
    )
    reasons: list[str] = []
    if is_repo_sourced_verify:
        reasons.append(f"repo-sourced verify command from `{verify_cmd_source}`")
    if needs_runner_consent:
        reasons.append(f"auto-approving provider `{providers}` requiring explicit user consent")
    if not reasons and uses_external_provider:
        reasons.append(f"untrusted repository sending code to provider `{providers}`")
    reason_text = "; ".join(reasons)

    if not _is_interactive_tty(json_mode=json_mode):
        hint = "pass `--trust-repo` to approve and persist in trust.json"
        if is_repo_sourced_verify and not needs_runner_consent:
            hint += ", or override with `--verify <cmd>` / `--no-verify`"
        raise SoloTrustError(
            f"Trust approval required ({reason_text}). "
            f"Verify command: `{redacted_cmd}` (source: `{verify_cmd_source}`). "
            f"Provider receiving repo code: `{providers}`. "
            f"Non-interactive mode cannot prompt; {hint}."
        )

    notice_lines = [
        f"Trust approval required before running in {store.repo_root.name}:",
        f"  Reason:         {reason_text}",
        f"  Verify source:  {verify_cmd_source}",
        f"  Verify command: {redacted_cmd}",
        f"  Provider(s):    {providers}",
    ]
    if needs_runner_consent:
        notice_lines.append(
            "  Warning:        Selected provider runs with auto-approval permissions inside "
            "the isolated worktree."
        )
    err_console.print(
        Panel.fit(
            rich_escape(redact_text("\n".join(notice_lines))),
            title="Solo Trust Gate",
            border_style="yellow",
        )
    )
    err_console.print(
        f"[bold]Authorize?[/bold] "
        f"{rich_escape('[y]es (this run) / [a]lways (save to trust.json) / [N]o: ')}",
        end="",
    )
    try:
        choice = sys.stdin.readline().strip().lower()
    except KeyboardInterrupt as exc:
        raise SoloTrustError("Trust prompt cancelled by user.") from exc

    if choice in {"a", "always"}:
        saved = store.save_trust(candidate)
        err_console.print(
            f"[dim]Saved trust approval to {rich_escape(str(store.trust_path))}[/dim]"
        )
        return saved, True
    if choice in {"y", "yes"}:
        return candidate, True
    raise SoloTrustError("Aborted: repository trust approval was declined.")


@contextmanager
def _install_stop_signal_handlers(stop_event: threading.Event) -> Iterator[None]:
    """Wire SIGINT/SIGTERM cleanly to `stop_event` on the main thread, restoring in `finally:`."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    previous: dict[signal.Signals, Any] = {}

    def _on_signal(_signum: int, _frame: Any) -> None:
        stop_event.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        with suppress(ValueError, OSError):
            previous[sig] = signal.getsignal(sig)
            signal.signal(sig, _on_signal)
    try:
        yield
    finally:
        for sig, prev in previous.items():
            with suppress(ValueError, OSError):
                signal.signal(sig, prev)


def _count_worktree_changed_files(
    worktree_path: Path,
    *,
    base_sha: str | None,
    git_bin: str | None = None,
) -> int:
    """Compute verifiable changed-file count in `worktree_path` via read-only hook-disabled Git."""
    if not worktree_path.is_dir():
        return 0
    resolved_git = git_bin or shutil.which("git") or "/usr/bin/git"
    env = build_probe_env()
    changed: set[str] = set()
    base_args = [
        resolved_git,
        "--no-optional-locks",
        "-c",
        "core.hooksPath=/dev/null",
        "-c",
        "core.fsmonitor=false",
    ]
    if base_sha:
        with suppress(OSError, ValueError):
            diff_res = run_subprocess_bounded(
                [*base_args, "diff", "--name-only", base_sha, "--"],
                cwd=worktree_path,
                env=env,
                timeout_sec=2.0,
                supervise=False,
            )
            if not diff_res.timed_out and diff_res.returncode == 0:
                changed.update(
                    line.strip() for line in diff_res.stdout.splitlines() if line.strip()
                )

    with suppress(OSError, ValueError):
        status_res = run_subprocess_bounded(
            [*base_args, "status", "--porcelain", "--untracked-files=all"],
            cwd=worktree_path,
            env=env,
            timeout_sec=2.0,
            supervise=False,
        )
        if not status_res.timed_out and status_res.returncode == 0:
            for line in status_res.stdout.splitlines():
                if len(line) < 4:
                    continue
                path_part = line[3:].strip()
                if " -> " in path_part:
                    path_part = path_part.split(" -> ", 1)[1].strip()
                if path_part:
                    changed.add(path_part)
    return len(changed)


class _SoloStderrHeartbeat:
    """Control-plane daemon timer emitting deterministic progress strictly on `stderr`."""

    def __init__(
        self,
        store: SoloStore,
        *,
        base_sha: str | None,
        total_budget_sec: float,
        json_mode: bool,
        tick_interval_sec: float = DEFAULT_HEARTBEAT_TICK_SEC,
        stderr_stream: TextIO | None = None,
    ) -> None:
        self._store = store
        self._base_sha = base_sha
        self._total_budget_sec = max(1.0, float(total_budget_sec))
        self._tick_interval_sec = max(0.02, float(tick_interval_sec))
        self._stderr_stream: TextIO = stderr_stream or sys.stderr
        self._use_live = _is_stderr_tty(json_mode=json_mode) and stderr_stream is None
        self._git_bin = shutil.which("git") or "/usr/bin/git"

        self._lock = threading.Lock()
        self._render_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._start_monotonic = time.monotonic()
        self._task_id: str | None = None
        self._phase = "init"
        self._round_num = 0
        self._worktree_path: Path | None = None
        self._changed_files_count = 0
        self._thread: threading.Thread | None = None
        self._live: Live | None = None
        self._tick_count = 0

    @property
    def tick_count(self) -> int:
        with self._lock:
            return self._tick_count

    def _format_status_line(self) -> str:
        with self._lock:
            task_label = self._task_id or "solo"
            phase = self._phase
            round_num = self._round_num
            changed_count = self._changed_files_count
            elapsed = max(0.0, time.monotonic() - self._start_monotonic)

        remaining = max(0.0, self._total_budget_sec - elapsed)
        stage_label = f"{phase}(r{round_num})" if round_num > 0 else phase
        return redact_text(
            f"[solo] {task_label} | stage={stage_label} | "
            f"elapsed={int(elapsed)}s/{int(round(self._total_budget_sec))}s "
            f"(rem {int(remaining)}s) | changed={changed_count} file(s)"
        )

    def _refresh_changed_count(self) -> None:
        with self._lock:
            wt = self._worktree_path
            base_sha = self._base_sha
        if wt is None:
            return
        count = _count_worktree_changed_files(wt, base_sha=base_sha, git_bin=self._git_bin)
        with self._lock:
            self._changed_files_count = count

    def _render(self) -> None:
        line = self._format_status_line()
        with self._render_lock:
            if self._stop_event.is_set():
                return
            if self._live is not None:
                with suppress(Exception):
                    self._live.update(Text(line, style="cyan"), refresh=True)
            else:
                with suppress(Exception):
                    self._stderr_stream.write(f"{line}\n")
                    self._stderr_stream.flush()

    def on_progress(self, event: SoloProgressEvent) -> None:
        with self._lock:
            self._task_id = event.task_id
            self._phase = event.phase
            self._round_num = event.round_num
            if self._worktree_path is None:
                with suppress(SoloStoreError):
                    self._worktree_path = self._store.task_worktree_dir(event.task_id)
        if not event.is_heartbeat:
            self._refresh_changed_count()
            self._render()

    def _loop(self) -> None:
        while not self._stop_event.wait(self._tick_interval_sec):
            self._refresh_changed_count()
            with self._lock:
                self._tick_count += 1
            self._render()

    def start(self) -> None:
        self._start_monotonic = time.monotonic()
        if self._use_live:
            live = Live(
                Text(self._format_status_line(), style="cyan"),
                console=err_console,
                refresh_per_second=2,
                transient=True,
            )
            live.start()
            self._live = live
        self._thread = threading.Thread(
            target=self._loop,
            name="forgecruise-solo-stderr-heartbeat",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        with self._render_lock:
            if self._live is not None:
                with suppress(Exception):
                    self._live.stop()
                self._live = None

    def __enter__(self) -> _SoloStderrHeartbeat:
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.stop()


_STATUS_BADGES: dict[SoloTaskStatus, tuple[str, str]] = {
    SoloTaskStatus.READY: ("READY", "bold green"),
    SoloTaskStatus.READY_UNVERIFIED: ("READY (UNVERIFIED)", "bold yellow"),
    SoloTaskStatus.SIMULATED: ("SIMULATED (NOT MERGEABLE)", "bold magenta"),
    SoloTaskStatus.NO_CHANGES: ("NO CHANGES", "bold cyan"),
    SoloTaskStatus.BOUNDARY_BLOCKED: ("BOUNDARY BLOCKED", "bold red"),
    SoloTaskStatus.TEST_TAMPER_BLOCKED: ("TEST TAMPER BLOCKED", "bold red"),
    SoloTaskStatus.NEEDS_ATTENTION: ("NEEDS ATTENTION", "bold red"),
    SoloTaskStatus.RUNNING: ("RUNNING", "bold blue"),
    SoloTaskStatus.MERGING: ("MERGING", "bold blue"),
    SoloTaskStatus.MERGED: ("MERGED", "bold green"),
    SoloTaskStatus.DROPPED: ("DROPPED", "dim"),
}

_GATE_BADGES: dict[SoloGateStatus, str] = {
    SoloGateStatus.PASSED: "[green]passed[/green]",
    SoloGateStatus.FAILED: "[red]failed[/red]",
    SoloGateStatus.BLOCKED: "[bold red]blocked[/bold red]",
    SoloGateStatus.SKIPPED: "[yellow]skipped[/yellow]",
    SoloGateStatus.PENDING: "[dim]pending[/dim]",
}


def _status_badge(status: SoloTaskStatus) -> tuple[str, str]:
    return _STATUS_BADGES.get(status, (status.value.upper(), "bold"))


def _gate_badge(status: SoloGateStatus) -> str:
    return _GATE_BADGES.get(status, rich_escape(status.value))


def _next_commands_for_task(record: SoloTaskRecord) -> dict[str, str | None]:
    tid = shlex.quote(record.task_id)
    has_diff = bool(
        record.head_sha and record.head_sha != record.base_sha and not record.no_changes
    )
    merge_cmd: str | None = None
    if record.status == SoloTaskStatus.READY or (
        record.status == SoloTaskStatus.MERGED and record.cleanup_pending
    ):
        merge_cmd = f"forgecruise merge {tid}"
    elif record.status == SoloTaskStatus.READY_UNVERIFIED:
        merge_cmd = f"forgecruise merge {tid} --accept-unverified"

    return {
        "diff": f"forgecruise diff {tid}" if has_diff else None,
        "diff_stat": f"forgecruise diff {tid} --stat" if has_diff else None,
        "merge": merge_cmd,
        "drop": None if record.status.is_terminal else f"forgecruise drop {tid}",
    }


def _primary_next_command(record: SoloTaskRecord) -> str:
    cmds = _next_commands_for_task(record)
    if record.status in {SoloTaskStatus.READY, SoloTaskStatus.READY_UNVERIFIED}:
        return cmds["merge"] or f"forgecruise diff {shlex.quote(record.task_id)}"
    if record.status == SoloTaskStatus.MERGED and record.cleanup_pending:
        return cmds["merge"] or "—"
    if record.status.is_active:
        return "(in progress)"
    if record.status.is_terminal:
        return "—"
    if record.status in {SoloTaskStatus.SIMULATED, SoloTaskStatus.NO_CHANGES}:
        return cmds["drop"] or "—"
    return cmds["diff"] or cmds["drop"] or "—"


def _gate_summary_compact(record: SoloTaskRecord) -> str:
    return (
        f"path={record.path_guard_status.value} "
        f"test={record.existing_test_guard_status.value} "
        f"rev={record.review_status.value} "
        f"ver={record.verify_status.value}"
    )


def _render_verification_receipt(record: SoloTaskRecord) -> None:
    """Render a crisp Verification Receipt panel on stdout."""
    label, badge_style = _status_badge(record.status)
    head_short = (record.head_sha or record.base_sha)[:12]
    redacted_verify = redact_text(record.verify_cmd) if record.verify_cmd else "none"

    lines: list[str] = [
        f"[bold]Status:[/bold] [{badge_style}]{rich_escape(label)}[/{badge_style}]",
        (
            f"[bold]Task:[/bold]   {rich_escape(record.task_id)} — "
            f"{rich_escape(redact_text(record.title))}"
        ),
        (
            f"[bold]Pinned:[/bold] {rich_escape(record.base_branch)} "
            f"({rich_escape(record.base_sha[:12])}..{rich_escape(head_short)}) "
            f"on branch `{rich_escape(record.branch_name)}`"
        ),
        (
            f"[bold]Runners:[/bold] coding={rich_escape(record.coding_runner)}, "
            f"review={rich_escape(record.review_runner or 'none')} | "
            f"duration={record.duration_ms / 1000.0:.1f}s | "
            f"rounds=review:{record.review_rounds}, autofix:{record.autofix_rounds}"
        ),
        "",
        "[bold]Gates:[/bold]",
        f"  PathGuard:           {_gate_badge(record.path_guard_status)}",
        f"  Existing-Test Guard: {_gate_badge(record.existing_test_guard_status)}",
        f"  Independent Review:  {_gate_badge(record.review_status)}"
        + (
            f" ({len(record.remaining_findings)} remaining finding(s))"
            if record.remaining_findings
            else ""
        ),
        (
            f"  Verify:              {_gate_badge(record.verify_status)} "
            f"(`{rich_escape(redacted_verify)}`, source: {rich_escape(record.verify_cmd_source)})"
        ),
        "",
        "[bold]Diff & Tests:[/bold]",
        f"  Changed files ({len(record.changed_files)}): "
        f"{rich_escape(_format_list(record.changed_files))}",
        f"  Added test files ({len(record.added_test_files)}): "
        f"{rich_escape(_format_list(record.added_test_files))}",
        f"  Modified existing test files ({len(record.touched_existing_test_files)}): "
        f"{rich_escape(_format_list(record.touched_existing_test_files))}",
    ]
    if record.verification_control_files:
        lines.append(
            f"  Verification control files ({len(record.verification_control_files)}): "
            f"{rich_escape(_format_list(record.verification_control_files))}"
        )
    if record.failure_reason:
        lines.extend(
            ["", f"[bold red]Reason:[/bold red] {rich_escape(redact_text(record.failure_reason))}"]
        )
    if record.remaining_findings:
        lines.extend(["", "[bold]Remaining Findings:[/bold]"])
        for finding in record.remaining_findings[:5]:
            fp = finding.file_path or "<repo>"
            loc = f"{fp}:{finding.line}" if finding.line else fp
            lines.append(
                f"  - {rich_escape(f'[{finding.severity.value}]')} "
                f"{rich_escape(redact_text(finding.title))} ({rich_escape(loc)})"
            )
        if len(record.remaining_findings) > 5:
            lines.append(f"  ... +{len(record.remaining_findings) - 5} more finding(s)")

    cmds = _next_commands_for_task(record)
    lines.extend(["", "[bold]Next Commands:[/bold]"])
    if cmds["diff"]:
        lines.append(f"  Inspect diff:  {rich_escape(cmds['diff'])}")
        if cmds["diff_stat"]:
            lines.append(f"  Diff summary:  {rich_escape(cmds['diff_stat'])}")
    if cmds["merge"]:
        lines.append(f"  Land changes:  {rich_escape(cmds['merge'])}")
    elif record.status == SoloTaskStatus.SIMULATED:
        lines.append("  [dim]Simulated (MockRunner) runs cannot be merged.[/dim]")
    if cmds["drop"]:
        lines.append(f"  Discard task:  {rich_escape(cmds['drop'])}")

    border = (
        "green"
        if record.status == SoloTaskStatus.READY
        else "yellow"
        if record.status in {SoloTaskStatus.READY_UNVERIFIED, SoloTaskStatus.NO_CHANGES}
        else "magenta"
        if record.status == SoloTaskStatus.SIMULATED
        else "red"
    )
    console.print(
        Panel(
            "\n".join(lines),
            title=f"Verification Receipt — {rich_escape(record.task_id)}",
            border_style=border,
            expand=False,
        )
    )


def cmd_do(
    goal: Annotated[
        str | None,
        typer.Argument(
            help="Task goal prompt (mutually exclusive with `--file`; never interpreted as a path)."
        ),
    ] = None,
    file: Annotated[
        Path | None,
        typer.Option(
            "--file",
            "-f",
            help=(
                "Read task goal prompt from an explicit file path (mutually exclusive with "
                "positional GOAL; never auto-executes commands parsed from the file)."
            ),
        ),
    ] = None,
    allow: Annotated[
        list[str] | None,
        typer.Option(
            "--allow",
            help="Repeatable allowed relative path/prefix/glob for diff boundary enforcement.",
        ),
    ] = None,
    authorize_protected: Annotated[
        list[str] | None,
        typer.Option(
            "--authorize-protected",
            help=(
                "Repeatable explicit authorization for protected paths, existing tests, or "
                "verification control files (strictly distinct from `--allow`)."
            ),
        ),
    ] = None,
    protect: Annotated[
        list[str] | None,
        typer.Option(
            "--protect", help="Repeatable additional protected relative path/prefix/glob."
        ),
    ] = None,
    verify: Annotated[
        str | None,
        typer.Option(
            "--verify",
            help="Explicit verification command (mutually exclusive with `--no-verify`).",
        ),
    ] = None,
    no_verify: Annotated[
        bool,
        typer.Option(
            "--no-verify",
            help=(
                "Skip verification (mutually exclusive with `--verify`; yields `ready_unverified`)."
            ),
        ),
    ] = False,
    agent: Annotated[
        str | None,
        typer.Option(
            "--agent", help="Coding runner override (`codex`, `antigravity`/`agy`, or `mock`)."
        ),
    ] = None,
    reviewer: Annotated[
        str | None,
        typer.Option(
            "--reviewer",
            help="Independent review runner override (`codex`, `antigravity`/`agy`, or `mock`).",
        ),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option("--model", help="Optional model ID override for the coding runner."),
    ] = None,
    effort: Annotated[
        ReasoningEffort | None,
        typer.Option("--effort", help="Optional reasoning effort level (`low`, `medium`, `high`)."),
    ] = None,
    rounds: Annotated[
        int,
        typer.Option("--rounds", min=0, help="Maximum bounded Auto-Fix rounds (default 2)."),
    ] = DEFAULT_SOLO_MAX_AUTOFIX_ROUNDS,
    timeout: Annotated[
        float | None,
        typer.Option(
            "--timeout", help="Total wall-clock timeout budget in seconds (default 3600)."
        ),
    ] = None,
    branch: Annotated[
        str | None,
        typer.Option(
            "--branch", help="Explicit local base branch to pin (useful when HEAD is detached)."
        ),
    ] = None,
    trust_repo: Annotated[
        bool,
        typer.Option(
            "--trust-repo",
            help=(
                "Non-interactive explicit consent for this repo's verify command and "
                "selected runners (persisted in out-of-repo trust.json)."
            ),
        ),
    ] = False,
    path: SoloRepoPathOpt = None,
    json_mode: SoloJsonOpt = False,
) -> None:
    """Run an isolated, verified L0 Solo task on the current Git repo with zero config."""
    for cond, msg in (
        (
            goal is not None and file is not None,
            "Cannot specify both positional GOAL and `--file`; provide exactly one.",
        ),
        (goal is None and file is None, "Provide a task GOAL argument or `--file <path>`."),
        (
            verify is not None and no_verify,
            "Cannot combine `--verify` and `--no-verify`; choose one.",
        ),
        (timeout is not None and timeout <= 0, "`--timeout` must be greater than 0 seconds."),
    ):
        if cond:
            _fail(msg, json_mode=json_mode, exit_code=2, error_code="invalid_arguments")

    try:
        if file is not None:
            goal_text = _read_goal_from_file(file)
        else:
            assert goal is not None
            goal_text = goal.strip()
            if not goal_text:
                raise SoloPreconditionError("GOAL cannot be empty or whitespace.")
        coding_override = _normalize_runner_option(agent, flag_name="--agent")
        review_override = _normalize_runner_option(reviewer, flag_name="--reviewer")
        allowed_paths = _validate_path_rules(allow, flag_name="--allow")
        authorized_protected = _validate_path_rules(
            authorize_protected, flag_name="--authorize-protected"
        )
        extra_protected = _validate_path_rules(protect, flag_name="--protect")
    except SoloPreconditionError as exc:
        _fail(str(exc), json_mode=json_mode, exit_code=2, error_code="invalid_arguments")
        return

    try:
        store = SoloStore((path or Path(".")).expanduser())
    except SoloStoreError as exc:
        _fail(str(exc), json_mode=json_mode, exit_code=2, error_code="precondition_error")
        return

    env = detect_solo_environment(store.repo_root, explicit_branch=branch)
    if env.precondition_error is not None:
        _fail(
            env.precondition_error,
            json_mode=json_mode,
            exit_code=2,
            error_code="precondition_error",
        )
    if env.repo_root is None or env.base_branch is None or env.base_sha is None:
        _fail(
            f"Failed to resolve Git repository preconditions for {store.repo_root}.",
            json_mode=json_mode,
            exit_code=2,
            error_code="precondition_error",
        )
        return

    try:
        coding_runner, review_runner_opt = resolve_solo_runners(
            coding_runner=coding_override,
            review_runner=review_override,
            env=env,
        )
        review_runner = review_runner_opt or coding_runner
        verify_cmd, verify_cmd_source = resolve_solo_verify(
            verify_cmd=verify,
            skip_verify=no_verify,
            env=env,
            reject_blank_explicit=True,
        )
    except SoloPreconditionError as exc:
        _fail(str(exc), json_mode=json_mode, exit_code=2, error_code="precondition_error")
        return

    effective_protected = merge_solo_protected_paths(env, extra_protected, ignore_invalid=True)
    _emit_startup_summary(
        repo_root=env.repo_root,
        base_branch=env.base_branch,
        base_sha=env.base_sha,
        is_dirty=env.is_dirty,
        coding_runner=coding_runner,
        review_runner=review_runner,
        verify_cmd=verify_cmd,
        verify_cmd_source=verify_cmd_source,
        allowed_paths=allowed_paths,
        protected_paths=effective_protected,
        authorized_protected_paths=authorized_protected,
        json_mode=json_mode,
    )

    verify_fp = compute_verify_config_fingerprint(
        env.repo_root, verify_cmd_source=verify_cmd_source, verify_cmd=verify_cmd
    )
    try:
        effective_trust, explicit_consent = _enforce_cli_trust_gate(
            store=store,
            env=env,
            coding_runner=coding_runner,
            review_runner=review_runner,
            verify_cmd=verify_cmd,
            verify_cmd_source=verify_cmd_source,
            verify_config_fingerprint=verify_fp,
            trust_repo=trust_repo,
            explicit_agent_flag=(coding_override is not None),
            explicit_verify_flag=(verify is not None or no_verify),
            json_mode=json_mode,
        )
    except SoloTrustError as exc:
        _fail(str(exc), json_mode=json_mode, exit_code=1, error_code="trust_required")
        return
    except SoloStoreError as exc:
        _fail(str(exc), json_mode=json_mode, exit_code=1, error_code="store_error")
        return

    total_timeout = float(timeout) if timeout is not None else DEFAULT_SOLO_TOTAL_TIMEOUT_SEC
    cleaned_model = model.strip() if model and model.strip() else None
    options = SoloRunOptions(
        goal=goal_text,
        branch=env.base_branch,
        coding_runner=coding_runner,
        review_runner=review_runner,
        coding_model=cleaned_model,
        coding_effort=effort,
        review_model=cleaned_model if cleaned_model and review_runner == coding_runner else None,
        review_effort=effort,
        verify_cmd=verify_cmd,
        verify_cmd_source=verify_cmd_source,
        skip_verify=no_verify,
        allowed_paths=allowed_paths,
        protected_paths=extra_protected,
        authorized_protected_paths=authorized_protected,
        explicit_runner_consent=explicit_consent,
        trust_record=effective_trust,
        max_autofix_rounds=rounds,
        coding_timeout_sec=min(float(DEFAULT_CODING_TIMEOUT_SEC), total_timeout),
        review_timeout_sec=min(float(DEFAULT_REVIEW_TIMEOUT_SEC), total_timeout),
        verify_timeout_sec=min(DEFAULT_SOLO_VERIFY_TIMEOUT_SEC, total_timeout),
        total_timeout_sec=total_timeout,
        heartbeat_interval_sec=None,
    )

    stop_event = threading.Event()
    heartbeat = _SoloStderrHeartbeat(
        store,
        base_sha=env.base_sha,
        total_budget_sec=total_timeout,
        json_mode=json_mode,
        tick_interval_sec=DEFAULT_HEARTBEAT_TICK_SEC,
    )
    try:
        runner = SoloTaskRunner(
            store,
            progress_callback=heartbeat.on_progress,
            detect_env_fn=lambda *_args, **_kwargs: env,
        )
        with _install_stop_signal_handlers(stop_event), heartbeat:
            record = runner.run(options, stop_event=stop_event)
    except KeyboardInterrupt:
        _fail(
            "Solo task interrupted by user (SIGINT).",
            json_mode=json_mode,
            exit_code=130,
            error_code="cancelled",
        )
        return
    except SoloTrustError as exc:
        _fail(str(exc), json_mode=json_mode, exit_code=1, error_code="trust_required")
        return
    except SoloPreconditionError as exc:
        _fail(str(exc), json_mode=json_mode, exit_code=2, error_code="precondition_error")
        return
    except (
        SoloError,
        SoloStoreError,
        OrchestratorLockError,
        WorkspaceError,
        RunnerExecutionError,
        ConfigError,
        ValueError,
        OSError,
    ) as exc:
        _fail(str(exc), json_mode=json_mode, exit_code=1, error_code="execution_error")
        return

    ok = record.status in _SUCCESS_SOLO_STATUSES
    exit_code = 0 if ok else 1
    if json_mode:
        _emit_json(
            {
                "ok": ok,
                "exit_code": exit_code,
                **record.model_dump(mode="json"),
                "gates": {
                    "path_guard": record.path_guard_status.value,
                    "existing_test_guard": record.existing_test_guard_status.value,
                    "review": record.review_status.value,
                    "verify": record.verify_status.value,
                },
                "next_commands": _next_commands_for_task(record),
                "warnings": [redact_text(w) for w in env.warnings],
            }
        )
    else:
        _render_verification_receipt(record)

    if exit_code != 0:
        raise typer.Exit(code=exit_code)


def cmd_tasks(
    all_tasks: Annotated[
        bool,
        typer.Option(
            "--all",
            "-a",
            help="Include terminal (`merged` and `dropped`) tasks in addition to active tasks.",
        ),
    ] = False,
    path: SoloRepoPathOpt = None,
    json_mode: SoloJsonOpt = False,
) -> None:
    """Reconcile and list L0 Solo tasks for the current repository."""
    try:
        store = SoloStore((path or Path(".")).expanduser())
        sandbox = GitWorktreeSandbox(
            store.repo_root,
            protected_paths=list(SOLO_DEFAULT_PROTECTED_PATHS),
            worktrees_root=store.worktrees_dir,
            state_dir=store.state_dir,
        )
        reconciled = store.reconcile_tasks(sandbox)
        records = store.list_tasks(include_terminal=all_tasks)
    except (SoloStoreError, OrchestratorLockError, WorkspaceError, OSError) as exc:
        _fail(str(exc), json_mode=json_mode, exit_code=1, error_code="tasks_error")
        return

    if json_mode:
        items = [
            {
                **rec.model_dump(mode="json"),
                "changed_files_count": len(rec.changed_files),
                "gate_summary": _gate_summary_compact(rec),
                "next_command": _primary_next_command(rec),
                "next_commands": _next_commands_for_task(rec),
            }
            for rec in records
        ]
        _emit_json(
            {
                "ok": True,
                "exit_code": 0,
                "repo_root": str(store.repo_root),
                "reconciled_ids": [rec.task_id for rec in reconciled],
                "include_all": all_tasks,
                "count": len(items),
                "tasks": items,
            }
        )
        return

    if reconciled:
        rec_ids = ", ".join(rec.task_id for rec in reconciled)
        err_console.print(
            f"[dim]Reconciled {len(reconciled)} interrupted solo task(s): "
            f"{rich_escape(rec_ids)}[/dim]"
        )

    if not records:
        scope_hint = "" if all_tasks else " (pass `--all` to include merged/dropped tasks)"
        console.print(
            f"[dim]No solo tasks found for {rich_escape(store.repo_root.name)}{scope_hint}. "
            'Run `forgecruise do "<goal>"` to start one.[/dim]'
        )
        return

    table = Table(title=f"ForgeCruise Solo Tasks ({rich_escape(store.repo_root.name)})")
    table.add_column("Task", style="bold cyan", no_wrap=True)
    table.add_column("Status", no_wrap=True)
    table.add_column("Base", no_wrap=True)
    table.add_column("Files", justify="right", no_wrap=True)
    table.add_column("Gates")
    table.add_column("Next Command")
    for rec in records:
        label, style = _status_badge(rec.status)
        table.add_row(
            rich_escape(rec.task_id),
            f"[{style}]{rich_escape(label)}[/{style}]",
            rich_escape(rec.base_branch),
            str(len(rec.changed_files)),
            rich_escape(_gate_summary_compact(rec)),
            rich_escape(_primary_next_command(rec)),
        )
    console.print(table)


def cmd_diff(
    task_id: Annotated[str, typer.Argument(help="Solo task ID to inspect (e.g. SOLO-001).")],
    stat_only: Annotated[
        bool,
        typer.Option("--stat", help="Emit `--stat` diff summary instead of full patch."),
    ] = False,
    path: SoloRepoPathOpt = None,
) -> None:
    """Emit deterministic pinned patch (`base_sha..head_sha`) for a Solo task."""
    try:
        patch = SoloLander(SoloStore((path or Path(".")).expanduser())).diff(
            task_id, stat=stat_only
        )
    except (SoloLandingError, SoloStoreError, WorkspaceError, ValueError, OSError) as exc:
        _fail(str(exc), json_mode=False, exit_code=1)
        return
    if patch:
        sys.stdout.write(patch)
        sys.stdout.flush()


def cmd_merge(
    task_id: Annotated[
        str,
        typer.Argument(
            help="Explicit Solo task ID to fast-forward land (e.g. SOLO-001; required)."
        ),
    ],
    accept_unverified: Annotated[
        bool,
        typer.Option(
            "--accept-unverified",
            help="Allow landing a `ready_unverified` task whose verification step was skipped.",
        ),
    ] = False,
    path: SoloRepoPathOpt = None,
    json_mode: SoloJsonOpt = False,
) -> None:
    """Fail-closed zero-drift `ff-only` merge of a verified Solo task onto its base branch."""
    try:
        record = SoloLander(SoloStore((path or Path(".")).expanduser())).merge(
            task_id, accept_unverified=accept_unverified
        )
    except (
        SoloLandingError,
        SoloError,
        SoloStoreError,
        OrchestratorLockError,
        WorkspaceError,
        ValueError,
        OSError,
    ) as exc:
        _fail(str(exc), json_mode=json_mode, exit_code=1, error_code="merge_failed")
        return

    cleaned_up = not record.cleanup_pending
    if json_mode:
        _emit_json(
            {"ok": True, "exit_code": 0, **record.model_dump(mode="json"), "cleaned_up": cleaned_up}
        )
        return

    merged_short = (record.merged_sha or record.head_sha or "")[:12]
    cleanup_note = (
        "worktree, temp branch, and cache cleaned up"
        if cleaned_up
        else "post-merge cleanup still pending (re-run `forgecruise merge`)"
    )
    console.print(
        f"[bold green]Merged {rich_escape(record.task_id)}[/bold green] into "
        f"[bold]{rich_escape(record.base_branch)}[/bold] at "
        f"[cyan]{rich_escape(merged_short)}[/cyan] ({rich_escape(cleanup_note)})."
    )


def cmd_drop(
    task_id: Annotated[
        str,
        typer.Argument(help="Explicit Solo task ID to discard (e.g. SOLO-001; required)."),
    ],
    force: Annotated[
        bool,
        typer.Option(
            "--force", help="Discard worktree even if it contains uncommitted manual edits."
        ),
    ] = False,
    path: SoloRepoPathOpt = None,
    json_mode: SoloJsonOpt = False,
) -> None:
    """Safely discard a non-active Solo task worktree, temporary branch, and cache."""
    try:
        record = SoloLander(SoloStore((path or Path(".")).expanduser())).drop(task_id, force=force)
    except (
        SoloLandingError,
        SoloError,
        SoloStoreError,
        OrchestratorLockError,
        WorkspaceError,
        ValueError,
        OSError,
    ) as exc:
        msg = str(exc)
        lower = msg.lower()
        if not force and ("dirty" in lower or "uncommitted" in lower) and "--force" not in lower:
            msg = f"{msg} Pass `--force` to discard uncommitted manual edits."
        _fail(msg, json_mode=json_mode, exit_code=1, error_code="drop_failed")
        return

    if json_mode:
        _emit_json({"ok": True, "exit_code": 0, "dropped": True, **record.model_dump(mode="json")})
        return

    console.print(
        f"[green]Dropped {rich_escape(record.task_id)}[/green] "
        f"(removed worktree, branch `{rich_escape(record.branch_name)}`, and task cache)."
    )


def register_solo_commands(
    app: typer.Typer,
    *,
    help_panel: str = PANEL_CORE_SOLO,
) -> None:
    """Register the 5 L0 Solo top-level verbs on `app` under `Core Solo (Zero-Config)`."""
    app.command("do", rich_help_panel=help_panel)(cmd_do)
    app.command("tasks", rich_help_panel=help_panel)(cmd_tasks)
    app.command("diff", rich_help_panel=help_panel)(cmd_diff)
    app.command("merge", rich_help_panel=help_panel)(cmd_merge)
    app.command("drop", rich_help_panel=help_panel)(cmd_drop)


__all__ = [
    "DEFAULT_HEARTBEAT_TICK_SEC",
    "PANEL_CORE_SOLO",
    "cmd_diff",
    "cmd_do",
    "cmd_drop",
    "cmd_merge",
    "cmd_tasks",
    "register_solo_commands",
]
