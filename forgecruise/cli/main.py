"""Thin, lock-safe Typer + Rich CLI for ForgeCruise delegating DI to `factory.py`."""

from __future__ import annotations

import json
import os
import secrets
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any
from uuid import uuid4

import typer
import uvicorn
import yaml
from pydantic import ValidationError
from rich.console import Console
from rich.markup import escape as rich_escape
from rich.table import Table

from forgecruise._safe_files import read_json_nofollow
from forgecruise.api.app import create_app, create_workspace_app
from forgecruise.bot_setup import (
    BotSetupError,
    render_bot_verification,
    run_bot_setup,
    run_bot_verify,
)
from forgecruise.cli.solo import PANEL_CORE_SOLO, register_solo_commands
from forgecruise.config import (
    ENV_OWNER,
    ENV_PROJECT,
    ENV_WORKER_ROLE,
    ENV_WORKSPACE,
    ConfigError,
    HandoffMode,
    HostKind,
    LocalOverridesConfig,
    ReviewPolicyConfig,
    RunnerKind,
    WorkerRole,
    WorkspaceConfig,
    WorkspaceContext,
    WorkspaceMode,
    _read_yaml_mapping,
    detect_git_origin_url,
    find_single_repo_root,
    find_workspace_root,
    list_workspace_projects,
    load_local_overrides,
    load_workspace_config,
    load_workspace_project_context,
    normalize_git_url,
    project_config_path,
    project_dir_path,
    read_default_workspace_hint,
    resolve_workspace,
    state_dir_path,
    validate_project_id,
    workspace_config_path,
)
from forgecruise.demo import create_demo_workspace
from forgecruise.doctor import render_doctor_table, run_doctor
from forgecruise.engine import PathBoundaryViolationError
from forgecruise.engine._helpers import resolve_stage_runner_config, resolve_verify_cmd
from forgecruise.factory import (
    build_engine,
    build_github_token_provider,
    build_runner,
    build_sandbox,
)
from forgecruise.handoff import ClaimConflictError, GitStateChannel, HandoffError
from forgecruise.harness.lessons import (
    FilesystemLessonStore,
    LessonInjector,
    LessonNotFoundError,
    LessonValidationError,
)
from forgecruise.harness.review_eval import (
    ReviewEvalBaselineDiff,
    ReviewEvalBlindingError,
    ReviewEvalError,
    ReviewEvalMatrixReport,
    compare_eval_reports,
    load_eval_report,
    load_eval_suite,
    resolve_case_outcome,
    run_review_eval_suite,
    save_eval_report,
)
from forgecruise.harness.telemetry import compute_latency_sample_counts, compute_telemetry
from forgecruise.hosts.github import GitHostError
from forgecruise.models import (
    BaseSyncStrategy,
    ControlIntent,
    ControlIntentKind,
    ControlIntentStatus,
    DispatchMode,
    FindingDisposition,
    HandoffEnvelope,
    HandoffStage,
    HandoffState,
    LessonStatus,
    MergeStrategy,
    NeedsHumanGate,
    ReasoningEffort,
    ReviewCompletionStatus,
    RunPhase,
    RunRecord,
    SpecContract,
    SpecKind,
    SpecStatus,
    compute_spec_sha,
)
from forgecruise.ports import AgentRunner
from forgecruise.projections import (
    load_project_harness_data,
    open_readonly_runtime_store,
    query_project_harness_snapshot,
    query_project_spec_views,
    redact_handoff_envelope,
    redact_ledger_resolution,
    redact_lesson,
    redact_optional_text,
    redact_path_boundary_check,
    redact_payload,
    redact_repo_url,
    redact_review_finding,
    redact_run_record,
    redact_text,
)
from forgecruise.repos import RepoManager
from forgecruise.review import ReadOnlyReviewViolationError, ReviewOrchestrator
from forgecruise.runners.codex import RunnerExecutionError
from forgecruise.scaffold import ScaffoldError, init_single_repo, init_workspace
from forgecruise.scheduler import (
    DAEMON_CONTROL_SPEC_ID,
    ConcurrentScheduler,
    OrchestratorLockError,
    ProcessFileLock,
    SchedulerSummary,
    daemon_artifact_paths,
    inspect_daemon_status,
)
from forgecruise.specs import FilesystemSpecStore, SpecNotFoundError, SpecValidationError
from forgecruise.store import RuntimeStore, backup_runtime_db
from forgecruise.workspace import WorkspaceError
from forgecruise.workspace_daemon import WorkspaceDaemon

app = typer.Typer(
    name="forgecruise",
    help="Self-hosted, GitHub-first autonomous software engineering engine.",
    no_args_is_help=True,
    add_completion=False,
)
workspace_app = typer.Typer(
    help="Initialize and manage multi-project control-plane workspaces.",
    no_args_is_help=True,
)
project_app = typer.Typer(
    help="Register, list, and sync target repositories inside a multi-project workspace.",
    no_args_is_help=True,
)
spec_app = typer.Typer(help="Author and govern unified Spec contracts.", no_args_is_help=True)
check_app = typer.Typer(
    help="Run deterministic control-plane guard checks against a worktree.",
    no_args_is_help=True,
)
run_app = typer.Typer(help="Drive autonomous orchestration runs.", no_args_is_help=True)
pr_app = typer.Typer(help="Approve Pull Requests clearing human gates.", no_args_is_help=True)
harness_app = typer.Typer(
    help=(
        "Inspect execution telemetry, failure clusters, improvement advisories, "
        "and blinded offline review evaluations."
    ),
    no_args_is_help=True,
)
lesson_app = typer.Typer(
    help="Manage Git-persisted, Reviewer-isolated engineering lessons.",
    no_args_is_help=True,
)
bot_app = typer.Typer(
    help="Configure and verify GitHub App Bot credentials on local or remote machines.",
    no_args_is_help=True,
)
db_app = typer.Typer(
    help="Back up and inspect ForgeCruise SQLite runtime databases.",
    no_args_is_help=True,
)

PANEL_SPEC_QUALITY = "Spec & Quality Workflow (L1–L2)"
PANEL_MULTI_TEAM = "Multi-Project & Team (L3–L4)"

register_solo_commands(app, help_panel=PANEL_CORE_SOLO)

app.add_typer(spec_app, name="spec", rich_help_panel=PANEL_SPEC_QUALITY)
app.add_typer(check_app, name="check", rich_help_panel=PANEL_SPEC_QUALITY)
app.add_typer(run_app, name="run", rich_help_panel=PANEL_SPEC_QUALITY)
app.add_typer(pr_app, name="pr", rich_help_panel=PANEL_SPEC_QUALITY)

app.add_typer(workspace_app, name="workspace", rich_help_panel=PANEL_MULTI_TEAM)
app.add_typer(project_app, name="project", rich_help_panel=PANEL_MULTI_TEAM)
app.add_typer(harness_app, name="harness", rich_help_panel=PANEL_MULTI_TEAM)
app.add_typer(lesson_app, name="lesson", rich_help_panel=PANEL_MULTI_TEAM)
app.add_typer(bot_app, name="bot", rich_help_panel=PANEL_MULTI_TEAM)
app.add_typer(db_app, name="db", rich_help_panel=PANEL_MULTI_TEAM)

console = Console()
err_console = Console(stderr=True)

_DAEMON_LOCK_MODES: frozenset[str] = frozenset({"daemon", "workspace_daemon"})
_WILDCARD_BIND_HOSTS: frozenset[str] = frozenset({"0.0.0.0", "::", "[::]"})

RepoPathOpt = Annotated[
    Path | None,
    typer.Option("--path", help="Target repository or multi-project workspace directory."),
]
ProjectOpt = Annotated[
    str | None,
    typer.Option("--project", "-p", help="Project ID inside a multi-project workspace."),
]
TargetRepoOpt = Annotated[
    Path | None,
    typer.Option("--repo", help="Override target Git repository path for this invocation."),
]
JsonOpt = Annotated[
    bool,
    typer.Option("--json", help="Emit deterministic machine-readable JSON output."),
]


def _emit_json(payload: Any) -> None:
    typer.echo(json.dumps(payload, indent=2, ensure_ascii=False))


def _fail(message: str, *, json_mode: bool, exit_code: int = 1) -> None:
    clean = redact_text(message)
    if json_mode:
        _emit_json({"ok": False, "error": clean, "exit_code": exit_code})
    else:
        err_console.print(f"[bold red]Error:[/bold red] {rich_escape(clean)}")
    raise typer.Exit(code=exit_code)


def _resolve_workspace_root_for_hub(path: Path | None, *, json_mode: bool) -> Path:
    explicit = path is not None
    start = (path or Path(".")).expanduser().resolve()
    ws_root = find_workspace_root(start)
    if ws_root is None and not explicit:
        hint = read_default_workspace_hint()
        if hint is not None and workspace_config_path(hint).is_file():
            ws_root = hint
    if ws_root is None:
        _fail(
            f"No multi-project workspace found at {start}. Run `forgecruise workspace init` first.",
            json_mode=json_mode,
            exit_code=2,
        )
        raise AssertionError("unreachable")
    return ws_root


def _load_workspace(
    repo_path: Path | None,
    *,
    project: str | None = None,
    repo_override: Path | None = None,
    json_mode: bool,
) -> tuple[WorkspaceContext, FilesystemSpecStore, FilesystemLessonStore]:
    try:
        ctx = resolve_workspace(
            repo_path or Path("."),
            project=project,
            repo_override=repo_override,
            explicit_path=(repo_path is not None),
        )
    except ConfigError as exc:
        _fail(str(exc), json_mode=json_mode, exit_code=2)
        raise AssertionError("unreachable") from exc

    spec_store = FilesystemSpecStore(ctx.specs_root, repo_root=ctx.control_root)
    lesson_store = FilesystemLessonStore(ctx.lessons_dir)
    return ctx, spec_store, lesson_store


@contextmanager
def _resource_lock(
    lock_path: Path,
    *,
    mode: str,
    scope: str,
    json_mode: bool,
) -> Iterator[ProcessFileLock]:
    """Acquire a resource-scoped single-writer OS flock, translating contention cleanly."""
    try:
        with ProcessFileLock(lock_path, mode=mode, scope=scope) as lock:
            yield lock
    except OrchestratorLockError as exc:
        _fail(str(exc), json_mode=json_mode, exit_code=1)
        raise AssertionError("unreachable") from exc
    except OSError as exc:
        _fail(f"Failed acquiring lock {lock_path}: {exc}", json_mode=json_mode, exit_code=1)
        raise AssertionError("unreachable") from exc


def _read_lock_holder_mode(lock_path: Path) -> str | None:
    """Inspect the JSON `mode` field written by the current lock holder, or None."""
    parsed, _exists, _err = read_json_nofollow(lock_path)
    if isinstance(parsed, dict) and isinstance(parsed.get("mode"), str):
        return parsed["mode"].strip().lower() or None
    return None


def _poll_intent_until_settled(
    store: RuntimeStore, intent: ControlIntent, wait_sec: float
) -> tuple[ControlIntent, bool]:
    if wait_sec <= 0:
        return intent, True
    deadline = time.monotonic() + wait_sec
    while time.monotonic() < deadline:
        current = store.get_intent(intent.id)
        if current is not None and current.status != ControlIntentStatus.PENDING:
            return current, False
        time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))
    final = store.get_intent(intent.id) or intent
    return final, final.status == ControlIntentStatus.PENDING


def _enqueue_and_maybe_wait_intent(
    ctx: WorkspaceContext,
    *,
    kind: ControlIntentKind,
    spec_id: str,
    payload: dict[str, Any] | None = None,
    wait_sec: float = 0.0,
) -> tuple[ControlIntent, bool]:
    """Persist a `ControlIntent` for a live daemon and optionally poll up to `wait_sec`."""
    with RuntimeStore(ctx.runtime_db) as store:
        intent = store.enqueue_intent(
            kind=kind,
            spec_id=spec_id,
            project_id=ctx.project_id or ctx.config.project_name,
            payload=payload,
        )
        return _poll_intent_until_settled(store, intent, wait_sec)


def _require_daemon_lock_holder(
    lock_path: Path, lock: ProcessFileLock, *, action_label: str, scope: str, json_mode: bool
) -> bool:
    if _read_lock_holder_mode(lock_path) in _DAEMON_LOCK_MODES:
        return True
    detail = f" ({lock.holder_details})" if lock.holder_details else ""
    _fail(
        f"Cannot {action_label}: {scope} is currently busy with a "
        f"non-daemon command{detail}. Wait for it to finish and retry.",
        json_mode=json_mode,
        exit_code=1,
    )
    return False


class VerifyStage(StrEnum):
    """Execution stage selector for `forgecruise verify`."""

    DISPATCH = "dispatch"
    CONVERGE = "converge"


# ----------------------------------------------------------------------
# Root commands: `init`, `doctor`, `serve`
# ----------------------------------------------------------------------


@app.command("init", rich_help_panel=PANEL_SPEC_QUALITY)
def cmd_init(
    path: RepoPathOpt = None,
    project_name: Annotated[str | None, typer.Option("--name")] = None,
    default_branch: Annotated[str, typer.Option("--default-branch")] = "main",
    pr_template: Annotated[
        bool,
        typer.Option(
            "--pr-template",
            help="Create `.github/pull_request_template.md` when absent (never overwrites).",
        ),
    ] = False,
    json_mode: JsonOpt = False,
) -> None:
    """Initialize standalone single-repo `.forgecruise/config.yaml` and `specs/`."""
    root = (path or Path(".")).expanduser().resolve()
    try:
        result = init_single_repo(
            root,
            project_name=project_name,
            default_branch=default_branch,
            pr_template=pr_template,
        )
    except (ScaffoldError, ConfigError, OSError) as exc:
        _fail(str(exc), json_mode=json_mode, exit_code=1)
        return

    if json_mode:
        _emit_json(result)
    else:
        cfg_rel = Path(result["config_path"]).relative_to(Path(result["repo_root"]))
        console.print(
            f"[green]Initialized ForgeCruise[/green] in [bold]{rich_escape(str(root))}[/bold] "
            f"(config: {rich_escape(str(cfg_rel))})"
        )
        if pr_template:
            status_word = "Created" if result.get("pr_template_created") else "Preserved existing"
            console.print(f"{status_word} `.github/pull_request_template.md`.")
        console.print(
            "[dim]Tip: Multi-repo Spec workspace? Run `forgecruise workspace init` "
            "in a dedicated specs repo.[/dim]"
        )


@app.command("doctor", rich_help_panel=PANEL_SPEC_QUALITY)
def cmd_doctor(
    path: RepoPathOpt = None,
    project: ProjectOpt = None,
    repo: TargetRepoOpt = None,
    verify_bot: Annotated[
        bool,
        typer.Option(
            "--verify-bot",
            help="Verify live GitHub App token minting and accessible repositories.",
        ),
    ] = False,
    json_mode: JsonOpt = False,
) -> None:
    """Verify Python, Git, runners, optional `gh`/`codex`/`agy`/`openssl`, and config validity."""
    result = run_doctor(
        path,
        project=project,
        repo=repo,
        verify_bot=verify_bot,
    )
    if json_mode:
        _emit_json(result.report)
    else:
        render_doctor_table(result, console, verify_bot=verify_bot)

    if result.exit_code != 0:
        raise typer.Exit(code=result.exit_code)


@app.command("serve", rich_help_panel=PANEL_MULTI_TEAM)
def cmd_serve(
    path: RepoPathOpt = None,
    project: ProjectOpt = None,
    repo: TargetRepoOpt = None,
    host: Annotated[str, typer.Option("--host")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port")] = 8787,
    demo_workspace: Annotated[
        bool,
        typer.Option(
            "--demo-workspace",
            help="Spin up a realistic temporary demo workspace populated across all states.",
        ),
    ] = False,
) -> None:
    """Start the strictly read-only FastAPI + SSE server (serving `web/dist` when built)."""
    if host.strip() in _WILDCARD_BIND_HOSTS:
        err_console.print(
            "[bold yellow]Warning:[/bold yellow] Binding ForgeCruise console to "
            f"[bold]{rich_escape(host)}[/bold] exposes the read-only API on all network "
            "interfaces. This is a visibility warning, not an authentication or access-control "
            "mechanism — place behind a VPN/reverse proxy with auth if reachable beyond localhost."
        )

    if demo_workspace:
        with tempfile.TemporaryDirectory(prefix="forgecruise-demo-") as tmp_dir:
            demo_repo = create_demo_workspace(Path(tmp_dir))
            console.print(
                f"[green]Serving ForgeCruise demo workspace[/green] at "
                f"[bold]http://{rich_escape(host)}:{port}[/bold] "
                f"(workspace: {rich_escape(str(demo_repo))})"
            )
            fastapi_app = create_app(demo_repo)
            uvicorn.run(fastapi_app, host=host, port=port, log_level="info")
        return

    if project is None and repo is None:
        start = (path or Path(".")).expanduser().resolve()
        ws_root = find_workspace_root(start)
        if ws_root is None and path is None:
            hint = read_default_workspace_hint()
            if hint is not None and workspace_config_path(hint).is_file():
                ws_root = hint
        if ws_root is not None:
            try:
                resolve_workspace(
                    start,
                    project=None,
                    repo_override=None,
                    explicit_path=(path is not None),
                )
            except ConfigError:
                try:
                    fastapi_app = create_workspace_app(ws_root)
                except ConfigError as exc:
                    _fail(str(exc), json_mode=False, exit_code=2)
                    return
                console.print(
                    f"[green]Serving ForgeCruise Workspace Console[/green] at "
                    f"[bold]http://{rich_escape(host)}:{port}[/bold] "
                    f"(workspace={rich_escape(str(ws_root))}, all projects)"
                )
                uvicorn.run(fastapi_app, host=host, port=port, log_level="info")
                return

    ctx, _spec_store, _lesson_store = _load_workspace(
        path, project=project, repo_override=repo, json_mode=False
    )
    label = (
        f"project={ctx.project_id}, workspace={ctx.workspace_root}"
        if ctx.project_id
        else f"repo={ctx.target_repo}"
    )
    console.print(
        f"[green]Serving ForgeCruise Engineering Console[/green] at "
        f"[bold]http://{rich_escape(host)}:{port}[/bold] ({rich_escape(label)})"
    )
    fastapi_app = create_app(ctx)
    uvicorn.run(fastapi_app, host=host, port=port, log_level="info")


# ----------------------------------------------------------------------
# `workspace` & `project` subcommands (Multi-Project Control Plane)
# ----------------------------------------------------------------------


@workspace_app.command("init")
def cmd_workspace_init(
    path: RepoPathOpt = None,
    projects_dir: Annotated[str, typer.Option("--projects-dir")] = "projects",
    runner: Annotated[RunnerKind, typer.Option("--runner")] = RunnerKind.MOCK,
    host: Annotated[HostKind, typer.Option("--host")] = HostKind.LOCAL,
    docs: Annotated[
        bool,
        typer.Option(
            "--docs/--no-docs",
            help="Generate starter README.md and AGENTS.md at workspace root when absent.",
        ),
    ] = True,
    app_id: Annotated[
        int | None,
        typer.Option("--app-id", help="GitHub App ID to persist under `github_app`."),
    ] = None,
    installation_id: Annotated[
        int | None,
        typer.Option(
            "--installation-id",
            help="GitHub App installation ID to persist under `github_app`.",
        ),
    ] = None,
    bot_name: Annotated[
        str | None,
        typer.Option("--bot-name", help="GitHub App Bot display name for `github_app`."),
    ] = None,
    bot_email: Annotated[
        str | None,
        typer.Option("--bot-email", help="GitHub App Bot commit email for `github_app`."),
    ] = None,
    private_key_path: Annotated[
        str | None,
        typer.Option(
            "--private-key-path",
            help="Path to the external GitHub App .pem private key (outside Git).",
        ),
    ] = None,
    json_mode: JsonOpt = False,
) -> None:
    """Initialize a multi-project control-plane workspace (`.forgecruise/workspace.yaml`)."""
    ws_root = (path or Path(".")).expanduser().resolve()
    try:
        result, ws_cfg = init_workspace(
            ws_root,
            projects_dir=projects_dir,
            runner=runner,
            host=host,
            docs=docs,
            app_id=app_id,
            installation_id=installation_id,
            bot_name=bot_name,
            bot_email=bot_email,
            private_key_path=private_key_path,
        )
    except ConfigError as exc:
        _fail(str(exc), json_mode=json_mode, exit_code=2)
        return
    except (ScaffoldError, OSError) as exc:
        _fail(str(exc), json_mode=json_mode, exit_code=1)
        return

    if json_mode:
        _emit_json(result)
    else:
        cfg_rel = Path(result["workspace_config_path"]).relative_to(Path(result["workspace_root"]))
        console.print(
            f"[green]Initialized ForgeCruise workspace[/green] in "
            f"[bold]{rich_escape(str(ws_root))}[/bold] (config: {rich_escape(str(cfg_rel))})"
        )
        if result["created_docs"]:
            console.print(f"Created starter docs: {rich_escape(', '.join(result['created_docs']))}")
        console.print("\n[bold]Next steps:[/bold]")
        console.print(
            "  1. Register a target repo: `forgecruise project add <id> --repo-url <url> --sync`"
        )
        step_idx = 2
        if ws_cfg.host == HostKind.GITHUB:
            if ws_cfg.github_app is not None:
                bot_cmd = "forgecruise bot setup --key-file /path/to/app.pem"
            else:
                bot_cmd = (
                    "forgecruise bot setup --app-id <id> --installation-id <id> "
                    "--key-file /path/to/app.pem"
                )
            console.print(f"  {step_idx}. Configure GitHub App Bot: `{bot_cmd}`")
            step_idx += 1
        console.print(f"  {step_idx}. Verify environment: `forgecruise doctor --project <id>`")


@project_app.command("list")
def cmd_project_list(
    path: RepoPathOpt = None,
    json_mode: JsonOpt = False,
) -> None:
    """List all repositories registered in the multi-project workspace."""
    ws_root = _resolve_workspace_root_for_hub(path, json_mode=json_mode)
    try:
        proj_ids = list_workspace_projects(ws_root)
    except ConfigError as exc:
        _fail(str(exc), json_mode=json_mode, exit_code=2)
        return
    records: list[dict[str, Any]] = []
    for proj_id in proj_ids:
        try:
            ctx = load_workspace_project_context(ws_root, proj_id)
        except ConfigError as exc:
            _fail(str(exc), json_mode=json_mode, exit_code=2)
            return
        repo_ready = (ctx.target_repo / ".git").exists()
        records.append(
            {
                "project_id": proj_id,
                "project_name": ctx.config.project_name,
                "repo_url": redact_repo_url(ctx.config.repo_url),
                "target_repo": str(ctx.target_repo),
                "checkout_mode": "managed" if ctx.is_managed_checkout else "local",
                "repo_ready": repo_ready,
                "default_branch": ctx.config.default_branch,
                "runner": ctx.config.runner.value,
                "host": ctx.config.host.value,
            }
        )

    if json_mode:
        _emit_json(records)
        return

    table = Table(title=f"ForgeCruise Workspace Projects ({rich_escape(ws_root.name)})")
    table.add_column("Project", style="bold cyan")
    table.add_column("Branch")
    table.add_column("Checkout")
    table.add_column("Ready")
    table.add_column("Target Repo / URL")
    for rec in records:
        table.add_row(
            rich_escape(str(rec["project_id"])),
            rich_escape(str(rec["default_branch"])),
            rich_escape(str(rec["checkout_mode"])),
            "yes" if rec["repo_ready"] else "pending sync",
            rich_escape(str(rec["repo_url"] or rec["target_repo"])),
        )
    console.print(table)


@project_app.command("add")
def cmd_project_add(
    project_id: str,
    repo_url: Annotated[str | None, typer.Option("--repo-url")] = None,
    repo_path: Annotated[str | None, typer.Option("--repo-path")] = None,
    project_name: Annotated[str | None, typer.Option("--name")] = None,
    default_branch: Annotated[str, typer.Option("--default-branch")] = "main",
    verify_cmd: Annotated[str, typer.Option("--verify-cmd")] = "pytest -q",
    setup_cmd: Annotated[str | None, typer.Option("--setup-cmd")] = None,
    prepend_worktree_pythonpath: Annotated[
        bool,
        typer.Option(
            "--prepend-worktree-pythonpath",
            help="Prepend worktree path to PYTHONPATH during verify_cmd (useful for Python repos).",
        ),
    ] = False,
    sync: Annotated[
        bool,
        typer.Option("--sync", help="Clone/fetch the target repo and run setup_cmd immediately."),
    ] = False,
    path: RepoPathOpt = None,
    json_mode: JsonOpt = False,
) -> None:
    """Register a target repository under `projects/<project_id>/`."""
    ws_root = _resolve_workspace_root_for_hub(path, json_mode=json_mode)
    if not repo_url and not repo_path:
        _fail(
            "Provide at least one of `--repo-url` or `--repo-path`.",
            json_mode=json_mode,
            exit_code=1,
        )
        return

    try:
        clean_id = validate_project_id(project_id)
        ws_cfg = load_workspace_config(ws_root)
    except ConfigError as exc:
        _fail(str(exc), json_mode=json_mode, exit_code=1)
        return

    lock_path = state_dir_path(ws_root) / "projects.lock"
    with _resource_lock(
        lock_path,
        mode="project_add",
        scope=f"workspace-projects:{ws_root.name}",
        json_mode=json_mode,
    ):
        proj_dir = project_dir_path(ws_root, ws_cfg, clean_id)
        cfg_file = project_config_path(proj_dir)
        if cfg_file.exists():
            _fail(f"Project {clean_id!r} already exists at {cfg_file}.", json_mode=json_mode)
            return

        proj_payload: dict[str, Any] = {
            "project_name": (project_name or clean_id).strip(),
        }
        if repo_url:
            proj_payload["repo_url"] = repo_url.strip()
        if repo_path:
            proj_payload["repo_path"] = repo_path.strip()
        proj_payload["default_branch"] = default_branch.strip()
        if setup_cmd:
            proj_payload["setup_cmd"] = setup_cmd.strip()
        proj_payload["default_verify_cmd"] = verify_cmd.strip()
        if prepend_worktree_pythonpath:
            proj_payload["prepend_worktree_pythonpath"] = True

        proj_dir.mkdir(parents=True, exist_ok=True)
        cfg_file.write_text(
            yaml.safe_dump(proj_payload, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )

        try:
            ctx = load_workspace_project_context(ws_root, clean_id)
        except ConfigError as exc:
            cfg_file.unlink(missing_ok=True)
            _fail(str(exc), json_mode=json_mode, exit_code=1)
            return

        spec_store = FilesystemSpecStore(ctx.specs_root, repo_root=ctx.control_root)
        spec_store.ensure_dirs()
        gitkeep = spec_store.active_dir / ".gitkeep"
        if not gitkeep.exists():
            gitkeep.write_text("", encoding="utf-8")

        sync_info: dict[str, Any] | None = None
        if sync:
            token_provider = build_github_token_provider(ctx.config)
            try:
                sync_res = RepoManager(
                    token_provider=token_provider, host_auth=ctx.config.host_auth
                ).ensure_ready(ctx, fetch=True, run_setup=True)
                sync_info = {
                    "action": sync_res.action,
                    "repo_path": str(sync_res.repo_path),
                    "setup_executed": sync_res.setup_executed,
                }
            except (WorkspaceError, GitHostError) as exc:
                _fail(str(exc), json_mode=json_mode, exit_code=1)
                return

    payload = {
        "ok": True,
        "project_id": clean_id,
        "config_path": str(cfg_file),
        "specs_dir": str(ctx.specs_root),
        "repo_url": redact_repo_url(ctx.config.repo_url),
        "target_repo": str(ctx.target_repo),
        "sync": sync_info,
    }
    if json_mode:
        _emit_json(payload)
    else:
        console.print(
            f"[green]Added project[/green] [bold]{rich_escape(clean_id)}[/bold] "
            f"(config: {rich_escape(str(cfg_file.relative_to(ws_root)))})"
        )


@project_app.command("sync")
def cmd_project_sync(
    project_id: str,
    skip_setup: Annotated[
        bool,
        typer.Option("--skip-setup", help="Skip executing project `setup_cmd`."),
    ] = False,
    no_fetch: Annotated[
        bool,
        typer.Option("--no-fetch", help="Skip `git fetch` when the managed clone already exists."),
    ] = False,
    path: RepoPathOpt = None,
    repo: TargetRepoOpt = None,
    json_mode: JsonOpt = False,
) -> None:
    """Clone or fetch the managed repository for `project_id` and run its `setup_cmd`."""
    ws_root = _resolve_workspace_root_for_hub(path, json_mode=json_mode)
    try:
        ctx = load_workspace_project_context(ws_root, project_id, repo_override=repo)
    except ConfigError as exc:
        _fail(str(exc), json_mode=json_mode, exit_code=2)
        return

    lock_path = ctx.state_dir / "repo-sync.lock"
    with _resource_lock(
        lock_path,
        mode="project_sync",
        scope=f"project-sync:{ctx.project_id}",
        json_mode=json_mode,
    ):
        token_provider = build_github_token_provider(ctx.config)
        try:
            res = RepoManager(
                token_provider=token_provider, host_auth=ctx.config.host_auth
            ).ensure_ready(
                ctx,
                fetch=not no_fetch,
                run_setup=not skip_setup,
                run_setup_on_clone=not skip_setup,
            )
        except (WorkspaceError, GitHostError) as exc:
            _fail(str(exc), json_mode=json_mode, exit_code=1)
            return

    payload = {
        "ok": True,
        "project_id": ctx.project_id,
        "action": res.action,
        "repo_path": str(res.repo_path),
        "repo_url": redact_repo_url(res.repo_url),
        "setup_executed": res.setup_executed,
        "setup_duration_ms": res.setup_result.duration_ms if res.setup_result else 0,
    }
    if json_mode:
        _emit_json(payload)
    else:
        setup_note = " + setup_cmd OK" if res.setup_executed else ""
        console.print(
            f"[green]Synced {rich_escape(str(ctx.project_id))}[/green] "
            f"({rich_escape(res.action)}: {rich_escape(str(res.repo_path))}{setup_note})"
        )


# ----------------------------------------------------------------------
# `spec` subcommands
# ----------------------------------------------------------------------


def _git_config_user_name(search_dirs: list[Path]) -> str | None:
    """Read `git config --get user.name` without running Git hooks."""
    git_bin = shutil.which("git")
    if not git_bin:
        return None
    cwd: Path | None = None
    for candidate in search_dirs:
        if candidate.is_dir():
            cwd = candidate
            break
    proc = subprocess.run(
        [git_bin, "-c", "core.hooksPath=/dev/null", "config", "--get", "user.name"],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        return proc.stdout.strip()
    return None


def _resolve_current_owner(ctx: WorkspaceContext) -> str | None:
    """Resolve current engineer handle from `FORGECRUISE_OWNER`, config, or `git user.name`."""
    env_owner = os.environ.get(ENV_OWNER, "").strip()
    if env_owner:
        return env_owner
    if ctx.config.owner_filter:
        return ctx.config.owner_filter
    return _git_config_user_name([ctx.target_repo, ctx.workspace_root, Path.cwd()])


@spec_app.command("list")
def cmd_spec_list(
    owner: Annotated[
        str | None,
        typer.Option("--owner", help="Filter specs by owner handle (or 'me')."),
    ] = None,
    target_branch: Annotated[
        str | None,
        typer.Option(
            "--target-branch",
            help="Filter specs by target_branch (or promote_from for Promotion Specs).",
        ),
    ] = None,
    include_body: Annotated[
        bool,
        typer.Option("--include-body/--no-include-body", help="Include markdown body in JSON."),
    ] = True,
    include_archived: Annotated[
        bool,
        typer.Option(
            "--include-archived/--no-include-archived",
            help="Include archived contracts.",
        ),
    ] = True,
    path: RepoPathOpt = None,
    project: ProjectOpt = None,
    json_mode: JsonOpt = False,
) -> None:
    """List Specs using the identical strictly read-only projection as `GET /api/specs`."""
    ctx, _spec_store, _lesson_store = _load_workspace(path, project=project, json_mode=json_mode)

    resolved_owner = _resolve_owner_option(ctx, owner, json_mode=json_mode) if owner else None

    store_res = open_readonly_runtime_store(ctx.runtime_db)
    try:
        views = query_project_spec_views(
            ctx,
            specs=_spec_store.list_specs(include_archived=True),
            store=store_res.store,
            include_body=include_body,
            include_archived=include_archived,
            owner=resolved_owner,
            target_branch=target_branch,
            redact=True,
        )
    except (SpecValidationError, OSError) as exc:
        _fail(str(exc), json_mode=json_mode, exit_code=1)
        return
    finally:
        if store_res.store is not None:
            store_res.store.close()

    if json_mode:
        _emit_json([view.model_dump(mode="json") for view in views])
        return

    table = Table(title=f"ForgeCruise Spec Contracts ({rich_escape(ctx.config.project_name)})")
    table.add_column("ID", style="bold cyan", no_wrap=True)
    table.add_column("Kind")
    table.add_column("Status")
    table.add_column("Owner")
    table.add_column("Dispatch")
    table.add_column("Target")
    table.add_column("Gate")
    table.add_column("Title")
    for view in views:
        if view.promote_from:
            target_display = (
                f"promote:{view.promote_from} -> {view.target_branch} "
                f"({view.branch_merged_count}/{view.branch_total_count})"
            )
        else:
            target_display = view.target_branch
        table.add_row(
            rich_escape(view.id),
            rich_escape(view.kind.value),
            rich_escape(view.status.value),
            rich_escape(view.owner or "-"),
            rich_escape(view.dispatch_mode.value),
            rich_escape(target_display),
            rich_escape(view.active_gate.value if view.active_gate else "-"),
            rich_escape(view.title),
        )
    console.print(table)


@spec_app.command("show")
def cmd_spec_show(
    spec_id: str,
    path: RepoPathOpt = None,
    project: ProjectOpt = None,
    json_mode: JsonOpt = False,
) -> None:
    """Inspect one Spec contract via the same read-only projection as `GET /api/specs/{id}`."""
    ctx, _spec_store, _lesson_store = _load_workspace(path, project=project, json_mode=json_mode)
    target = spec_id.strip().upper()
    store_res = open_readonly_runtime_store(ctx.runtime_db)
    try:
        views = query_project_spec_views(
            ctx,
            specs=_spec_store.list_specs(include_archived=True),
            store=store_res.store,
            include_body=True,
            include_archived=True,
            redact=True,
        )
    except (SpecValidationError, OSError) as exc:
        _fail(str(exc), json_mode=json_mode, exit_code=1)
        return
    finally:
        if store_res.store is not None:
            store_res.store.close()

    view = next((item for item in views if item.id == target), None)
    if view is None:
        _fail(f"Spec {target!r} not found", json_mode=json_mode, exit_code=1)
        return

    if json_mode:
        _emit_json(view.model_dump(mode="json"))
        return

    console.print(f"[bold]{rich_escape(view.id)}[/bold] — {rich_escape(view.title)}")
    console.print(
        f"Kind: [cyan]{rich_escape(view.kind.value)}[/cyan] | "
        f"Status: [bold]{rich_escape(view.status.value)}[/bold] | "
        f"Owner: {rich_escape(view.owner or '-')} | "
        f"Dispatch: {rich_escape(view.dispatch_mode.value)} | "
        f"Target: `{rich_escape(view.target_branch)}` | "
        f"File: `{rich_escape(view.file_path)}`"
    )
    if view.promote_from:
        promo_parts = [
            f"Promote: `{rich_escape(view.promote_from)}` -> `{rich_escape(view.target_branch)}`",
            f"Progress: {view.branch_merged_count}/{view.branch_total_count} merged",
            *([f"Merge Strategy: {view.merge_strategy.value}"] if view.merge_strategy else []),
        ]
        console.print(" | ".join(promo_parts))
        for label, items in (
            ("Members", view.branch_member_ids),
            ("Pending Branch Specs", view.pending_branch_specs),
        ):
            if items:
                console.print(f"{label}: {rich_escape(', '.join(items))}")
    else:
        meta_parts = [
            *([f"Base Branch: `{rich_escape(view.base_branch)}`"] if view.base_branch else []),
            *([f"Merge Strategy: {view.merge_strategy.value}"] if view.merge_strategy else []),
            *(
                [f"Promotion Spec: {rich_escape(view.promotion_spec_id)}"]
                if view.promotion_spec_id
                else []
            ),
            *(
                ["Pending promotion"]
                if view.status == SpecStatus.MERGED and not view.landed_on_default_branch
                else []
            ),
        ]
        if meta_parts:
            console.print(" | ".join(meta_parts))
    if view.reviewers:
        console.print(f"Reviewers: {rich_escape(', '.join(view.reviewers))}")
    if view.active_gate:
        console.print(
            f"[yellow]Needs You ({rich_escape(view.active_gate.value)}):[/yellow] "
            f"{rich_escape(view.gate_reason)}"
        )
    if view.suggested_cli:
        console.print(f"Action: [bold]{rich_escape(view.suggested_cli)}[/bold]")
    console.print("\n" + rich_escape(view.body_markdown.strip()))


def _sync_specs_and_event(
    ctx: WorkspaceContext,
    spec_store: FilesystemSpecStore,
    event_type: str,
    message: str,
    *,
    spec_id: str | None = None,
) -> None:
    with RuntimeStore(ctx.runtime_db) as store:
        store.sync_specs(spec_store.list_specs(include_archived=True))
        store.append_event(event_type, message, spec_id=spec_id)


def _spec_lock(ctx: WorkspaceContext, *, mode: str, json_mode: bool) -> Any:
    return _resource_lock(
        ctx.state_dir / "specs.lock",
        mode=mode,
        scope=f"specs:{ctx.project_id or ctx.config.project_name}",
        json_mode=json_mode,
    )


def _resolve_owner_default_me(ctx: WorkspaceContext, owner: str | None) -> str | None:
    if owner is None or owner.strip().lower() == "me":
        return _resolve_current_owner(ctx)
    return owner.strip() or None


@spec_app.command("new")
def cmd_spec_new(
    kind: SpecKind,
    slug: str,
    title: Annotated[str | None, typer.Option("--title")] = None,
    target_branch: Annotated[str | None, typer.Option("--target-branch")] = None,
    base_branch: Annotated[
        str | None,
        typer.Option(
            "--base-branch",
            help="Base branch to provision target_branch from when starting an integration branch.",
        ),
    ] = None,
    depends_on: Annotated[list[str] | None, typer.Option("--depends-on")] = None,
    allowed_path: Annotated[list[str] | None, typer.Option("--allowed-path")] = None,
    spec_review: Annotated[bool | None, typer.Option("--spec-review/--no-spec-review")] = None,
    owner: Annotated[
        str | None,
        typer.Option("--owner", help="Spec owner handle (defaults to FORGECRUISE_OWNER or git)."),
    ] = None,
    reviewer: Annotated[
        list[str] | None,
        typer.Option("--reviewer", help="Suggested reviewer handle (repeatable)."),
    ] = None,
    dispatch_mode: Annotated[
        DispatchMode | None,
        typer.Option("--dispatch-mode", help="Dispatch routing preference (local, shared, any)."),
    ] = None,
    spec_id: Annotated[
        str | None,
        typer.Option("--id", help="Explicit Spec ID override (e.g. FEAT-DS-001)."),
    ] = None,
    coding_model: Annotated[
        str | None,
        typer.Option("--coding-model", help="Optional per-Spec coding model override."),
    ] = None,
    coding_effort: Annotated[
        ReasoningEffort | None,
        typer.Option("--coding-effort", help="Optional per-Spec coding reasoning effort."),
    ] = None,
    review_model: Annotated[
        str | None,
        typer.Option("--review-model", help="Optional per-Spec independent review model override."),
    ] = None,
    review_effort: Annotated[
        ReasoningEffort | None,
        typer.Option("--review-effort", help="Optional per-Spec review reasoning effort."),
    ] = None,
    path: RepoPathOpt = None,
    project: ProjectOpt = None,
    json_mode: JsonOpt = False,
) -> None:
    """Create a new unified Spec contract under `specs/active/<ID>-<slug>/spec.md`."""
    ctx, spec_store, _lesson_store = _load_workspace(path, project=project, json_mode=json_mode)
    resolved_owner = _resolve_owner_default_me(ctx, owner)
    resolved_dispatch = (
        dispatch_mode if dispatch_mode is not None else ctx.config.default_dispatch_mode
    )
    with _spec_lock(ctx, mode="spec_new", json_mode=json_mode):
        try:
            created = spec_store.create_spec(
                kind=kind,
                slug=slug,
                title=title,
                target_branch=target_branch or ctx.config.default_branch,
                base_branch=base_branch,
                spec_id=spec_id,
                spec_id_strategy=ctx.config.spec_id_strategy,
                owner=resolved_owner,
                reviewers=reviewer,
                dispatch_mode=resolved_dispatch,
                depends_on=depends_on,
                allowed_paths=allowed_path,
                spec_review=spec_review,
                coding_model=coding_model,
                coding_effort=coding_effort,
                review_model=review_model,
                review_effort=review_effort,
            )
        except SpecValidationError as exc:
            _fail(str(exc), json_mode=json_mode, exit_code=1)
            return
        _sync_specs_and_event(
            ctx,
            spec_store,
            "spec.created",
            f"Created {created.id} ({created.title}).",
            spec_id=created.id,
        )

    if json_mode:
        _emit_json(created.model_dump(mode="json"))
    else:
        console.print(
            f"[green]Created[/green] [bold]{rich_escape(created.id)}[/bold] "
            f"at `{rich_escape(created.file_path)}`"
        )


@spec_app.command("retarget")
def cmd_spec_retarget(
    spec_ids: Annotated[
        list[str],
        typer.Argument(help="One or more Spec IDs to retarget onto `--target-branch`."),
    ],
    target_branch: Annotated[
        str,
        typer.Option("--target-branch", help="Destination target branch for the selected Specs."),
    ],
    base_branch: Annotated[
        str | None,
        typer.Option(
            "--base-branch",
            help="Optional base branch used to provision `--target-branch`.",
        ),
    ] = None,
    path: RepoPathOpt = None,
    project: ProjectOpt = None,
    json_mode: JsonOpt = False,
) -> None:
    """Atomically retarget mutable pre-execution Specs onto a shared development branch."""
    ctx, spec_store, _lesson_store = _load_workspace(path, project=project, json_mode=json_mode)
    normalized_ids = list(dict.fromkeys(sid.strip().upper() for sid in spec_ids if sid.strip()))
    if not normalized_ids:
        _fail("Provide at least one Spec ID to retarget.", json_mode=json_mode, exit_code=1)
        return

    with (
        _spec_lock(ctx, mode="spec_retarget", json_mode=json_mode),
        RuntimeStore(ctx.runtime_db) as store,
    ):
        for sid in normalized_ids:
            for run in store.list_runs(spec_id=sid):
                if run.phase.is_transient:
                    _fail(
                        f"Cannot retarget {sid}: active run {run.id} is in phase "
                        f"{run.phase.value!r}.",
                        json_mode=json_mode,
                        exit_code=1,
                    )
                    return
                if run.pr_number is not None:
                    _fail(
                        f"Cannot retarget {sid}: run {run.id} already has PR #{run.pr_number}.",
                        json_mode=json_mode,
                        exit_code=1,
                    )
                    return

        try:
            updated = spec_store.retarget_specs(
                normalized_ids, target_branch=target_branch, base_branch=base_branch
            )
        except (SpecNotFoundError, SpecValidationError) as exc:
            _fail(str(exc), json_mode=json_mode, exit_code=1)
            return

        store.sync_specs(spec_store.list_specs(include_archived=True))
        for spec in updated:
            store.append_event(
                "spec.updated",
                f"Retargeted {spec.id} to target_branch={spec.target_branch!r}.",
                spec_id=spec.id,
                payload={"target_branch": spec.target_branch, "base_branch": spec.base_branch},
            )

    if json_mode:
        _emit_json([spec.model_dump(mode="json") for spec in updated])
    else:
        for spec in updated:
            base_note = f" (base: `{rich_escape(spec.base_branch)}`)" if spec.base_branch else ""
            console.print(
                f"[green]Retargeted[/green] [bold]{rich_escape(spec.id)}[/bold] -> "
                f"`{rich_escape(spec.target_branch)}`{base_note}"
            )


@spec_app.command("promote")
def cmd_spec_promote(
    source_branch: Annotated[
        str,
        typer.Argument(help="Integration branch to promote (`promote_from`)."),
    ],
    into: Annotated[
        str,
        typer.Option("--into", help="Destination target branch to promote into."),
    ],
    title: Annotated[str | None, typer.Option("--title")] = None,
    slug: Annotated[str | None, typer.Option("--slug")] = None,
    kind: Annotated[SpecKind, typer.Option("--kind")] = SpecKind.FEAT,
    spec_id: Annotated[str | None, typer.Option("--id")] = None,
    merge_strategy: Annotated[
        MergeStrategy | None,
        typer.Option("--merge-strategy", help="PR merge strategy (squash, merge, rebase)."),
    ] = None,
    base_sync: Annotated[
        BaseSyncStrategy,
        typer.Option(
            "--base-sync",
            help="Target-branch drift verification strategy (trial_merge, merge_base, none).",
        ),
    ] = BaseSyncStrategy.TRIAL_MERGE,
    verify_cmd: Annotated[str | None, typer.Option("--verify-cmd")] = None,
    integration_review: Annotated[
        bool,
        typer.Option(
            "--integration-review/--no-integration-review",
            help="Run holistic 0-lessons Independent Review before Promotion merge.",
        ),
    ] = True,
    wait_for_branch_specs: Annotated[
        bool,
        typer.Option(
            "--wait-for-branch-specs/--no-wait-for-branch-specs",
            help="Wait for all non-closed Specs targeting source_branch to merge first.",
        ),
    ] = True,
    owner: Annotated[
        str | None,
        typer.Option("--owner", help="Spec owner handle (defaults to FORGECRUISE_OWNER or git)."),
    ] = None,
    ready: Annotated[
        bool,
        typer.Option("--ready", help="Immediately mark the Promotion Spec ready."),
    ] = False,
    path: RepoPathOpt = None,
    project: ProjectOpt = None,
    json_mode: JsonOpt = False,
) -> None:
    """Create a Promotion Spec consolidating an integration branch into `--into`."""
    ctx, spec_store, _lesson_store = _load_workspace(path, project=project, json_mode=json_mode)
    resolved_owner = _resolve_owner_default_me(ctx, owner)
    with _spec_lock(ctx, mode="spec_promote", json_mode=json_mode):
        try:
            created = spec_store.create_promotion_spec(
                promote_from=source_branch,
                target_branch=into,
                kind=kind,
                title=title,
                slug=slug,
                spec_id=spec_id,
                merge_strategy=merge_strategy,
                integration_review=integration_review,
                wait_for_branch_specs=wait_for_branch_specs,
                base_sync_strategy=base_sync,
                verify_cmd=verify_cmd,
                owner=resolved_owner,
                dispatch_mode=ctx.config.default_dispatch_mode,
                spec_id_strategy=ctx.config.spec_id_strategy,
            )
            if ready:
                created = spec_store.mark_ready(created.id)
        except (SpecNotFoundError, SpecValidationError) as exc:
            _fail(str(exc), json_mode=json_mode, exit_code=1)
            return
        _sync_specs_and_event(
            ctx,
            spec_store,
            "spec.created",
            f"Created Promotion Spec {created.id} ({created.promote_from} -> "
            f"{created.target_branch}).",
            spec_id=created.id,
        )

    if json_mode:
        _emit_json(created.model_dump(mode="json"))
    else:
        console.print(
            f"[green]Created Promotion Spec[/green] [bold]{rich_escape(created.id)}[/bold] "
            f"(`{rich_escape(str(created.promote_from))}` -> "
            f"`{rich_escape(created.target_branch)}`, "
            f"status={rich_escape(created.status.value)}, members={len(created.depends_on)}) "
            f"at `{rich_escape(created.file_path)}`"
        )


@spec_app.command("check")
def cmd_spec_check(
    spec_id: str,
    path: RepoPathOpt = None,
    project: ProjectOpt = None,
    json_mode: JsonOpt = False,
) -> None:
    """Validate Spec frontmatter, markdown body, and dependency graph acyclicity."""
    _ctx, spec_store, _lesson_store = _load_workspace(path, project=project, json_mode=json_mode)
    try:
        issues = spec_store.check_spec(spec_id)
    except (SpecNotFoundError, SpecValidationError) as exc:
        _fail(str(exc), json_mode=json_mode, exit_code=1)
        return

    ok = len(issues) == 0
    if json_mode:
        _emit_json({"ok": ok, "spec_id": spec_id.strip().upper(), "issues": issues})
    elif ok:
        console.print(f"[green]Spec {rich_escape(spec_id.strip().upper())} is valid.[/green]")
    else:
        for issue in issues:
            err_console.print(f"- {rich_escape(issue)}")
    if not ok:
        raise typer.Exit(code=1)


def _run_spec_state_command(
    spec_id: str,
    *,
    mode: str,
    event_type: str,
    action_fn: Callable[[FilesystemSpecStore, str], SpecContract],
    event_msg: Callable[[SpecContract], str],
    text_msg: Callable[[SpecContract], str],
    path: Path | None,
    project: str | None,
    json_mode: bool,
) -> None:
    ctx, spec_store, _lesson_store = _load_workspace(path, project=project, json_mode=json_mode)
    with _spec_lock(ctx, mode=mode, json_mode=json_mode):
        try:
            updated = action_fn(spec_store, spec_id)
        except (SpecNotFoundError, SpecValidationError) as exc:
            _fail(str(exc), json_mode=json_mode, exit_code=1)
            return
        _sync_specs_and_event(ctx, spec_store, event_type, event_msg(updated), spec_id=updated.id)
    if json_mode:
        _emit_json(updated.model_dump(mode="json"))
    else:
        console.print(text_msg(updated))


@spec_app.command("ready")
def cmd_spec_ready(
    spec_id: str,
    path: RepoPathOpt = None,
    project: ProjectOpt = None,
    json_mode: JsonOpt = False,
) -> None:
    """Mark a draft Spec ready (pauses at `review_required` when `spec_review: true`)."""
    _run_spec_state_command(
        spec_id,
        mode="spec_ready",
        event_type="spec.updated",
        action_fn=lambda store, sid: store.mark_ready(sid),
        event_msg=lambda s: f"Spec {s.id} transitioned to {s.status.value}.",
        text_msg=lambda s: (
            f"[green]Spec {rich_escape(s.id)}[/green] status -> "
            f"[bold]{rich_escape(s.status.value)}[/bold]"
        ),
        path=path,
        project=project,
        json_mode=json_mode,
    )


@spec_app.command("approve")
def cmd_spec_approve(
    spec_id: str,
    path: RepoPathOpt = None,
    project: ProjectOpt = None,
    json_mode: JsonOpt = False,
) -> None:
    """Approve a `review_required` Spec contract so autonomous execution can proceed."""
    _run_spec_state_command(
        spec_id,
        mode="spec_approve",
        event_type="spec.approved",
        action_fn=lambda store, sid: store.approve_spec(sid),
        event_msg=lambda s: f"Spec {s.id} approved and marked ready.",
        text_msg=lambda s: (
            f"[green]Approved {rich_escape(s.id)}[/green]; status -> "
            f"[bold]{rich_escape(s.status.value)}[/bold]"
        ),
        path=path,
        project=project,
        json_mode=json_mode,
    )


@spec_app.command("claim")
def cmd_spec_claim(
    spec_id: str,
    ade_provider: Annotated[
        str | None,
        typer.Option("--ade-provider", help="Optional ADE provider identifier (e.g. orca)."),
    ] = None,
    workspace_ref: Annotated[
        str | None,
        typer.Option("--workspace-ref", help="Optional ADE workspace reference."),
    ] = None,
    session_ref: Annotated[
        str | None,
        typer.Option("--session-ref", help="Optional ADE agent session reference."),
    ] = None,
    path: RepoPathOpt = None,
    project: ProjectOpt = None,
    repo: TargetRepoOpt = None,
    json_mode: JsonOpt = False,
) -> None:
    """Validate readiness, dependencies & promotion drain under lock, and claim in `fc/state`."""
    ctx, spec_store, lesson_store = _load_workspace(
        path, project=project, repo_override=repo, json_mode=json_mode
    )
    with _resource_lock(
        ctx.state_dir / "specs.lock",
        mode="spec_claim",
        scope=f"specs:{ctx.project_id or ctx.config.project_name}",
        json_mode=json_mode,
    ):
        try:
            spec = spec_store.get_spec(spec_id)
        except (SpecNotFoundError, SpecValidationError) as exc:
            _fail(str(exc), json_mode=json_mode, exit_code=1)
            return

        if spec.archived or spec.status != SpecStatus.READY:
            _fail(
                f"Spec {spec.id} is not claimable (status={spec.status.value}, "
                f"archived={spec.archived}).",
                json_mode=json_mode,
                exit_code=1,
            )
            return

        if spec.spec_review and not spec.spec_approved:
            _fail(
                f"Spec {spec.id} requires upfront spec approval (`spec_approved: true`) "
                "before claim.",
                json_mode=json_mode,
                exit_code=1,
            )
            return

        try:
            all_specs = spec_store.list_specs(include_archived=True)
        except (SpecValidationError, OSError) as exc:
            _fail(str(exc), json_mode=json_mode, exit_code=1)
            return
        specs_by_id = {item.id: item for item in all_specs}
        unmet_deps = [
            dep
            for dep in spec.depends_on
            if dep not in specs_by_id or specs_by_id[dep].status != SpecStatus.MERGED
        ]
        if unmet_deps:
            _fail(
                f"Spec {spec.id} has unmet dependencies: {', '.join(unmet_deps)}.",
                json_mode=json_mode,
                exit_code=1,
            )
            return

        # Verify Promotion Spec branch drain under lock.
        if spec.is_promotion and spec.promote_from and spec.wait_for_branch_specs:
            pending_members = sorted(
                item.id
                for item in all_specs
                if item.id != spec.id
                and item.target_branch == spec.promote_from
                and item.status not in {SpecStatus.MERGED, SpecStatus.CLOSED}
            )
            if pending_members:
                _fail(
                    f"Promotion Spec {spec.id} cannot be claimed until all branch Specs on "
                    f"{spec.promote_from!r} merge: {', '.join(pending_members)}.",
                    json_mode=json_mode,
                    exit_code=1,
                )
                return

        spec_sha = compute_spec_sha(spec)
        branch_name = (
            spec.promote_from
            if spec.is_promotion and spec.promote_from
            else f"fc/{spec.id}-{spec.slug}"
        )
        lessons = LessonInjector(lesson_store).select_for_coding(spec)

        claimed_envelope: HandoffEnvelope | None = None
        if ctx.config.handoff_mode == HandoffMode.GIT_STATE:
            channel = GitStateChannel(
                ctx.workspace_root,
                handoff_branch=ctx.config.handoff_branch,
                single_repo=(ctx.mode == WorkspaceMode.SINGLE_REPO),
            )
            envelope = HandoffEnvelope(
                project_id=ctx.project_id or ctx.config.project_name,
                spec_id=spec.id,
                spec_sha=spec_sha,
                owner=spec.owner,
                executor_host=ctx.config.resolved_host_id(),
                stage=HandoffStage.DISPATCH,
                state=HandoffState.CLAIMING,
                branch_name=branch_name,
                lessons_used=[lesson.id for lesson in lessons],
                ade_provider=ade_provider,
                ade_workspace_ref=workspace_ref,
                ade_session_ref=session_ref,
            )
            try:
                claimed_envelope = channel.claim_spec(envelope, allow_same_host_reclaim=True)
            except (ClaimConflictError, HandoffError) as exc:
                _fail(str(exc), json_mode=json_mode, exit_code=1)
                return

    payload = {
        "ok": True,
        "spec_id": spec.id,
        "spec_sha": spec_sha,
        "branch_name": branch_name,
        "target_branch": spec.target_branch,
        "spec": spec.model_dump(mode="json"),
        "lessons": [redact_lesson(lesson).model_dump(mode="json") for lesson in lessons],
        "claimed_in_handoff": claimed_envelope is not None,
        "envelope": (
            redact_handoff_envelope(claimed_envelope).model_dump(mode="json")
            if claimed_envelope
            else None
        ),
    }
    if json_mode:
        _emit_json(payload)
    else:
        claim_note = " (claimed in fc/state)" if claimed_envelope is not None else ""
        console.print(
            f"[green]Claimed {rich_escape(spec.id)}[/green]{claim_note} — "
            f"branch `{rich_escape(branch_name)}`, lessons={len(lessons)}, "
            f"spec_sha=`{spec_sha[:12]}`"
        )


# ----------------------------------------------------------------------
# Lean ADE-Agnostic Atomic Primitives: `check paths`, `verify`, `review`
# ----------------------------------------------------------------------


def _load_spec_and_worktree(
    spec_id: str,
    worktree: Path,
    *,
    path: Path | None,
    project: str | None,
    repo: Path | None,
    json_mode: bool,
) -> tuple[WorkspaceContext, FilesystemSpecStore, FilesystemLessonStore, SpecContract, Path]:
    ctx, spec_store, lesson_store = _load_workspace(
        path, project=project, repo_override=repo, json_mode=json_mode
    )
    try:
        spec = spec_store.get_spec(spec_id)
    except (SpecNotFoundError, SpecValidationError) as exc:
        _fail(str(exc), json_mode=json_mode, exit_code=1)
        raise typer.Exit(code=1) from exc
    wt_path = worktree.expanduser().resolve()
    if not wt_path.is_dir():
        _fail(f"Worktree directory not found: {wt_path}", json_mode=json_mode, exit_code=1)
        raise typer.Exit(code=1)
    return ctx, spec_store, lesson_store, spec, wt_path


def _resolve_worktree_base_sha(
    sandbox: Any, wt_path: Path, base_sha: str | None, *, target_branch: str | None = None
) -> str | None:
    if base_sha:
        resolve_oid = getattr(sandbox, "resolve_commit_oid", None)
        return str(resolve_oid(wt_path, base_sha)) if callable(resolve_oid) else base_sha
    if target_branch is not None:
        return str(sandbox.resolve_base_sha(wt_path, target_branch))
    return None


@check_app.command("paths")
def cmd_check_paths(
    spec_id: str,
    worktree: Annotated[
        Path,
        typer.Option("--worktree", help="Path to the isolated Git worktree to inspect."),
    ],
    base_sha: Annotated[
        str | None,
        typer.Option("--base-sha", help="Explicit base commit SHA (defaults to merge-base)."),
    ] = None,
    path: RepoPathOpt = None,
    project: ProjectOpt = None,
    repo: TargetRepoOpt = None,
    json_mode: JsonOpt = False,
) -> None:
    """Stateless path-boundary guard using ONLY `WorkspaceSandbox` (zero DB/engine overhead)."""
    ctx, _spec_store, _lesson_store, spec, wt_path = _load_spec_and_worktree(
        spec_id, worktree, path=path, project=project, repo=repo, json_mode=json_mode
    )
    try:
        sandbox = build_sandbox(ctx)
        resolved_base = _resolve_worktree_base_sha(
            sandbox, wt_path, base_sha, target_branch=spec.target_branch
        )
        assert resolved_base is not None
        boundary = sandbox.check_path_boundaries(wt_path, resolved_base, spec)
    except (WorkspaceError, GitHostError) as exc:
        _fail(str(exc), json_mode=json_mode, exit_code=1)
        return

    payload = redact_payload(
        {
            "ok": boundary.passed,
            "spec_id": spec.id,
            "worktree": str(wt_path),
            "allowed_paths_mode": ctx.config.boundary_policy.allowed_paths_mode.value,
            "test_integrity_mode": ctx.config.boundary_policy.test_integrity_mode.value,
            **boundary.model_dump(mode="json"),
        }
    )
    if json_mode:
        _emit_json(payload)
    else:
        policy_line = (
            f"Policy: allowed_paths_mode={ctx.config.boundary_policy.allowed_paths_mode.value}, "
            f"test_integrity_mode={ctx.config.boundary_policy.test_integrity_mode.value}"
        )
        stats = boundary.diff_stats
        budget_note = (
            f" [EXCEEDS BUDGET: >{stats.max_files_warning} files or "
            f">{stats.max_lines_warning} lines]"
            if stats.exceeds_budget
            else ""
        )
        stats_line = (
            f"Diff stats: {stats.files_changed} file(s), "
            f"+{stats.insertions}/-{stats.deletions} lines, "
            f"{stats.binary_files} binary{budget_note}"
        )
        out_console = console if boundary.passed else err_console
        if boundary.passed:
            out_console.print(
                f"[green]Path boundaries clean[/green] for [bold]{rich_escape(spec.id)}[/bold] "
                f"({len(boundary.changed_files)} changed file(s))."
            )
        else:
            out_console.print(
                f"[bold red]Path boundary violation[/bold red] for "
                f"[bold]{rich_escape(spec.id)}[/bold]: {rich_escape(redact_text(boundary.reason))}"
            )
        out_console.print(f"  {rich_escape(policy_line)}")
        out_console.print(f"  {rich_escape(stats_line)}")
        if not boundary.passed:
            if boundary.unauthorized_protected:
                out_console.print(
                    "  Unauthorized protected paths: "
                    + rich_escape(redact_text(", ".join(boundary.unauthorized_protected)))
                )
            if boundary.outside_allowed:
                out_console.print(
                    "  Outside allowed_paths (hard): "
                    + rich_escape(redact_text(", ".join(boundary.outside_allowed)))
                )
            if boundary.nonwaivable_reasons:
                out_console.print(
                    "  Non-waivable reasons: "
                    + rich_escape(", ".join(r.value for r in boundary.nonwaivable_reasons))
                )
            else:
                out_console.print(f"  Waivable: {'yes' if boundary.waivable else 'no'}")

        for label, items in (
            ("[yellow]Verification control files:[/yellow]", boundary.verification_control_files),
            (
                "[yellow]Modified/deleted test files:[/yellow]",
                boundary.modified_or_deleted_test_files,
            ),
            ("Added test files:", boundary.added_test_files),
            ("[yellow]Advisory outside allowed_paths:[/yellow]", boundary.advisory_outside_allowed),
            ("[yellow]Suspected dot-typo roots:[/yellow]", boundary.dot_typo_roots),
        ):
            if items:
                out_console.print(f"  {label} {rich_escape(redact_text(', '.join(items)))}")

    if not boundary.passed:
        raise typer.Exit(code=1)


@app.command("verify", rich_help_panel=PANEL_SPEC_QUALITY)
def cmd_verify(
    spec_id: str,
    worktree: Annotated[
        Path,
        typer.Option("--worktree", help="Path to the isolated Git worktree to verify."),
    ],
    stage: Annotated[
        VerifyStage,
        typer.Option("--stage", help="Verification stage profile (dispatch or converge)."),
    ] = VerifyStage.DISPATCH,
    cmd: Annotated[
        str | None,
        typer.Option("--cmd", help="Optional explicit verification command override."),
    ] = None,
    path: RepoPathOpt = None,
    project: ProjectOpt = None,
    repo: TargetRepoOpt = None,
    json_mode: JsonOpt = False,
) -> None:
    """Stateless verification using ONLY `WorkspaceSandbox` (zero DB/engine overhead)."""
    ctx, _spec_store, _lesson_store, spec, wt_path = _load_spec_and_worktree(
        spec_id, worktree, path=path, project=project, repo=repo, json_mode=json_mode
    )

    try:
        sandbox = build_sandbox(ctx)
        verify_cmd = cmd or resolve_verify_cmd(ctx.config, spec, stage=stage.value)
        result = sandbox.run_verify(wt_path, verify_cmd)
    except (WorkspaceError, GitHostError) as exc:
        _fail(str(exc), json_mode=json_mode, exit_code=1)
        return

    redacted_result = result.model_copy(
        update={
            "stdout": redact_text(result.stdout),
            "stderr": redact_text(result.stderr),
        }
    )
    payload = {
        "ok": redacted_result.succeeded,
        "spec_id": spec.id,
        "stage": stage.value,
        "worktree": str(wt_path),
        **redacted_result.model_dump(mode="json"),
    }
    if json_mode:
        _emit_json(payload)
    elif redacted_result.succeeded:
        console.print(
            f"[green]Verification passed[/green] for [bold]{rich_escape(spec.id)}[/bold] "
            f"(`{rich_escape(redacted_result.command)}`, {redacted_result.duration_ms}ms)."
        )
    else:
        err_console.print(
            f"[bold red]Verification failed[/bold red] for [bold]{rich_escape(spec.id)}[/bold] "
            f"(exit={redacted_result.exit_code}, `{rich_escape(redacted_result.command)}`)."
        )
        if redacted_result.combined_output:
            err_console.print(rich_escape(redacted_result.combined_output))

    if not redacted_result.succeeded:
        raise typer.Exit(code=1)


def _build_optional_skeptic_runner(
    cfg: Any,
    *,
    eff_kind: RunnerKind,
    eff_model: str | None,
    eff_effort: ReasoningEffort | None,
    spec: SpecContract | None = None,
    runner_override: RunnerKind | None = None,
    sandbox: Any | None = None,
    check_explicit_override_only: bool = False,
) -> AgentRunner | None:
    rp = cfg.review_policy
    ver_kind, ver_model, ver_effort, _ = resolve_stage_runner_config(
        cfg,
        "skeptic_verifier",
        spec=spec,
        execution_stage="dispatch",
        runner_override=runner_override,
    )
    if ver_kind == RunnerKind.ORCA:
        raise ConfigError(
            "`orca` cannot be used as `skeptic_verifier_runner`; configure a headless "
            "runner (antigravity, codex, mock)."
        )
    if check_explicit_override_only:
        needs_distinct = (
            rp.skeptic_verifier_runner is not None
            or ver_kind != eff_kind
            or (rp.skeptic_verifier_model is not None and ver_model != eff_model)
            or (rp.skeptic_verifier_effort is not None and ver_effort != eff_effort)
        )
    else:
        needs_distinct = (
            rp.skeptic_verifier_runner is not None
            or ver_kind != eff_kind
            or ver_model != eff_model
            or ver_effort != eff_effort
        )
    if not needs_distinct:
        return None
    extra_kwargs: dict[str, Any] = {"review_timeout_sec": cfg.review_timeout_sec}
    if sandbox is not None:
        extra_kwargs.update(
            coding_timeout_sec=cfg.coding_timeout_sec, orca_config=cfg.orca, sandbox=sandbox
        )
    return build_runner(ver_kind, model=ver_model, effort=ver_effort, **extra_kwargs)


@app.command("review", rich_help_panel=PANEL_SPEC_QUALITY)
def cmd_review(
    spec_id: str,
    worktree: Annotated[
        Path,
        typer.Option("--worktree", help="Path to the isolated Git worktree to review."),
    ],
    base_sha: Annotated[
        str | None,
        typer.Option("--base-sha", help="Explicit base commit SHA (defaults to merge-base)."),
    ] = None,
    runner: Annotated[
        RunnerKind | None,
        typer.Option("--runner", help="Optional headless reviewer backend override."),
    ] = None,
    round_num: Annotated[
        int,
        typer.Option("--round", min=0, help="Review round index (default 0)."),
    ] = 0,
    path: RepoPathOpt = None,
    project: ProjectOpt = None,
    repo: TargetRepoOpt = None,
    json_mode: JsonOpt = False,
) -> None:
    """Execute epistemically isolated headless review (0 Lessons, zero DB/host overhead)."""
    if runner == RunnerKind.ORCA:
        _fail(
            "`orca` cannot be used as an Independent Reviewer (`--runner`); "
            "select a headless reviewer backend (antigravity, codex, mock).",
            json_mode=json_mode,
            exit_code=2,
        )
        return

    ctx, _spec_store, _lesson_store, spec, wt_path = _load_spec_and_worktree(
        spec_id, worktree, path=path, project=project, repo=repo, json_mode=json_mode
    )
    cfg = ctx.config
    try:
        sandbox = build_sandbox(ctx)
        resolved_base = _resolve_worktree_base_sha(
            sandbox, wt_path, base_sha, target_branch=spec.target_branch
        )
        assert resolved_base is not None
        head_sha = sandbox.get_head_sha(wt_path)
        boundary = sandbox.check_path_boundaries(wt_path, resolved_base, spec)
        if not boundary.passed:
            _fail(
                redact_text(
                    boundary.reason
                    or "Path boundary or unsafe symlink check failed; refusing to dispatch review."
                ),
                json_mode=json_mode,
                exit_code=1,
            )
            return
        diff_text = sandbox.get_diff(wt_path, resolved_base)
        inspect_wt = getattr(sandbox, "inspect_working_tree_changes", None)
        is_dirty_tree, _untracked_files = (
            inspect_wt(wt_path) if callable(inspect_wt) else (False, [])
        )

        eff_review_kind, eff_model, eff_effort, _ = resolve_stage_runner_config(
            cfg,
            "review",
            spec=spec,
            execution_stage="dispatch",
            runner_override=runner,
        )
        review_runner: AgentRunner = build_runner(
            eff_review_kind,
            model=eff_model,
            effort=eff_effort,
            coding_timeout_sec=cfg.coding_timeout_sec,
            review_timeout_sec=cfg.review_timeout_sec,
            orca_config=cfg.orca,
            sandbox=sandbox,
        )
        rp = cfg.review_policy
        skeptic_runner = _build_optional_skeptic_runner(
            cfg,
            eff_kind=eff_review_kind,
            eff_model=eff_model,
            eff_effort=eff_effort,
            spec=spec,
            runner_override=runner,
            sandbox=sandbox,
        )
        orchestrator = ReviewOrchestrator(
            sandbox=sandbox,
            runner=review_runner,
            skeptic_verifier_runner=skeptic_runner,
            policy=rp,
            review_timeout_sec=cfg.review_timeout_sec,
        )
        review_spec = spec.model_copy(
            update={"review_model": eff_model, "review_effort": eff_effort}
        )
        review_res = orchestrator.execute_review(
            run_id=f"review-{uuid4().hex[:8]}",
            spec=review_spec,
            worktree_path=wt_path,
            base_sha=resolved_base,
            head_sha=head_sha,
            round_num=round_num,
            diff_text=diff_text,
            changed_files=boundary.changed_files,
            boundary_check=boundary,
            test_integrity_mode=cfg.boundary_policy.test_integrity_mode,
            include_working_tree=is_dirty_tree,
        )
    except ConfigError as exc:
        _fail(str(exc), json_mode=json_mode, exit_code=2)
        return
    except (
        WorkspaceError,
        GitHostError,
        ReadOnlyReviewViolationError,
        RunnerExecutionError,
    ) as exc:
        _fail(str(exc), json_mode=json_mode, exit_code=1)
        return

    redacted_findings = [redact_review_finding(finding) for finding in review_res.findings]
    redacted_verdicts = [
        verdict.model_copy(update={"rationale": redact_text(verdict.rationale)})
        for verdict in review_res.verdicts
    ]
    redacted_resolutions = [redact_ledger_resolution(res) for res in review_res.ledger_resolutions]
    redacted_res = review_res.model_copy(
        update={
            "summary": redact_text(review_res.summary),
            "incomplete_reason": redact_optional_text(review_res.incomplete_reason),
            "output_log": redact_text(review_res.output_log),
            "findings": redacted_findings,
            "verdicts": redacted_verdicts,
            "ledger_resolutions": redacted_resolutions,
        }
    )
    payload = {
        "ok": redacted_res.passed,
        "passed": redacted_res.passed,
        "spec_id": spec.id,
        "round": round_num,
        "worktree": str(wt_path),
        "review_scope": "working_tree" if is_dirty_tree else "committed",
        "include_working_tree": is_dirty_tree,
        **redacted_res.model_dump(mode="json"),
    }
    if json_mode:
        _emit_json(payload)
    else:
        if is_dirty_tree:
            console.print(
                "[yellow]Scope:[/yellow] dirty working-tree review "
                "(includes uncommitted/untracked edits; not a committed approval candidate)."
            )
        if redacted_res.passed:
            console.print(
                f"[green]Independent review passed[/green] for [bold]{rich_escape(spec.id)}[/bold] "
                f"(round {round_num}, {len(redacted_res.findings)} finding(s)): "
                f"{rich_escape(redacted_res.summary)}"
            )
        else:
            blocking = [
                f
                for f in redacted_res.findings
                if f.disposition == FindingDisposition.ACTIVE and f.severity.blocks_merge
            ]
            if redacted_res.completion_status != ReviewCompletionStatus.COMPLETE:
                status_label = redacted_res.completion_status.value
                detail_msg = redacted_res.incomplete_reason or redacted_res.summary
                err_console.print(
                    f"[bold red]Independent review {rich_escape(status_label)}[/bold red] for "
                    f"[bold]{rich_escape(spec.id)}[/bold] "
                    f"({len(blocking)} active blocking finding(s)): "
                    f"{rich_escape(detail_msg)}"
                )
            else:
                err_console.print(
                    f"[bold red]Independent review blocked[/bold red] for "
                    f"[bold]{rich_escape(spec.id)}[/bold] ({len(blocking)} blocking finding(s)): "
                    f"{rich_escape(redacted_res.summary)}"
                )
            for item in blocking:
                loc = f" ({item.file_path}:{item.line})" if item.file_path else ""
                err_console.print(
                    f"- [{item.severity.value.upper()}] {rich_escape(item.title)}"
                    f"{rich_escape(loc)}: {rich_escape(redact_text(item.detail))}"
                )

    if not redacted_res.passed:
        raise typer.Exit(code=1)


# ----------------------------------------------------------------------
# `run` subcommands
# ----------------------------------------------------------------------


def _resolve_owner_option(
    ctx: WorkspaceContext,
    owner: str | None,
    *,
    json_mode: bool,
) -> str | None:
    if owner is not None and owner.strip():
        raw_owner = owner.strip()
        if raw_owner.lower() == "me":
            resolved = _resolve_current_owner(ctx)
            if not resolved:
                _fail(
                    f"Cannot resolve `--owner me`: set `{ENV_OWNER}` or `git config user.name`.",
                    json_mode=json_mode,
                    exit_code=1,
                )
                raise AssertionError("unreachable")
            return resolved
        return raw_owner
    return ctx.config.owner_filter


def _resolve_workspace_banner_role(
    ws_cfg: WorkspaceConfig,
    local_cfg: LocalOverridesConfig,
    cli_role: WorkerRole | None,
) -> WorkerRole:
    """Resolve effective workspace default role for startup banner display."""
    if cli_role is not None:
        return cli_role
    raw_env = os.environ.get(ENV_WORKER_ROLE, "").strip().lower()
    if raw_env:
        try:
            return WorkerRole(raw_env)
        except ValueError as exc:
            valid = ", ".join(item.value for item in WorkerRole)
            raise ConfigError(
                f"Invalid {ENV_WORKER_ROLE}={raw_env!r}; expected one of: {valid}"
            ) from exc
    if local_cfg.worker_role is not None:
        return local_cfg.worker_role
    return ws_cfg.worker_role


def _resolve_workspace_owner_option(
    ws_root: Path,
    owner: str | None,
    *,
    json_mode: bool,
) -> str | None:
    if owner is not None and owner.strip():
        raw_owner = owner.strip()
        if raw_owner.lower() == "me":
            env_owner = os.environ.get(ENV_OWNER, "").strip()
            if env_owner:
                return env_owner
            try:
                ws_cfg = load_workspace_config(ws_root)
                local_cfg = load_local_overrides(ws_root)
            except ConfigError as exc:
                _fail(str(exc), json_mode=json_mode, exit_code=2)
                raise AssertionError("unreachable") from exc
            configured = local_cfg.owner_filter or ws_cfg.owner_filter
            if configured:
                return configured
            resolved = _git_config_user_name([ws_root, Path.cwd()])
            if not resolved:
                _fail(
                    f"Cannot resolve `--owner me`: set `{ENV_OWNER}` or `git config user.name`.",
                    json_mode=json_mode,
                    exit_code=1,
                )
                raise AssertionError("unreachable")
            return resolved
        return raw_owner
    return None


def _reject_all_projects_conflicts(
    *,
    project: str | None,
    repo: Path | None,
    json_mode: bool,
    spec: str | None = None,
    drain: bool = False,
) -> None:
    if project is not None:
        _fail("Cannot combine `--all-projects` with `--project`.", json_mode=json_mode, exit_code=2)
    if spec is not None:
        _fail(
            "Cannot combine `--all-projects` with `--spec`; pass `--project <id> --spec <ID>`.",
            json_mode=json_mode,
            exit_code=2,
        )
    if repo is not None:
        _fail("Cannot combine `--all-projects` with `--repo`.", json_mode=json_mode, exit_code=2)
    if drain:
        _fail(
            "Cannot combine `--all-projects` with `--drain`; "
            "use `--project <id> --drain` or `forgecruise run daemon --all-projects`.",
            json_mode=json_mode,
            exit_code=2,
        )


@dataclass(frozen=True)
class _DaemonScopeTarget:
    all_projects: bool
    lock_path: Path
    state_path: Path
    receipt_path: Path
    expected_mode: str
    ws_root: Path | None = None
    ctx: WorkspaceContext | None = None


def _resolve_daemon_scope_target(
    *,
    all_projects: bool,
    path: Path | None,
    project: str | None,
    repo: Path | None,
    json_mode: bool,
) -> _DaemonScopeTarget:
    """Resolve daemon lock/state/receipt strictly from the selected launch scope (LES-006)."""
    if all_projects:
        _reject_all_projects_conflicts(project=project, repo=repo, json_mode=json_mode)
        ws_root = _resolve_workspace_root_for_hub(path, json_mode=json_mode)
        lock_path, state_path, receipt_path = daemon_artifact_paths(
            state_dir_path(ws_root), workspace_scope=True
        )
        return _DaemonScopeTarget(
            all_projects=True,
            lock_path=lock_path,
            state_path=state_path,
            receipt_path=receipt_path,
            expected_mode="workspace_daemon",
            ws_root=ws_root,
        )
    ctx, _spec_store, _lesson_store = _load_workspace(
        path, project=project, repo_override=repo, json_mode=json_mode
    )
    lock_path, state_path, receipt_path = daemon_artifact_paths(
        ctx.state_dir, workspace_scope=False
    )
    return _DaemonScopeTarget(
        all_projects=False,
        lock_path=lock_path,
        state_path=state_path,
        receipt_path=receipt_path,
        expected_mode="daemon",
        ctx=ctx,
    )


@dataclass
class _DaemonSignalState:
    scheduler_ref: list[ConcurrentScheduler]
    stop_requested: bool = False
    force_requested: bool = False
    drain_requested: bool = False

    def bind_scheduler(self, sched: ConcurrentScheduler) -> None:
        self.scheduler_ref.append(sched)
        if self.drain_requested:
            sched.request_drain()
        if self.stop_requested:
            sched.request_stop(force=self.force_requested)


@contextmanager
def _daemon_signal_scope(*, handle_drain: bool = True) -> Iterator[_DaemonSignalState]:
    """Install SIGTERM/SIGINT (and optional SIGUSR1) handlers and restore them on exit."""
    state = _DaemonSignalState(scheduler_ref=[])

    def _on_stop(_signum: int, _frame: Any) -> None:
        if not state.stop_requested:
            state.stop_requested = True
            if state.scheduler_ref:
                state.scheduler_ref[0].request_stop(force=False)
        else:
            state.force_requested = True
            if state.scheduler_ref:
                state.scheduler_ref[0].request_stop(force=True)

    def _on_drain(_signum: int, _frame: Any) -> None:
        state.drain_requested = True
        if state.scheduler_ref:
            state.scheduler_ref[0].request_drain()

    is_main = threading.current_thread() is threading.main_thread()
    sigusr1 = getattr(signal, "SIGUSR1", None) if handle_drain else None
    prev_sigterm = signal.signal(signal.SIGTERM, _on_stop) if is_main else None
    prev_sigint = signal.signal(signal.SIGINT, _on_stop) if is_main else None
    prev_sigusr1 = signal.signal(sigusr1, _on_drain) if (is_main and sigusr1 is not None) else None
    try:
        yield state
    finally:
        if is_main:
            signal.signal(signal.SIGTERM, prev_sigterm)
            signal.signal(signal.SIGINT, prev_sigint)
            if sigusr1 is not None:
                signal.signal(sigusr1, prev_sigusr1)


def _format_run_line(run: RunRecord, *, include_project: bool = False) -> str:
    proj_label = f"[{rich_escape(run.project_id)}] " if include_project and run.project_id else ""
    return (
        f"{proj_label}Run [bold]{rich_escape(run.id)}[/bold] "
        f"({rich_escape(run.spec_id)}) -> [cyan]{rich_escape(run.phase.value)}[/cyan]"
    )


@run_app.command("precheck")
def cmd_run_precheck(
    role: Annotated[
        WorkerRole | None,
        typer.Option("--role", help="Worker role filter (all, dispatch, converge)."),
    ] = None,
    owner: Annotated[
        str | None,
        typer.Option("--owner", help="Filter specs by owner handle (or 'me')."),
    ] = None,
    all_projects: Annotated[
        bool,
        typer.Option(
            "--all-projects",
            help="Probe actionable work across all projects in a multi-project workspace.",
        ),
    ] = False,
    path: RepoPathOpt = None,
    project: ProjectOpt = None,
    repo: TargetRepoOpt = None,
    json_mode: JsonOpt = False,
) -> None:
    """Zero-token, side-effect-free readiness probe (exit 0 if actionable work exists, 1 idle)."""
    inspect_errors: dict[str, str] = {}
    if all_projects:
        _reject_all_projects_conflicts(project=project, repo=repo, json_mode=json_mode)
        ws_root = _resolve_workspace_root_for_hub(path, json_mode=json_mode)
        resolved_owner = _resolve_workspace_owner_option(ws_root, owner, json_mode=json_mode)
        try:
            daemon = WorkspaceDaemon(ws_root, engine_factory=build_engine, ensure_repos=False)
            pending, inspect_errors = daemon.inspect_pending_work_with_errors(
                worker_role=role, owner_filter=resolved_owner
            )
        except ConfigError as exc:
            _fail(str(exc), json_mode=json_mode, exit_code=2)
            return
        except (WorkspaceError, GitHostError, HandoffError) as exc:
            _fail(str(exc), json_mode=json_mode, exit_code=1)
            return
        actionable = len(pending) > 0
        payload: dict[str, Any] = {
            "ok": actionable,
            "actionable": actionable,
            "all_projects": True,
            "workspace_root": str(ws_root),
            "role": role.value if role is not None else None,
            "owner": resolved_owner,
            "count": len(pending),
            "pending": pending,
            "errors": {k: redact_text(v) for k, v in inspect_errors.items()},
        }
    else:
        ctx, spec_store, lesson_store = _load_workspace(
            path, project=project, repo_override=repo, json_mode=json_mode
        )
        resolved_role = role if role is not None else ctx.config.worker_role
        resolved_owner = _resolve_owner_option(ctx, owner, json_mode=json_mode)
        try:
            with RuntimeStore.for_inspection(ctx.runtime_db) as store:
                engine = build_engine(ctx, spec_store, lesson_store, store, ensure_repo=False)
                pending = engine.inspect_pending_work(
                    worker_role=resolved_role, owner_filter=resolved_owner
                )
        except (WorkspaceError, GitHostError, HandoffError) as exc:
            _fail(str(exc), json_mode=json_mode, exit_code=1)
            return
        actionable = len(pending) > 0
        payload = {
            "ok": actionable,
            "actionable": actionable,
            "all_projects": False,
            "project_id": ctx.project_id,
            "role": resolved_role.value,
            "owner": resolved_owner,
            "count": len(pending),
            "pending": pending,
        }

    if json_mode:
        _emit_json(payload)
    else:
        for proj_id, err_msg in inspect_errors.items():
            err_console.print(
                f"[yellow][{rich_escape(proj_id)}] Precheck error:[/yellow] "
                f"{rich_escape(redact_text(err_msg))}"
            )
        scope_note = " across workspace" if all_projects else ""
        if actionable:
            console.print(
                f"[green]Actionable work found[/green] ({len(pending)} item(s){scope_note})."
            )
            for item in pending:
                proj_label = (
                    f"[{rich_escape(str(item.get('project_id')))}] "
                    if all_projects and item.get("project_id")
                    else ""
                )
                console.print(
                    f"  - {proj_label}{rich_escape(str(item.get('spec_id')))} "
                    f"({rich_escape(str(item.get('action')))}, "
                    f"stage={rich_escape(str(item.get('stage')))})"
                )
        else:
            console.print(f"[dim]Idle: no actionable Specs found{scope_note}.[/dim]")

    if not actionable:
        raise typer.Exit(code=1)


def _emit_locked_skip(
    *,
    action: str,
    lock: ProcessFileLock,
    role: WorkerRole,
    owner: str | None,
    extra: dict[str, Any],
    json_mode: bool,
) -> None:
    skip_msg = f"Skipped {action} because {lock.scope} is locked" + (
        f" ({lock.holder_details})" if lock.holder_details else ""
    )
    if json_mode:
        _emit_json(
            {
                "ok": True,
                "skipped": True,
                "skipped_locked": True,
                "skipped_scope": lock.scope,
                "skip_reason": skip_msg,
                "role": role.value,
                "owner": owner,
                **extra,
            }
        )
    else:
        console.print(f"[dim]{rich_escape(skip_msg)}[/dim]")


def _emit_daemon_completion(
    *,
    label: str,
    cycles: int,
    drained: bool,
    interrupted_in_flight: int,
    payload: dict[str, Any],
    json_mode: bool,
    skipped: bool = False,
    skip_reason: str = "",
) -> None:
    if json_mode:
        _emit_json(payload)
    elif skipped:
        console.print(f"[dim]{rich_escape(skip_reason)}[/dim]")
    elif drained:
        console.print(f"[green]{label} drained cleanly[/green] after {cycles} cycle(s).")
    else:
        interrupted_note = (
            f" ({interrupted_in_flight} in-flight interrupted)" if interrupted_in_flight else ""
        )
        console.print(f"[green]{label} stopped[/green] after {cycles} cycle(s){interrupted_note}.")


@run_app.command("once")
def cmd_run_once(
    spec: Annotated[str | None, typer.Option("--spec", help="Optional target Spec ID.")] = None,
    drain: Annotated[
        bool,
        typer.Option(
            "--drain",
            help="Continuously drain all parallel and dependent ready Specs to completion.",
        ),
    ] = False,
    role: Annotated[
        WorkerRole | None,
        typer.Option("--role", help="Worker role for this pass (all, dispatch, converge)."),
    ] = None,
    owner: Annotated[
        str | None,
        typer.Option("--owner", help="Filter specs by owner handle (or 'me')."),
    ] = None,
    all_projects: Annotated[
        bool,
        typer.Option(
            "--all-projects",
            help="Orchestrate all registered projects in a multi-project workspace.",
        ),
    ] = False,
    skip_if_locked: Annotated[
        bool,
        typer.Option(
            "--skip-if-locked",
            help="Exit cleanly without error if another orchestrator already holds the lock.",
        ),
    ] = False,
    path: RepoPathOpt = None,
    project: ProjectOpt = None,
    repo: TargetRepoOpt = None,
    json_mode: JsonOpt = False,
) -> None:
    """Reconcile interrupted runs and execute one synchronous orchestration pass."""
    if drain and spec is not None:
        _fail(
            "Cannot combine `--drain` with `--spec`; pass `--spec <ID>` alone or `--drain` alone.",
            json_mode=json_mode,
            exit_code=2,
        )
        return

    if all_projects:
        _reject_all_projects_conflicts(
            project=project, repo=repo, spec=spec, drain=drain, json_mode=json_mode
        )
        ws_root = _resolve_workspace_root_for_hub(path, json_mode=json_mode)
        resolved_owner = _resolve_workspace_owner_option(ws_root, owner, json_mode=json_mode)
        try:
            daemon = WorkspaceDaemon(ws_root, engine_factory=build_engine)
            tick_result = daemon.tick(
                worker_role=role,
                owner_filter=resolved_owner,
                reconcile=True,
                skip_if_locked=skip_if_locked,
            )
        except ConfigError as exc:
            _fail(str(exc), json_mode=json_mode, exit_code=2)
            return
        except (OrchestratorLockError, WorkspaceError, GitHostError, HandoffError) as exc:
            _fail(str(exc), json_mode=json_mode, exit_code=1)
            return

        has_errors = len(tick_result.errors) > 0
        payload = {
            "ok": not has_errors,
            "all_projects": True,
            "workspace_root": tick_result.workspace_root,
            "role": tick_result.role,
            "owner": tick_result.owner,
            "skipped": tick_result.skipped,
            "skipped_locked": tick_result.skipped,
            "skipped_scope": tick_result.skipped_scope,
            "skip_reason": tick_result.skip_reason,
            "control_plane_synced": tick_result.control_plane_synced,
            "control_plane_error": (
                redact_text(tick_result.control_plane_error)
                if tick_result.control_plane_error
                else None
            ),
            "projects": [
                p.model_copy(
                    update={
                        "error": redact_text(p.error) if p.error else None,
                        "recovered_runs": [redact_run_record(r) for r in p.recovered_runs],
                        "executed_runs": [redact_run_record(r) for r in p.executed_runs],
                    }
                ).model_dump(mode="json")
                for p in tick_result.projects
            ],
            "recovered_runs": [
                redact_run_record(r).model_dump(mode="json") for r in tick_result.recovered_runs
            ],
            "executed_runs": [
                redact_run_record(r).model_dump(mode="json") for r in tick_result.executed_runs
            ],
            "errors": {k: redact_text(v) for k, v in tick_result.errors.items()},
        }
        if json_mode:
            _emit_json(payload)
        elif tick_result.skipped:
            console.print(f"[dim]{rich_escape(tick_result.skip_reason)}[/dim]")
        else:
            if tick_result.control_plane_error:
                err_console.print(
                    f"[yellow]Control-plane sync warning:[/yellow] "
                    f"{rich_escape(redact_text(tick_result.control_plane_error))}"
                )
            for proj_id, err_msg in tick_result.errors.items():
                err_console.print(
                    f"[yellow][{rich_escape(proj_id)}] Error:[/yellow] "
                    f"{rich_escape(redact_text(err_msg))}"
                )
            if not tick_result.executed_runs:
                console.print("[dim]No dispatchable ready Specs found across workspace.[/dim]")
            for run in tick_result.executed_runs:
                console.print(_format_run_line(run, include_project=True))
        if has_errors and not tick_result.skipped:
            raise typer.Exit(code=1)
        return

    ctx, spec_store, lesson_store = _load_workspace(
        path, project=project, repo_override=repo, json_mode=json_mode
    )
    resolved_role = role if role is not None else ctx.config.worker_role
    resolved_owner = _resolve_owner_option(ctx, owner, json_mode=json_mode)
    try:
        with ProcessFileLock(
            ctx.state_dir / "orchestrator.lock",
            mode="run_once",
            skip_if_locked=skip_if_locked,
            scope=f"project:{ctx.project_id or ctx.config.project_name}",
        ) as lock:
            if lock.skipped:
                _emit_locked_skip(
                    action="run once",
                    lock=lock,
                    role=resolved_role,
                    owner=resolved_owner,
                    extra={"recovered_runs": [], "executed_runs": []},
                    json_mode=json_mode,
                )
                return
            with RuntimeStore(ctx.runtime_db) as store:
                engine = build_engine(ctx, spec_store, lesson_store, store, ensure_repo=True)
                if ctx.config.handoff_mode == HandoffMode.GIT_STATE:
                    engine.sync_control_plane()
                recovered = engine.reconcile_interrupted_runs()
                if drain:
                    scheduler = ConcurrentScheduler(
                        engine,
                        interval=0.5,
                        worker_role=resolved_role,
                        owner_filter=resolved_owner,
                    )
                    with _daemon_signal_scope(handle_drain=False) as sig_state:
                        sig_state.bind_scheduler(scheduler)
                        scheduler.run_forever(drain=True)
                    executed = scheduler.completed_runs
                else:
                    executed = engine.tick(
                        spec_id=spec, worker_role=resolved_role, owner_filter=resolved_owner
                    )
    except (
        OrchestratorLockError,
        WorkspaceError,
        GitHostError,
        HandoffError,
        SpecNotFoundError,
        SpecValidationError,
    ) as exc:
        _fail(str(exc), json_mode=json_mode, exit_code=1)
        return

    payload = {
        "ok": True,
        "role": resolved_role.value,
        "owner": resolved_owner,
        "recovered_runs": [redact_run_record(r).model_dump(mode="json") for r in recovered],
        "executed_runs": [redact_run_record(r).model_dump(mode="json") for r in executed],
    }
    if json_mode:
        _emit_json(payload)
    else:
        if not executed:
            console.print("[dim]No dispatchable ready Specs found.[/dim]")
        for run in executed:
            console.print(_format_run_line(run))


@run_app.command("daemon")
def cmd_run_daemon(
    interval: Annotated[float, typer.Option("--interval", min=0.2)] = 5.0,
    max_cycles: Annotated[int | None, typer.Option("--max-cycles", min=1)] = None,
    role: Annotated[
        WorkerRole | None,
        typer.Option("--role", help="Worker role for this daemon (all, dispatch, converge)."),
    ] = None,
    owner: Annotated[
        str | None,
        typer.Option("--owner", help="Filter specs by owner handle (or 'me')."),
    ] = None,
    all_projects: Annotated[
        bool,
        typer.Option(
            "--all-projects",
            help="Continuously orchestrate all registered projects in a multi-project workspace.",
        ),
    ] = False,
    skip_if_locked: Annotated[
        bool,
        typer.Option(
            "--skip-if-locked",
            help="Exit cleanly without error if another orchestrator already holds the lock.",
        ),
    ] = False,
    path: RepoPathOpt = None,
    project: ProjectOpt = None,
    repo: TargetRepoOpt = None,
    json_mode: JsonOpt = False,
) -> None:
    """Continuously poll and drive ready Specs as a single-writer local daemon."""
    console_lock = threading.Lock()

    def _on_run_complete(run: RunRecord) -> None:
        if not json_mode:
            with console_lock:
                console.print(_format_run_line(run, include_project=all_projects))
                sys.stdout.flush()

    def _on_error(err_msg: str) -> None:
        if not json_mode:
            with console_lock:
                err_console.print(f"[yellow]{rich_escape(redact_text(err_msg))}[/yellow]")
                sys.stderr.flush()

    if all_projects:
        _reject_all_projects_conflicts(project=project, repo=repo, json_mode=json_mode)
        ws_root = _resolve_workspace_root_for_hub(path, json_mode=json_mode)
        resolved_owner = _resolve_workspace_owner_option(ws_root, owner, json_mode=json_mode)
        try:
            ws_cfg = load_workspace_config(ws_root)
            local_cfg = load_local_overrides(ws_root)
            banner_role = _resolve_workspace_banner_role(ws_cfg, local_cfg, role)
            daemon = WorkspaceDaemon(ws_root, engine_factory=build_engine)
        except ConfigError as exc:
            _fail(str(exc), json_mode=json_mode, exit_code=2)
            return

        def _on_ws_project_error(proj_id: str, err_msg: str) -> None:
            if not json_mode:
                with console_lock:
                    err_console.print(
                        f"[yellow][{rich_escape(proj_id)}] Tick error:[/yellow] "
                        f"{rich_escape(redact_text(err_msg))}"
                    )
                    sys.stderr.flush()

        try:
            with _daemon_signal_scope(handle_drain=True) as sig_state:
                if not json_mode:
                    owner_note = f", owner={rich_escape(resolved_owner)}" if resolved_owner else ""
                    eff_cap = local_cfg.max_concurrent_runs or ws_cfg.max_concurrent_runs
                    console.print(
                        f"[green]Workspace daemon started[/green] "
                        f"(workspace={rich_escape(ws_root.name)}, "
                        f"role={banner_role.value}{owner_note}, "
                        f"max_concurrent_runs={eff_cap}, interval={interval}s)"
                    )
                    sys.stdout.flush()
                ws_summary, ws_skipped, ws_skip_reason = daemon.run_forever(
                    interval=interval,
                    max_cycles=max_cycles,
                    worker_role=role,
                    owner_filter=resolved_owner,
                    reconcile=True,
                    skip_if_locked=skip_if_locked,
                    on_run_complete=_on_run_complete,
                    on_error=_on_error,
                    on_project_error=_on_ws_project_error,
                    on_scheduler_ready=sig_state.bind_scheduler,
                )
        except OrchestratorLockError as exc:
            _fail(str(exc), json_mode=json_mode, exit_code=1)
            return

        has_errors = len(ws_summary.project_errors) > 0
        _emit_daemon_completion(
            label="Workspace daemon",
            cycles=ws_summary.cycles,
            drained=ws_summary.drained,
            interrupted_in_flight=ws_summary.interrupted_in_flight,
            skipped=ws_skipped,
            skip_reason=ws_skip_reason,
            json_mode=json_mode,
            payload={
                "ok": not has_errors,
                "all_projects": True,
                "skipped": ws_skipped,
                "skipped_locked": ws_skipped,
                "skip_reason": ws_skip_reason,
                "cycles": ws_summary.cycles,
                "executed_runs": ws_summary.executed_runs,
                "interrupted_in_flight": ws_summary.interrupted_in_flight,
                "drained": ws_summary.drained,
                "daemon_nonce": ws_summary.daemon_nonce,
                "errors": {k: redact_text(v) for k, v in ws_summary.project_errors.items()},
            },
        )
        if has_errors and not ws_skipped:
            raise typer.Exit(code=1)
        return

    ctx, spec_store, lesson_store = _load_workspace(
        path, project=project, repo_override=repo, json_mode=json_mode
    )
    cfg = ctx.config
    resolved_role = role if role is not None else cfg.worker_role
    resolved_owner = _resolve_owner_option(ctx, owner, json_mode=json_mode)
    lock_path, state_path, receipt_path = daemon_artifact_paths(
        ctx.state_dir, workspace_scope=False
    )
    daemon_nonce = secrets.token_hex(16)
    token_provider = build_github_token_provider(cfg)
    summary = SchedulerSummary()

    try:
        with (
            _daemon_signal_scope(handle_drain=True) as sig_state,
            ProcessFileLock(
                lock_path,
                mode="daemon",
                skip_if_locked=skip_if_locked,
                scope=f"project:{ctx.project_id or cfg.project_name}",
                daemon_nonce=daemon_nonce,
            ) as lock,
        ):
            if lock.skipped:
                _emit_locked_skip(
                    action="daemon",
                    lock=lock,
                    role=resolved_role,
                    owner=resolved_owner,
                    extra={
                        "cycles": 0,
                        "executed_runs": 0,
                        "interrupted_in_flight": 0,
                        "drained": False,
                    },
                    json_mode=json_mode,
                )
                return

            with RuntimeStore(ctx.runtime_db) as store:
                engine = build_engine(ctx, spec_store, lesson_store, store, ensure_repo=False)
                repo_manager = RepoManager(
                    token_provider=token_provider,
                    host_auth=cfg.host_auth,
                    repo_locks=engine.repo_locks,
                )

                def _on_draining(in_flight_count: int, grace_sec: float) -> None:
                    if not json_mode and sig_state.stop_requested:
                        with console_lock:
                            console.print(
                                f"[yellow]Graceful shutdown:[/yellow] waiting up to "
                                f"{grace_sec:g}s for {in_flight_count} in-flight run(s) "
                                "(send SIGINT/SIGTERM again to force stop)."
                            )
                            sys.stdout.flush()

                if not json_mode:
                    owner_note = f", owner={rich_escape(resolved_owner)}" if resolved_owner else ""
                    with console_lock:
                        console.print(
                            f"[green]Daemon started[/green] "
                            f"(project={rich_escape(cfg.project_name)}, "
                            f"role={resolved_role.value}{owner_note}, "
                            f"concurrency={cfg.max_concurrent_runs}, "
                            f"runner={cfg.runner.value}, host={cfg.host.value}, "
                            f"interval={interval}s)"
                        )
                        sys.stdout.flush()

                try:
                    if ctx.is_managed_checkout:
                        repo_manager.ensure_ready(ctx, fetch=True, run_setup=False)
                    if cfg.handoff_mode == HandoffMode.GIT_STATE:
                        engine.sync_control_plane()
                    recovered = engine.reconcile_interrupted_runs()
                    if recovered and not json_mode:
                        with console_lock:
                            console.print(
                                f"[cyan]Recovered {len(recovered)} interrupted run(s).[/cyan]"
                            )
                            sys.stdout.flush()
                except Exception as exc:
                    err_msg = f"Startup reconciliation error: {redact_text(str(exc))}"
                    _on_error(err_msg)
                    store.append_event("daemon.error", err_msg)

                def _fetch_remotes() -> None:
                    if ctx.is_managed_checkout:
                        repo_manager.ensure_ready(ctx, fetch=True, run_setup=False)
                    if cfg.handoff_mode == HandoffMode.GIT_STATE:
                        engine.sync_control_plane()
                        engine._fetch_target_origin()

                fetch_cb = (
                    _fetch_remotes
                    if (ctx.is_managed_checkout or cfg.handoff_mode == HandoffMode.GIT_STATE)
                    else None
                )
                scheduler = ConcurrentScheduler(
                    engine,
                    interval=interval,
                    fetch_fn=fetch_cb,
                    worker_role=resolved_role,
                    owner_filter=resolved_owner,
                    on_run_complete=_on_run_complete,
                    on_error=_on_error,
                    on_draining=_on_draining,
                    daemon_nonce=daemon_nonce,
                    daemon_mode="daemon",
                    state_path=state_path,
                    receipt_path=receipt_path,
                    state_dir=ctx.state_dir,
                )
                sig_state.bind_scheduler(scheduler)
                summary = scheduler.run_forever(max_cycles=max_cycles, drain=False)
    except OrchestratorLockError as exc:
        _fail(str(exc), json_mode=json_mode, exit_code=1)
        return

    _emit_daemon_completion(
        label="Daemon",
        cycles=summary.cycles,
        drained=summary.drained,
        interrupted_in_flight=summary.interrupted_in_flight,
        json_mode=json_mode,
        payload={
            "ok": True,
            "role": resolved_role.value,
            "owner": resolved_owner,
            "cycles": summary.cycles,
            "executed_runs": summary.executed_runs,
            "interrupted_in_flight": summary.interrupted_in_flight,
            "drained": summary.drained,
            "daemon_nonce": summary.daemon_nonce,
        },
    )


def _count_active_runs_readonly(db_path: Path) -> int:
    store_res = open_readonly_runtime_store(db_path)
    if store_res.store is None:
        return 0
    try:
        return sum(1 for run in store_res.store.list_runs() if run.phase.is_transient)
    finally:
        store_res.store.close()


@run_app.command("daemon-status")
def cmd_run_daemon_status(
    all_projects: Annotated[
        bool,
        typer.Option(
            "--all-projects",
            help="Inspect the multi-project workspace daemon bound to `scheduler.lock`.",
        ),
    ] = False,
    path: RepoPathOpt = None,
    project: ProjectOpt = None,
    repo: TargetRepoOpt = None,
    json_mode: JsonOpt = False,
) -> None:
    """Inspect live daemon liveness, heartbeat metadata, and active run counts (read-only)."""
    target = _resolve_daemon_scope_target(
        all_projects=all_projects, path=path, project=project, repo=repo, json_mode=json_mode
    )
    status = inspect_daemon_status(target.lock_path, target.state_path, target.receipt_path)
    if target.all_projects:
        assert target.ws_root is not None
        active_by_project: dict[str, int] = {}
        try:
            proj_ids = list_workspace_projects(target.ws_root)
        except ConfigError as exc:
            _fail(str(exc), json_mode=json_mode, exit_code=2)
            return
        for proj_id in proj_ids:
            try:
                proj_ctx = load_workspace_project_context(target.ws_root, proj_id)
                active_by_project[proj_id] = _count_active_runs_readonly(proj_ctx.runtime_db)
            except (ConfigError, OSError, sqlite3.Error):
                active_by_project[proj_id] = 0
        payload: dict[str, Any] = {
            "ok": status.get("error") is None,
            "all_projects": True,
            "workspace_root": str(target.ws_root),
            **status,
            "active_runs_count": sum(active_by_project.values()),
            "active_runs_by_project": active_by_project,
        }
    else:
        assert target.ctx is not None
        payload = {
            "ok": status.get("error") is None,
            "all_projects": False,
            "project_id": target.ctx.project_id or target.ctx.config.project_name,
            **status,
            "active_runs_count": _count_active_runs_readonly(target.ctx.runtime_db),
        }

    if json_mode:
        _emit_json(payload)
        return

    state_str = str(payload["state"])
    mode_str = str(payload["holder_mode"] or "-")
    pid_str = str(payload["pid"]) if payload["pid"] is not None else "-"
    console.print(
        f"[bold]Daemon Status[/bold]: state=[cyan]{rich_escape(state_str)}[/cyan] | "
        f"alive={payload['alive']} | holder_mode={rich_escape(mode_str)} | "
        f"pid={rich_escape(pid_str)} | in_flight={payload['in_flight_count']} | "
        f"active_runs={payload['active_runs_count']} | "
        f"stale_state_file={payload['stale_state_file']}"
    )
    if payload.get("in_flight_specs"):
        console.print(
            f"In-flight specs: {rich_escape(', '.join(str(s) for s in payload['in_flight_specs']))}"
        )
    if payload.get("error"):
        err_console.print(f"[yellow]Warning:[/yellow] {rich_escape(str(payload['error']))}")


@run_app.command("drain")
def cmd_run_drain(
    all_projects: Annotated[
        bool,
        typer.Option(
            "--all-projects",
            help="Gracefully drain the multi-project workspace daemon.",
        ),
    ] = False,
    wait: Annotated[
        bool,
        typer.Option(
            "--wait",
            help="Wait for the daemon to finish in-flight work, write a clean receipt, and exit.",
        ),
    ] = False,
    timeout_sec: Annotated[
        float,
        typer.Option("--timeout-sec", min=0.1, help="Maximum seconds to wait with `--wait`."),
    ] = 1800.0,
    poll_interval: Annotated[
        float,
        typer.Option("--poll-interval", min=0.05, help="Poll interval in seconds with `--wait`."),
    ] = 1.0,
    path: RepoPathOpt = None,
    project: ProjectOpt = None,
    repo: TargetRepoOpt = None,
    json_mode: JsonOpt = False,
) -> None:
    """Gracefully drain a live daemon without cancelling already-in-flight workers."""
    target = _resolve_daemon_scope_target(
        all_projects=all_projects, path=path, project=project, repo=repo, json_mode=json_mode
    )
    lock_path, state_path, receipt_path = target.lock_path, target.state_path, target.receipt_path
    expected_mode = target.expected_mode
    status = inspect_daemon_status(lock_path, state_path, receipt_path)
    if status.get("error"):
        _fail(str(status["error"]), json_mode=json_mode, exit_code=1)
        return

    if not status["lock_held"]:
        if json_mode:
            _emit_json(
                {
                    "ok": True,
                    "already_stopped": True,
                    "drained": True,
                    "all_projects": all_projects,
                    "mode": expected_mode,
                }
            )
        else:
            console.print("[dim]Daemon is already stopped (no lock held).[/dim]")
        return

    holder_mode = status.get("holder_mode")
    if not all_projects and holder_mode == "workspace_daemon":
        _fail(
            "Refusing implicit workspace shutdown: project lock is held by a `workspace_daemon`. "
            "Run `forgecruise run drain --all-projects` instead.",
            json_mode=json_mode,
            exit_code=1,
        )
        return
    if not status["alive"] or holder_mode != expected_mode:
        _fail(
            f"Cannot drain: lock {lock_path} is held by a non-daemon or ambiguous holder "
            f"(mode={holder_mode!r}).",
            json_mode=json_mode,
            exit_code=1,
        )
        return

    lock_holder = status["lock_holder"]
    assert isinstance(lock_holder, dict)
    target_pid = int(lock_holder["pid"])
    daemon_nonce = str(lock_holder["daemon_nonce"])
    target_mode = str(holder_mode)

    target_db: Path | None = None
    target_project_id: str | None = None
    if all_projects:
        assert target.ws_root is not None
        admitted_projects = list(status.get("projects") or [])
        if not admitted_projects:
            retry_deadline = time.monotonic() + 0.5
            while time.monotonic() < retry_deadline and not admitted_projects:
                time.sleep(0.05)
                admitted_projects = list(
                    inspect_daemon_status(lock_path, state_path, receipt_path).get("projects") or []
                )
        if not admitted_projects:
            with suppress(ConfigError):
                admitted_projects = list_workspace_projects(target.ws_root)
        if admitted_projects:
            first_proj_id = admitted_projects[0]
            try:
                first_ctx = load_workspace_project_context(target.ws_root, first_proj_id)
                target_db = first_ctx.runtime_db
                target_project_id = first_ctx.project_id or first_ctx.config.project_name
            except ConfigError as exc:
                _fail(
                    f"Failed resolving admitted project {first_proj_id!r} for drain intent: {exc}",
                    json_mode=json_mode,
                    exit_code=1,
                )
                return
    else:
        assert target.ctx is not None
        target_db = target.ctx.runtime_db
        target_project_id = target.ctx.project_id or target.ctx.config.project_name

    intent_id: int | None = None
    if target_db is not None:
        with RuntimeStore(target_db) as store:
            intent_id = store.enqueue_intent(
                kind=ControlIntentKind.DRAIN,
                spec_id=DAEMON_CONTROL_SPEC_ID,
                project_id=target_project_id,
                payload={
                    "target_pid": target_pid,
                    "daemon_nonce": daemon_nonce,
                    "target_mode": target_mode,
                },
            ).id

    signaled = False
    sigusr1 = getattr(signal, "SIGUSR1", None)
    if sigusr1 is not None:
        recheck = inspect_daemon_status(lock_path, state_path, receipt_path)
        recheck_holder = recheck.get("lock_holder") or {}
        if (
            recheck.get("alive")
            and recheck_holder.get("pid") == target_pid
            and recheck_holder.get("daemon_nonce") == daemon_nonce
            and recheck.get("holder_mode") == target_mode
        ):
            try:
                os.kill(target_pid, sigusr1)
                signaled = True
            except (ProcessLookupError, PermissionError):
                signaled = False

    if target_db is None and not signaled:
        _fail(
            "Unable to deliver drain request: no admitted project runtime.db found and SIGUSR1 "
            "could not be delivered.",
            json_mode=json_mode,
            exit_code=1,
        )
        return

    base_payload: dict[str, Any] = {
        "already_stopped": False,
        "all_projects": all_projects,
        "mode": target_mode,
        "pid": target_pid,
        "daemon_nonce": daemon_nonce,
        "intent_id": intent_id,
        "signaled": signaled,
    }
    if not wait:
        if json_mode:
            _emit_json({"ok": True, "drained": False, "draining": True, **base_payload})
        else:
            console.print(
                f"[cyan]Requested graceful drain[/cyan] for {rich_escape(target_mode)} "
                f"(pid={target_pid}, intent_id={intent_id}, signaled={signaled})."
            )
        return

    def _fail_drain(err_msg: str, *, exit_code: int = 1, **extra: Any) -> None:
        if json_mode:
            _emit_json(
                {
                    "ok": False,
                    "drained": False,
                    **base_payload,
                    **extra,
                    "error": err_msg,
                    "exit_code": exit_code,
                }
            )
        else:
            prefix = (
                "[bold yellow]Timeout:[/bold yellow]"
                if exit_code == 124
                else "[bold red]Error:[/bold red]"
            )
            err_console.print(f"{prefix} {rich_escape(err_msg)}")
        raise typer.Exit(code=exit_code)

    deadline = time.monotonic() + timeout_sec
    current = inspect_daemon_status(lock_path, state_path, receipt_path)
    while (
        bool(current.get("lock_held"))
        and (cur_holder := current.get("lock_holder") or {}).get("pid") == target_pid
        and cur_holder.get("daemon_nonce") == daemon_nonce
    ):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            _fail_drain(
                f"Timed out after {timeout_sec:g}s waiting for {target_mode} (pid={target_pid}) "
                "to drain; daemon was left running.",
                exit_code=124,
                timed_out=True,
                in_flight_count=current.get("in_flight_count", 0),
                in_flight_specs=current.get("in_flight_specs", []),
            )
        time.sleep(min(poll_interval, remaining))
        current = inspect_daemon_status(lock_path, state_path, receipt_path)

    receipt = current.get("last_receipt")
    receipt_ok = (
        isinstance(receipt, dict)
        and receipt.get("daemon_nonce") == daemon_nonce
        and receipt.get("pid") == target_pid
        and str(receipt.get("mode") or "").strip().lower() == target_mode
        and receipt.get("exit_reason") == "drained"
        and receipt.get("interrupted_in_flight") == 0
    )
    if not receipt_ok:
        _fail_drain(
            f"Daemon {target_mode} (pid={target_pid}) exited without a matching clean drain "
            "receipt (it may have crashed or been terminated via SIGTERM).",
            receipt=receipt,
        )

    if json_mode:
        _emit_json({"ok": True, "drained": True, **base_payload, "receipt": receipt})
    else:
        console.print(
            f"[green]Drained {rich_escape(target_mode)} cleanly[/green] "
            f"(pid={target_pid}, interrupted_in_flight=0)."
        )


@run_app.command("status")
def cmd_run_status(
    path: RepoPathOpt = None,
    project: ProjectOpt = None,
    json_mode: JsonOpt = False,
) -> None:
    """Display recent runs, active phases, and `Needs You` gates strictly read-only."""
    ctx, _spec_store, _lesson_store = _load_workspace(path, project=project, json_mode=json_mode)
    store_res = open_readonly_runtime_store(ctx.runtime_db)
    try:
        if store_res.store is not None:
            runs = [redact_run_record(r) for r in store_res.store.list_runs()]
        else:
            runs = []
    finally:
        if store_res.store is not None:
            store_res.store.close()

    if json_mode:
        _emit_json([run.model_dump(mode="json") for run in runs])
        return

    table = Table(title=f"ForgeCruise Execution Runs ({rich_escape(ctx.config.project_name)})")
    table.add_column("Run ID", style="bold")
    table.add_column("Spec")
    table.add_column("Phase")
    table.add_column("Round")
    table.add_column("PR")
    table.add_column("Reason / Gate")
    for run in runs:
        pr_str = f"#{run.pr_number}" if run.pr_number else "-"
        table.add_row(
            rich_escape(run.id),
            rich_escape(run.spec_id),
            rich_escape(run.phase.value),
            str(run.autofix_round),
            pr_str,
            rich_escape(run.status_reason or "-"),
        )
    console.print(table)


def _dispatch_control_intent_command(
    *,
    ctx: WorkspaceContext,
    spec_store: FilesystemSpecStore,
    lesson_store: FilesystemLessonStore,
    spec_id: str,
    kind: ControlIntentKind,
    action_verb: str,
    intent_label: str,
    applied_style: str,
    wait: float,
    json_mode: bool,
    direct_fn: Callable[[Any, RuntimeStore], tuple[dict[str, Any], str]],
    payload_fn: Callable[[str], dict[str, Any]] | None = None,
) -> None:
    """Execute a control mutation directly when unlocked or enqueue a daemon ControlIntent."""
    lock_path = ctx.state_dir / "orchestrator.lock"
    scope = f"project:{ctx.project_id or ctx.config.project_name}"
    with ProcessFileLock(lock_path, mode="control", skip_if_locked=True, scope=scope) as lock:
        if not lock.skipped:
            with RuntimeStore(ctx.runtime_db) as store:
                engine = build_engine(ctx, spec_store, lesson_store, store, ensure_repo=False)
                try:
                    direct_json, direct_msg = direct_fn(engine, store)
                except (
                    sqlite3.Error,
                    SpecNotFoundError,
                    SpecValidationError,
                    ValueError,
                    GitHostError,
                    WorkspaceError,
                    HandoffError,
                ) as exc:
                    _fail(str(exc), json_mode=json_mode, exit_code=1)
                    return
            if json_mode:
                _emit_json(direct_json)
            else:
                console.print(direct_msg)
            return

        if not _require_daemon_lock_holder(
            lock_path,
            lock,
            action_label=f"{action_verb} {spec_id.strip().upper()}",
            scope=scope,
            json_mode=json_mode,
        ):
            return

        try:
            spec = spec_store.get_spec(spec_id)
            extra_payload = payload_fn(spec.id) if payload_fn is not None else None
        except (sqlite3.Error, OSError, SpecNotFoundError, SpecValidationError, ValueError) as exc:
            _fail(str(exc), json_mode=json_mode, exit_code=1)
            return

        intent, _still_pending = _enqueue_and_maybe_wait_intent(
            ctx, kind=kind, spec_id=spec.id, payload=extra_payload, wait_sec=wait
        )

    if intent.status == ControlIntentStatus.FAILED:
        _fail(
            intent.error
            or f"Daemon failed to apply {kind.value} intent {intent.id} for {spec.id}.",
            json_mode=json_mode,
            exit_code=1,
        )
        return

    resp: dict[str, Any] = {
        "ok": True,
        "accepted": True,
        "intent_id": intent.id,
        "kind": intent.kind.value,
        "spec_id": intent.spec_id,
        "status": intent.status.value,
        "completed": intent.status == ControlIntentStatus.APPLIED,
    }
    if json_mode:
        _emit_json(resp)
    elif intent.status == ControlIntentStatus.APPLIED:
        console.print(
            f"[{applied_style}]Applied {intent_label} intent #{intent.id}[/{applied_style}] "
            f"for {rich_escape(spec.id)}."
        )
    else:
        console.print(
            f"[cyan]Accepted {intent_label} intent #{intent.id}[/cyan] for {rich_escape(spec.id)} "
            "(status: pending daemon execution)."
        )


@run_app.command("retry")
def cmd_run_retry(
    spec_id: str,
    wait: Annotated[
        float,
        typer.Option(
            "--wait",
            min=0.0,
            max=120.0,
            help="Optional seconds to poll when enqueued to a live daemon.",
        ),
    ] = 0.0,
    path: RepoPathOpt = None,
    project: ProjectOpt = None,
    repo: TargetRepoOpt = None,
    json_mode: JsonOpt = False,
) -> None:
    """Reset a paused `needs_human` Spec back to `ready` (or enqueue intent to a live daemon)."""
    ctx, spec_store, lesson_store = _load_workspace(
        path, project=project, repo_override=repo, json_mode=json_mode
    )

    def _direct(engine: Any, _store: RuntimeStore) -> tuple[dict[str, Any], str]:
        updated = engine.retry_spec(spec_id)
        return (
            updated.model_dump(mode="json"),
            f"[green]Reset {rich_escape(updated.id)}[/green] to `ready`.",
        )

    _dispatch_control_intent_command(
        ctx=ctx,
        spec_store=spec_store,
        lesson_store=lesson_store,
        spec_id=spec_id,
        kind=ControlIntentKind.RETRY,
        action_verb="retry",
        intent_label="retry",
        applied_style="green",
        wait=wait,
        json_mode=json_mode,
        direct_fn=_direct,
    )


@run_app.command("approve-boundary")
def cmd_run_approve_boundary(
    spec_id: str,
    sha: Annotated[
        str,
        typer.Option(
            "--sha",
            help="Exact full 40-character hexadecimal commit SHA to approve.",
        ),
    ],
    run_id: Annotated[
        str | None,
        typer.Option(
            "--run-id",
            help="Optional expected paused Run ID (defaults to latest run).",
        ),
    ] = None,
    wait: Annotated[
        float,
        typer.Option(
            "--wait",
            min=0.0,
            max=120.0,
            help="Optional seconds to poll when enqueued to a live daemon.",
        ),
    ] = 0.0,
    path: RepoPathOpt = None,
    project: ProjectOpt = None,
    repo: TargetRepoOpt = None,
    json_mode: JsonOpt = False,
) -> None:
    """Queue a content-addressed Gate #2 boundary approval for atomic worker pickup."""
    ctx, spec_store, lesson_store = _load_workspace(
        path, project=project, repo_override=repo, json_mode=json_mode
    )
    lock_path = ctx.state_dir / "orchestrator.lock"
    scope = f"project:{ctx.project_id or ctx.config.project_name}"
    with ProcessFileLock(lock_path, mode="control", skip_if_locked=True, scope=scope) as lock:
        daemon_locked = False
        if lock.skipped:
            if not _require_daemon_lock_holder(
                lock_path,
                lock,
                action_label=f"approve boundary for {spec_id.strip().upper()}",
                scope=scope,
                json_mode=json_mode,
            ):
                return
            daemon_locked = True

        with RuntimeStore(ctx.runtime_db) as store:
            engine = build_engine(ctx, spec_store, lesson_store, store, ensure_repo=False)
            try:
                intent = engine.request_boundary_approval(spec_id, run_id=run_id, expected_sha=sha)
            except (
                sqlite3.Error,
                SpecNotFoundError,
                SpecValidationError,
                ValueError,
                WorkspaceError,
                HandoffError,
            ) as exc:
                _fail(str(exc), json_mode=json_mode, exit_code=1)
                return

            if daemon_locked and wait > 0:
                intent, _ = _poll_intent_until_settled(store, intent, wait)

    if intent.status == ControlIntentStatus.FAILED:
        _fail(
            intent.error
            or f"Daemon failed to apply approve_boundary intent {intent.id} for {intent.spec_id}.",
            json_mode=json_mode,
            exit_code=1,
        )
        return

    approved_run_id = intent.payload.get("run_id")
    approved_sha = intent.payload.get("head_sha")
    if json_mode:
        _emit_json(
            {
                "ok": True,
                "accepted": True,
                "intent_id": intent.id,
                "kind": intent.kind.value,
                "spec_id": intent.spec_id,
                "run_id": approved_run_id,
                "head_sha": approved_sha,
                "status": intent.status.value,
                "completed": intent.status == ControlIntentStatus.APPLIED,
            }
        )
        return

    ref_label = f"{rich_escape(str(approved_run_id))} at {rich_escape(str(approved_sha)[:8])}"
    if intent.status == ControlIntentStatus.APPLIED:
        console.print(
            f"[green]Applied boundary approval intent #{intent.id}[/green] for "
            f"{rich_escape(intent.spec_id)} ({ref_label})."
        )
    elif daemon_locked:
        console.print(
            f"[cyan]Accepted boundary approval intent #{intent.id}[/cyan] for "
            f"{rich_escape(intent.spec_id)} ({ref_label}; pending daemon pickup)."
        )
    else:
        console.print(
            f"[green]Queued boundary approval intent #{intent.id}[/green] for "
            f"{rich_escape(intent.spec_id)} ({ref_label}). Run "
            f"`forgecruise run once --spec {rich_escape(intent.spec_id)}{ctx.cli_project_flag}` "
            "or start the daemon to resume."
        )


@run_app.command("abort")
def cmd_run_abort(
    spec_id: str,
    wait: Annotated[
        float,
        typer.Option(
            "--wait",
            min=0.0,
            max=120.0,
            help="Optional seconds to poll when enqueued to a live daemon.",
        ),
    ] = 0.0,
    path: RepoPathOpt = None,
    project: ProjectOpt = None,
    repo: TargetRepoOpt = None,
    json_mode: JsonOpt = False,
) -> None:
    """Abort an active/paused run and close `spec_id` (or enqueue intent to a live daemon)."""
    ctx, spec_store, lesson_store = _load_workspace(
        path, project=project, repo_override=repo, json_mode=json_mode
    )

    def _direct(engine: Any, _store: RuntimeStore) -> tuple[dict[str, Any], str]:
        closed = engine.abort_spec(spec_id)
        return (
            closed.model_dump(mode="json"),
            f"[yellow]Aborted and closed {rich_escape(closed.id)}.[/yellow]",
        )

    _dispatch_control_intent_command(
        ctx=ctx,
        spec_store=spec_store,
        lesson_store=lesson_store,
        spec_id=spec_id,
        kind=ControlIntentKind.ABORT,
        action_verb="abort",
        intent_label="abort",
        applied_style="yellow",
        wait=wait,
        json_mode=json_mode,
        direct_fn=_direct,
    )


# ----------------------------------------------------------------------
# `pr` subcommands
# ----------------------------------------------------------------------


def _approval_target(store: RuntimeStore, spec_id: str) -> tuple[str, str]:
    latest = store.get_latest_run_for_spec(spec_id.strip().upper())
    if (
        latest is None
        or latest.phase != RunPhase.NEEDS_HUMAN
        or latest.needs_human_gate != NeedsHumanGate.AWAITING_PR_APPROVAL
        or latest.pr_number is None
        or not latest.head_sha
        or not latest.head_sha.strip()
    ):
        raise ValueError(
            f"{spec_id} has no run awaiting PR approval with a PR number and head SHA."
        )
    return latest.id, latest.head_sha


@pr_app.command("approve")
def cmd_pr_approve(
    spec_id: str,
    approver: Annotated[str, typer.Option("--approver")] = "engineer",
    wait: Annotated[
        float,
        typer.Option(
            "--wait",
            min=0.0,
            max=120.0,
            help="Optional seconds to poll when enqueued to a live daemon.",
        ),
    ] = 0.0,
    path: RepoPathOpt = None,
    project: ProjectOpt = None,
    repo: TargetRepoOpt = None,
    json_mode: JsonOpt = False,
) -> None:
    """Approve a pending Pull Request (or enqueue intent to a live daemon)."""
    ctx, spec_store, lesson_store = _load_workspace(
        path, project=project, repo_override=repo, json_mode=json_mode
    )

    def _direct(engine: Any, store: RuntimeStore) -> tuple[dict[str, Any], str]:
        run_id, head_sha = _approval_target(store, spec_id)
        redacted = redact_run_record(
            engine.approve_pr(
                spec_id,
                approver=approver,
                expected_run_id=run_id,
                expected_head_sha=head_sha,
            )
        )
        return (
            redacted.model_dump(mode="json"),
            f"[green]Approved PR for {rich_escape(redacted.spec_id)}[/green]; "
            f"run {rich_escape(redacted.id)} -> [bold]{rich_escape(redacted.phase.value)}[/bold]",
        )

    def _payload(resolved_spec_id: str) -> dict[str, Any]:
        with RuntimeStore(ctx.runtime_db, read_only=True) as reader:
            run_id, head_sha = _approval_target(reader, resolved_spec_id)
        return {"approver": approver, "expected_run_id": run_id, "head_sha": head_sha}

    _dispatch_control_intent_command(
        ctx=ctx,
        spec_store=spec_store,
        lesson_store=lesson_store,
        spec_id=spec_id,
        kind=ControlIntentKind.APPROVE_PR,
        action_verb="approve PR for",
        intent_label="PR approval",
        applied_style="green",
        wait=wait,
        json_mode=json_mode,
        direct_fn=_direct,
        payload_fn=_payload,
    )


@pr_app.command("handoff")
def cmd_pr_handoff(
    spec_id: str,
    worktree: Annotated[
        Path,
        typer.Option("--worktree", help="Path to the isolated Git worktree to hand off."),
    ],
    base_sha: Annotated[
        str | None,
        typer.Option("--base-sha", help="Explicit base commit SHA (defaults to merge-base)."),
    ] = None,
    message: Annotated[
        str | None,
        typer.Option("--message", help="Optional commit message override."),
    ] = None,
    coding_ms: Annotated[
        int,
        typer.Option("--coding-ms", min=0, help="Elapsed coding duration in milliseconds."),
    ] = 0,
    review_ms: Annotated[
        int,
        typer.Option("--review-ms", min=0, help="Elapsed local review duration in milliseconds."),
    ] = 0,
    rounds: Annotated[
        int,
        typer.Option("--rounds", min=0, help="Dispatch Auto-Fix rounds completed."),
    ] = 0,
    reviewed_head_sha: Annotated[
        str | None,
        typer.Option("--reviewed-head-sha", help="Optional HEAD SHA already reviewed locally."),
    ] = None,
    ade_provider: Annotated[
        str | None,
        typer.Option("--ade-provider", help="Optional ADE provider identifier (e.g. orca)."),
    ] = None,
    workspace_ref: Annotated[
        str | None,
        typer.Option("--workspace-ref", help="Optional ADE workspace reference."),
    ] = None,
    session_ref: Annotated[
        str | None,
        typer.Option("--session-ref", help="Optional ADE agent session reference."),
    ] = None,
    path: RepoPathOpt = None,
    project: ProjectOpt = None,
    repo: TargetRepoOpt = None,
    json_mode: JsonOpt = False,
) -> None:
    """Check path boundaries, commit, open/update Bot PR, and publish `ready_for_converge`."""
    ctx, spec_store, lesson_store, spec, wt_path = _load_spec_and_worktree(
        spec_id, worktree, path=path, project=project, repo=repo, json_mode=json_mode
    )
    lessons = LessonInjector(lesson_store).select_for_coding(spec)
    lesson_ids = [item.id for item in lessons]
    resolved_branch = (
        spec.promote_from
        if spec.is_promotion and spec.promote_from
        else f"fc/{spec.id}-{spec.slug}"
    )

    with _resource_lock(
        ctx.state_dir / "pr-handoff.lock",
        mode="pr_handoff",
        scope=f"pr-handoff:{ctx.project_id or ctx.config.project_name}",
        json_mode=json_mode,
    ):
        try:
            with RuntimeStore(ctx.runtime_db) as store:
                engine = build_engine(ctx, spec_store, lesson_store, store, ensure_repo=False)
                resolved_base_sha = (
                    _resolve_worktree_base_sha(engine.sandbox, wt_path, base_sha)
                    if base_sha
                    else None
                )
                try:
                    envelope = engine.handoff_worktree(
                        spec,
                        wt_path,
                        base_sha=resolved_base_sha,
                        branch_name=resolved_branch,
                        commit_message=message,
                        coding_ms=coding_ms,
                        local_review_ms=review_ms,
                        dispatch_rounds=rounds,
                        lessons_used=lesson_ids,
                        ade_provider=ade_provider,
                        ade_workspace_ref=workspace_ref,
                        ade_session_ref=session_ref,
                        reviewed_head_sha=reviewed_head_sha,
                    )
                except PathBoundaryViolationError as exc:
                    published_envelope: HandoffEnvelope | None = None
                    handoff_publish_error: str | None = None
                    if (
                        ctx.config.handoff_mode == HandoffMode.GIT_STATE
                        and engine.handoff_channel is not None
                    ):
                        candidate = HandoffEnvelope(
                            project_id=ctx.project_id or ctx.config.project_name,
                            spec_id=spec.id,
                            spec_sha=compute_spec_sha(spec),
                            owner=spec.owner,
                            executor_host=ctx.config.resolved_host_id(),
                            stage=HandoffStage.HANDOFF,
                            state=HandoffState.NEEDS_HUMAN,
                            gate=NeedsHumanGate.PATH_BOUNDARY_VIOLATION,
                            reason=redact_text(exc.boundary.reason),
                            error_excerpt=redact_text(exc.boundary.reason),
                            branch_name=resolved_branch,
                            dispatch_rounds=rounds,
                            coding_ms=coding_ms,
                            local_review_ms=review_ms,
                            lessons_used=lesson_ids,
                            ade_provider=ade_provider,
                            ade_workspace_ref=workspace_ref,
                            ade_session_ref=session_ref,
                        )
                        try:
                            published_envelope = engine.handoff_channel.publish_envelope(candidate)
                        except HandoffError as pub_exc:
                            handoff_publish_error = redact_text(str(pub_exc))

                    redacted_published = (
                        redact_handoff_envelope(published_envelope)
                        if published_envelope is not None
                        else None
                    )
                    if json_mode:
                        _emit_json(
                            {
                                "ok": False,
                                "spec_id": spec.id,
                                "error": redact_text(str(exc)),
                                "gate": NeedsHumanGate.PATH_BOUNDARY_VIOLATION.value,
                                "boundary": redact_path_boundary_check(exc.boundary).model_dump(
                                    mode="json"
                                ),
                                "handoff_published": published_envelope is not None,
                                "handoff_publish_error": handoff_publish_error,
                                "envelope": (
                                    redacted_published.model_dump(mode="json")
                                    if redacted_published is not None
                                    else None
                                ),
                            }
                        )
                    else:
                        err_console.print(
                            f"[bold red]Handoff blocked by path boundary guard[/bold red] for "
                            f"[bold]{rich_escape(spec.id)}[/bold]: "
                            f"{rich_escape(redact_text(exc.boundary.reason))}"
                        )
                        if handoff_publish_error:
                            err_console.print(
                                f"[yellow]Failed to publish failure envelope to fc/state:[/yellow] "
                                f"{rich_escape(handoff_publish_error)}"
                            )
                    raise typer.Exit(code=1) from exc
        except typer.Exit:
            raise
        except (WorkspaceError, GitHostError, HandoffError) as exc:
            _fail(str(exc), json_mode=json_mode, exit_code=1)
            return

    redacted_envelope = redact_handoff_envelope(envelope)
    payload = {
        "ok": True,
        "spec_id": spec.id,
        "envelope": redacted_envelope.model_dump(mode="json"),
    }
    if json_mode:
        _emit_json(payload)
    else:
        pr_note = (
            f", PR #{redacted_envelope.pr_number} ({rich_escape(str(redacted_envelope.pr_url))})"
            if redacted_envelope.pr_number
            else ""
        )
        console.print(
            f"[green]Handed off {rich_escape(spec.id)}[/green] -> "
            f"`{rich_escape(redacted_envelope.state.value)}` "
            f"(branch `{rich_escape(str(redacted_envelope.branch_name))}`, "
            f"head `{str(redacted_envelope.head_sha)[:8]}`{pr_note})"
        )


# ----------------------------------------------------------------------
# `harness` subcommands (100% Read-Only Parity with `GET /api/harness`)
# ----------------------------------------------------------------------


@harness_app.command("report")
def cmd_harness_report(
    owner: Annotated[
        str | None,
        typer.Option("--owner", help="Filter runs by Spec owner handle (or 'me')."),
    ] = None,
    path: RepoPathOpt = None,
    project: ProjectOpt = None,
    json_mode: JsonOpt = False,
) -> None:
    """Report execution KPIs and stage latency percentiles (read-only API parity)."""
    ctx, _spec_store, _lesson_store = _load_workspace(path, project=project, json_mode=json_mode)
    resolved_owner = _resolve_owner_option(ctx, owner, json_mode=json_mode) if owner else None
    store_res = open_readonly_runtime_store(ctx.runtime_db)
    try:
        data = load_project_harness_data(
            ctx,
            specs=_spec_store.list_specs(include_archived=True),
            store=store_res.store,
            owner=resolved_owner,
            include_steps=False,
            include_lessons=False,
        )
        t = compute_telemetry(data.runs, data.findings, events=data.events)
        sample_counts = compute_latency_sample_counts(data.runs)
    except (SpecValidationError, OSError) as exc:
        _fail(str(exc), json_mode=json_mode, exit_code=1)
        return
    finally:
        if store_res.store is not None:
            store_res.store.close()

    if json_mode:
        _emit_json(t.model_dump(mode="json"))
        return

    def _fmt_latency(name: str, p50_ms: int, p95_ms: int, count: int) -> str:
        if count <= 0:
            return f"{name} n/a (n=0)"
        return f"{name} {p50_ms}ms/{p95_ms}ms (n={count})"

    proj = rich_escape(ctx.config.project_name)
    console.print(
        f"[bold]Harness Telemetry ({proj})[/bold] — Total Runs: {t.total_runs} | "
        f"Merged: {t.merged_runs} | First-Pass Review: {t.first_pass_review_rate:.0%} "
        f"({t.reviewed_runs_count} reviewed) | Avg Auto-Fix Rounds: {t.avg_autofix_rounds}"
    )
    latency_parts = [
        _fmt_latency(
            "coding", t.coding_latency.p50_ms, t.coding_latency.p95_ms, sample_counts["coding"]
        ),
        _fmt_latency(
            "review", t.review_latency.p50_ms, t.review_latency.p95_ms, sample_counts["review"]
        ),
        _fmt_latency(
            "autofix",
            t.autofix_latency.p50_ms,
            t.autofix_latency.p95_ms,
            sample_counts["autofix"],
        ),
        _fmt_latency(
            "verify", t.verify_latency.p50_ms, t.verify_latency.p95_ms, sample_counts["verify"]
        ),
    ]
    console.print(f"  Stage Latencies (P50/P95): {' | '.join(latency_parts)}")


@harness_app.command("diagnose")
def cmd_harness_diagnose(
    owner: Annotated[
        str | None,
        typer.Option("--owner", help="Filter runs by Spec owner handle (or 'me')."),
    ] = None,
    path: RepoPathOpt = None,
    project: ProjectOpt = None,
    json_mode: JsonOpt = False,
) -> None:
    """Cluster recurring failures and emit read-only improvement suggestions (API parity)."""
    ctx, _spec_store, _lesson_store = _load_workspace(path, project=project, json_mode=json_mode)
    resolved_owner = _resolve_owner_option(ctx, owner, json_mode=json_mode) if owner else None
    store_res = open_readonly_runtime_store(ctx.runtime_db)
    try:
        snapshot = query_project_harness_snapshot(
            ctx,
            specs=_spec_store.list_specs(include_archived=True),
            store=store_res.store,
            owner=resolved_owner,
            redact=True,
        )
    except (SpecValidationError, OSError) as exc:
        _fail(str(exc), json_mode=json_mode, exit_code=1)
        return
    finally:
        if store_res.store is not None:
            store_res.store.close()

    if json_mode:
        _emit_json(snapshot.model_dump(mode="json"))
        return

    if not snapshot.clusters and not snapshot.suggestions:
        console.print("[green]No recurring failure clusters or improvement advisories.[/green]")
        return

    if snapshot.clusters:
        console.print("[bold]Failure Clusters[/bold]")
        for cluster in snapshot.clusters:
            occ = cluster.occurrence_count or cluster.count
            merged_note = (
                f", {cluster.merged_deliveries} merged" if cluster.merged_deliveries > 0 else ""
            )
            dur_note = (
                f" | {cluster.measured_ms}ms ({cluster.measured_count} measured)"
                if cluster.measured_count > 0
                else ""
            )
            latest_ev = cluster.latest_evidence[0] if cluster.latest_evidence else None
            ev_note = (
                f"\n  Latest: {rich_escape(latest_ev.run_id)} ({rich_escape(latest_ev.spec_id)}) — "
                f"{rich_escape(latest_ev.summary)}"
                if latest_ev is not None
                else ""
            )
            console.print(
                f"  [bold]{rich_escape(cluster.cluster_key)}[/bold] — "
                f"{occ} occurrence(s), {cluster.affected_attempts} attempt(s), "
                f"{cluster.affected_deliveries} delivery(ies){merged_note}{dur_note}{ev_note}"
            )

    for sug in snapshot.suggestions:
        console.print(
            f"[bold]{rich_escape(sug.id)}[/bold] [{sug.severity.value.upper()}] "
            f"{rich_escape(sug.title)}\n"
            f"  Evidence: {rich_escape(sug.evidence)}\n"
            f"  Command:  `{rich_escape(sug.cli_command)}`"
        )


def _format_eval_ratio(value: float | None, num: int, den: int) -> str:
    if value is None:
        return "n/a"
    return f"{value:.1%} ({num}/{den})"


def _format_eval_outcome_label(outcome: str) -> str:
    labels = {
        "complete_zero_finding_pass": "[green]COMPLETE (0-pass)[/green]",
        "complete_with_findings": "[cyan]COMPLETE (findings)[/cyan]",
        "incomplete": "[yellow]INCOMPLETE[/yellow]",
        "failed": "[bold red]FAILED[/bold red]",
        "skipped": "[dim]SKIPPED[/dim]",
    }
    return labels.get(outcome, rich_escape(outcome))


def _render_harness_eval_report(
    report: ReviewEvalMatrixReport,
    baseline_diff: ReviewEvalBaselineDiff | None,
    *,
    output_path: Path | None = None,
) -> None:
    o = report.overall
    console.print(
        f"[bold]Offline Review Evaluation ({rich_escape(report.suite_name)})[/bold] — "
        f"Cases: {o.total_cases} | "
        f"Complete (0-finding pass): [green]{o.complete_zero_finding_passes}[/green] | "
        f"Complete (findings): [cyan]{o.complete_with_findings_cases}[/cyan] | "
        f"Incomplete: [yellow]{o.incomplete_cases}[/yellow] | "
        f"Failed: [red]{o.failed_cases}[/red] | "
        f"Skipped: [dim]{o.skipped_cases}[/dim]"
    )
    recall_str = _format_eval_ratio(
        o.blocker_recall,
        o.blocker_recall_numerator,
        o.blocker_recall_denominator,
    )
    precision_str = _format_eval_ratio(
        o.precision,
        o.precision_numerator,
        o.precision_denominator,
    )
    console.print(
        f"  Blocker Recall: {recall_str} | "
        f"Precision: {precision_str} | "
        f"Clean Control: {o.clean_control_complete_passes}/{o.clean_control_cases} "
        f"complete pass(es), {o.clean_control_false_positives} FP(s) | "
        f"Calls: {o.total_calls} | Provider: {o.provider_duration_ms}ms | "
        f"Wall: {o.wall_duration_ms}ms"
    )

    table = Table(title="Evaluation Cases")
    table.add_column("Case", style="bold")
    table.add_column("Risk")
    table.add_column("Bucket")
    table.add_column("Outcome", no_wrap=True)
    table.add_column("Matched")
    table.add_column("FPs")
    table.add_column("Calls")
    table.add_column("Detail")
    for item in report.case_results:
        outcome = resolve_case_outcome(item)
        matched_str = (
            f"{len(item.matched_defect_ids)}/{len(item.expected_defect_ids)}"
            if item.expected_defect_ids
            else "-"
        )
        details: list[str] = []
        if item.incomplete_reason:
            details.append(item.incomplete_reason)
        if item.missed_defect_ids:
            details.append(f"missed={','.join(item.missed_defect_ids)}")
        if item.forbidden_false_positive_hits:
            details.append(f"forbidden_fp={','.join(item.forbidden_false_positive_hits)}")
        detail_text = "; ".join(details)
        if len(detail_text) > 100:
            detail_text = detail_text[:97] + "..."
        table.add_row(
            rich_escape(item.case_id),
            rich_escape(item.risk_class),
            rich_escape(item.diff_size_bucket),
            _format_eval_outcome_label(outcome),
            matched_str,
            str(item.false_positive_count),
            str(item.total_calls),
            rich_escape(detail_text),
        )
    console.print(table)

    if output_path is not None:
        console.print(f"Saved report: {rich_escape(str(output_path))}")

    if baseline_diff is not None:
        style = "bold red" if baseline_diff.has_regressions else "green"
        console.print(f"[{style}]Baseline Diff:[/{style}] {rich_escape(baseline_diff.summary)}")
        for reg in baseline_diff.regressions:
            slice_tag = rich_escape(f"[{reg.slice_dimension}:{reg.slice_value}]")
            console.print(
                f"  [red]REGRESSED[/red] {slice_tag} {rich_escape(reg.detail or reg.metric)}"
            )
        for imp in baseline_diff.improvements:
            slice_tag = rich_escape(f"[{imp.slice_dimension}:{imp.slice_value}]")
            console.print(
                f"  [green]IMPROVED[/green]  {slice_tag} {rich_escape(imp.detail or imp.metric)}"
            )


def _discover_eval_workspace() -> WorkspaceContext | None:
    """Use an implicit workspace hint only for a uniquely matching Git origin."""
    hint = read_default_workspace_hint()
    if hint is None or not workspace_config_path(hint).is_file():
        return None
    if not (origin := detect_git_origin_url(Path("."))):
        return None
    key = normalize_git_url(origin)
    cfg = load_workspace_config(hint)
    matches = []
    for project in list_workspace_projects(hint):
        config_path = project_config_path(project_dir_path(hint, cfg, project))
        url = _read_yaml_mapping(config_path).get("repo_url")
        if key and isinstance(url, str) and normalize_git_url(url) == key:
            matches.append(project)
    if len(matches) > 1:
        raise ConfigError(
            f"Multiple projects match the Git origin in {hint}. "
            f"Pass --project to select one of: {', '.join(matches)}."
        )
    return load_workspace_project_context(hint, matches[0]) if matches else None


@harness_app.command("eval")
def cmd_harness_eval(
    suite: Annotated[
        Path,
        typer.Option(
            "--suite",
            help="Path to a JSON/YAML offline review evaluation suite file or fixture directory.",
        ),
    ],
    runner: Annotated[
        RunnerKind | None,
        typer.Option(
            "--runner",
            help="Headless independent reviewer backend (mock, codex, antigravity; never orca).",
        ),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option("--model", help="Optional unified model override for evaluated reviews."),
    ] = None,
    effort: Annotated[
        ReasoningEffort | None,
        typer.Option("--effort", help="Optional unified reasoning effort override."),
    ] = None,
    policy_profile: Annotated[
        str,
        typer.Option("--policy-profile", help="Policy profile label recorded in matrix slices."),
    ] = "default",
    suite_name: Annotated[
        str | None,
        typer.Option("--suite-name", help="Optional suite name recorded in the eval report."),
    ] = None,
    case_ids: Annotated[
        list[str] | None,
        typer.Option(
            "--case",
            help="Optional case_id filter (repeatable); executes only matching cases.",
        ),
    ] = None,
    baseline: Annotated[
        Path | None,
        typer.Option(
            "--baseline",
            help="Path to a saved evaluation report JSON for deterministic A/B regression diff.",
        ),
    ] = None,
    out: Annotated[
        Path | None,
        typer.Option(
            "--out",
            help="Optional path to persist the canonical evaluation matrix report JSON.",
        ),
    ] = None,
    path: RepoPathOpt = None,
    project: ProjectOpt = None,
    json_mode: JsonOpt = False,
) -> None:
    """Run blinded 0-Lessons offline review evaluation suites and optional `--baseline` diffs."""
    if runner == RunnerKind.ORCA:
        _fail(
            "`orca` cannot be used as an Independent Reviewer (`--runner`); "
            "select a headless reviewer backend (antigravity, codex, mock).",
            json_mode=json_mode,
            exit_code=2,
        )
        return

    clean_profile = policy_profile.strip()
    if not clean_profile:
        _fail("--policy-profile cannot be empty.", json_mode=json_mode, exit_code=2)
        return

    ctx: WorkspaceContext | None = None
    if (
        path is not None
        or project is not None
        or find_single_repo_root(Path(".")) is not None
        or find_workspace_root(Path(".")) is not None
        or os.environ.get(ENV_WORKSPACE, "").strip()
        or os.environ.get(ENV_PROJECT, "").strip()
    ):
        ctx, _spec_store, _lesson_store = _load_workspace(
            path, project=project, json_mode=json_mode
        )
    else:
        try:
            ctx = _discover_eval_workspace()
        except ConfigError as exc:
            _fail(str(exc), json_mode=json_mode, exit_code=2)
            return

    explicit_model = model.strip() if model and model.strip() else None
    if ctx is not None:
        cfg = ctx.config
        eff_kind, cfg_model, cfg_effort, _ = resolve_stage_runner_config(
            cfg,
            "review",
            execution_stage="dispatch",
            runner_override=runner,
        )
        eff_model = explicit_model or cfg_model
        eff_effort = effort or cfg_effort
        review_policy = cfg.review_policy
        review_timeout_sec: int | None = cfg.review_timeout_sec
    else:
        eff_kind = runner or RunnerKind.MOCK
        eff_model = explicit_model
        eff_effort = effort
        review_policy = ReviewPolicyConfig()
        review_timeout_sec = None

    if eff_kind == RunnerKind.ORCA:
        _fail(
            "`orca` cannot be used as an Independent Reviewer; pass `--runner` with a "
            "headless reviewer backend (antigravity, codex, mock).",
            json_mode=json_mode,
            exit_code=2,
        )
        return

    suite_path = suite.expanduser().resolve()
    try:
        loaded_cases = load_eval_suite(suite_path)
    except (ReviewEvalError, ReviewEvalBlindingError, ValidationError, ConfigError, OSError) as exc:
        _fail(str(exc), json_mode=json_mode, exit_code=1)
        return

    if case_ids:
        requested = [item.strip() for item in case_ids]
        if "" in requested:
            _fail("--case cannot be empty.", json_mode=json_mode, exit_code=1)
            return
        available_ids = {item.case_id for item in loaded_cases}
        unknown = [cid for cid in requested if cid not in available_ids]
        if unknown:
            _fail(
                f"Unknown --case id(s) not found in suite {suite_path}: {', '.join(unknown)}",
                json_mode=json_mode,
                exit_code=1,
            )
            return
        requested_set = set(requested)
        loaded_cases = [item for item in loaded_cases if item.case_id in requested_set]

    baseline_report: ReviewEvalMatrixReport | None = None
    if baseline is not None:
        try:
            baseline_report = load_eval_report(baseline.expanduser().resolve())
        except (ReviewEvalError, ValidationError, OSError) as exc:
            _fail(str(exc), json_mode=json_mode, exit_code=1)
            return

    try:
        eval_runner: AgentRunner = build_runner(
            eff_kind,
            model=eff_model,
            effort=eff_effort,
            review_timeout_sec=review_timeout_sec,
        )
        skeptic_runner: AgentRunner | None = None
        if ctx is not None and review_policy.skeptic_verifier_mode != "off":
            effective_config = ctx.config.model_copy(
                update={
                    "review_runner": eff_kind,
                    "review_model": eff_model,
                    "review_effort": eff_effort,
                }
            )
            skeptic_runner = _build_optional_skeptic_runner(
                effective_config,
                eff_kind=eff_kind,
                eff_model=eff_model,
                eff_effort=eff_effort,
                check_explicit_override_only=True,
            )
    except ConfigError as exc:
        _fail(str(exc), json_mode=json_mode, exit_code=2)
        return

    resolved_suite_name = (
        (suite_name.strip() if suite_name and suite_name.strip() else None)
        or (suite_path.stem if suite_path.is_file() else suite_path.name)
        or "review_eval"
    )

    try:
        report = run_review_eval_suite(
            loaded_cases,
            runner=eval_runner,
            policy=review_policy,
            policy_profile=clean_profile,
            model=eff_model,
            effort=eff_effort,
            skeptic_verifier_runner=skeptic_runner,
            review_timeout_sec=review_timeout_sec,
            suite_name=resolved_suite_name,
        )
    except (ReviewEvalError, ReviewEvalBlindingError, ConfigError, OSError) as exc:
        _fail(str(exc), json_mode=json_mode, exit_code=1)
        return

    saved_path: Path | None = None
    if out is not None:
        try:
            saved_path = save_eval_report(report, out.expanduser().resolve())
        except OSError as exc:
            _fail(f"Failed saving eval report to {out}: {exc}", json_mode=json_mode, exit_code=1)
            return

    baseline_diff: ReviewEvalBaselineDiff | None = (
        compare_eval_reports(report, baseline_report) if baseline_report is not None else None
    )
    ok = not baseline_diff.has_regressions if baseline_diff is not None else True

    if json_mode:
        _emit_json(
            {
                "ok": ok,
                "report": report.model_dump(mode="json"),
                "baseline_diff": (
                    baseline_diff.model_dump(mode="json") if baseline_diff is not None else None
                ),
                "output_path": str(saved_path) if saved_path is not None else None,
            }
        )
    else:
        _render_harness_eval_report(report, baseline_diff, output_path=saved_path)

    if not ok:
        raise typer.Exit(code=1)


# ----------------------------------------------------------------------
# `lesson` subcommands
# ----------------------------------------------------------------------


@lesson_app.command("list")
def cmd_lesson_list(
    status: Annotated[LessonStatus | None, typer.Option("--status")] = None,
    path: RepoPathOpt = None,
    project: ProjectOpt = None,
    json_mode: JsonOpt = False,
) -> None:
    """List Git-persisted engineering lessons under `specs/lessons/`."""
    ctx, _spec_store, lesson_store = _load_workspace(path, project=project, json_mode=json_mode)
    lessons, _errors = lesson_store.list_lessons_with_errors(status=status)
    lessons = [redact_lesson(item) for item in lessons]

    if json_mode:
        _emit_json([item.model_dump(mode="json") for item in lessons])
        return

    table = Table(title=f"ForgeCruise Engineering Lessons ({rich_escape(ctx.config.project_name)})")
    table.add_column("ID", style="bold")
    table.add_column("Status")
    table.add_column("Kinds")
    table.add_column("Globs")
    table.add_column("Title")
    for item in lessons:
        table.add_row(
            rich_escape(item.id),
            rich_escape(item.status.value),
            rich_escape(",".join(k.value for k in item.applies_to_kinds)),
            rich_escape(",".join(item.path_globs)),
            rich_escape(item.title),
        )
    console.print(table)


@lesson_app.command("distill")
def cmd_lesson_distill(
    run_id: Annotated[str | None, typer.Option("--run", help="Target Run ID.")] = None,
    path: RepoPathOpt = None,
    project: ProjectOpt = None,
    json_mode: JsonOpt = False,
) -> None:
    """Distill a `candidate` lesson YAML from a multi-round Auto-Fix or paused Run."""
    ctx, spec_store, lesson_store = _load_workspace(path, project=project, json_mode=json_mode)
    with (
        _resource_lock(
            ctx.state_dir / "lessons.lock",
            mode="lesson_distill",
            scope=f"lessons:{ctx.project_id or ctx.config.project_name}",
            json_mode=json_mode,
        ),
        RuntimeStore(ctx.runtime_db) as store,
    ):
        target_detail = None
        if run_id is not None:
            target_detail = store.get_run_detail(run_id)
            if target_detail is None:
                _fail(f"Run {run_id!r} not found", json_mode=json_mode, exit_code=1)
                return
        else:
            distilled = {lesson.source_run_id for lesson in lesson_store.list_lessons()}
            candidates = [
                r
                for r in store.list_runs()
                if r.id not in distilled and (r.autofix_round > 0 or r.needs_human_gate)
            ]
            if not candidates:
                _fail(
                    "No Auto-Fix or paused runs available to distill",
                    json_mode=json_mode,
                    exit_code=1,
                )
                return
            target_detail = store.get_run_detail(candidates[0].id)

        assert target_detail is not None
        try:
            spec = spec_store.get_spec(target_detail.spec_id)
        except (SpecNotFoundError, SpecValidationError) as exc:
            _fail(str(exc), json_mode=json_mode, exit_code=1)
            return
        lesson = redact_lesson(lesson_store.distill_from_run(target_detail, spec))
        store.append_event(
            "lesson.updated",
            f"Distilled candidate lesson {lesson.id} from {target_detail.id}.",
            spec_id=spec.id,
            run_id=target_detail.id,
        )

    if json_mode:
        _emit_json(lesson.model_dump(mode="json"))
    else:
        console.print(
            f"[green]Distilled candidate lesson[/green] [bold]{rich_escape(lesson.id)}[/bold]: "
            f"{rich_escape(lesson.title)}"
        )


def _set_lesson_status(
    *,
    lesson_id: str,
    status: LessonStatus,
    mode: str,
    verb: str,
    style: str,
    path: Path | None,
    project: str | None,
    json_mode: bool,
) -> None:
    ctx, _spec_store, lesson_store = _load_workspace(path, project=project, json_mode=json_mode)
    with _resource_lock(
        ctx.state_dir / "lessons.lock",
        mode=mode,
        scope=f"lessons:{ctx.project_id or ctx.config.project_name}",
        json_mode=json_mode,
    ):
        try:
            updated = lesson_store.set_status(lesson_id, status)
        except (LessonNotFoundError, LessonValidationError) as exc:
            _fail(str(exc), json_mode=json_mode, exit_code=1)
            return
        with RuntimeStore(ctx.runtime_db) as store:
            store.append_event("lesson.updated", f"{verb} lesson {updated.id}.")
    if json_mode:
        _emit_json(redact_lesson(updated).model_dump(mode="json"))
    else:
        console.print(f"[{style}]{verb} lesson {rich_escape(updated.id)}.[/{style}]")


@lesson_app.command("activate")
def cmd_lesson_activate(
    lesson_id: str,
    path: RepoPathOpt = None,
    project: ProjectOpt = None,
    json_mode: JsonOpt = False,
) -> None:
    """Promote a lesson to `active` so Coding and Auto-Fix runs inject it."""
    _set_lesson_status(
        lesson_id=lesson_id,
        status=LessonStatus.ACTIVE,
        mode="lesson_activate",
        verb="Activated",
        style="green",
        path=path,
        project=project,
        json_mode=json_mode,
    )


@lesson_app.command("archive")
def cmd_lesson_archive(
    lesson_id: str,
    path: RepoPathOpt = None,
    project: ProjectOpt = None,
    json_mode: JsonOpt = False,
) -> None:
    """Archive a retired lesson so it is no longer injected into Coding runs."""
    _set_lesson_status(
        lesson_id=lesson_id,
        status=LessonStatus.ARCHIVED,
        mode="lesson_archive",
        verb="Archived",
        style="yellow",
        path=path,
        project=project,
        json_mode=json_mode,
    )


# ----------------------------------------------------------------------
# `bot` subcommands (delegating to `forgecruise.bot_setup`)
# ----------------------------------------------------------------------


@bot_app.command("verify")
def cmd_bot_verify(
    path: RepoPathOpt = None,
    project: ProjectOpt = None,
    json_mode: JsonOpt = False,
) -> None:
    """Verify GitHub App Bot token minting and repository permissions (env var or file key)."""
    try:
        verification = run_bot_verify(path, project=project)
    except BotSetupError as exc:
        _fail(str(exc), json_mode=json_mode, exit_code=exc.exit_code)
        return

    if json_mode:
        _emit_json({"ok": True, **verification.model_dump(mode="json")})
    else:
        render_bot_verification(verification, console)


@bot_app.command("setup")
def cmd_bot_setup(
    key_file: Annotated[
        Path | None,
        typer.Option("--key-file", help="Import an existing GitHub App .pem file."),
    ] = None,
    from_env: Annotated[
        bool,
        typer.Option(
            "--from-env",
            help="Import key from FORGECRUISE_GITHUB_APP_PRIVATE_KEY(_B64) into local disk.",
        ),
    ] = False,
    from_stdin: Annotated[
        bool,
        typer.Option("--stdin", help="Read raw PEM or base64-encoded PEM from stdin."),
    ] = False,
    dest: Annotated[
        Path | None,
        typer.Option(
            "--dest",
            help="Destination key path (defaults to `github_app.private_key_path`).",
        ),
    ] = None,
    app_id: Annotated[
        int | None,
        typer.Option("--app-id", help="GitHub App ID to create/update in `github_app` config."),
    ] = None,
    installation_id: Annotated[
        int | None,
        typer.Option(
            "--installation-id",
            help="GitHub App installation ID to create/update in `github_app` config.",
        ),
    ] = None,
    bot_name: Annotated[
        str | None,
        typer.Option("--bot-name", help="GitHub App Bot display name for `github_app` config."),
    ] = None,
    bot_email: Annotated[
        str | None,
        typer.Option("--bot-email", help="GitHub App Bot commit email for `github_app` config."),
    ] = None,
    force: Annotated[
        bool,
        typer.Option("--force", help="Overwrite an existing private key file at destination."),
    ] = False,
    verify: Annotated[
        bool,
        typer.Option(
            "--verify/--no-verify",
            help="Run live GitHub App token & repo verification before replacing key/config.",
        ),
    ] = True,
    path: RepoPathOpt = None,
    project: ProjectOpt = None,
    json_mode: JsonOpt = False,
) -> None:
    """Install a GitHub App Bot private key atomically (`chmod 600`) and verify access."""

    def _prompt_for_key() -> str:
        entered = str(
            typer.prompt(
                "Path to GitHub App .pem file (leave empty to paste PEM/base64)",
                default="",
                show_default=False,
            )
        )
        if not entered.strip():
            console.print("Paste PEM or base64 private key, then press Ctrl-D on an empty line:")
        return entered

    try:
        payload, target, verification = run_bot_setup(
            path=path,
            project=project,
            key_file=key_file,
            from_env=from_env,
            from_stdin=from_stdin,
            dest=dest,
            app_id=app_id,
            installation_id=installation_id,
            bot_name=bot_name,
            bot_email=bot_email,
            force=force,
            verify=verify,
            prompt_fn=_prompt_for_key,
        )
    except BotSetupError as exc:
        _fail(str(exc), json_mode=json_mode, exit_code=exc.exit_code)
        return
    except OrchestratorLockError as exc:
        _fail(str(exc), json_mode=json_mode, exit_code=1)
        return

    if json_mode:
        _emit_json(payload)
    else:
        if payload["config_updated"]:
            console.print(
                f"[green]Updated `github_app`[/green] in "
                f"[bold]{rich_escape(str(target.config_path))}[/bold]"
            )
        console.print(
            f"[green]Installed GitHub App private key[/green] at "
            f"[bold]{rich_escape(str(payload['key_path']))}[/bold] "
            f"(mode 0600, source: {rich_escape(str(payload['input_source']))})"
        )
        if verification is not None:
            render_bot_verification(verification, console)


# ----------------------------------------------------------------------
# `db` subcommands (WAL-Safe Online SQLite Backup)
# ----------------------------------------------------------------------


@db_app.command("backup")
def cmd_db_backup(
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-o",
            help="Destination path for the standalone SQLite backup file.",
        ),
    ] = None,
    overwrite: Annotated[
        bool,
        typer.Option(
            "--overwrite",
            help="Overwrite an existing regular file at `--output`.",
        ),
    ] = False,
    path: RepoPathOpt = None,
    project: ProjectOpt = None,
    repo: TargetRepoOpt = None,
    json_mode: JsonOpt = False,
) -> None:
    """Create a crash-consistent, integrity-checked WAL-safe backup of `runtime.db`."""
    ctx, _spec_store, _lesson_store = _load_workspace(
        path, project=project, repo_override=repo, json_mode=json_mode
    )
    if output is not None:
        dest_path = output
    else:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        dest_path = ctx.state_dir / "backups" / f"runtime-{stamp}.db"

    try:
        meta = backup_runtime_db(ctx.runtime_db, dest_path, overwrite=overwrite)
    except (FileNotFoundError, FileExistsError, ValueError, OSError, sqlite3.Error) as exc:
        _fail(str(exc), json_mode=json_mode, exit_code=1)
        return

    payload: dict[str, Any] = {
        "ok": True,
        "project_id": ctx.project_id or ctx.config.project_name,
        **meta,
    }
    if json_mode:
        _emit_json(payload)
    else:
        console.print(
            f"[green]Backed up runtime.db[/green] -> "
            f"[bold]{rich_escape(str(meta['backup_path']))}[/bold] "
            f"({meta['size_bytes']} bytes, integrity_ok={meta['integrity_ok']})"
        )


def main() -> None:
    """Entry point for `forgecruise` CLI console script."""
    app()


if __name__ == "__main__":
    main()
