"""Pure helper functions and shared exceptions for `forgecruise.engine`."""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import re
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from forgecruise.config import ProjectConfig, PrReportConfig, RunnerKind, WorkerRole
from forgecruise.models import (
    CheckStatus,
    CommandExecutionResult,
    EffectiveRunnerIdentity,
    HandoffEnvelope,
    HandoffStage,
    HandoffState,
    Lesson,
    MergeStrategy,
    NeedsHumanGate,
    PathBoundaryCheck,
    PullRequestInfo,
    ReasoningEffort,
    RunRecord,
    SpecContract,
    StepOutcomeCode,
    compute_spec_sha,
)
from forgecruise.ports import GitHostAdapter, WorkspaceSandbox, WorktreeObserver
from forgecruise.pr_report import PrReportContext, render_structured_pr_body
from forgecruise.projections import redact_text
from forgecruise.runners._protocol import RunnerExecutionError, RunnerTimeoutError
from forgecruise.store import RuntimeStore
from forgecruise.workspace import WorkspaceError, resolve_subprocess_stop_event

LessonProvider = Callable[[SpecContract], list[Lesson]]

DEFAULT_CLAIM_STALE_AFTER_SEC = 7200


class PathBoundaryViolationError(WorkspaceError):
    """Raised when `handoff_worktree` detects unauthorized or out-of-scope edits."""

    def __init__(self, boundary: PathBoundaryCheck) -> None:
        super().__init__(boundary.reason or "Path boundary violation")
        self.boundary = boundary


def _step_id() -> str:
    return f"step-{uuid4().hex[:10]}"


_INTERRUPTED_EXC_RE = re.compile(
    r"\b(?:cancel(?:led|ed|lation)?|interrupt(?:ed|ion)?|stop_event)\b",
    re.IGNORECASE,
)


def elapsed_ms_since(started_mono: float) -> int:
    """Return non-negative integer milliseconds elapsed since `started_mono`."""
    return max(0, int((time.monotonic() - started_mono) * 1000))


def is_interrupted_exception(
    exc: BaseException,
    stop_event: threading.Event | None = None,
) -> bool:
    """Return True when `exc` or `stop_event` reflects cancellation or interruption."""
    if stop_event is not None and stop_event.is_set():
        return True
    if isinstance(exc, (KeyboardInterrupt, InterruptedError)):
        return True
    if getattr(exc, "preserve_worktree", False):
        return True
    if isinstance(exc, (RunnerExecutionError, RuntimeError)):
        return bool(_INTERRUPTED_EXC_RE.search(str(exc)))
    return False


def classify_coding_failure_outcome(
    exc: BaseException,
    stop_event: threading.Event | None = None,
) -> StepOutcomeCode:
    """Classify an exceptional Coding / Auto-Fix runner exit into a canonical outcome code."""
    if isinstance(exc, RunnerTimeoutError):
        return StepOutcomeCode.CODING_TIMEOUT
    if is_interrupted_exception(exc, stop_event):
        return StepOutcomeCode.CODING_INTERRUPTED
    return StepOutcomeCode.RUNNER_ERROR


def classify_review_failure_outcome(
    exc: BaseException,
    stop_event: threading.Event | None = None,
) -> StepOutcomeCode:
    """Classify an exceptional Independent Review exit into a canonical outcome code."""
    if isinstance(exc, RunnerTimeoutError):
        return StepOutcomeCode.REVIEW_TIMEOUT
    if is_interrupted_exception(exc, stop_event):
        return StepOutcomeCode.REVIEW_INTERRUPTED
    return StepOutcomeCode.REVIEW_RUNNER_ERROR


def _excerpt(text: str, *, limit: int = 2400) -> str:
    """Return a tail-preserving head+tail excerpt (~20% head + ~80% tail) within `limit` chars."""
    cleaned = text.strip()
    if len(cleaned) <= limit:
        return cleaned
    if limit <= 0:
        return ""
    marker_reserve = 36
    if limit <= marker_reserve + 16:
        return cleaned[-limit:]
    content_budget = limit - marker_reserve
    head_budget = int(content_budget * 0.2)
    head = cleaned[:head_budget]
    last_nl = head.rfind("\n")
    if last_nl > 0:
        head = head[:last_nl]
    tail_budget = content_budget - len(head)
    tail = cleaned[-tail_budget:] if tail_budget > 0 else ""
    if tail and len(cleaned) > len(head) + len(tail):
        first_nl = tail.find("\n")
        if 0 <= first_nl < len(tail) - 1:
            tail = tail[first_nl + 1 :]
    omitted = max(0, len(cleaned) - len(head) - len(tail))
    marker = f"\n... [truncated {omitted} chars] ...\n"
    return f"{head}{marker}{tail}" if head else f"{marker.lstrip()}{tail}"


def _format_verify_failure(
    cmd_res: CommandExecutionResult,
    refreshed_pr: PullRequestInfo,
    *,
    remote_ci_log: str = "",
) -> str:
    """Assemble local verify_cmd and remote CI failure diagnostics without short-circuiting."""
    sections: list[str] = []
    if not cmd_res.succeeded:
        local_header = f"[Local verify_cmd failed (exit={cmd_res.exit_code})]"
        local_body = cmd_res.combined_output.strip()
        sections.append(f"{local_header}\n{local_body}" if local_body else local_header)

    if refreshed_pr.checks_status == CheckStatus.FAILED:
        head_label = refreshed_pr.head_sha.strip() or "unknown"
        remote_lines = [f"[Remote CI checks failed (PR #{refreshed_pr.number}, head={head_label})]"]
        if refreshed_pr.checks_summary.strip():
            remote_lines.append(refreshed_pr.checks_summary.strip())
        if remote_ci_log.strip():
            remote_lines.append(remote_ci_log.strip())
        sections.append("\n".join(remote_lines))

    if not sections:
        return cmd_res.combined_output.strip() or refreshed_pr.checks_summary.strip()
    return "\n\n".join(sections)


def _format_local_verify_failure(cmd_res: CommandExecutionResult) -> str:
    """Assemble local verify_cmd failure diagnostics before a PR exists."""
    header = f"[Local verify_cmd failed (exit={cmd_res.exit_code})]"
    body = cmd_res.combined_output.strip()
    return f"{header}\n{body}" if body else header


def _format_fast_verify_failure(cmd_res: CommandExecutionResult) -> str:
    """Assemble pre-review fast_verify_cmd failure diagnostics."""
    header = f"[Pre-review fast_verify_cmd failed (exit={cmd_res.exit_code})]"
    body = cmd_res.combined_output.strip()
    return f"{header}\n{body}" if body else header


def _normalize_verify_failure_fingerprint(failure_output: str) -> str:
    """Whitespace-normalized SHA-256 helper retained for `solo.py` compatibility."""
    normalized = re.sub(r"\s+", " ", failure_output.strip()).lower()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest() if normalized else ""


def _normalize_worker_role(worker_role: WorkerRole | str | None, default: WorkerRole) -> WorkerRole:
    if worker_role is None:
        return default
    if isinstance(worker_role, WorkerRole):
        return worker_role
    return WorkerRole(worker_role.strip().lower())


def _matches_owner(spec: SpecContract, owner_filter: str | None) -> bool:
    if owner_filter is None or not owner_filter.strip():
        return True
    if spec.owner is None or not spec.owner.strip():
        return False
    return spec.owner.strip().lower() == owner_filter.strip().lower()


def render_pr_body(
    spec: SpecContract,
    *,
    ctx: PrReportContext | None = None,
    config: PrReportConfig | None = None,
) -> str:
    """Render clean Pull Request markdown body (`fc/state` carries cross-host state)."""
    return render_structured_pr_body(spec, ctx=ctx, config=config)


RunnerStage = Literal["coding", "review", "converge", "skeptic_verifier"]
RunnerRelation = Literal[
    "same_model",
    "heterogeneous_model",
    "heterogeneous_runner",
    "unknown_default",
]


def default_headless_review_kind(config: ProjectConfig) -> RunnerKind:
    """Resolve a headless `RunnerKind` paired with `coding_runner: orca` (never `orca`)."""
    coding_agent = (
        (config.orca.coding_agent if config.orca is not None else "antigravity").strip().lower()
    )
    if coding_agent == RunnerKind.CODEX.value:
        return RunnerKind.CODEX
    if coding_agent == RunnerKind.MOCK.value:
        return RunnerKind.MOCK
    return RunnerKind.ANTIGRAVITY


def _clean_optional_model(raw: Any) -> str | None:
    if isinstance(raw, str):
        cleaned = raw.strip()
        return cleaned or None
    return None


def infer_runner_kind(runner: Any) -> str:
    """Infer canonical lowercase runner kind from a `RunnerKind`, string, or runner instance."""
    if isinstance(runner, RunnerKind):
        return runner.value
    if isinstance(runner, str):
        cleaned = runner.strip().lower()
        return cleaned or "unknown"

    from forgecruise.runners.antigravity import AntigravityRunner
    from forgecruise.runners.codex import CodexRunner
    from forgecruise.runners.mock import MockRunner

    if isinstance(runner, MockRunner):
        return RunnerKind.MOCK.value
    if isinstance(runner, CodexRunner):
        return RunnerKind.CODEX.value
    if isinstance(runner, AntigravityRunner):
        return RunnerKind.ANTIGRAVITY.value

    from forgecruise.ade.orca import OrcaAgentRunner

    if isinstance(runner, OrcaAgentRunner):
        return RunnerKind.ORCA.value

    explicit = getattr(runner, "runner_kind", None)
    if isinstance(explicit, RunnerKind):
        return explicit.value
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip().lower()
    return type(runner).__name__.lower()


def infer_runner_default_model(runner: Any) -> str | None:
    """Return the configured constructor-default model on a runner instance, or `None`."""
    return _clean_optional_model(getattr(runner, "model", None))


def resolve_effective_runner_identity_for_instance(
    runner: Any,
    *,
    requested_model: str | None = None,
    source: str = "request",
) -> EffectiveRunnerIdentity:
    """Resolve effective `(runner_kind, requested_model, certainty)` for a live runner instance."""
    kind = infer_runner_kind(runner)
    explicit = _clean_optional_model(requested_model)
    if explicit is not None:
        return EffectiveRunnerIdentity(
            runner_kind=kind,
            requested_model=explicit,
            identity_certainty="known",
            source=source,
        )
    ctor_model = infer_runner_default_model(runner)
    if ctor_model is not None:
        return EffectiveRunnerIdentity(
            runner_kind=kind,
            requested_model=ctor_model,
            identity_certainty="known",
            source="runner_constructor",
        )
    return EffectiveRunnerIdentity(
        runner_kind=kind,
        requested_model=None,
        identity_certainty="unknown",
        source="runner_default",
    )


def classify_runner_identity_relation(
    primary: EffectiveRunnerIdentity,
    secondary: EffectiveRunnerIdentity,
) -> RunnerRelation:
    """Classify the exact relationship between two effective runner identities.

    - Distinct runner kinds -> `"heterogeneous_runner"` (never conflated with proven distinct
      backend weights).
    - Same runner + both models known and identical -> `"same_model"`.
    - Same runner + both models known and distinct -> `"heterogeneous_model"`.
    - Same runner + one or both models `None` -> `"unknown_default"` (never claims exact
      sameness or proven diversity).
    """
    kind_a = primary.runner_kind.strip().lower()
    kind_b = secondary.runner_kind.strip().lower()
    if kind_a != kind_b:
        return "heterogeneous_runner"

    model_a = _clean_optional_model(primary.requested_model)
    model_b = _clean_optional_model(secondary.requested_model)
    if (
        primary.identity_certainty == "known"
        and secondary.identity_certainty == "known"
        and model_a is not None
        and model_b is not None
    ):
        if model_a.lower() == model_b.lower():
            return "same_model"
        return "heterogeneous_model"
    return "unknown_default"


def resolve_stage_runner_config(
    config: ProjectConfig,
    stage: RunnerStage,
    *,
    spec: SpecContract | None = None,
    execution_stage: str = "dispatch",
    runner_override: RunnerKind | None = None,
) -> tuple[RunnerKind, str | None, ReasoningEffort | None, str]:
    """Single source of truth for effective `(runner_kind, model, effort, source)` per stage."""
    if stage == "coding":
        if execution_stage == "converge":
            return resolve_stage_runner_config(
                config,
                "converge",
                spec=spec,
                execution_stage="converge",
            )
        kind = config.runner
        if spec is not None and _clean_optional_model(spec.coding_model) is not None:
            model, source = _clean_optional_model(spec.coding_model), "spec.coding_model"
        elif _clean_optional_model(config.coding_model) is not None:
            model, source = _clean_optional_model(config.coding_model), "config.coding_model"
        else:
            model, source = None, "runner_default"
        effort = (spec.coding_effort if spec is not None else None) or config.coding_effort
        return kind, model, effort, source

    if stage == "converge":
        kind = config.converge_runner or config.runner
        same_as_coding = kind == config.runner
        if spec is not None and _clean_optional_model(spec.coding_model) is not None:
            model, source = _clean_optional_model(spec.coding_model), "spec.coding_model"
        elif _clean_optional_model(config.converge_model) is not None:
            model, source = _clean_optional_model(config.converge_model), "config.converge_model"
        elif same_as_coding and _clean_optional_model(config.coding_model) is not None:
            model, source = _clean_optional_model(config.coding_model), "config.coding_model"
        else:
            model, source = None, "runner_default"
        stage_effort = config.converge_effort or (config.coding_effort if same_as_coding else None)
        effort = (spec.coding_effort if spec is not None else None) or stage_effort
        return kind, model, effort, source

    if stage == "review":
        if runner_override is not None:
            kind = runner_override
        elif config.review_runner is not None:
            kind = config.review_runner
        elif config.runner == RunnerKind.ORCA:
            kind = default_headless_review_kind(config)
        elif execution_stage == "converge" and config.converge_runner == RunnerKind.ORCA:
            kind = config.runner
        elif execution_stage == "converge" and config.converge_runner is not None:
            kind = config.converge_runner
        else:
            kind = config.runner

        sp_m = _clean_optional_model(spec.review_model) if spec is not None else None
        sp_e = spec.review_effort if spec is not None else None
        if sp_m is not None:
            model, source = sp_m, "spec.review_model"
        elif runner_override is not None:
            same = runner_override == config.runner
            if _clean_optional_model(config.review_model) is not None and (
                config.review_runner is None or config.review_runner == runner_override
            ):
                model, source = _clean_optional_model(config.review_model), "config.review_model"
            elif same and _clean_optional_model(config.coding_model) is not None:
                model, source = _clean_optional_model(config.coding_model), "config.coding_model"
            else:
                model, source = None, "runner_default"
        elif config.review_runner is not None:
            same = config.review_runner == config.runner
            if _clean_optional_model(config.review_model) is not None:
                model, source = _clean_optional_model(config.review_model), "config.review_model"
            elif same and _clean_optional_model(config.coding_model) is not None:
                model, source = _clean_optional_model(config.coding_model), "config.coding_model"
            else:
                model, source = None, "runner_default"
        elif config.runner == RunnerKind.ORCA or (
            execution_stage == "converge" and config.converge_runner == RunnerKind.ORCA
        ):
            if _clean_optional_model(config.review_model) is not None:
                model, source = _clean_optional_model(config.review_model), "config.review_model"
            elif _clean_optional_model(config.coding_model) is not None:
                model, source = _clean_optional_model(config.coding_model), "config.coding_model"
            else:
                model, source = None, "runner_default"
        elif execution_stage == "converge" and config.converge_runner is not None:
            same = config.converge_runner == config.runner
            if _clean_optional_model(config.review_model) is not None:
                model, source = _clean_optional_model(config.review_model), "config.review_model"
            elif _clean_optional_model(config.converge_model) is not None:
                model, source = (
                    _clean_optional_model(config.converge_model),
                    "config.converge_model",
                )
            elif same and _clean_optional_model(config.coding_model) is not None:
                model, source = _clean_optional_model(config.coding_model), "config.coding_model"
            else:
                model, source = None, "runner_default"
        elif execution_stage == "converge":
            if _clean_optional_model(config.review_model) is not None:
                model, source = _clean_optional_model(config.review_model), "config.review_model"
            elif _clean_optional_model(config.converge_model) is not None:
                model, source = (
                    _clean_optional_model(config.converge_model),
                    "config.converge_model",
                )
            elif _clean_optional_model(config.coding_model) is not None:
                model, source = _clean_optional_model(config.coding_model), "config.coding_model"
            else:
                model, source = None, "runner_default"
        else:
            if _clean_optional_model(config.review_model) is not None:
                model, source = _clean_optional_model(config.review_model), "config.review_model"
            elif _clean_optional_model(config.coding_model) is not None:
                model, source = _clean_optional_model(config.coding_model), "config.coding_model"
            else:
                model, source = None, "runner_default"

        if runner_override is not None:
            same_eff = runner_override == config.runner
            stage_e = (
                config.review_effort
                if (config.review_runner is None or config.review_runner == runner_override)
                else None
            ) or (config.coding_effort if same_eff else None)
        elif config.review_runner is not None:
            same_eff = config.review_runner == config.runner
            stage_e = config.review_effort or (config.coding_effort if same_eff else None)
        elif config.runner == RunnerKind.ORCA or (
            execution_stage == "converge" and config.converge_runner == RunnerKind.ORCA
        ):
            stage_e = config.review_effort or config.coding_effort
        elif execution_stage == "converge" and config.converge_runner is not None:
            same_eff = config.converge_runner == config.runner
            stage_e = (
                config.review_effort
                or config.converge_effort
                or (config.coding_effort if same_eff else None)
            )
        elif execution_stage == "converge":
            stage_e = config.review_effort or config.converge_effort or config.coding_effort
        else:
            stage_e = config.review_effort or config.coding_effort

        return kind, model, (sp_e or stage_e), source

    # stage == "skeptic_verifier"
    rev_kind, rev_model, rev_effort, rev_source = resolve_stage_runner_config(
        config,
        "review",
        spec=spec,
        execution_stage=execution_stage,
        runner_override=runner_override,
    )
    rp = config.review_policy
    kind = rp.skeptic_verifier_runner or rev_kind
    same_kind = kind == rev_kind
    explicit_model = _clean_optional_model(rp.skeptic_verifier_model)
    if explicit_model is not None:
        model, source = explicit_model, "review_policy.skeptic_verifier_model"
    elif same_kind and rev_model is not None:
        model, source = rev_model, rev_source
    else:
        model, source = None, "runner_default"
    effort = rp.skeptic_verifier_effort or (rev_effort if same_kind else None)
    return kind, model, effort, source


def resolve_effective_runner_identity(
    config: ProjectConfig,
    stage: RunnerStage,
    *,
    spec: SpecContract | None = None,
    execution_stage: str = "dispatch",
    runner_override: RunnerKind | None = None,
) -> EffectiveRunnerIdentity:
    """Resolve typed `EffectiveRunnerIdentity` for any execution stage."""
    kind, model, _effort, source = resolve_stage_runner_config(
        config,
        stage,
        spec=spec,
        execution_stage=execution_stage,
        runner_override=runner_override,
    )
    return EffectiveRunnerIdentity(
        runner_kind=kind.value,
        requested_model=model,
        identity_certainty="known" if model is not None else "unknown",
        source=source,
    )


def resolve_coding_model_effort(
    config: ProjectConfig, spec: SpecContract, *, stage: str
) -> tuple[str | None, ReasoningEffort | None]:
    _kind, model, effort, _source = resolve_stage_runner_config(
        config,
        "coding",
        spec=spec,
        execution_stage=stage,
    )
    return model, effort


def resolve_review_model_effort(
    config: ProjectConfig, spec: SpecContract | None, *, stage: str
) -> tuple[str | None, ReasoningEffort | None]:
    _kind, model, effort, _source = resolve_stage_runner_config(
        config,
        "review",
        spec=spec,
        execution_stage=stage,
    )
    return model, effort


def resolve_review_profile(
    config: ProjectConfig, *, stage: str, spec: SpecContract | None = None
) -> str:
    rev_kind, eff_m, eff_e, _source = resolve_stage_runner_config(
        config,
        "review",
        spec=spec,
        execution_stage=stage,
    )
    pol = config.review_policy
    return (
        f"{rev_kind.value}:{eff_m or 'default'}:{eff_e.value if eff_e else 'default'}:"
        f"{pol.scope_policy.value}:{pol.skeptic_verifier_mode}"
    )


def build_handoff_envelope(
    *,
    project_id: str,
    spec: SpecContract,
    run: RunRecord,
    executor_host: str,
    stage: HandoffStage,
    state: HandoffState,
    gate: NeedsHumanGate | None = None,
    reason: str = "",
    error_excerpt: str = "",
) -> HandoffEnvelope:
    return HandoffEnvelope(
        project_id=project_id,
        spec_id=spec.id,
        spec_sha=compute_spec_sha(spec),
        owner=spec.owner,
        executor_host=executor_host,
        stage=stage,
        state=state,
        gate=gate,
        reason=reason,
        error_excerpt=error_excerpt,
        branch_name=run.branch_name,
        pr_number=run.pr_number,
        pr_url=run.pr_url,
        head_sha=run.head_sha,
        dispatch_rounds=run.autofix_round,
        coding_ms=run.coding_ms + run.autofix_ms,
        local_review_ms=run.review_ms,
        lessons_used=list(run.lessons_used),
        ade_provider=run.ade_provider,
        ade_workspace_ref=run.ade_workspace_ref,
        ade_session_ref=run.coding_session_ref,
    )


def call_with_optional_stop_event[T](
    fn: Callable[..., T],
    *args: Any,
    stop_event: threading.Event | None = None,
    **kwargs: Any,
) -> T:
    """Invoke `fn(*args, **kwargs)` forwarding `stop_event` only when `fn` accepts it."""
    sub_stop = resolve_subprocess_stop_event(stop_event)
    if sub_stop is not None:
        try:
            sig = inspect.signature(fn)
            if "stop_event" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            ):
                return fn(*args, stop_event=sub_stop, **kwargs)
        except (TypeError, ValueError):
            pass
    return fn(*args, **kwargs)


def safe_get_worktree_metadata(
    sandbox: WorkspaceSandbox,
    worktree_path: Path,
    *,
    observer: WorktreeObserver | None = None,
) -> dict[str, str]:
    for target in (observer, sandbox):
        if target is None:
            continue
        for attr in ("worktree_metadata", "_worktree_metadata", "get_worktree_metadata"):
            getter = getattr(target, attr, None)
            if callable(getter):
                try:
                    meta = getter(worktree_path)
                except Exception:
                    continue
                if isinstance(meta, dict) and meta:
                    return dict(meta)
    return {}


def safe_report_worktree_status(
    observer: WorktreeObserver | None,
    worktree_path: Path | str | None,
    *,
    status: str,
    comment: str = "",
    needs_attention: bool = False,
) -> None:
    if observer is None or not worktree_path:
        return
    needs_human = bool(needs_attention or status.strip().lower() in {"needs_human", "needs-human"})
    safe_comment = redact_text(comment) if comment else ""
    with contextlib.suppress(Exception):
        observer.on_worktree_status(
            Path(worktree_path),
            status=status,
            comment=safe_comment,
            needs_human=needs_human,
        )


def safe_attach_worktree_reference(
    observer: WorktreeObserver | None,
    worktree_path: Path | str | None,
    *,
    url: str | None,
    kind: str = "pull_request",
) -> None:
    if observer is None or not worktree_path or not url:
        return
    with contextlib.suppress(Exception):
        observer.on_worktree_reference(Path(worktree_path), url=url, kind=kind)


def is_pr_ready_to_merge(config: ProjectConfig, target_branch: str, pr: PullRequestInfo) -> bool:
    if not pr.mergeable:
        return False
    if config.is_protected_branch(target_branch):
        return pr.approved and pr.checks_status == CheckStatus.PASSED
    if config.require_checks_on_unprotected:
        return pr.checks_status == CheckStatus.PASSED
    return pr.checks_status != CheckStatus.FAILED


def resolve_merge_strategy(config: ProjectConfig, spec: SpecContract) -> MergeStrategy:
    if spec.merge_strategy is not None:
        return spec.merge_strategy
    if spec.is_promotion:
        return config.default_promotion_merge_strategy
    return config.default_merge_strategy


def resolve_verify_cmd(config: ProjectConfig, spec: SpecContract, *, stage: str) -> str:
    if spec.verify_cmd:
        return spec.verify_cmd
    if stage == "converge":
        return config.converge_verify_cmd or config.default_verify_cmd
    return config.dispatch_verify_cmd or config.default_verify_cmd


def resolve_fast_verify_cmd(config: ProjectConfig, spec: SpecContract) -> str | None:
    """Resolve optional pre-review fast_verify_cmd (`SpecContract` overrides `ProjectConfig`)."""
    if spec.fast_verify_cmd:
        return spec.fast_verify_cmd
    return config.fast_verify_cmd


def safe_get_pull_request(
    host: GitHostAdapter,
    store: RuntimeStore,
    *,
    branch_name: str,
    pr_number: int | None = None,
    spec_id: str | None = None,
    run_id: str | None = None,
) -> PullRequestInfo | None:
    try:
        return host.get_pull_request(branch_name=branch_name, pr_number=pr_number)
    except Exception as exc:
        with contextlib.suppress(Exception):
            store.append_event(
                "host.warning",
                f"Transient host error fetching PR ({branch_name}): {exc}",
                spec_id=spec_id,
                run_id=run_id,
            )
        return None


def safe_post_comment(
    host: GitHostAdapter,
    store: RuntimeStore,
    *,
    pr_number: int,
    body: str,
    spec_id: str | None = None,
    run_id: str | None = None,
) -> None:
    try:
        host.post_comment(pr_number=pr_number, body=body)
    except Exception as exc:
        with contextlib.suppress(Exception):
            store.append_event(
                "host.warning",
                f"Non-fatal error posting comment on PR #{pr_number}: {exc}",
                spec_id=spec_id,
                run_id=run_id,
            )


def fetch_remote_ci_log(
    host: GitHostAdapter, pr: PullRequestInfo, *, fallback_head_sha: str
) -> str:
    getter = (
        getattr(host, "get_failed_checks_log", None)
        if pr.checks_status == CheckStatus.FAILED
        else None
    )
    if not callable(getter):
        return ""
    try:
        res = getter(pr_number=pr.number, head_sha=pr.head_sha or fallback_head_sha)
    except Exception:
        return ""
    return res if isinstance(res, str) else ""
