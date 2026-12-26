"""`CodexRunner` stdin-first CLI adapter (`codex exec --json`) with Reviewer isolation."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
from contextlib import suppress
from pathlib import Path
from typing import Any

from forgecruise.config import RunnerKind
from forgecruise.detect import RunnerCapabilities, build_probe_env, probe_runner_capabilities
from forgecruise.models import (
    CodingRequest,
    CodingResult,
    Lesson,
    ReasoningEffort,
    ReviewCompletionStatus,
    ReviewMode,
    ReviewRequest,
    ReviewResult,
)
from forgecruise.runners._protocol import (
    CODEX_LEDGER_AUDIT_JSON_SCHEMA,
    CODEX_REVIEW_JSON_SCHEMA,
    CODEX_SKEPTIC_VERIFY_JSON_SCHEMA,
    DEFAULT_CODING_TIMEOUT_SEC,
    DEFAULT_REVIEW_TIMEOUT_SEC,
    LEDGER_AUDIT_JSON_SCHEMA,
    REVIEW_JSON_SCHEMA,
    RUNNER_PROXY_ENV_KEYS,
    SKEPTIC_VERIFY_JSON_SCHEMA,
    ModelUnavailableError,
    RunnerAvailabilityError,
    RunnerExecutionError,
    RunnerPolicyRefusalError,
    RunnerTimeoutError,
    RunnerUnavailableError,
    SubprocessFn,
    build_coding_prompt,
    build_review_prompt,
    classify_spawn_os_error,
    extract_provider_refusal_metadata,
    format_runner_error_message,
    format_timeout_partial_output,
    invocation_error,
    is_deterministic_runner_failure,
    is_executable_missing_or_unexecutable,
    is_raw_json_stream,
    parse_ledger_audit_json,
    parse_ledger_audit_result,
    parse_review_json,
    parse_review_verdict,
    parse_skeptic_verdict_result,
    parse_skeptic_verdicts_json,
    parse_validated_provider_error_object,
    review_json_schema_for_mode,
    truncate_utf8_bytes,
    verdicts_from_structured,
    write_toolless_review_patch,
)
from forgecruise.workspace import (
    build_sanitized_env,
    combine_stop_events,
    run_subprocess_bounded,
)

# Backward-compatible re-exports for existing callers/imports
_parse_review_json = parse_review_json
_parse_skeptic_verdicts_json = parse_skeptic_verdicts_json
_parse_ledger_audit_json = parse_ledger_audit_json
_verdicts_from_structured = verdicts_from_structured
_truncate_utf8_bytes = truncate_utf8_bytes
_format_timeout_partial_output = format_timeout_partial_output

CODEX_EXTRA_ENV_KEYS: frozenset[str] = RUNNER_PROXY_ENV_KEYS | frozenset(
    {"OPENAI_API_KEY", "CODEX_HOME"}
)

_NON_ASSISTANT_EVENT_TYPES: frozenset[str] = frozenset(
    {
        "thread.started",
        "turn.started",
        "turn.completed",
        "turn.failed",
        "error",
        "item.started",
        "item.updated",
        "reasoning",
        "command_execution",
        "tool_call",
        "tool_result",
        "function_call",
        "function_call_output",
        "mcp_tool_call",
        "file_change",
        "web_search",
        "todo_list",
    }
)
_ASSISTANT_ITEM_TYPES: frozenset[str] = frozenset(
    {"", "agent_message", "assistant_message", "message"}
)
_NON_ASSISTANT_ROLES: frozenset[str] = frozenset({"user", "system", "developer", "tool"})
_NON_TEXT_BLOCK_TYPES: frozenset[str] = frozenset(
    {"reasoning", "thinking", "tool_use", "tool_call", "tool_result", "refusal"}
)
_TURN_COMPLETED_OK_STATUSES: frozenset[str] = frozenset(
    {"", "completed", "complete", "succeeded", "success", "ok"}
)


def _extract_content_blocks(content: Any) -> str:
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for block in content:
        if not isinstance(block, dict):
            continue
        btype = str(block.get("type") or "").strip().lower()
        if btype in _NON_TEXT_BLOCK_TYPES:
            continue
        text = block.get("text")
        if isinstance(text, str) and text.strip():
            parts.append(text)
    return "\n".join(parts).strip()


def _extract_item_refusal(obj: dict[str, Any]) -> str | None:
    """Return explicit refusal detail from an assistant refusal item or content block."""
    obj_type = str(obj.get("type") or "").strip().lower()
    if obj_type == "refusal":
        for key in ("refusal", "text", "message"):
            val = obj.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
        return "policy refusal"
    raw_refusal = obj.get("refusal")
    if isinstance(raw_refusal, str) and raw_refusal.strip():
        return raw_refusal.strip()
    content = obj.get("content")
    if isinstance(content, list):
        refusal_parts: list[str] = []
        for block in content:
            if not isinstance(block, dict):
                continue
            btype = str(block.get("type") or "").strip().lower()
            if btype == "refusal":
                text = block.get("refusal") or block.get("text") or block.get("message")
                if isinstance(text, str) and text.strip():
                    refusal_parts.append(text.strip())
                else:
                    refusal_parts.append("policy refusal")
        if refusal_parts:
            return "\n".join(refusal_parts)
    return None


def _extract_codex_event_error(event: dict[str, Any]) -> tuple[str | None, str]:
    """Extract `(error_code, message)` from a Codex JSONL failure/error event."""
    err = event.get("error")
    err_code: str | None = None
    err_msg: str | None = None
    if isinstance(err, dict):
        raw_code = err.get("code") or err.get("type") or err.get("reason")
        if isinstance(raw_code, str) and raw_code.strip():
            err_code = raw_code.strip()
        msg = err.get("message")
        if isinstance(msg, str) and msg.strip():
            err_msg = msg.strip()
    elif isinstance(err, str) and err.strip():
        err_msg = err.strip()
    if err_code is None:
        raw_code = event.get("error_code") or event.get("code") or event.get("reason")
        if isinstance(raw_code, str) and raw_code.strip():
            err_code = raw_code.strip()
    if err_msg is None:
        msg = event.get("message")
        if isinstance(msg, str) and msg.strip():
            err_msg = msg.strip()
    if err_msg is None:
        status_val = str(event.get("status") or "").strip()
        err_msg = err_code or status_val or str(event.get("type") or "codex error")
    return err_code, err_msg


def _extract_codex_event_error_detail(event: dict[str, Any]) -> tuple[str | None, str, bool]:
    """Return `(error_code, formatted_detail, is_policy_refusal)` for a Codex error event."""
    refusal = extract_provider_refusal_metadata(event, allow_error_fields=True)
    if refusal is not None:
        ref_code, ref_msg = refusal
        return ref_code, ref_msg, True
    err_code, err_msg = _extract_codex_event_error(event)
    formatted = (
        f"[{err_code}] {err_msg}"
        if (err_code and err_code.lower() not in err_msg.lower())
        else err_msg
    )
    return err_code, formatted, False


def _format_codex_event_error(event: dict[str, Any]) -> str:
    """Extract a readable diagnostic message preserving structured error codes when present."""
    _err_code, formatted, _is_refusal = _extract_codex_event_error_detail(event)
    return formatted


def _check_turn_completed_metadata(event: dict[str, Any]) -> tuple[str | None, str, bool] | None:
    """Check a `turn.completed` event for explicit refusal or failure status/error metadata."""
    refusal = extract_provider_refusal_metadata(event, allow_error_fields=True)
    if refusal is not None:
        ref_code, ref_msg = refusal
        return ref_code, ref_msg, True
    raw_err = event.get("error")
    status_val = str(event.get("status") or "").strip().lower()
    if raw_err is not None and raw_err != "" and raw_err != {}:
        return _extract_codex_event_error_detail(event)
    if status_val not in _TURN_COMPLETED_OK_STATUSES:
        err_code, err_msg = _extract_codex_event_error(event)
        detail = err_msg if err_msg else f"turn.completed status={status_val}"
        formatted = (
            f"[{err_code}] {detail}"
            if (err_code and err_code.lower() not in detail.lower())
            else detail
        )
        return err_code, formatted, False
    return None


def _extract_codex_terminal_failure(raw_stdout: str) -> tuple[str | None, str, bool] | None:
    """Scan `codex exec --json` stdout for terminal failure, refusal, or unresolved error events.

    Recovered `error` events followed by assistant text and clean `turn.completed` remain
    non-terminal.
    """
    pending_error: tuple[str | None, str, bool] | None = None
    pending_refusal: str | None = None
    for raw_line in raw_stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue

        ev_type = str(event.get("type") or "").strip().lower()
        ev_role = str(event.get("role") or "").strip().lower()

        if ev_type == "turn.failed":
            return _extract_codex_event_error_detail(event)
        if ev_type == "error":
            pending_error = _extract_codex_event_error_detail(event)
            continue
        if ev_type == "turn.completed":
            turn_err = _check_turn_completed_metadata(event)
            if turn_err is not None:
                return turn_err
            if pending_error is not None:
                return pending_error
            if pending_refusal is not None:
                return ("refusal", pending_refusal, True)
            continue
        if ev_type in _NON_ASSISTANT_EVENT_TYPES or ev_role in _NON_ASSISTANT_ROLES:
            continue

        item = event.get("item")
        if isinstance(item, dict):
            item_type = str(item.get("type") or "").strip().lower()
            item_role = str(item.get("role") or "").strip().lower()
            if item_type == "error":
                pending_error = _extract_codex_event_error_detail(item)
                continue
            if item_type == "refusal" or (
                item_type in _ASSISTANT_ITEM_TYPES and item_role not in _NON_ASSISTANT_ROLES
            ):
                refusal_msg = _extract_item_refusal(item)
                if refusal_msg is not None:
                    pending_refusal = refusal_msg
                    pending_error = None
                    continue
            if item_type not in _ASSISTANT_ITEM_TYPES or item_role in _NON_ASSISTANT_ROLES:
                continue
            if (isinstance(item.get("text"), str) and item["text"].strip()) or (
                _extract_content_blocks(item.get("content"))
            ):
                pending_error = None
                pending_refusal = None
            continue

        if ev_type not in {"", "message", "agent_message", "assistant_message", "result"}:
            continue
        refusal_msg = _extract_item_refusal(event)
        if refusal_msg is not None:
            pending_refusal = refusal_msg
            pending_error = None
            continue
        if (
            (isinstance(event.get("text"), str) and event["text"].strip())
            or (isinstance(event.get("message"), str) and event["message"].strip())
            or _extract_content_blocks(event.get("content"))
        ):
            pending_error = None
            pending_refusal = None

    if pending_error is not None:
        return pending_error
    if pending_refusal is not None:
        return ("refusal", pending_refusal, True)
    return None


def _raise_codex_event_error(
    prefix: str,
    err_detail: tuple[str | None, str, bool],
) -> None:
    err_code, formatted, is_refusal = err_detail
    msg = format_runner_error_message(prefix, formatted)
    if is_refusal:
        raise RunnerPolicyRefusalError(msg)
    raise invocation_error(msg, code=err_code, raw_detail=formatted)


def _extract_codex_text(raw_stdout: str, *, final_only: bool = False) -> str:
    """Validate ordered `codex exec --json` JSONL stream and extract assistant message text.

    Requires valid ordered terminal `turn.completed` for both coding (`final_only=False`) and
    review/evaluator (`final_only=True`) invocations. Rejects stray non-JSON text, truncated or
    non-object JSONL lines, `turn.failed`, unresolved `error` events, explicit refusal metadata,
    out-of-order lifecycle events, and contradictory tails after `turn.completed`.
    """
    assistant_messages: list[str] = []
    saw_any_event = False
    saw_turn_started = False
    saw_turn_activity = False
    turn_completed = False
    pending_error: tuple[str | None, str, bool] | None = None
    pending_refusal: str | None = None

    for line_no, raw_line in enumerate(raw_stdout.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        parse_failed = False
        event: Any = None
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            parse_failed = True
        if parse_failed:
            raise RunnerExecutionError(
                f"codex exec emitted truncated or malformed JSONL line (line {line_no})"
            )
        if not isinstance(event, dict):
            raise RunnerExecutionError(f"codex exec emitted non-object JSONL line (line {line_no})")

        ev_type = str(event.get("type") or "").strip().lower()
        ev_role = str(event.get("role") or "").strip().lower()

        if turn_completed:
            if ev_type == "turn.failed":
                _raise_codex_event_error(
                    "codex exec emitted turn.failed event: ",
                    _extract_codex_event_error_detail(event),
                )
            if ev_type == "error":
                _raise_codex_event_error(
                    "codex exec terminated on error event: ",
                    _extract_codex_event_error_detail(event),
                )
            if ev_type == "turn.started":
                turn_completed = False
                saw_turn_started = True
                saw_turn_activity = False
                pending_error = None
                pending_refusal = None
                continue
            raise RunnerExecutionError(
                f"codex exec emitted unexpected trailing event {ev_type or 'unknown'!r} "
                f"after turn.completed (line {line_no})"
            )

        saw_any_event = True

        if ev_type == "thread.started":
            if saw_turn_started or saw_turn_activity:
                raise RunnerExecutionError(
                    f"codex exec emitted out-of-order thread.started event (line {line_no})"
                )
            continue

        if ev_type == "turn.started":
            if saw_turn_started or saw_turn_activity:
                raise RunnerExecutionError(
                    f"codex exec emitted out-of-order turn.started event (line {line_no})"
                )
            saw_turn_started = True
            continue

        if ev_type == "turn.failed":
            _raise_codex_event_error(
                "codex exec emitted turn.failed event: ",
                _extract_codex_event_error_detail(event),
            )

        if ev_type == "error":
            pending_error = _extract_codex_event_error_detail(event)
            continue

        if ev_type == "turn.completed":
            turn_err = _check_turn_completed_metadata(event)
            if turn_err is not None:
                _raise_codex_event_error("codex exec turn.completed reported failure: ", turn_err)
            if pending_error is not None:
                _raise_codex_event_error("codex exec terminated on error event: ", pending_error)
            if pending_refusal is not None:
                raise RunnerPolicyRefusalError(
                    format_runner_error_message("codex exec refused request: ", pending_refusal)
                )
            turn_completed = True
            continue

        if ev_type in _NON_ASSISTANT_EVENT_TYPES or ev_role in _NON_ASSISTANT_ROLES:
            if ev_type in {"item.started", "item.updated"}:
                saw_turn_activity = True
            continue

        item = event.get("item")
        if isinstance(item, dict):
            saw_turn_activity = True
            item_type = str(item.get("type") or "").strip().lower()
            item_role = str(item.get("role") or "").strip().lower()
            if item_type == "error":
                pending_error = _extract_codex_event_error_detail(item)
                continue
            if item_type == "refusal" or (
                item_type in _ASSISTANT_ITEM_TYPES and item_role not in _NON_ASSISTANT_ROLES
            ):
                refusal_msg = _extract_item_refusal(item)
                if refusal_msg is not None:
                    pending_refusal = refusal_msg
                    pending_error = None
                    continue
            if item_type not in _ASSISTANT_ITEM_TYPES or item_role in _NON_ASSISTANT_ROLES:
                continue
            item_text = item.get("text")
            if isinstance(item_text, str) and item_text.strip():
                assistant_messages.append(item_text)
                pending_error = None
                pending_refusal = None
                continue
            block_text = _extract_content_blocks(item.get("content"))
            if block_text:
                assistant_messages.append(block_text)
                pending_error = None
                pending_refusal = None
            continue

        if ev_type not in {"", "message", "agent_message", "assistant_message", "result"}:
            continue

        saw_turn_activity = True
        refusal_msg = _extract_item_refusal(event)
        if refusal_msg is not None:
            pending_refusal = refusal_msg
            pending_error = None
            continue

        if isinstance(event.get("text"), str) and event["text"].strip():
            assistant_messages.append(event["text"])
            pending_error = None
            pending_refusal = None
        elif isinstance(event.get("message"), str) and event["message"].strip():
            assistant_messages.append(event["message"])
            pending_error = None
            pending_refusal = None
        else:
            block_text = _extract_content_blocks(event.get("content"))
            if block_text:
                assistant_messages.append(block_text)
                pending_error = None
                pending_refusal = None

    if pending_error is not None:
        _raise_codex_event_error("codex exec terminated on error event: ", pending_error)

    if pending_refusal is not None:
        raise RunnerPolicyRefusalError(
            format_runner_error_message("codex exec refused request: ", pending_refusal)
        )

    if not saw_any_event or not turn_completed:
        raise RunnerExecutionError("codex exec exited without a terminal turn.completed event")

    if assistant_messages:
        if final_only:
            return assistant_messages[-1].strip()
        return "\n".join(assistant_messages).strip()

    return ""


class CodexRunner:
    """Stdin-first subprocess adapter around `codex exec --json` enforcing Reviewer isolation."""

    runner_kind: RunnerKind = RunnerKind.CODEX
    requires_explicit_consent: bool = False

    def __init__(
        self,
        *,
        codex_bin: str = "codex",
        model: str | None = None,
        effort: ReasoningEffort | None = None,
        timeout_sec: int | None = None,
        coding_timeout_sec: int | None = None,
        review_timeout_sec: int | None = None,
        runner_fn: SubprocessFn | None = None,
        stop_event: threading.Event | None = None,
        supports_output_schema: bool | None = None,
        allow_shell_inspection: bool = True,
        capabilities: RunnerCapabilities | None = None,
    ) -> None:
        self.codex_bin = shutil.which(codex_bin) or codex_bin
        self.model = model.strip() if isinstance(model, str) and model.strip() else None
        self.effort = effort
        self.coding_timeout_sec = (
            coding_timeout_sec
            if coding_timeout_sec is not None
            else (timeout_sec if timeout_sec is not None else DEFAULT_CODING_TIMEOUT_SEC)
        )
        self.review_timeout_sec = (
            review_timeout_sec
            if review_timeout_sec is not None
            else (timeout_sec if timeout_sec is not None else DEFAULT_REVIEW_TIMEOUT_SEC)
        )
        self.timeout_sec = timeout_sec if timeout_sec is not None else self.coding_timeout_sec
        self._runner_fn: SubprocessFn | None = runner_fn
        self._stop_event = stop_event
        self._supports_output_schema_cached: bool | None = supports_output_schema
        self.allow_shell_inspection = allow_shell_inspection
        if capabilities is not None:
            if capabilities.runner.strip().lower() != RunnerKind.CODEX.value:
                raise ValueError(f"Expected codex RunnerCapabilities, got {capabilities.runner!r}")
            self._capabilities: RunnerCapabilities | None = capabilities.model_copy(deep=True)
        else:
            self._capabilities = None

    def probe_capabilities(self, *, bypass_cache: bool = False) -> RunnerCapabilities:
        """Return probed `RunnerCapabilities` for this Codex CLI binary."""
        if self._capabilities is not None and not bypass_cache:
            return self._capabilities.model_copy(deep=True)
        if self._runner_fn is not None:
            return RunnerCapabilities(
                runner=RunnerKind.CODEX.value,
                binary=self.codex_bin,
                available=True,
                coding_flags=["--approve-for-me", "--ephemeral"],
                review_flags=["--sandbox", "read-only", "--ephemeral", "--ignore-rules"],
                supports_readonly_review=True,
                requires_explicit_consent=False,
                error=None,
            )
        return probe_runner_capabilities(
            RunnerKind.CODEX,
            binary=self.codex_bin,
            bypass_cache=bypass_cache,
        )

    def _coding_flags(self) -> list[str]:
        caps = self.probe_capabilities()
        if not caps.available or not caps.coding_flags:
            detail = caps.error or (
                f"Codex binary {self.codex_bin!r} does not advertise supported non-interactive "
                "coding flags (`--approve-for-me` or `--full-auto`)."
            )
            raise RunnerExecutionError(
                f"Codex coding mode unavailable for {self.codex_bin!r}: {detail}"
            )
        return list(caps.coding_flags)

    def _review_flags(self) -> list[str]:
        caps = self.probe_capabilities()
        if not caps.supports_readonly_review or not caps.review_flags:
            detail = caps.error or (
                f"Codex binary {self.codex_bin!r} does not advertise `--sandbox read-only` "
                "for read-only review."
            )
            reason_code = "binary_missing" if caps.binary is None else "runner_unavailable"
            raise RunnerUnavailableError(
                f"Codex read-only review unavailable for {self.codex_bin!r}: {detail}",
                reason_code=reason_code,
            )
        return list(caps.review_flags)

    def _supports_output_schema(self) -> bool:
        """Capability-gate `--output-schema` support without polluting injected test runners."""
        if self._supports_output_schema_cached is not None:
            return self._supports_output_schema_cached
        if self._runner_fn is not None:
            self._supports_output_schema_cached = False
            return False
        env = build_probe_env()
        try:
            probe = run_subprocess_bounded(
                [self.codex_bin, "exec", "--help"],
                env=env,
                timeout_sec=5.0,
                supervise=False,
            )
            supported = (
                not probe.timed_out
                and probe.returncode == 0
                and "--output-schema" in (probe.stdout + "\n" + probe.stderr)
            )
        except OSError:
            supported = False
        self._supports_output_schema_cached = supported
        return supported

    def _model_effort_flags(
        self, *, model: str | None, effort: ReasoningEffort | None
    ) -> list[str]:
        effective_model = model.strip() if isinstance(model, str) and model.strip() else self.model
        effective_effort = effort if effort is not None else self.effort
        flags: list[str] = []
        if effective_model:
            flags.extend(["-m", effective_model])
        if effective_effort is not None:
            flags.extend(["-c", f"model_reasoning_effort={effective_effort.value}"])
        return flags

    def _raise_nonzero_error(
        self,
        *,
        returncode: int,
        stdout: str,
        stderr: str,
        executable: str,
        cwd: Any,
        from_bounded: bool,
    ) -> None:
        stderr_clean = stderr.strip()
        stdout_clean = stdout.strip()
        if (
            from_bounded
            and ("FileNotFoundError" in stderr_clean or "PermissionError" in stderr_clean)
            and is_executable_missing_or_unexecutable(executable)
            and (cwd is None or Path(cwd).is_dir())
        ):
            err_detail = stderr_clean or f"exit {returncode}"
            raise RunnerUnavailableError(
                format_runner_error_message(
                    f"codex binary unavailable ({executable!r}): ",
                    err_detail,
                ),
                reason_code="binary_missing",
            )

        terminal_err = _extract_codex_terminal_failure(stdout)
        if terminal_err is not None:
            err_code, formatted, is_refusal = terminal_err
            if is_refusal:
                raise RunnerPolicyRefusalError(
                    format_runner_error_message("codex exec failed: ", formatted)
                )
            primary_err = invocation_error(
                format_runner_error_message("codex exec failed: ", formatted),
                code=err_code,
                raw_detail=formatted,
            )
            if (
                type(primary_err) is RunnerExecutionError
                and stderr_clean
                and not is_raw_json_stream(stderr_clean)
                and not is_deterministic_runner_failure(formatted, code=err_code)
            ):
                stderr_err = invocation_error(
                    format_runner_error_message("codex exec failed: ", stderr_clean),
                    raw_detail=stderr_clean,
                )
                if isinstance(stderr_err, RunnerAvailabilityError):
                    combined_detail = format_runner_error_message(
                        "codex exec failed: ",
                        f"{formatted} ({stderr_clean})",
                    )
                    if isinstance(stderr_err, ModelUnavailableError):
                        raise ModelUnavailableError(
                            combined_detail,
                            reason_code=stderr_err.reason_code,
                        )
                    raise RunnerUnavailableError(
                        combined_detail,
                        reason_code=stderr_err.reason_code,
                    )
            raise primary_err

        # Narrowly validated provider error object on stderr or stdout (e.g. JSON API error).
        for candidate in (stderr_clean, stdout_clean):
            validated = parse_validated_provider_error_object(candidate)
            if validated is not None:
                _raise_codex_event_error("codex exec failed: ", validated)

        if stderr_clean and not is_raw_json_stream(stderr_clean):
            raise invocation_error(
                format_runner_error_message("codex exec failed: ", stderr_clean),
                raw_detail=stderr_clean,
            )
        if stdout_clean and not is_raw_json_stream(stdout_clean):
            raise invocation_error(
                format_runner_error_message("codex exec failed: ", stdout_clean),
                raw_detail=stdout_clean,
            )
        if is_raw_json_stream(stdout_clean) or is_raw_json_stream(stderr_clean):
            raise RunnerExecutionError(
                f"codex exec failed: exit {returncode} (no error detail in stream)"
            )
        raise RunnerExecutionError(f"codex exec failed: exit {returncode}")

    def _invoke(
        self,
        argv: list[str],
        *,
        prompt: str,
        cwd: Any,
        timeout_sec: int,
        stop_event: threading.Event | None = None,
    ) -> tuple[str, int]:
        env = build_sanitized_env(extra_allow=set(CODEX_EXTRA_ENV_KEYS))
        effective_stop = combine_stop_events(self._stop_event, stop_event)
        executable = argv[0] if argv else self.codex_bin
        if self._runner_fn is not None:
            if effective_stop is not None and effective_stop.is_set():
                raise RunnerExecutionError("codex exec cancelled by stop_event")
            start = time.monotonic()
            proc: subprocess.CompletedProcess[str] | None = None
            timeout_err: RunnerTimeoutError | None = None
            spawn_err: RunnerExecutionError | None = None
            try:
                proc = self._runner_fn(
                    argv,
                    cwd=cwd,
                    env=env,
                    input=prompt,
                    capture_output=True,
                    text=True,
                    timeout=timeout_sec,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                elapsed_ms = int((time.monotonic() - start) * 1000)
                partial = format_timeout_partial_output(exc.stdout, exc.stderr)
                timeout_err = RunnerTimeoutError(
                    f"codex exec timed out after {timeout_sec}s",
                    timeout_sec=timeout_sec,
                    elapsed_ms=elapsed_ms,
                    partial_output=partial,
                )
            except (FileNotFoundError, PermissionError) as exc:
                spawn_err = classify_spawn_os_error(
                    exc, executable=executable, cwd=cwd, label="codex exec"
                )
            if timeout_err is not None:
                raise timeout_err
            if spawn_err is not None:
                raise spawn_err
            assert proc is not None
            elapsed_ms = int((time.monotonic() - start) * 1000)
            if proc.returncode != 0:
                self._raise_nonzero_error(
                    returncode=proc.returncode,
                    stdout=proc.stdout,
                    stderr=proc.stderr,
                    executable=executable,
                    cwd=cwd,
                    from_bounded=False,
                )
            return proc.stdout, elapsed_ms

        bounded = None
        spawn_err_bounded: RunnerExecutionError | None = None
        try:
            bounded = run_subprocess_bounded(
                argv,
                cwd=cwd,
                env=env,
                timeout_sec=timeout_sec,
                stop_event=effective_stop,
                stdin_text=prompt,
            )
        except (FileNotFoundError, PermissionError) as exc:
            spawn_err_bounded = classify_spawn_os_error(
                exc, executable=executable, cwd=cwd, label="codex exec"
            )
        if spawn_err_bounded is not None:
            raise spawn_err_bounded
        assert bounded is not None
        if bounded.timed_out:
            partial = format_timeout_partial_output(bounded.stdout, bounded.stderr)
            raise RunnerTimeoutError(
                f"codex exec timed out after {timeout_sec}s",
                timeout_sec=timeout_sec,
                elapsed_ms=bounded.duration_ms,
                partial_output=partial,
            )
        if bounded.cancelled:
            raise RunnerExecutionError("codex exec cancelled by stop_event")
        if bounded.returncode != 0:
            self._raise_nonzero_error(
                returncode=bounded.returncode,
                stdout=bounded.stdout,
                stderr=bounded.stderr,
                executable=executable,
                cwd=cwd,
                from_bounded=True,
            )
        return bounded.stdout, bounded.duration_ms

    def run_coding(
        self,
        request: CodingRequest,
        lessons: list[Lesson],
        *,
        stop_event: threading.Event | None = None,
    ) -> CodingResult:
        """Invoke `codex exec --json <probed-coding-flags> -- -` piping prompt over stdin."""
        effective_timeout = request.timeout_sec or self.coding_timeout_sec
        coding_flags = self._coding_flags()
        prompt = build_coding_prompt(request, lessons)
        argv = [
            self.codex_bin,
            "exec",
            "--json",
            *coding_flags,
            *self._model_effort_flags(model=request.model, effort=request.effort),
            "--",
            "-",
        ]
        stdout, elapsed_ms = self._invoke(
            argv,
            prompt=prompt,
            cwd=request.worktree_path,
            timeout_sec=effective_timeout,
            stop_event=stop_event,
        )
        text = _extract_codex_text(stdout, final_only=False)
        summary_line = text.splitlines()[0][:160] if text else "Codex coding completed"
        return CodingResult(
            summary=summary_line,
            output_log=text,
            duration_ms=elapsed_ms,
        )

    def run_review(
        self,
        request: ReviewRequest,
        *,
        stop_event: threading.Event | None = None,
    ) -> ReviewResult:
        """Invoke `codex exec --json <probed-review-flags> -- -` with zero lessons over stdin."""
        effective_timeout = request.timeout_sec or self.review_timeout_sec
        review_flags = self._review_flags()
        schema_file: Path | None = None
        patch_file: Path | None = None
        schema_flags: list[str] = []
        try:
            if not self.allow_shell_inspection:
                patch_file, patch_incomplete = write_toolless_review_patch(request)
                if patch_incomplete is not None:
                    return ReviewResult(
                        summary=patch_incomplete,
                        findings=[],
                        completion_status=ReviewCompletionStatus.INCOMPLETE,
                        incomplete_reason=patch_incomplete,
                        duration_ms=0,
                    )

            prompt = build_review_prompt(
                request,
                allow_shell_inspection=self.allow_shell_inspection,
                patch_file_path=patch_file,
            )
            if self._supports_output_schema():
                fd, tmp_name = tempfile.mkstemp(prefix="fc-codex-schema-", suffix=".json")
                schema_file = Path(tmp_name)
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    handle.write(
                        review_json_schema_for_mode(request.review_mode, openai_strict=True)
                    )
                schema_flags = ["--output-schema", str(schema_file)]

            argv = [
                self.codex_bin,
                "exec",
                "--json",
                *review_flags,
                *schema_flags,
                *self._model_effort_flags(model=request.model, effort=request.effort),
                "--",
                "-",
            ]
            stdout, elapsed_ms = self._invoke(
                argv,
                prompt=prompt,
                cwd=request.worktree_path,
                timeout_sec=effective_timeout,
                stop_event=stop_event,
            )
        finally:
            if schema_file is not None:
                with suppress(OSError):
                    schema_file.unlink()
            if patch_file is not None:
                with suppress(OSError):
                    patch_file.unlink()

        text = _extract_codex_text(stdout, final_only=True)
        if request.review_mode == ReviewMode.SKEPTIC_VERIFY:
            summary, verdicts, incomplete_reason = parse_skeptic_verdict_result(text)
            completion_status = (
                ReviewCompletionStatus.INCOMPLETE
                if incomplete_reason is not None
                else ReviewCompletionStatus.COMPLETE
            )
            return ReviewResult(
                summary=summary,
                findings=[],
                verdicts=verdicts,
                completion_status=completion_status,
                incomplete_reason=incomplete_reason,
                output_log=text,
                duration_ms=elapsed_ms,
                wall_duration_ms=elapsed_ms,
            )
        if request.review_mode == ReviewMode.LEDGER_AUDIT:
            summary, resolutions, incomplete_reason = parse_ledger_audit_result(text)
            completion_status = (
                ReviewCompletionStatus.INCOMPLETE
                if incomplete_reason is not None
                else ReviewCompletionStatus.COMPLETE
            )
            return ReviewResult(
                summary=summary,
                findings=[],
                ledger_resolutions=resolutions,
                completion_status=completion_status,
                incomplete_reason=incomplete_reason,
                output_log=text,
                duration_ms=elapsed_ms,
                wall_duration_ms=elapsed_ms,
            )
        summary, findings, incomplete_reason = parse_review_verdict(
            text, run_id=request.run_id, round_num=request.round_num
        )
        completion_status = (
            ReviewCompletionStatus.INCOMPLETE
            if incomplete_reason is not None
            else ReviewCompletionStatus.COMPLETE
        )
        return ReviewResult(
            summary=summary,
            findings=findings,
            completion_status=completion_status,
            incomplete_reason=incomplete_reason,
            output_log=text,
            duration_ms=elapsed_ms,
            wall_duration_ms=elapsed_ms,
        )


__all__ = [
    "CODEX_EXTRA_ENV_KEYS",
    "CODEX_LEDGER_AUDIT_JSON_SCHEMA",
    "CODEX_REVIEW_JSON_SCHEMA",
    "CODEX_SKEPTIC_VERIFY_JSON_SCHEMA",
    "DEFAULT_CODING_TIMEOUT_SEC",
    "DEFAULT_REVIEW_TIMEOUT_SEC",
    "LEDGER_AUDIT_JSON_SCHEMA",
    "REVIEW_JSON_SCHEMA",
    "SKEPTIC_VERIFY_JSON_SCHEMA",
    "CodexRunner",
    "RunnerExecutionError",
    "RunnerPolicyRefusalError",
    "RunnerTimeoutError",
    "build_coding_prompt",
    "build_review_prompt",
]
