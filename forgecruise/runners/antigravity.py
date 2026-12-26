"""`AntigravityRunner` stdin-first CLI adapter (`agy` stream-json protocol)."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import threading
import time
from contextlib import suppress
from pathlib import Path
from typing import Any

from forgecruise.config import RunnerKind
from forgecruise.detect import RunnerCapabilities, probe_runner_capabilities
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
    DEFAULT_CODING_TIMEOUT_SEC,
    DEFAULT_REVIEW_TIMEOUT_SEC,
    LEDGER_AUDIT_JSON_SCHEMA,
    REVIEW_JSON_SCHEMA,
    RUNNER_PROXY_ENV_KEYS,
    SKEPTIC_VERIFY_JSON_SCHEMA,
    RunnerExecutionError,
    RunnerPolicyRefusalError,
    RunnerTimeoutError,
    RunnerUnavailableError,
    SubprocessFn,
    bound_runner_diagnostic,
    build_coding_prompt,
    build_review_prompt,
    classify_spawn_os_error,
    extract_provider_refusal_metadata,
    extract_review_incomplete_reason,
    findings_from_structured,
    format_runner_error_message,
    format_timeout_partial_output,
    invocation_error,
    is_executable_missing_or_unexecutable,
    is_raw_json_stream,
    ledger_resolutions_from_structured,
    parse_ledger_audit_result,
    parse_review_verdict,
    parse_skeptic_verdict_result,
    parse_validated_provider_error_object,
    review_json_schema_for_mode,
    verdicts_from_structured,
    write_toolless_review_patch,
)
from forgecruise.workspace import (
    build_sanitized_env,
    combine_stop_events,
    run_subprocess_bounded,
)

AGY_EXTRA_ENV_KEYS: frozenset[str] = RUNNER_PROXY_ENV_KEYS | frozenset(
    {"AGY_CLI_DISABLE_AUTO_UPDATE"}
)

# Narrowly match only `agy`'s own `--print-timeout` diagnostic so fast-fail upstream/network
# errors (e.g. "connection timed out", "DEADLINE_EXCEEDED") are not misclassified as turn timeouts.
_AGY_PRINT_TIMEOUT_RE = re.compile(r"\bprint\s+timeout\b", re.IGNORECASE)
_AGY_PRINT_TIMEOUT_MESSAGE = "agy timed out: agy print_timeout"
_AGY_PRINT_TIMEOUT_EMPTY_PARTIAL = "agy print_timeout without response"


def _encode_stream_json_prompt(prompt: str) -> str:
    """Encode a single prompt turn as an `agy --input-format stream-json` NDJSON message."""
    return (
        json.dumps(
            {"event": "user", "message": {"content": prompt}},
            ensure_ascii=False,
        )
        + "\n"
    )


def _extract_agy_envelope(raw_stdout: str) -> dict[str, Any] | None:
    """Parse terminal result envelope from `agy --output-format stream-json` (or flat `json`).

    For NDJSON `stream-json` output, strictly requires the final non-empty line to be a valid
    `{"event": "result", "result": {...}}` terminal event (rejecting wrong terminal events or
    truncated tails).
    """
    stripped = raw_stdout.strip()
    if not stripped:
        return None

    # Flat single JSON document (either `{"event": "result", "result": {...}}` or flat envelope).
    try:
        parsed_whole: Any = json.loads(stripped)
    except json.JSONDecodeError:
        parsed_whole = None
    else:
        if isinstance(parsed_whole, dict):
            if "event" in parsed_whole:
                result_obj = parsed_whole.get("result")
                if parsed_whole.get("event") == "result" and isinstance(result_obj, dict):
                    return result_obj
                return None
            return parsed_whole
        return None

    # Multi-line NDJSON stream: the terminal non-empty event MUST be `event == "result"`.
    non_empty_lines = [line.strip() for line in stripped.splitlines() if line.strip()]
    if not non_empty_lines:
        return None
    terminal_line = non_empty_lines[-1]
    if not terminal_line.startswith("{"):
        return None
    try:
        parsed_terminal: Any = json.loads(terminal_line)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed_terminal, dict):
        return None
    result_obj = parsed_terminal.get("result")
    if parsed_terminal.get("event") == "result" and isinstance(result_obj, dict):
        return result_obj
    return None


def _extract_agy_terminal_error_event(raw_stdout: str) -> dict[str, Any] | None:
    """Return the final non-empty NDJSON line when it is an explicit `{"event": "error"}` dict."""
    stripped = raw_stdout.strip()
    if not stripped:
        return None
    non_empty_lines = [line.strip() for line in stripped.splitlines() if line.strip()]
    if not non_empty_lines:
        return None
    terminal_line = non_empty_lines[-1]
    if not terminal_line.startswith("{"):
        return None
    try:
        parsed: Any = json.loads(terminal_line)
    except json.JSONDecodeError:
        return None
    if isinstance(parsed, dict) and str(parsed.get("event") or "").strip().lower() == "error":
        return parsed
    return None


def _is_agy_print_timeout(detail: str, envelope: dict[str, Any] | None = None) -> bool:
    if envelope and str(envelope.get("finished_reason") or "").strip().lower() == "print_timeout":
        return True
    return bool(_AGY_PRINT_TIMEOUT_RE.search(detail))


class AntigravityRunner:
    """Stdin-first subprocess adapter around `agy` CLI enforcing Reviewer epistemic isolation."""

    runner_kind: RunnerKind = RunnerKind.ANTIGRAVITY
    requires_explicit_consent: bool = True

    def __init__(
        self,
        *,
        agy_bin: str = "agy",
        model: str | None = None,
        effort: ReasoningEffort | None = None,
        timeout_sec: int | None = None,
        coding_timeout_sec: int | None = None,
        review_timeout_sec: int | None = None,
        runner_fn: SubprocessFn | None = None,
        stop_event: threading.Event | None = None,
        allow_shell_inspection: bool = True,
        capabilities: RunnerCapabilities | None = None,
    ) -> None:
        self.agy_bin = shutil.which(agy_bin) or agy_bin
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
        self.allow_shell_inspection = allow_shell_inspection
        if capabilities is not None:
            normalized = capabilities.runner.strip().lower()
            if normalized not in {RunnerKind.ANTIGRAVITY.value, "agy"}:
                raise ValueError(
                    f"Expected antigravity RunnerCapabilities, got {capabilities.runner!r}"
                )
            self._capabilities: RunnerCapabilities | None = capabilities.model_copy(
                update={
                    "runner": RunnerKind.ANTIGRAVITY.value,
                    "requires_explicit_consent": True,
                },
                deep=True,
            )
        else:
            self._capabilities = None

    def probe_capabilities(self, *, bypass_cache: bool = False) -> RunnerCapabilities:
        """Return probed `RunnerCapabilities` for Antigravity (always explicit-consent)."""
        if self._capabilities is not None and not bypass_cache:
            return self._capabilities.model_copy(
                update={"requires_explicit_consent": True}, deep=True
            )
        if self._runner_fn is not None:
            return RunnerCapabilities(
                runner=RunnerKind.ANTIGRAVITY.value,
                binary=self.agy_bin,
                available=True,
                coding_flags=["--dangerously-skip-permissions"],
                review_flags=["--sandbox"],
                supports_readonly_review=True,
                requires_explicit_consent=True,
                error=None,
            )
        caps = probe_runner_capabilities(
            RunnerKind.ANTIGRAVITY,
            binary=self.agy_bin,
            bypass_cache=bypass_cache,
        )
        return caps.model_copy(update={"requires_explicit_consent": True}, deep=True)

    def _review_flags(self) -> list[str]:
        caps = self.probe_capabilities()
        if not caps.supports_readonly_review or not caps.review_flags:
            detail = caps.error or (
                f"Antigravity binary {self.agy_bin!r} does not advertise `--sandbox` "
                "for read-only review."
            )
            reason_code = "binary_missing" if caps.binary is None else "runner_unavailable"
            raise RunnerUnavailableError(
                f"Antigravity review mode unavailable for {self.agy_bin!r}: {detail}",
                reason_code=reason_code,
            )
        return list(caps.review_flags)

    def _base_flags(
        self,
        *,
        timeout_sec: int | None = None,
        model: str | None = None,
        effort: ReasoningEffort | None = None,
    ) -> list[str]:
        effective_timeout = timeout_sec if timeout_sec is not None else self.timeout_sec
        effective_model = model.strip() if isinstance(model, str) and model.strip() else self.model
        effective_effort = effort if effort is not None else self.effort
        flags = [
            self.agy_bin,
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--disable-slash-commands",
            "--print-timeout",
            f"{effective_timeout}s",
        ]
        if effective_model:
            flags.extend(["--model", effective_model])
        if effective_effort is not None:
            flags.extend(["--effort", effective_effort.value])
        return flags

    def _invoke(
        self,
        argv: list[str],
        *,
        prompt: str,
        cwd: Any,
        timeout_sec: int,
        stop_event: threading.Event | None = None,
    ) -> tuple[dict[str, Any], str, int]:
        env = build_sanitized_env(extra_allow=set(AGY_EXTRA_ENV_KEYS))
        subprocess_timeout = timeout_sec + 30
        stdin_payload = _encode_stream_json_prompt(prompt)
        effective_stop = combine_stop_events(self._stop_event, stop_event)
        executable = argv[0] if argv else self.agy_bin
        from_bounded = False

        if self._runner_fn is not None:
            if effective_stop is not None and effective_stop.is_set():
                raise RunnerExecutionError("agy cancelled by stop_event")
            start = time.monotonic()
            proc: subprocess.CompletedProcess[str] | None = None
            timeout_err: RunnerTimeoutError | None = None
            spawn_err: RunnerExecutionError | None = None
            try:
                proc = self._runner_fn(
                    argv,
                    cwd=cwd,
                    env=env,
                    input=stdin_payload,
                    capture_output=True,
                    text=True,
                    timeout=subprocess_timeout,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                elapsed_ms = int((time.monotonic() - start) * 1000)
                partial = format_timeout_partial_output(exc.stdout, exc.stderr)
                timeout_err = RunnerTimeoutError(
                    f"agy timed out after {timeout_sec}s",
                    timeout_sec=timeout_sec,
                    elapsed_ms=elapsed_ms,
                    partial_output=partial,
                )
            except (FileNotFoundError, PermissionError) as exc:
                spawn_err = classify_spawn_os_error(
                    exc, executable=executable, cwd=cwd, label="agy"
                )
            if timeout_err is not None:
                raise timeout_err
            if spawn_err is not None:
                raise spawn_err
            assert proc is not None
            elapsed_ms = int((time.monotonic() - start) * 1000)
            returncode = proc.returncode
            stdout = proc.stdout
            stderr = proc.stderr
        else:
            from_bounded = True
            bounded = None
            spawn_err_bounded: RunnerExecutionError | None = None
            try:
                bounded = run_subprocess_bounded(
                    argv,
                    cwd=cwd,
                    env=env,
                    timeout_sec=subprocess_timeout,
                    stop_event=effective_stop,
                    stdin_text=stdin_payload,
                )
            except (FileNotFoundError, PermissionError) as exc:
                spawn_err_bounded = classify_spawn_os_error(
                    exc, executable=executable, cwd=cwd, label="agy"
                )
            if spawn_err_bounded is not None:
                raise spawn_err_bounded
            assert bounded is not None
            if bounded.timed_out:
                partial = format_timeout_partial_output(bounded.stdout, bounded.stderr)
                raise RunnerTimeoutError(
                    f"agy timed out after {timeout_sec}s",
                    timeout_sec=timeout_sec,
                    elapsed_ms=bounded.duration_ms,
                    partial_output=partial,
                )
            if bounded.cancelled:
                raise RunnerExecutionError("agy cancelled by stop_event")
            elapsed_ms = bounded.duration_ms
            returncode = bounded.returncode
            stdout = bounded.stdout
            stderr = bounded.stderr

        envelope = _extract_agy_envelope(stdout)
        terminal_err_event = (
            None if envelope is not None else _extract_agy_terminal_error_event(stdout)
        )
        envelope_response = (
            str(envelope.get("response") or "").strip() if envelope is not None else ""
        )

        def _safe_timeout_partial() -> str:
            if envelope_response:
                return bound_runner_diagnostic(envelope_response)
            extracted = format_timeout_partial_output(stdout, stderr)
            if extracted:
                return extracted
            return _AGY_PRINT_TIMEOUT_EMPTY_PARTIAL

        def _extract_envelope_error(env_obj: dict[str, Any] | None) -> tuple[str | None, str]:
            if env_obj is None:
                return None, ""
            raw_err = env_obj.get("error")
            code: str | None = None
            msg = ""
            if isinstance(raw_err, dict):
                raw_code = raw_err.get("code") or raw_err.get("type") or raw_err.get("reason")
                if isinstance(raw_code, str) and raw_code.strip():
                    code = raw_code.strip()
                raw_msg = raw_err.get("message")
                if isinstance(raw_msg, str) and raw_msg.strip():
                    msg = raw_msg.strip()
            elif isinstance(raw_err, str) and raw_err.strip():
                msg = raw_err.strip()
            if code is None:
                raw_code = env_obj.get("error_code") or env_obj.get("code")
                if isinstance(raw_code, str) and raw_code.strip():
                    code = raw_code.strip()
            if not msg:
                raw_msg = env_obj.get("message")
                if isinstance(raw_msg, str) and raw_msg.strip():
                    msg = raw_msg.strip()
            return code, msg

        stderr_clean = stderr.strip()
        stdout_clean = stdout.strip()
        safe_stderr = (
            stderr_clean if (stderr_clean and not is_raw_json_stream(stderr_clean)) else ""
        )
        safe_stdout = (
            stdout_clean if (stdout_clean and not is_raw_json_stream(stdout_clean)) else ""
        )

        if returncode != 0:
            if (
                from_bounded
                and ("FileNotFoundError" in stderr_clean or "PermissionError" in stderr_clean)
                and is_executable_missing_or_unexecutable(executable)
                and (cwd is None or Path(cwd).is_dir())
            ):
                err_detail = safe_stderr or f"exit {returncode}"
                raise RunnerUnavailableError(
                    format_runner_error_message(
                        f"agy binary unavailable ({executable!r}): ",
                        err_detail,
                    ),
                    reason_code="binary_missing",
                )
            err_code, err_msg = _extract_envelope_error(envelope or terminal_err_event)
            detail = err_msg or safe_stderr or safe_stdout
            if _is_agy_print_timeout(detail, envelope):
                timeout_msg = format_runner_error_message(
                    "agy timed out: ",
                    detail or "agy print_timeout",
                )
                raise RunnerTimeoutError(
                    timeout_msg,
                    timeout_sec=timeout_sec,
                    elapsed_ms=elapsed_ms,
                    partial_output=_safe_timeout_partial(),
                )
            refusal_source = envelope if envelope is not None else terminal_err_event
            if refusal_source is not None:
                refusal = extract_provider_refusal_metadata(refusal_source, allow_error_fields=True)
                if refusal is not None:
                    _ref_code, ref_msg = refusal
                    raise RunnerPolicyRefusalError(
                        format_runner_error_message("agy failed: ", ref_msg)
                    )
            else:
                for candidate in (stderr_clean, stdout_clean):
                    validated = parse_validated_provider_error_object(candidate)
                    if validated is not None:
                        v_code, v_detail, v_refusal = validated
                        msg = format_runner_error_message("agy failed: ", v_detail)
                        if v_refusal:
                            raise RunnerPolicyRefusalError(msg)
                        raise invocation_error(msg, code=v_code, raw_detail=v_detail)

            if not detail:
                if is_raw_json_stream(stdout_clean) or is_raw_json_stream(stderr_clean):
                    detail = f"exit {returncode} (no error detail in stream)"
                else:
                    detail = f"exit {returncode}"
            raise invocation_error(
                format_runner_error_message("agy failed: ", detail),
                code=err_code,
                raw_detail=detail,
            )

        if envelope is None:
            if terminal_err_event is not None:
                refusal = extract_provider_refusal_metadata(
                    terminal_err_event, allow_error_fields=True
                )
                if refusal is not None:
                    _ref_code, ref_msg = refusal
                    raise RunnerPolicyRefusalError(
                        format_runner_error_message("agy refused request: ", ref_msg)
                    )
            _term_code, term_msg = _extract_envelope_error(terminal_err_event)
            detail = term_msg or safe_stderr or safe_stdout or "no terminal result event emitted"
            if _is_agy_print_timeout(detail):
                raise RunnerTimeoutError(
                    format_runner_error_message("agy timed out: ", detail),
                    timeout_sec=timeout_sec,
                    elapsed_ms=elapsed_ms,
                    partial_output=_safe_timeout_partial(),
                )
            raise RunnerExecutionError(
                format_runner_error_message(
                    "agy exited without a terminal result event: ",
                    detail,
                )
            )

        status_val = str(envelope.get("status") or "").strip().upper()
        if status_val and status_val != "SUCCESS":
            err_code, err_msg = _extract_envelope_error(envelope)
            err_detail = err_msg or f"Unknown Antigravity CLI {status_val} error"
            if _is_agy_print_timeout(err_detail, envelope):
                raise RunnerTimeoutError(
                    format_runner_error_message("agy timed out: ", err_detail),
                    timeout_sec=timeout_sec,
                    elapsed_ms=elapsed_ms,
                    partial_output=_safe_timeout_partial(),
                )
            refusal = extract_provider_refusal_metadata(envelope, allow_error_fields=True)
            if refusal is not None:
                _ref_code, ref_msg = refusal
                raise RunnerPolicyRefusalError(
                    format_runner_error_message(f"agy returned {status_val} status: ", ref_msg)
                )
            raise invocation_error(
                format_runner_error_message(f"agy returned {status_val} status: ", err_detail),
                code=err_code,
                raw_detail=err_detail,
            )

        if _is_agy_print_timeout("", envelope):
            if envelope_response:
                timeout_partial = bound_runner_diagnostic(envelope_response)
            else:
                timeout_partial = _AGY_PRINT_TIMEOUT_EMPTY_PARTIAL
            raise RunnerTimeoutError(
                _AGY_PRINT_TIMEOUT_MESSAGE,
                timeout_sec=timeout_sec,
                elapsed_ms=elapsed_ms,
                partial_output=timeout_partial,
            )

        refusal = extract_provider_refusal_metadata(envelope, allow_error_fields=False)
        if refusal is not None:
            _ref_code, ref_msg = refusal
            raise RunnerPolicyRefusalError(
                format_runner_error_message("agy refused request: ", ref_msg)
            )

        return envelope, stdout, elapsed_ms

    def run_coding(
        self,
        request: CodingRequest,
        lessons: list[Lesson],
        *,
        stop_event: threading.Event | None = None,
    ) -> CodingResult:
        """Invoke `agy` in non-interactive edit mode streaming the prompt as NDJSON over stdin."""
        effective_timeout = request.timeout_sec or self.coding_timeout_sec
        if self._capabilities is not None:
            if not self._capabilities.available or not self._capabilities.coding_flags:
                detail = (
                    self._capabilities.error
                    or "Antigravity CLI does not advertise `--dangerously-skip-permissions`."
                )
                raise RunnerExecutionError(
                    f"Antigravity coding mode unavailable for {self.agy_bin!r}: {detail}"
                )
            coding_flags = list(self._capabilities.coding_flags)
        else:
            coding_flags = ["--dangerously-skip-permissions"]
        prompt = build_coding_prompt(request, lessons)
        argv = [
            *self._base_flags(
                timeout_sec=effective_timeout,
                model=request.model,
                effort=request.effort,
            ),
            *coding_flags,
        ]
        envelope, _raw_stdout, elapsed_ms = self._invoke(
            argv,
            prompt=prompt,
            cwd=request.worktree_path,
            timeout_sec=effective_timeout,
            stop_event=stop_event,
        )
        text = str(envelope.get("response") or "").strip()
        summary_line = (
            text.splitlines()[0].strip()[:160] if text else "Antigravity coding completed"
        )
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
        """Invoke `agy <probed-review-flags> --json-schema ...` with zero lessons over stdin."""
        effective_timeout = request.timeout_sec or self.review_timeout_sec
        review_flags = self._review_flags()
        patch_file: Path | None = None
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
            schema = review_json_schema_for_mode(request.review_mode)
            argv = [
                *self._base_flags(
                    timeout_sec=effective_timeout,
                    model=request.model,
                    effort=request.effort,
                ),
                *review_flags,
                "--json-schema",
                schema,
            ]
            envelope, raw_stdout, elapsed_ms = self._invoke(
                argv,
                prompt=prompt,
                cwd=request.worktree_path,
                timeout_sec=effective_timeout,
                stop_event=stop_event,
            )
        finally:
            if patch_file is not None:
                with suppress(OSError):
                    patch_file.unlink()

        text = str(envelope.get("response") or "").strip() or raw_stdout.strip()

        structured = envelope.get("structured_output")
        if request.review_mode == ReviewMode.SKEPTIC_VERIFY:
            key = "verdicts"
        elif request.review_mode == ReviewMode.LEDGER_AUDIT:
            key = "resolutions"
        else:
            key = "findings"

        if structured is not None and (not isinstance(structured, dict) or key not in structured):
            raise RunnerExecutionError(f"Structured output is missing required '{key}' key")

        incomplete_reason: str | None = None
        if request.review_mode == ReviewMode.SKEPTIC_VERIFY:
            if isinstance(structured, dict):
                summary, verdicts = verdicts_from_structured(structured)
                incomplete_reason = extract_review_incomplete_reason(structured)
            else:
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
            if isinstance(structured, dict):
                summary, resolutions = ledger_resolutions_from_structured(structured)
                incomplete_reason = extract_review_incomplete_reason(structured)
            else:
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

        if isinstance(structured, dict):
            summary, findings = findings_from_structured(
                structured,
                run_id=request.run_id,
                round_num=request.round_num,
            )
            incomplete_reason = extract_review_incomplete_reason(structured)
        else:
            summary, findings, incomplete_reason = parse_review_verdict(
                text,
                run_id=request.run_id,
                round_num=request.round_num,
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
    "AGY_EXTRA_ENV_KEYS",
    "LEDGER_AUDIT_JSON_SCHEMA",
    "REVIEW_JSON_SCHEMA",
    "SKEPTIC_VERIFY_JSON_SCHEMA",
    "AntigravityRunner",
    "RunnerPolicyRefusalError",
]
