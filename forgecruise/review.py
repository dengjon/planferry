"""Control-plane convergent review orchestration, skeptic filter, and delta tracking."""

from __future__ import annotations

import inspect
import json
import re
import threading
import time
import unicodedata
from collections import defaultdict
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from forgecruise.config import BoundaryPolicyConfig, ReviewPolicyConfig
from forgecruise.models import (
    ChangedFileStatus,
    DiffManifestEntry,
    EffectiveRunnerIdentity,
    FileChangeKind,
    FindingDelta,
    FindingDisposition,
    FindingSeverity,
    FindingVerificationVerdict,
    PathBoundaryCheck,
    ReasoningEffort,
    ReviewCompletionStatus,
    ReviewFinding,
    ReviewMode,
    ReviewRequest,
    ReviewResult,
    ReviewScopePolicy,
    SkepticBatchSummary,
    SkepticExecutionSummary,
    SpecContract,
    TestIntegrityMode,
)
from forgecruise.ports import AgentRunner, WorkspaceSandbox
from forgecruise.projections import redact_text
from forgecruise.runners._protocol import (
    RunnerExecutionError,
    TransientRunnerError,
    extract_final_json_object,
    extract_resolved_finding_ids,
)
from forgecruise.runners.mock import MockRunner
from forgecruise.workspace import (
    evaluate_path_boundaries,
    resolve_subprocess_stop_event,
)

if TYPE_CHECKING:
    from forgecruise.council import (
        BoundCouncilTarget,
        CouncilExecutionPlan,
        CouncilExecutionResult,
        ResolvedCouncilMember,
    )
    from forgecruise.engine._helpers import RunnerRelation

_SEMAPHORE_POLL_SEC = 0.05
_HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_REVIEW_RETRY_DELAYS = (5.0, 10.0)
_TITLE_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_CJK_SPAN_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]+")
_TITLE_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "at",
        "by",
        "for",
        "from",
        "in",
        "is",
        "of",
        "on",
        "or",
        "the",
        "to",
        "with",
    }
)
_SEVERITY_RANK: dict[FindingSeverity, int] = {
    FindingSeverity.BLOCKER: 4,
    FindingSeverity.MAJOR: 3,
    FindingSeverity.MINOR: 2,
    FindingSeverity.NIT: 1,
}
_MISSING_EVIDENCE_REASON = (
    "Downgraded to minor: blocking finding lacks both a non-empty evidence_trace "
    "and explicit file_path:line citation."
)
_DETERMINISTIC_GROUNDING_FAILURE_PREFIX = "Deterministic anchor grounding failed: "
_DETERMINISTIC_GROUNDING_WARNING_PREFIX = "Deterministic anchor grounding warning: "
_MAX_UNTOUCHED_CONTEXT_BYTES = 16 * 1024
_FILTERED_DISPOSITIONS: frozenset[FindingDisposition] = frozenset(
    {
        FindingDisposition.DOWNGRADED_OUT_OF_SCOPE,
        FindingDisposition.REFUTED_BY_VERIFIER,
    }
)


class ReadOnlyReviewViolationError(RuntimeError):
    """Raised when an independent review invocation mutates the isolated worktree."""


def assert_readonly_worktree_unchanged(
    before_snapshot: str,
    after_snapshot: str,
    *,
    label: str,
    round_num: int | None = None,
    detail: str | None = None,
    cause: BaseException | None = None,
) -> None:
    """Raise `ReadOnlyReviewViolationError` if a read-only worktree snapshot changed."""
    if after_snapshot == before_snapshot:
        return
    if detail:
        msg = detail
    else:
        round_part = f" during round {round_num}" if round_num is not None else ""
        msg = (
            f"{label} mutated read-only worktree{round_part} "
            f"(snapshot {before_snapshot[:12]} -> {after_snapshot[:12]})."
        )
    if cause is not None:
        raise ReadOnlyReviewViolationError(msg) from cause
    raise ReadOnlyReviewViolationError(msg)


@dataclass(frozen=True)
class _JudgeBinding:
    """Resolved headless Judge binding combining `(runner, model, effort, identity)`."""

    key: tuple[int, str, str | None, str | None]
    runner: AgentRunner
    model: str | None
    effort: ReasoningEffort | None
    identity: EffectiveRunnerIdentity
    source: str


def _is_target_unavailable_in_council_round(
    target: BoundCouncilTarget,
    council_result: CouncilExecutionResult,
) -> bool:
    """Return True if `target` failed via peer reassignment in this round and never succeeded."""
    target_kind = target.member.runner_kind.strip().lower()
    target_model = (target.member.model or "").strip().lower()

    for seat in council_result.seat_results:
        if (
            seat.status != "ok"
            or seat.review_result is None
            or seat.review_result.completion_status != ReviewCompletionStatus.COMPLETE
        ):
            continue
        eff_runner = (seat.executed_runner_name or seat.runner_name).strip().lower()
        eff_model = (
            (seat.executed_model or "").strip().lower()
            if (seat.reassigned_from is not None or seat.executed_runner_name is not None)
            else (seat.requested_model or "").strip().lower()
        )
        if eff_runner == target_kind and eff_model == target_model:
            return False

    for seat in council_result.seat_results:
        if seat.reassigned_from is None:
            continue
        orig_kind = seat.reassigned_from.strip().lower()
        if orig_kind != target_kind:
            continue
        reason_code = (seat.reassign_reason_code or "").strip().lower()
        if reason_code in {
            "binary_missing",
            "runner_unavailable",
            "auth_failed",
            "quota_exceeded",
        }:
            return True
        orig_model = (seat.requested_model or "").strip().lower()
        if orig_model == target_model:
            return True
    return False


def _evaluate_binding_independence(
    binding_id: EffectiveRunnerIdentity,
    contributors: Sequence[EffectiveRunnerIdentity],
) -> tuple[bool, RunnerRelation]:
    """Require `heterogeneous_runner` or `heterogeneous_model` against EVERY contributor."""
    from forgecruise.engine._helpers import classify_runner_identity_relation

    if not contributors:
        return False, "unknown_default"
    relations: list[RunnerRelation] = [
        classify_runner_identity_relation(contrib, binding_id) for contrib in contributors
    ]
    non_independent = [
        rel for rel in relations if rel not in {"heterogeneous_runner", "heterogeneous_model"}
    ]
    if non_independent:
        if "same_model" in non_independent:
            return False, "same_model"
        return False, "unknown_default"
    if all(rel == "heterogeneous_runner" for rel in relations):
        return True, "heterogeneous_runner"
    return True, "heterogeneous_model"


_GIT_SIMPLE_ESCAPES: dict[str, int] = {
    "a": 0x07,
    "b": 0x08,
    "f": 0x0C,
    "n": 0x0A,
    "r": 0x0D,
    "t": 0x09,
    "v": 0x0B,
    "\\": ord("\\"),
    '"': ord('"'),
}


def _unescape_git_c_quoted(inner: str) -> str:
    raw = bytearray()
    i, n = 0, len(inner)
    while i < n:
        ch = inner[i]
        if ch == "\\" and i + 1 < n:
            nxt = inner[i + 1]
            if (
                i + 3 < n
                and "0" <= nxt <= "3"
                and "0" <= inner[i + 2] <= "7"
                and "0" <= inner[i + 3] <= "7"
            ):
                raw.append(int(inner[i + 1 : i + 4], 8))
                i += 4
                continue
            if nxt in _GIT_SIMPLE_ESCAPES:
                raw.append(_GIT_SIMPLE_ESCAPES[nxt])
            else:
                raw.extend(nxt.encode("utf-8"))
            i += 2
            continue
        raw.extend(ch.encode("utf-8"))
        i += 1
    return raw.decode("utf-8", errors="replace")


def _consume_quoted_token(text: str, start: int) -> tuple[str, int] | None:
    if start >= len(text) or text[start] != '"':
        return None
    i, n = start + 1, len(text)
    while i < n:
        if text[i] == "\\" and i + 1 < n:
            i += 2
            continue
        if text[i] == '"':
            return _unescape_git_c_quoted(text[start + 1 : i]), i + 1
        i += 1
    return None


def _unquote_diff_path(raw: str) -> str:
    cleaned = raw.strip()
    if len(cleaned) >= 2 and cleaned.startswith('"') and cleaned.endswith('"'):
        return _unescape_git_c_quoted(cleaned[1:-1])
    return cleaned


def _strip_ab_prefix(raw: str, prefix: str) -> str:
    unquoted = _unquote_diff_path(raw)
    return unquoted[len(prefix) :] if unquoted.startswith(prefix) else unquoted


def _strip_diff_header_timestamp(candidate: str) -> str:
    if candidate.startswith('"'):
        parsed = _consume_quoted_token(candidate, 0)
        if parsed is not None:
            return f'"{candidate[1 : parsed[1] - 1]}"'
    return candidate.split("\t", 1)[0] if "\t" in candidate else candidate


def _parse_diff_git_header(line: str) -> tuple[str | None, str | None]:
    rest = line[len("diff --git ") :]
    if not rest:
        return None, None
    if rest.startswith('"'):
        parsed_first = _consume_quoted_token(rest, 0)
        if parsed_first is None:
            return None, None
        raw_a, pos = parsed_first
        a_path = raw_a[2:] if raw_a.startswith("a/") else raw_a
        if pos >= len(rest) or rest[pos] != " ":
            return a_path, None
        second_str = rest[pos + 1 :]
        if second_str.startswith('"'):
            parsed_second = _consume_quoted_token(second_str, 0)
            if parsed_second is None:
                return a_path, None
            raw_b = parsed_second[0]
        else:
            raw_b = second_str
        return a_path, raw_b[2:] if raw_b.startswith("b/") else raw_b
    if rest.startswith("a/") and rest.endswith('"'):
        idx = rest.rfind(' "b/')
        if idx != -1:
            parsed_second = _consume_quoted_token(rest, idx + 1)
            if parsed_second is not None:
                raw_b = parsed_second[0]
                return rest[2:idx], raw_b[2:] if raw_b.startswith("b/") else raw_b
    if rest.startswith("a/"):
        splits: list[int] = []
        pos = rest.find(" b/", 2)
        while pos != -1:
            splits.append(pos)
            pos = rest.find(" b/", pos + 1)
        if splits:
            for sp in splits:
                if rest[2:sp] == rest[sp + 3 :]:
                    return rest[2:sp], rest[sp + 3 :]
            sp = splits[-1]
            return rest[2:sp], rest[sp + 3 :]
    return None, None


def _normalize_rel_path(path: str | None) -> str | None:
    if path is None:
        return None
    cleaned = unicodedata.normalize("NFC", path.strip()).replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned or None


def _extract_path_from_diff_chunk(chunk_lines: list[str]) -> str:
    rename_to: str | None = None
    plus_path: str | None = None
    minus_path: str | None = None
    header_a: str | None = None
    header_b: str | None = None

    for raw_line in chunk_lines:
        line = raw_line.rstrip("\r\n")
        if line.startswith("@@ "):
            break
        if line.startswith("diff --git "):
            header_a, header_b = _parse_diff_git_header(line)
        elif line.startswith("rename to "):
            rename_to = _unquote_diff_path(line[len("rename to ") :])
        elif line.startswith("+++ "):
            candidate = _strip_diff_header_timestamp(line[4:].strip())
            if candidate != "/dev/null":
                plus_path = _strip_ab_prefix(candidate, "b/")
        elif line.startswith("--- "):
            candidate = _strip_diff_header_timestamp(line[4:].strip())
            if candidate != "/dev/null":
                minus_path = _strip_ab_prefix(candidate, "a/")

    for resolved in (rename_to, plus_path, header_b, minus_path, header_a):
        norm = _normalize_rel_path(resolved)
        if norm:
            return norm
    return "(unknown)"


def _split_lf_lines(text: str) -> list[str]:
    """Split `text` strictly on LF (`\\n`), preserving trailing `\\n` on each line.

    Unlike `str.splitlines(keepends=True)`, never splits on `\\r`, `\\x0b`, `\\x0c`,
    `\\x85`, `\\u2028`, or `\\u2029`, preventing diff-header or hunk-header smuggling.
    """
    if not text:
        return []
    parts = text.split("\n")
    lines = [f"{part}\n" for part in parts[:-1]]
    if parts[-1]:
        lines.append(parts[-1])
    return lines


def split_unified_diff_by_file(diff_text: str) -> list[tuple[str, str]]:
    """Split a multi-file unified diff on `diff --git` boundaries preserving all headers."""
    if not diff_text or not diff_text.strip():
        return []

    lines = _split_lf_lines(diff_text)
    chunks: list[list[str]] = []
    current: list[str] = []

    for line in lines:
        if line.startswith("diff --git "):
            if current:
                chunks.append(current)
            current = [line]
        else:
            if current:
                current.append(line)
            elif line.strip():
                current = [line]

    if current:
        chunks.append(current)

    result: list[tuple[str, str]] = []
    for chunk_lines in chunks:
        chunk_text = "".join(chunk_lines)
        if not chunk_text.strip():
            continue
        file_path = _extract_path_from_diff_chunk(chunk_lines)
        result.append((file_path, chunk_text))
    return result


def _head_matches_worktree(
    sandbox: WorkspaceSandbox | None,
    worktree_path: Path | None,
    head_sha: str | None,
) -> bool:
    """Return True when `head_sha` matches `worktree_path`'s checked-out `HEAD`."""
    if not head_sha or worktree_path is None or not worktree_path.is_dir():
        return False
    if sandbox is None:
        return True
    get_head = getattr(sandbox, "get_head_sha", None)
    if not callable(get_head):
        return False
    try:
        current_head = get_head(worktree_path)
    except Exception:
        return False
    return isinstance(current_head, str) and current_head.strip() == head_sha.strip()


def _read_worktree_file_lines(
    worktree_path: Path | None,
    norm_path: str,
) -> tuple[list[str] | None, bool]:
    """Read UTF-8 lines of `norm_path` from live `worktree_path` with symlink containment."""
    if worktree_path is None or not worktree_path.is_dir():
        return None, False
    if (
        not norm_path
        or norm_path == "."
        or "\x00" in norm_path
        or norm_path.startswith("/")
        or norm_path.endswith("/")
        or ".." in Path(norm_path).parts
    ):
        return None, True
    try:
        root_resolved = worktree_path.resolve()
        candidate = (worktree_path / norm_path).resolve()
        if not candidate.is_relative_to(root_resolved):
            return None, True
        rel_parts = candidate.relative_to(root_resolved).parts
        if not rel_parts or rel_parts[0].casefold() == ".git":
            return None, True
        if candidate.is_file():
            return candidate.read_text(encoding="utf-8", errors="replace").splitlines(), True
        if (worktree_path / ".git").exists():
            return None, True
    except (OSError, RuntimeError):
        return None, False
    return None, False


def _read_candidate_file_lines(
    sandbox: WorkspaceSandbox | None,
    worktree_path: Path | None,
    ref: str | None,
    norm_path: str,
    *,
    prefer_worktree: bool = False,
) -> tuple[list[str] | None, bool]:
    """Read pinned or worktree lines for `norm_path`.

    When `prefer_worktree=True` (working-tree review at checked-out `HEAD`), consults
    `worktree_path / norm_path` before pinned Git blobs so newly staged files and
    uncommitted working-tree edits are grounded accurately.

    Returns `(lines, verifiable)` where `verifiable=False` signals that neither a pinned Git
    reader nor a populated worktree is available (e.g., synthetic unit-test mocks).
    """
    wt_verifiable = False
    if prefer_worktree and worktree_path is not None:
        wt_lines, wt_verifiable = _read_worktree_file_lines(worktree_path, norm_path)
        if wt_lines is not None:
            return wt_lines, True

    if sandbox is not None and worktree_path is not None and ref:
        reader = getattr(sandbox, "read_pinned_file_lines", None)
        if callable(reader):
            raw = reader(worktree_path, ref, norm_path)
            if raw is None:
                return None, True
            if isinstance(raw, list) and all(isinstance(line, str) for line in raw):
                return raw, True
            return None, wt_verifiable

    if prefer_worktree:
        return None, wt_verifiable
    return _read_worktree_file_lines(worktree_path, norm_path)


def _format_untouched_file_context(
    file_path: str,
    lines: Sequence[str],
    *,
    focus_lines: Sequence[int] = (),
    ref_label: str = "head",
    max_bytes: int = _MAX_UNTOUCHED_CONTEXT_BYTES,
) -> str:
    """Format a bounded numbered snippet of an untouched candidate/caller file for Skeptic."""
    total = len(lines)
    if total == 0:
        return f"# Candidate File Context: {file_path} ({ref_label}, 0 lines)\n"

    valid_focus = sorted({ln for ln in focus_lines if 1 <= ln <= total})
    if valid_focus:
        windows: list[tuple[int, int]] = []
        for ln in valid_focus:
            s_ln = max(1, ln - 30)
            e_ln = min(total, ln + 30) + 1
            if windows and s_ln <= windows[-1][1]:
                windows[-1] = (windows[-1][0], max(windows[-1][1], e_ln))
            else:
                windows.append((s_ln, e_ln))
    else:
        windows = [(1, min(total, 120) + 1)]

    header = f"# Candidate File Context: {file_path} ({ref_label}, {total} lines)\n"
    out_parts = [header]
    used = len(header.encode("utf-8"))
    for start_ln, end_excl in windows:
        marker = f"@@ lines {start_ln}-{end_excl - 1} @@\n"
        marker_b = len(marker.encode("utf-8"))
        if used + marker_b > max_bytes:
            break
        out_parts.append(marker)
        used += marker_b
        for ln in range(start_ln, end_excl):
            entry = f"{ln:>5}: {lines[ln - 1]}\n"
            entry_b = len(entry.encode("utf-8"))
            if used + entry_b > max_bytes:
                out_parts.append("# ... [context truncated]\n")
                return "".join(out_parts)
            out_parts.append(entry)
            used += entry_b
    return "".join(out_parts)


def _extract_skeptic_context_for_findings(
    full_diff_text: str,
    findings: Sequence[ReviewFinding],
    *,
    fallback_changed_files: Sequence[str] = (),
    sandbox: WorkspaceSandbox | None = None,
    worktree_path: Path | None = None,
    head_sha: str | None = None,
    base_sha: str | None = None,
    prev_head_sha: str | None = None,
    allow_worktree_head: bool | None = None,
    delta_diff_text: str = "",
) -> tuple[str, list[str], set[str]]:
    """Build exact diff + missing-caller context for `findings` and report missing-context IDs.

    Fixes partial-match slice drops: when `findings` spans both diff-included files AND
    untouched caller/consumer files, missing candidate file content is fetched explicitly from
    the pinned tree/worktree. Any candidate whose required file context cannot be located is
    returned in `missing_context_finding_ids` so Skeptic is forbidden from refuting it.
    """
    if not findings:
        return full_diff_text, list(fallback_changed_files), set()

    use_worktree_head = (
        allow_worktree_head
        if allow_worktree_head is not None
        else _head_matches_worktree(sandbox, worktree_path, head_sha)
    )

    file_diffs = split_unified_diff_by_file(full_diff_text) if full_diff_text.strip() else []
    diff_by_norm: dict[str, tuple[str, str]] = {}
    for file_path, chunk_text in file_diffs:
        norm = _normalize_rel_path(file_path)
        if norm is None:
            continue
        if norm in diff_by_norm:
            prev_path, prev_chunk = diff_by_norm[norm]
            diff_by_norm[norm] = (prev_path, prev_chunk + chunk_text)
        else:
            diff_by_norm[norm] = (norm, chunk_text)

    ref_range = (
        f"{prev_head_sha[:8]}..{head_sha[:8]}"
        if prev_head_sha and head_sha
        else "prev_head_sha..head_sha"
    )
    cumulative_label = (
        "# Cumulative Base-to-Working-Tree Diff"
        if allow_worktree_head
        else "# Cumulative Base-to-Head Diff"
    )
    delta_by_norm: dict[str, str] = {}
    if delta_diff_text.strip():
        same_as_full = delta_diff_text.strip() == full_diff_text.strip()
        for file_path, chunk_text in split_unified_diff_by_file(delta_diff_text):
            norm = _normalize_rel_path(file_path)
            if norm is None:
                continue
            delta_by_norm[norm] = delta_by_norm.get(norm, "") + chunk_text
        for norm, delta_chunk in delta_by_norm.items():
            safe_norm = json.dumps(norm, ensure_ascii=True).replace("`", r"\u0060")
            labeled_delta = f"# Incremental Delta Diff ({ref_range}): {safe_norm}\n{delta_chunk}"
            if same_as_full or norm not in diff_by_norm:
                diff_by_norm[norm] = (norm, labeled_delta)
            else:
                prev_path, prev_chunk = diff_by_norm[norm]
                diff_by_norm[norm] = (
                    prev_path,
                    f"{labeled_delta}\n{cumulative_label}: {safe_norm}\n{prev_chunk}",
                )

    # Collect per-finding referenced paths and focus line numbers.
    finding_paths: dict[str, list[str]] = {}
    focus_by_path: dict[str, list[int]] = defaultdict(list)
    ordered_target_paths: list[str] = []
    has_fileless = False

    for item in findings:
        refs: list[str] = []
        primary_norm = _normalize_rel_path(item.file_path)
        if primary_norm is not None:
            refs.append(primary_norm)
            if item.line is not None:
                focus_by_path[primary_norm].append(item.line)
        finding_paths[item.id] = refs
        if not refs:
            has_fileless = True
        for ref_path in refs:
            if ref_path not in ordered_target_paths:
                ordered_target_paths.append(ref_path)

    matched_chunks: list[str] = []
    matched_files: list[str] = []
    seen_matched: set[str] = set()
    available_paths: set[str] = set()
    missing_paths: set[str] = set()

    if has_fileless and full_diff_text.strip():
        if delta_diff_text.strip():
            matched_chunks.append(f"# Incremental Delta Diff ({ref_range})\n{delta_diff_text}")
        elif prev_head_sha:
            matched_chunks.append(f"# No incremental changes ({ref_range})\n")
        if prev_head_sha or delta_diff_text.strip():
            if delta_diff_text.strip() != full_diff_text.strip():
                matched_chunks.append(f"\n{cumulative_label}\n{full_diff_text}")
        else:
            matched_chunks.append(full_diff_text)
        for fb in fallback_changed_files:
            norm_fb = _normalize_rel_path(fb)
            if norm_fb and norm_fb not in seen_matched:
                seen_matched.add(norm_fb)
                matched_files.append(norm_fb)
        for norm_d in diff_by_norm:
            available_paths.add(norm_d)
            if norm_d not in seen_matched:
                seen_matched.add(norm_d)
                matched_files.append(norm_d)

    for target in ordered_target_paths:
        hit = diff_by_norm.get(target)
        if hit is not None:
            hit_path, hit_chunk = hit
            available_paths.add(target)
            if prev_head_sha and hit_path not in delta_by_norm:
                safe_path = json.dumps(hit_path, ensure_ascii=True).replace("`", r"\u0060")
                matched_chunks.append(f"# No incremental changes ({ref_range}): {safe_path}\n")
                if not has_fileless:
                    matched_chunks.append(f"{cumulative_label}: {safe_path}\n")
            if hit_path not in seen_matched:
                seen_matched.add(hit_path)
                matched_files.append(hit_path)
                if not (has_fileless and full_diff_text.strip()):
                    matched_chunks.append(hit_chunk)
            continue

        # Target path not in full_diff_text: fetch pinned/worktree context explicitly.
        fetched_lines: list[str] | None = None
        ref_used = "head"
        for idx, (cand_ref, label) in enumerate(
            (
                (head_sha, f"head:{head_sha[:8]}" if head_sha else "head"),
                (prev_head_sha, f"prev:{prev_head_sha[:8]}" if prev_head_sha else "prev"),
                (base_sha, f"base:{base_sha[:8]}" if base_sha else "base"),
            )
        ):
            if cand_ref is None and label != "head":
                continue
            lines, _verifiable = _read_candidate_file_lines(
                sandbox,
                worktree_path,
                cand_ref,
                target,
                prefer_worktree=use_worktree_head and idx == 0,
            )
            if lines is not None:
                fetched_lines = lines
                ref_used = label
                break

        if fetched_lines is not None:
            available_paths.add(target)
            if target not in seen_matched:
                seen_matched.add(target)
                matched_files.append(target)
            matched_chunks.append(
                _format_untouched_file_context(
                    target,
                    fetched_lines,
                    focus_lines=focus_by_path.get(target, ()),
                    ref_label=ref_used,
                )
            )
        else:
            missing_paths.add(target)

    missing_context_finding_ids: set[str] = set()
    for item in findings:
        refs = finding_paths.get(item.id, [])
        if not refs:
            if not full_diff_text.strip():
                missing_context_finding_ids.add(item.id)
            continue
        if any(ref in missing_paths for ref in refs):
            missing_context_finding_ids.add(item.id)

    if not matched_chunks:
        return full_diff_text, list(fallback_changed_files), missing_context_finding_ids
    return "".join(matched_chunks), matched_files, missing_context_finding_ids


def extract_diff_slice_for_findings(
    full_diff_text: str,
    findings: Sequence[ReviewFinding],
    *,
    fallback_changed_files: Sequence[str] = (),
    sandbox: WorkspaceSandbox | None = None,
    worktree_path: Path | None = None,
    head_sha: str | None = None,
    base_sha: str | None = None,
    prev_head_sha: str | None = None,
    delta_diff_text: str = "",
) -> tuple[str, list[str]]:
    """Extract full-PR diff chunks + missing caller/candidate file context for `findings`."""
    sliced_diff, sliced_files, _missing = _extract_skeptic_context_for_findings(
        full_diff_text,
        findings,
        fallback_changed_files=fallback_changed_files,
        sandbox=sandbox,
        worktree_path=worktree_path,
        head_sha=head_sha,
        base_sha=base_sha,
        prev_head_sha=prev_head_sha,
        delta_diff_text=delta_diff_text,
    )
    return sliced_diff, sliced_files


def _significant_title_tokens(title: str) -> set[str]:
    """Tokenize title with full Unicode & CJK bigram support for fuzzy similarity matching."""
    tokens: set[str] = set()
    for word in _TITLE_TOKEN_RE.findall(title):
        pos = 0
        for cjk_match in _CJK_SPAN_RE.finditer(word):
            if cjk_match.start() > pos:
                non_cjk = word[pos : cjk_match.start()].lower()
                if non_cjk:
                    tokens.add(non_cjk)
            span = cjk_match.group(0)
            if len(span) == 1:
                tokens.add(span)
            else:
                for i in range(len(span) - 1):
                    tokens.add(span[i : i + 2])
            pos = cjk_match.end()
        if pos < len(word):
            tail = word[pos:].lower()
            if tail:
                tokens.add(tail)

    filtered = tokens - _TITLE_STOPWORDS
    return filtered or tokens


def _title_overlap_metrics(title_a: str, title_b: str) -> tuple[int, float, float]:
    tokens_a = _significant_title_tokens(title_a)
    tokens_b = _significant_title_tokens(title_b)
    if not tokens_a or not tokens_b:
        return 0, 0.0, 0.0
    shared = len(tokens_a & tokens_b)
    if shared == 0:
        return 0, 0.0, 0.0
    overlap_coeff = shared / min(len(tokens_a), len(tokens_b))
    jaccard = shared / len(tokens_a | tokens_b)
    return shared, overlap_coeff, jaccard


def _findings_are_duplicates(a: ReviewFinding, b: ReviewFinding) -> bool:
    path_a = _normalize_rel_path(a.file_path) or ""
    path_b = _normalize_rel_path(b.file_path) or ""
    if path_a != path_b:
        return False

    same_category = a.category.strip().lower() == b.category.strip().lower()
    if same_category and normalize_finding_fingerprint(a) == normalize_finding_fingerprint(b):
        return True

    shared, overlap_coeff, jaccard = _title_overlap_metrics(a.title, b.title)
    if shared == 0:
        return False

    if same_category:
        if a.line is not None and b.line is not None:
            if abs(a.line - b.line) <= 5 and (overlap_coeff >= 0.5 or jaccard >= 0.4):
                return True
            return abs(a.line - b.line) <= 20 and jaccard >= 0.6
        return jaccard >= 0.6

    # Cross-category deduplication when the same file & defect get different labels across shards
    if a.line is not None and b.line is not None:
        if a.line == b.line and (overlap_coeff >= 0.6 or jaccard >= 0.5):
            return True
        return abs(a.line - b.line) <= 20 and jaccard >= 0.9
    return jaccard >= 0.9


def _finding_quality_key(finding: ReviewFinding) -> tuple[int, int, int, int, int]:
    trace_len = len(finding.evidence_trace.strip())
    detail_len = len(finding.detail.strip())
    return (
        _SEVERITY_RANK[finding.severity],
        1 if trace_len > 0 else 0,
        1 if finding.line is not None else 0,
        trace_len,
        detail_len,
    )


def _merge_two_findings(existing: ReviewFinding, incoming: ReviewFinding) -> ReviewFinding:
    """Merge duplicate findings keeping title, detail, evidence_trace, and line paired."""
    if _finding_quality_key(incoming) > _finding_quality_key(existing):
        winner, loser = incoming, existing
    else:
        winner, loser = existing, incoming

    evidence_trace = winner.evidence_trace.strip() or loser.evidence_trace.strip()
    detail = winner.detail.strip() or loser.detail.strip()
    line = winner.line if winner.line is not None else loser.line
    spec_clause = winner.spec_clause
    if loser.spec_clause and (spec_clause is None or len(loser.spec_clause) > len(spec_clause)):
        spec_clause = loser.spec_clause
    origin_finding_id = winner.origin_finding_id or loser.origin_finding_id

    return winner.model_copy(
        update={
            "detail": detail,
            "evidence_trace": evidence_trace,
            "line": line,
            "spec_clause": spec_clause,
            "origin_finding_id": origin_finding_id,
        }
    )


_ReportKey = tuple[str | None, int | None, str, str]


def _report_key(item: ReviewFinding) -> _ReportKey:
    return _normalize_rel_path(item.file_path), item.line, item.category, item.title


def _report_sources(shard_results: Sequence[ReviewResult]) -> dict[_ReportKey, set[int]]:
    """Attribute direct matches between original reports before one-to-one deduplication."""
    sources: dict[_ReportKey, set[int]] = defaultdict(set)
    prior_by_path: dict[str, list[tuple[int, ReviewFinding]]] = defaultdict(list)
    for shard_idx, result in enumerate(shard_results):
        for finding in result.findings:
            key = _report_key(finding)
            sources[key].add(shard_idx)
            # Even an exact pair can describe different defects at the same location.
            # Include both reporters of every plausible match, without propagating
            # fuzzy matches transitively through unrelated reports.
            for other_idx, other in prior_by_path[key[0] or ""]:
                if _findings_are_duplicates(other, finding):
                    sources[key].add(other_idx)
                    sources[_report_key(other)].add(shard_idx)
        for finding in result.findings:
            path = _normalize_rel_path(finding.file_path) or ""
            prior_by_path[path].append((shard_idx, finding))
    return sources


def merge_and_dedupe_shard_findings(
    shard_results: list[ReviewResult],
    *,
    run_id: str,
    round_num: int,
    wall_duration_ms: int | None = None,
    source_shards: list[tuple[int, ...]] | None = None,
) -> ReviewResult:
    """Merge reports, optionally returning the contributing shard indices in final order."""
    sources_by_key = _report_sources(shard_results) if source_shards is not None else {}
    merged: list[tuple[ReviewFinding, set[int]]] = []
    for shard_idx, result in enumerate(shard_results):
        available = dict(enumerate(merged))
        pending = result.findings
        if source_shards is not None:
            # Reserve exact Council pairs across the entire seat before either
            # side of a pair can be consumed by a nearby fuzzy match.
            exact: dict[_ReportKey, list[int]] = defaultdict(list)
            for idx in reversed(available):
                exact[_report_key(available[idx][0])].append(idx)
            pending = []
            for finding in result.findings:
                matches = exact.get(_report_key(finding))
                if not matches:
                    pending.append(finding)
                    continue
                idx = matches.pop()
                existing, sources = available.pop(idx)
                reporters = sources_by_key[_report_key(finding)]
                merged[idx] = _merge_two_findings(existing, finding), sources | reporters

        for finding in pending:
            reporters = (
                sources_by_key[_report_key(finding)] if source_shards is not None else {shard_idx}
            )
            matched_idx = next(
                (
                    idx
                    for idx, (item, _) in available.items()
                    if _findings_are_duplicates(item, finding)
                ),
                None,
            )
            if matched_idx is None:
                merged.append((finding, reporters))
            else:
                existing, sources = available.pop(matched_idx)
                combined = _merge_two_findings(existing, finding)
                contributors = sources | reporters
                if source_shards is not None:
                    # A winning title can borrow the other report's line. Attribute
                    # each such version before a later merge can replace it, even
                    # if a matching report is consumed by a different finding.
                    key = _report_key(combined)
                    if key not in sources_by_key:
                        sources_by_key[key] = {
                            idx
                            for idx, shard in enumerate(shard_results)
                            if any(_findings_are_duplicates(combined, f) for f in shard.findings)
                        }
                    contributors.update(sources_by_key[key])
                merged[matched_idx] = combined, contributors

    merged.sort(
        key=lambda pair: (
            -_SEVERITY_RANK[pair[0].severity],
            (_normalize_rel_path(pair[0].file_path) or "").lower(),
            _normalize_rel_path(pair[0].file_path) or "",
            pair[0].line if pair[0].line is not None else 0,
            pair[0].category.strip().lower(),
            pair[0].title.strip().lower(),
        )
    )
    if source_shards is not None:
        source_shards[:] = [tuple(sorted(sources)) for _, sources in merged]

    reindexed = [
        item.model_copy(
            update={
                "id": f"{run_id}-r{round_num}-f{idx}",
                "run_id": run_id,
                "round_num": round_num,
            }
        )
        for idx, (item, _) in enumerate(merged, start=1)
    ]

    blocking_count = sum(1 for item in reindexed if item.severity.blocks_merge)
    shard_count = len(shard_results)
    if blocking_count > 0:
        summary = (
            f"Sharded review ({shard_count} shard(s)) reported {blocking_count} "
            f"blocking finding(s) ({len(reindexed)} total)."
        )
    elif reindexed:
        summary = (
            f"Sharded review ({shard_count} shard(s)) passed "
            f"({len(reindexed)} non-blocking note(s))."
        )
    else:
        summary = f"Sharded review ({shard_count} shard(s)) passed with 0 findings."

    log_sections: list[str] = []
    for idx, res in enumerate(shard_results, start=1):
        body = res.output_log.strip() or res.summary.strip()
        if body:
            log_sections.append(f"[Shard {idx}/{shard_count}] {body}")

    return ReviewResult(
        summary=summary,
        findings=reindexed,
        output_log="\n\n".join(log_sections),
        duration_ms=sum(res.duration_ms for res in shard_results),
        wall_duration_ms=wall_duration_ms,
    )


def apply_skeptic_verdicts(
    findings: list[ReviewFinding],
    verdicts: list[FindingVerificationVerdict],
    *,
    protected_finding_ids: Collection[str] = (),
) -> list[ReviewFinding]:
    """Deterministically apply Skeptic Verifier verdicts with fail-safe preservation."""
    protected = set(protected_finding_ids)
    verdict_by_id: dict[str, FindingVerificationVerdict] = {}
    for entry in verdicts:
        verdict_by_id.setdefault(entry.finding_id, entry)

    processed: list[ReviewFinding] = []
    for finding in findings:
        if finding.id in protected:
            processed.append(finding)
            continue
        verdict = verdict_by_id.get(finding.id)
        if verdict is None:
            processed.append(finding)
            continue

        rationale = verdict.rationale.strip()
        if not verdict.confirmed:
            if finding.severity.blocks_merge:
                processed.append(
                    finding.model_copy(
                        update={
                            "severity": FindingSeverity.MINOR,
                            "original_severity": finding.original_severity or finding.severity,
                            "disposition": FindingDisposition.REFUTED_BY_VERIFIER,
                            "disposition_reason": (
                                rationale or "Refuted by independent Skeptic Verifier."
                            ),
                        }
                    )
                )
            else:
                processed.append(
                    finding.model_copy(
                        update={
                            "disposition": FindingDisposition.REFUTED_BY_VERIFIER,
                            "disposition_reason": (
                                rationale or "Refuted by independent Skeptic Verifier."
                            ),
                        }
                    )
                )
            continue

        if (
            verdict.adjusted_severity is not None
            and _SEVERITY_RANK[verdict.adjusted_severity] < _SEVERITY_RANK[finding.severity]
        ):
            updates: dict[str, object] = {
                "severity": verdict.adjusted_severity,
                "original_severity": finding.original_severity or finding.severity,
            }
            if rationale:
                updates["disposition_reason"] = rationale
            processed.append(finding.model_copy(update=updates))
            continue

        processed.append(finding)

    return processed


def normalize_finding_fingerprint(finding: ReviewFinding) -> str:
    """Build a canonical case-sensitive path fingerprint over `(file_path, category, title)`."""
    norm_path = _normalize_rel_path(finding.file_path) or ""
    norm_category = finding.category.strip().lower()
    tokens = sorted({tok.lower() for tok in _TITLE_TOKEN_RE.findall(finding.title)})
    title_key = " ".join(tokens) if tokens else finding.title.strip().lower()
    return f"{norm_path}|{norm_category}|{title_key}"


def build_issue_ledger(findings: list[ReviewFinding]) -> list[ReviewFinding]:
    """Extract active merge-blocking findings from the latest round as the frozen Issue Ledger."""
    if not findings:
        return []
    latest_round = max(item.round_num for item in findings)
    return [
        item
        for item in findings
        if item.round_num == latest_round
        and item.disposition == FindingDisposition.ACTIVE
        and item.severity.blocks_merge
    ]


def _mode_only_delta_paths(diff_text: str) -> set[str]:
    """Only a complete mode-only patch can stand in for textual hunks."""
    return {
        path
        for path, chunk in split_unified_diff_by_file(diff_text)
        if re.fullmatch(r"diff --git [^\n]+\nold mode [0-7]{6}\nnew mode [0-7]{6}\n?", chunk)
    }


def extract_delta_hunk_lines(delta_diff_text: str) -> dict[str, tuple[set[int], set[int]]]:
    """Parse unified diff hunks into `{norm_path: (prev_deleted_lines, head_added_lines)}`."""
    hunks_by_file: dict[str, tuple[set[int], set[int]]] = {}
    for file_path, chunk_text in split_unified_diff_by_file(delta_diff_text):
        norm_primary = _normalize_rel_path(file_path)
        if not norm_primary or norm_primary == "(unknown)":
            continue
        prev_lines: set[int] = set()
        head_lines: set[int] = set()
        old_path_alias: str | None = None
        old_ln = 0
        new_ln = 0
        in_hunk = False

        for raw_line in chunk_text.splitlines():
            if raw_line.startswith("rename from "):
                old_path_alias = _normalize_rel_path(
                    _unquote_diff_path(raw_line[len("rename from ") :])
                )
            elif raw_line.startswith("--- "):
                cand = _strip_diff_header_timestamp(raw_line[4:].strip())
                if cand != "/dev/null":
                    parsed_old = _normalize_rel_path(_strip_ab_prefix(cand, "a/"))
                    if parsed_old and parsed_old != norm_primary:
                        old_path_alias = parsed_old
            match = _HUNK_HEADER_RE.match(raw_line)
            if match:
                old_ln = int(match.group(1))
                new_ln = int(match.group(3))
                in_hunk = True
                continue
            if not in_hunk:
                continue
            if raw_line.startswith("\\"):
                continue
            if raw_line.startswith("-"):
                prev_lines.add(old_ln)
                old_ln += 1
            elif raw_line.startswith("+"):
                head_lines.add(new_ln)
                new_ln += 1
            else:
                old_ln += 1
                new_ln += 1

        existing_prev, existing_head = hunks_by_file.get(norm_primary, (set(), set()))
        hunks_by_file[norm_primary] = (existing_prev | prev_lines, existing_head | head_lines)
        if old_path_alias and old_path_alias != norm_primary:
            alias_prev, alias_head = hunks_by_file.get(old_path_alias, (set(), set()))
            hunks_by_file[old_path_alias] = (alias_prev | prev_lines, alias_head)

    return hunks_by_file


def _extract_result_resolved_ids(
    raw_result: ReviewResult,
    *,
    allow_implicit_mock_closure: bool,
) -> tuple[list[str] | None, str | None]:
    """Extract and validate explicit `resolved_finding_ids` from `raw_result` or its JSON log.

    Returns `(ids_or_none, protocol_error)`. `ids_or_none is None` ONLY when
    `allow_implicit_mock_closure=True` and the runner emitted plain non-JSON `MockRunner` output.
    """
    if "resolved_finding_ids" in raw_result.model_fields_set:
        try:
            return (
                extract_resolved_finding_ids(
                    {"resolved_finding_ids": raw_result.resolved_finding_ids}
                ),
                None,
            )
        except RunnerExecutionError as exc:
            return None, str(exc)

    raw_log = raw_result.output_log.strip()
    if raw_log:
        try:
            parsed = extract_final_json_object(raw_log)
        except RunnerExecutionError:
            parsed = None
        if isinstance(parsed, dict):
            target: dict[str, Any] = parsed
            structured = parsed.get("structured_output")
            if not isinstance(structured, dict):
                nested_result = parsed.get("result")
                if isinstance(nested_result, dict):
                    structured = nested_result.get("structured_output")
            if isinstance(structured, dict) and "resolved_finding_ids" in structured:
                target = structured
            try:
                return extract_resolved_finding_ids(target), None
            except RunnerExecutionError as exc:
                return None, str(exc)

    if allow_implicit_mock_closure:
        return None, None
    return [], None


def reconcile_prior_findings(
    ledger: Sequence[ReviewFinding],
    raw_result: ReviewResult,
    *,
    round_num: int,
    allow_implicit_mock_closure: bool = False,
) -> tuple[list[ReviewFinding], list[ReviewFinding], list[str], str | None]:
    """Reconcile Round >= 1 discovery output against prior blocking findings by explicit ID.

    Returns `(retained_prior, new_findings, closed_ids, protocol_error)`:
    - Invalid/duplicate/unknown `resolved_finding_ids` fail closed (`protocol_error != None`)
      and preserve every prior blocker.
    - Fixed prior IDs explicitly listed in `resolved_finding_ids` (and not simultaneously
      re-emitted as blocking) close cleanly without verbatim code-quote fragility.
    - Prior IDs omitted from `resolved_finding_ids` (or re-emitted with `origin_finding_id`)
      are deterministically retained at their prior blocking severity.
    """
    blocking_ledger = [
        item
        for item in ledger
        if item.disposition == FindingDisposition.ACTIVE and item.severity.blocks_merge
    ]

    def _retain_item(item: ReviewFinding, reason: str) -> ReviewFinding:
        return item.model_copy(
            update={
                "round_num": round_num,
                "origin_finding_id": item.origin_finding_id or item.id,
                "disposition": FindingDisposition.ACTIVE,
                "disposition_reason": reason,
            }
        )

    ledger_by_id: dict[str, ReviewFinding] = {}
    for item in blocking_ledger:
        ledger_by_id[item.id] = item
        if item.origin_finding_id:
            ledger_by_id.setdefault(item.origin_finding_id, item)

    resolved_ids, parse_err = _extract_result_resolved_ids(
        raw_result, allow_implicit_mock_closure=allow_implicit_mock_closure
    )
    if parse_err is not None:
        err = (
            f"Follow-up review protocol violation: {parse_err}; "
            f"preserving all {len(blocking_ledger)} open blocker(s)."
        )
        return [_retain_item(item, err) for item in blocking_ledger], [], [], err

    resolved_set: set[str] = set()
    if resolved_ids is not None:
        for fid in resolved_ids:
            if fid not in ledger_by_id:
                err = (
                    f"Follow-up review protocol violation: unknown resolved_finding_id {fid!r} "
                    f"not in prior blocking findings; preserving all {len(blocking_ledger)} "
                    "open blocker(s)."
                )
                return [_retain_item(item, err) for item in blocking_ledger], [], [], err
            resolved_set.add(fid)

    reemitted_by_ledger_id: dict[str, ReviewFinding] = {}
    new_findings: list[ReviewFinding] = []
    for finding in raw_result.findings:
        origin_id = (finding.origin_finding_id or "").strip()
        target_prior = ledger_by_id.get(origin_id) if origin_id else None
        if (
            target_prior is not None
            and finding.severity.blocks_merge
            and _paths_consistent(target_prior.file_path, finding.file_path)
        ):
            reemitted_by_ledger_id.setdefault(target_prior.id, finding)
            continue
        # Strip unknown/spoofed origin_finding_id so it cannot bypass incremental scope.
        if finding.origin_finding_id:
            new_findings.append(finding.model_copy(update={"origin_finding_id": None}))
        else:
            new_findings.append(finding)

    # For uneditable MockRunner tests that return plain findings_by_round without JSON/resolved IDs.
    if resolved_ids is None:
        reemitted_fps = {
            normalize_finding_fingerprint(f) for f in raw_result.findings if f.severity.blocks_merge
        }
        retained_mock: list[ReviewFinding] = []
        closed_mock: list[str] = []
        for item in blocking_ledger:
            if item.id in reemitted_by_ledger_id:
                reem = reemitted_by_ledger_id[item.id]
                retained_mock.append(
                    reem.model_copy(
                        update={
                            "round_num": round_num,
                            "origin_finding_id": item.origin_finding_id or item.id,
                            "disposition": FindingDisposition.ACTIVE,
                        }
                    )
                )
            elif normalize_finding_fingerprint(item) in reemitted_fps:
                retained_mock.append(
                    _retain_item(
                        item,
                        f"Retained unresolved prior finding ({item.id}): "
                        f"still reported in round {round_num}.",
                    )
                )
            else:
                closed_mock.append(item.id)
        return retained_mock, new_findings, closed_mock, None

    retained: list[ReviewFinding] = []
    closed_ids: list[str] = []
    for item in blocking_ledger:
        item_keys = {item.id} | ({item.origin_finding_id} if item.origin_finding_id else set())
        claimed_resolved = bool(item_keys & resolved_set)
        reemitted = reemitted_by_ledger_id.get(item.id)

        if reemitted is not None:
            if claimed_resolved:
                reason = (
                    f"Retained unresolved prior finding ({item.id}): conflicting closure "
                    "(listed in resolved_finding_ids while still reported as blocking)."
                )
                retained.append(_retain_item(item, reason))
            else:
                retained.append(
                    reemitted.model_copy(
                        update={
                            "round_num": round_num,
                            "origin_finding_id": item.origin_finding_id or item.id,
                            "disposition": FindingDisposition.ACTIVE,
                        }
                    )
                )
            continue

        if claimed_resolved:
            closed_ids.append(item.id)
            continue

        reason = (
            f"Retained unresolved prior finding ({item.id}): omitted from Round {round_num} "
            "resolved_finding_ids."
        )
        retained.append(_retain_item(item, reason))

    return retained, new_findings, closed_ids, None


def _has_sufficient_evidence(finding: ReviewFinding) -> bool:
    """Return True if finding supplies a non-empty `evidence_trace` or explicit `file:line`."""
    if finding.evidence_trace.strip():
        return True
    norm_path = _normalize_rel_path(finding.file_path)
    return norm_path is not None and finding.line is not None


def _downgrade_missing_evidence(finding: ReviewFinding) -> ReviewFinding:
    """Downgrade an in-scope blocking finding lacking evidence without mislabeling out-of-scope."""
    return finding.model_copy(
        update={
            "severity": FindingSeverity.MINOR,
            "original_severity": finding.original_severity or finding.severity,
            "disposition": FindingDisposition.ACTIVE,
            "disposition_reason": _MISSING_EVIDENCE_REASON,
        }
    )


def ground_candidate_blocking_findings(
    findings: list[ReviewFinding],
    *,
    sandbox: WorkspaceSandbox | None,
    worktree_path: Path | None,
    head_sha: str,
    base_sha: str,
    prev_head_sha: str | None = None,
    diff_text: str = "",
    allow_worktree_head: bool | None = None,
) -> tuple[list[ReviewFinding], list[str]]:
    """Run cheap deterministic file-existence and line-bound validation on blocking findings.

    Verifies cited `file_path` exists in the pinned tree/worktree (without brittle verbatim
    quote matching) and appends a non-downgrading warning when cited `line` exceeds file length.
    """
    processed: list[ReviewFinding] = []
    checked = 0
    downgraded = 0
    warned = 0
    use_worktree_head = (
        allow_worktree_head
        if allow_worktree_head is not None
        else _head_matches_worktree(sandbox, worktree_path, head_sha)
    )
    synthetic_diff_paths: set[str] = set()
    if base_sha == head_sha and diff_text.strip():
        for diff_path, _chunk in split_unified_diff_by_file(diff_text):
            norm_dp = _normalize_rel_path(diff_path)
            if norm_dp:
                synthetic_diff_paths.add(norm_dp)

    for finding in findings:
        if finding.disposition != FindingDisposition.ACTIVE or not finding.severity.blocks_merge:
            processed.append(finding)
            continue

        checked += 1
        norm_path = _normalize_rel_path(finding.file_path)
        if norm_path is None:
            processed.append(finding)
            continue

        lines: list[str] | None = None
        verifiable = False
        seen_refs: set[str] = set()
        for idx, ref in enumerate((head_sha, prev_head_sha, base_sha)):
            if not ref or ref in seen_refs:
                continue
            seen_refs.add(ref)
            cand_lines, cand_verifiable = _read_candidate_file_lines(
                sandbox,
                worktree_path,
                ref,
                norm_path,
                prefer_worktree=use_worktree_head and idx == 0,
            )
            verifiable = verifiable or cand_verifiable
            if cand_lines is not None:
                lines = cand_lines
                break

        if lines is None and verifiable:
            if norm_path in synthetic_diff_paths:
                processed.append(finding)
                continue
            downgraded += 1
            processed.append(
                finding.model_copy(
                    update={
                        "severity": FindingSeverity.MINOR,
                        "original_severity": finding.original_severity or finding.severity,
                        "disposition": FindingDisposition.ACTIVE,
                        "disposition_reason": (
                            f"{_DETERMINISTIC_GROUNDING_FAILURE_PREFIX}"
                            f"cited file {norm_path!r} does not exist at head ({head_sha[:8]}) "
                            f"or base ({base_sha[:8]})."
                        ),
                    }
                )
            )
            continue

        if lines is not None and finding.line is not None and finding.line > len(lines):
            warned += 1
            warn_note = (
                f"{_DETERMINISTIC_GROUNDING_WARNING_PREFIX}"
                f"cited line {finding.line} exceeds {norm_path} ({len(lines)} lines)."
            )
            existing_reason = finding.disposition_reason.strip()
            combined_reason = (
                f"{existing_reason} {warn_note}".strip() if existing_reason else warn_note
            )
            processed.append(finding.model_copy(update={"disposition_reason": combined_reason}))
            continue

        processed.append(finding)

    logs: list[str] = []
    if checked > 0:
        logs.append(
            f"[Deterministic Grounding] Checked {checked} candidate blocking finding(s): "
            f"{checked - downgraded - warned} grounded, {warned} line-bound warning(s), "
            f"{downgraded} downgraded."
        )
    return processed, logs


def enforce_evidence_requirement(findings: list[ReviewFinding]) -> list[ReviewFinding]:
    """Deterministically downgrade blocking findings lacking both evidence_trace and file:line."""
    processed: list[ReviewFinding] = []
    for finding in findings:
        if finding.severity.blocks_merge and not _has_sufficient_evidence(finding):
            processed.append(_downgrade_missing_evidence(finding))
        else:
            processed.append(finding)
    return processed


def _paths_consistent(path_a: str | None, path_b: str | None) -> bool:
    norm_a = _normalize_rel_path(path_a) or ""
    norm_b = _normalize_rel_path(path_b) or ""
    if not norm_a or not norm_b:
        return True
    return norm_a == norm_b


def enforce_frozen_delta_scope(
    findings: list[ReviewFinding],
    *,
    ledger: Sequence[ReviewFinding],
    delta_changed_files: Sequence[str],
    require_evidence_trace: bool = False,
) -> list[ReviewFinding]:
    """Enforce deterministic scoped follow-up rules on Round >= 1 review findings.

    Keeps a blocking finding active ONLY when:
    (a) It explicitly attributes an open prior blocking finding via `origin_finding_id`
        with a consistent case-sensitive normalized path; OR
    (b) Its case-sensitive normalized `file_path` is in `delta_changed_files`.

    Spoofed/unknown `origin_finding_id` values are stripped and never bypass delta scope.
    Untouched-file and unattributed fileless blocking findings are deterministically
    downgraded to `MINOR` with `FindingDisposition.DOWNGRADED_OUT_OF_SCOPE`.
    """
    delta_files: set[str] = {
        norm for raw in delta_changed_files if (norm := _normalize_rel_path(raw)) is not None
    }
    blocking_ledger = [
        item
        for item in ledger
        if item.disposition == FindingDisposition.ACTIVE and item.severity.blocks_merge
    ]
    ledger_by_id: dict[str, ReviewFinding] = {}
    for item in blocking_ledger:
        ledger_by_id[item.id] = item
        if item.origin_finding_id:
            ledger_by_id.setdefault(item.origin_finding_id, item)

    processed: list[ReviewFinding] = []
    for finding in findings:
        if not finding.severity.blocks_merge:
            processed.append(finding)
            continue

        origin_id = (finding.origin_finding_id or "").strip()
        origin_target = ledger_by_id.get(origin_id) if origin_id else None
        matched_by_verified_id = origin_target is not None and _paths_consistent(
            origin_target.file_path, finding.file_path
        )

        candidate = finding
        had_invalid_origin = bool(origin_id) and not matched_by_verified_id
        if had_invalid_origin:
            candidate = candidate.model_copy(update={"origin_finding_id": None})

        norm_path = _normalize_rel_path(candidate.file_path)
        in_delta = norm_path is not None and norm_path in delta_files

        if not (matched_by_verified_id or in_delta):
            spoof_note = " (invalid origin_finding_id stripped)" if had_invalid_origin else ""
            reason = (
                f"Out-of-scope blocking finding on untouched file '{norm_path}' during "
                f"scoped follow-up review (not in delta_changed_files){spoof_note}."
                if norm_path is not None
                else (
                    "Out-of-scope fileless blocking finding during scoped follow-up review "
                    f"(not attributed to an open prior finding){spoof_note}."
                )
            )
            processed.append(
                candidate.model_copy(
                    update={
                        "severity": FindingSeverity.MINOR,
                        "original_severity": candidate.original_severity or candidate.severity,
                        "disposition": FindingDisposition.DOWNGRADED_OUT_OF_SCOPE,
                        "disposition_reason": reason,
                    }
                )
            )
            continue

        if require_evidence_trace and not _has_sufficient_evidence(candidate):
            processed.append(_downgrade_missing_evidence(candidate))
            continue

        processed.append(candidate)

    return processed


def _matches_origin_id(earlier: ReviewFinding, later: ReviewFinding) -> bool:
    later_origin = (later.origin_finding_id or "").strip()
    if not later_origin:
        return False
    if not _paths_consistent(earlier.file_path, later.file_path):
        return False
    if later_origin == earlier.id:
        return True
    earlier_origin = (earlier.origin_finding_id or "").strip()
    return bool(earlier_origin and earlier_origin == later_origin)


def _compute_delta_similarity(earlier: ReviewFinding, later: ReviewFinding) -> float:
    path_a = _normalize_rel_path(earlier.file_path) or ""
    path_b = _normalize_rel_path(later.file_path) or ""
    both_have_path = bool(path_a and path_b)
    same_path = path_a == path_b
    if both_have_path and not same_path:
        return 0.0

    same_category = earlier.category.strip().lower() == later.category.strip().lower()
    title_a = " ".join(earlier.title.strip().lower().split())
    title_b = " ".join(later.title.strip().lower().split())
    if title_a and title_a == title_b:
        if same_path and same_category:
            return 0.98
        if same_path:
            return 0.90
        return 0.75 if same_category else 0.0

    shared, overlap_coeff, jaccard = _title_overlap_metrics(earlier.title, later.title)
    if shared == 0:
        return 0.0

    if same_path and both_have_path:
        if same_category:
            if shared >= 2 or overlap_coeff >= 0.4 or jaccard >= 0.3:
                return 0.5 + 0.4 * max(overlap_coeff, jaccard)
            if (
                earlier.line is not None
                and later.line is not None
                and abs(earlier.line - later.line) <= 15
            ):
                return 0.55
            return 0.0
        # Cross-category fallback requires stronger overlap on the same file
        if overlap_coeff >= 0.6 or jaccard >= 0.5:
            return 0.45 + 0.35 * max(overlap_coeff, jaccard)
        return 0.0

    # Fileless findings require same category and stronger title overlap
    if same_category and shared >= 2 and jaccard >= 0.5:
        return 0.45 + 0.3 * jaccard
    return 0.0


def annotate_finding_deltas(
    findings_by_round: Mapping[int, Sequence[ReviewFinding]],
) -> dict[int, list[ReviewFinding]]:
    """Compute authoritative `FindingDelta` and `previous_severity` across review rounds.

    - Filtered findings (`DOWNGRADED_OUT_OF_SCOPE`, `REFUTED_BY_VERIFIER`) remain unannotated
      (`delta=None`, `previous_severity=None`) and are excluded from cross-round matching.
    - Pass 1 performs monotonic 1-to-1 matching on verified `origin_finding_id` (most recent
      earlier round first, deduplicating claimed `prev` IDs).
    - Pass 2 performs deterministic greedy 1-to-1 fallback matching using Unicode/CJK-safe
      title tokenization, normalized file paths, and line proximity.
    - Severity comparison compares each finding ONLY against its immediate matched ancestor
      (`prev_match.severity`) so 3-round downgrade-then-escalate transitions report accurate
      per-round deltas (`OPEN` -> `RECURRED` -> `ESCALATED` with exact `previous_severity`).
    """
    if not findings_by_round:
        return {}

    all_rounds = sorted(findings_by_round.keys())
    active_by_round: dict[int, list[ReviewFinding]] = {}
    for round_num in all_rounds:
        active_by_round[round_num] = [
            item
            for item in findings_by_round[round_num]
            if item.disposition not in _FILTERED_DISPOSITIONS
        ]

    prev_match_by_id: dict[str, ReviewFinding] = {}
    next_match_by_id: dict[str, ReviewFinding] = {}

    for idx in range(1, len(all_rounds)):
        curr_round = all_rounds[idx]
        curr_findings = active_by_round[curr_round]
        if not curr_findings:
            continue

        earlier_rounds = list(reversed(all_rounds[:idx]))
        used_prev_ids: set[str] = set()

        # Pass 1: monotonic 1-to-1 exact origin_finding_id matching (most recent round first)
        for curr in curr_findings:
            matched: ReviewFinding | None = None
            for prev_round in earlier_rounds:
                for prev in active_by_round[prev_round]:
                    if prev.id in used_prev_ids or prev.id in next_match_by_id:
                        continue
                    if _matches_origin_id(prev, curr):
                        matched = prev
                        break
                if matched is not None:
                    break
            if matched is not None:
                prev_match_by_id[curr.id] = matched
                used_prev_ids.add(matched.id)
                next_match_by_id.setdefault(matched.id, curr)

        # Pass 2: deterministic 1-to-1 Unicode-safe similarity fallback
        candidates: list[tuple[float, int, int, int, ReviewFinding, ReviewFinding]] = []
        for curr_idx, curr in enumerate(curr_findings):
            if curr.id in prev_match_by_id:
                continue
            for r_dist, prev_round in enumerate(earlier_rounds):
                for prev_idx, prev in enumerate(active_by_round[prev_round]):
                    if prev.id in used_prev_ids or prev.id in next_match_by_id:
                        continue
                    score = _compute_delta_similarity(prev, curr)
                    if score > 0.0:
                        candidates.append((-score, r_dist, prev_idx, curr_idx, prev, curr))

        candidates.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
        for _neg_score, _r_dist, _prev_idx, _curr_idx, prev, curr in candidates:
            if (
                curr.id in prev_match_by_id
                or prev.id in used_prev_ids
                or prev.id in next_match_by_id
            ):
                continue
            prev_match_by_id[curr.id] = prev
            used_prev_ids.add(prev.id)
            next_match_by_id.setdefault(prev.id, curr)

    annotated: dict[int, list[ReviewFinding]] = {}
    for round_num in all_rounds:
        has_subsequent_round = any(r > round_num for r in all_rounds)
        round_out: list[ReviewFinding] = []
        for finding in findings_by_round[round_num]:
            if finding.disposition in _FILTERED_DISPOSITIONS:
                round_out.append(
                    finding.model_copy(update={"delta": None, "previous_severity": None})
                )
                continue

            prev_match = prev_match_by_id.get(finding.id)
            next_match = next_match_by_id.get(finding.id)
            prev_severity = prev_match.severity if prev_match is not None else None

            if has_subsequent_round and next_match is None:
                delta = FindingDelta.FIXED
            elif prev_match is not None:
                if _SEVERITY_RANK[finding.severity] > _SEVERITY_RANK[prev_match.severity]:
                    delta = FindingDelta.ESCALATED
                else:
                    delta = FindingDelta.RECURRED
            elif round_num > all_rounds[0]:
                delta = FindingDelta.NEW
            else:
                delta = FindingDelta.OPEN

            round_out.append(
                finding.model_copy(update={"delta": delta, "previous_severity": prev_severity})
            )
        annotated[round_num] = round_out

    return annotated


def evaluate_convergence_progress(
    round_blocking_counts: list[int],
    round_fingerprints: list[set[str]],
    *,
    max_stagnant_rounds: int = 1,
    round_prior_ledger_closed: Sequence[bool] | None = None,
) -> tuple[bool, str]:
    """Guard against exact blocking-set repeats and A->B->A oscillation; warn on count stagnation.

    Legitimate multi-defect progress such as `{A, B} -> {B, C}` returns `(True, warning)` so
    the loop continues within `max_autofix_rounds` rather than tripping a false stagnation pause.
    """
    _ = (max_stagnant_rounds, round_prior_ledger_closed)
    if len(round_blocking_counts) < 2 or round_blocking_counts[-1] == 0:
        return True, ""

    if len(round_fingerprints) >= 2:
        latest_idx = len(round_fingerprints) - 1
        latest_fps = round_fingerprints[latest_idx]
        if latest_fps:
            for prev_idx, prev_fps in enumerate(round_fingerprints[:latest_idx]):
                if prev_fps == latest_fps:
                    return (
                        False,
                        (
                            f"Convergence guard tripped: identical blocking finding set "
                            f"({len(latest_fps)} finding(s)) repeated between round "
                            f"{prev_idx} and round {latest_idx}."
                        ),
                    )
            if latest_idx >= 2:
                earlier_fps: set[str] = set().union(*round_fingerprints[: latest_idx - 1])
                reappeared = (latest_fps & earlier_fps) - round_fingerprints[latest_idx - 1]
                if reappeared:
                    return (
                        False,
                        (
                            f"Convergence guard tripped: ping-pong oscillation detected "
                            f"({len(reappeared)} previously resolved finding(s) reappeared "
                            f"in round {latest_idx})."
                        ),
                    )

    if round_blocking_counts[-2] > 0 and round_blocking_counts[-1] >= round_blocking_counts[-2]:
        trajectory = " -> ".join(str(count) for count in round_blocking_counts)
        return (
            True,
            (
                f"Warning: blocking finding count did not decrease ({trajectory}); "
                "continuing within autofix budget."
            ),
        )

    return True, ""


def _acquire_semaphore_cancellable(
    semaphore: threading.Semaphore,
    stop_event: threading.Event | None,
    *,
    poll_interval: float = _SEMAPHORE_POLL_SEC,
) -> None:
    """Acquire `semaphore` with bounded polling so `stop_event` cancels without deadlocking."""
    while True:
        if stop_event is not None and stop_event.is_set():
            raise RuntimeError("Independent review cancelled")
        if semaphore.acquire(timeout=poll_interval):
            if stop_event is not None and stop_event.is_set():
                semaphore.release()
                raise RuntimeError("Independent review cancelled")
            return


class ReviewOrchestrator:
    """Composable control-plane orchestrator for epistemically isolated, convergent reviews."""

    def __init__(
        self,
        *,
        sandbox: WorkspaceSandbox,
        runner: AgentRunner,
        skeptic_verifier_runner: AgentRunner | None = None,
        policy: ReviewPolicyConfig | None = None,
        review_timeout_sec: int | None = None,
        agent_call_semaphore: threading.Semaphore | None = None,
    ) -> None:
        self.sandbox = sandbox
        self.runner = runner
        self.skeptic_verifier_runner = skeptic_verifier_runner
        # Reconcile cleanly with `ReviewPolicyConfig`'s default `skeptic_verifier_mode="auto"`,
        # which runs LLM Skeptic only when verifier identity is genuinely heterogeneous.
        self.policy = policy or ReviewPolicyConfig()
        self.review_timeout_sec = review_timeout_sec
        self.agent_call_semaphore = agent_call_semaphore

    def _merge_incremental_boundary_evidence(
        self,
        *,
        spec: SpecContract,
        worktree_path: Path,
        head_sha: str,
        prev_head_sha: str | None,
        boundary_check: PathBoundaryCheck | None,
        test_integrity_mode: TestIntegrityMode,
        delta_manifest: Sequence[DiffManifestEntry] | None = None,
        delta_changed_files: Sequence[str] = (),
    ) -> tuple[PathBoundaryCheck | None, list[DiffManifestEntry]]:
        """Merge `prev_head_sha..head_sha` test-weakening signals into whole-candidate evidence."""
        delta = (
            list(delta_manifest)
            if delta_manifest is not None
            else (
                self._resolve_pinned_manifest(
                    worktree_path=worktree_path, from_sha=prev_head_sha, to_sha=head_sha
                )
                if prev_head_sha
                else []
            )
        )
        status_by_path: dict[str, FileChangeKind] = {}
        for entry in delta:
            norm = _normalize_rel_path(entry.path)
            if not norm:
                continue
            code = entry.change_kind[:1].upper()
            status_by_path[norm] = (
                FileChangeKind.ADDED
                if code == "A"
                else FileChangeKind.DELETED
                if code == "D"
                else FileChangeKind.MODIFIED
            )
        for raw in delta_changed_files:
            norm = _normalize_rel_path(raw)
            if norm and norm not in status_by_path:
                status_by_path[norm] = FileChangeKind.MODIFIED
        if not status_by_path:
            return boundary_check, delta

        delta_paths = sorted(status_by_path)
        policy = self._resolve_boundary_policy().model_copy(
            update={"test_integrity_mode": test_integrity_mode}
        )
        incremental = evaluate_path_boundaries(
            changed_files=delta_paths,
            protected_paths=[],
            allowed_paths=spec.allowed_paths,
            authorized_protected_paths=spec.authorized_protected_paths,
            file_statuses=[
                ChangedFileStatus(path=path, change_kind=status_by_path[path])
                for path in delta_paths
            ],
            boundary_policy=policy,
        )
        if boundary_check is None:
            return (
                PathBoundaryCheck(
                    passed=True,
                    changed_files=incremental.changed_files,
                    file_statuses=incremental.file_statuses,
                    advisory_outside_allowed=incremental.advisory_outside_allowed,
                    added_test_files=incremental.added_test_files,
                    modified_or_deleted_test_files=incremental.modified_or_deleted_test_files,
                    verification_control_files=incremental.verification_control_files,
                ),
                delta,
            )

        # Preserve whole-candidate boundary evidence while surfacing tests added in an earlier
        # round and weakened/deleted in this round, without re-flagging granted paths.
        cum_evaluated = {
            norm
            for item in boundary_check.changed_files
            if (norm := _normalize_rel_path(item)) is not None
        }
        new_advisory = [
            path for path in incremental.advisory_outside_allowed if path not in cum_evaluated
        ]
        evidence = boundary_check.model_copy(
            update={
                "modified_or_deleted_test_files": sorted(
                    set(boundary_check.modified_or_deleted_test_files)
                    | set(incremental.modified_or_deleted_test_files)
                ),
                "verification_control_files": sorted(
                    set(boundary_check.verification_control_files)
                    | set(incremental.verification_control_files)
                ),
                "advisory_outside_allowed": sorted(
                    set(boundary_check.advisory_outside_allowed) | set(new_advisory)
                ),
            }
        )
        return evidence, delta

    def council_invoker(
        self,
        *,
        spec: SpecContract,
        worktree_path: Path,
        head_sha: str,
        boundary_check: PathBoundaryCheck | None,
        test_integrity_mode: TestIntegrityMode,
        prev_head_sha: str | None,
        delivered: threading.Event | None = None,
        delta_diff_text: str | None = None,
    ) -> Callable[..., ReviewResult]:
        """Bind identical engine evidence to every seat, including retries and failover."""
        evidence, delta = self._merge_incremental_boundary_evidence(
            spec=spec,
            worktree_path=worktree_path,
            head_sha=head_sha,
            prev_head_sha=prev_head_sha,
            boundary_check=boundary_check,
            test_integrity_mode=test_integrity_mode,
        )

        if delta_diff_text is None and prev_head_sha:
            delta_diff_text, _ = self.sandbox.get_diff_between(
                worktree_path, prev_head_sha, head_sha
            )

        def invoke(
            runner: AgentRunner,
            request: ReviewRequest,
            *,
            stop_event: threading.Event | None = None,
        ) -> ReviewResult:
            bound = request.model_copy(
                update={
                    "boundary_check": evidence.model_copy(deep=True)
                    if evidence is not None
                    else None,
                    "test_integrity_mode": test_integrity_mode,
                    "prev_head_sha": prev_head_sha,
                    "delta_diff_text": delta_diff_text or "",
                    "delta_diff_manifest": list(delta),
                    "delta_changed_files": [entry.path for entry in delta],
                }
            )
            result = self._invoke_review_once(runner, bound, stop_event=stop_event)
            if delivered is not None and bound.boundary_check is not None:
                delivered.set()
            return result

        return invoke

    def _invoke_review_once(
        self,
        runner: AgentRunner,
        request: ReviewRequest,
        *,
        stop_event: threading.Event | None = None,
    ) -> ReviewResult:
        """Invoke `runner.run_review` exactly once (single-attempt, no retry/semaphore loop)."""
        sub_stop = resolve_subprocess_stop_event(stop_event)
        if sub_stop is not None and sub_stop.is_set():
            raise RuntimeError("Independent review cancelled")
        accepts_stop = False
        if sub_stop is not None:
            try:
                sig = inspect.signature(runner.run_review)
                accepts_stop = "stop_event" in sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                )
            except (TypeError, ValueError):
                accepts_stop = False
        if accepts_stop and sub_stop is not None:
            return runner.run_review(request, stop_event=sub_stop)
        return runner.run_review(request)

    def _invoke_review(
        self,
        runner: AgentRunner,
        request: ReviewRequest,
        *,
        stop_event: threading.Event | None = None,
        retry_transient: bool = True,
    ) -> ReviewResult:
        """Invoke the runner with a shared slot and no retries for Council Judge batches."""
        sub_stop = resolve_subprocess_stop_event(stop_event)

        # Release the shared agent slot while this individual call backs off.
        wait_event = sub_stop if sub_stop is not None else threading.Event()
        delays = iter(_REVIEW_RETRY_DELAYS if retry_transient else ())
        while True:
            try:
                if self.agent_call_semaphore is None:
                    return self._invoke_review_once(runner, request, stop_event=sub_stop)
                _acquire_semaphore_cancellable(self.agent_call_semaphore, sub_stop)
                try:
                    return self._invoke_review_once(runner, request, stop_event=sub_stop)
                finally:
                    self.agent_call_semaphore.release()
            except TransientRunnerError:
                delay = next(delays, None)
                if delay is None:
                    raise
                if wait_event.is_set() or wait_event.wait(delay):
                    raise RuntimeError("Independent review cancelled") from None

    def _resolve_skeptic_identities(
        self,
        *,
        spec: SpecContract | None,
        policy: ReviewPolicyConfig,
        verifier_runner: AgentRunner,
    ) -> tuple[
        EffectiveRunnerIdentity,
        EffectiveRunnerIdentity,
        str | None,
        ReasoningEffort | None,
        RunnerRelation,
    ]:
        """Resolve effective reviewer & verifier identities, request flags, and relation."""
        from forgecruise.engine._helpers import (
            classify_runner_identity_relation,
            infer_runner_default_model,
            infer_runner_kind,
            resolve_effective_runner_identity_for_instance,
        )

        spec_review_model = spec.review_model if spec is not None else None
        spec_review_effort = spec.review_effort if spec is not None else None

        reviewer_identity = resolve_effective_runner_identity_for_instance(
            self.runner,
            requested_model=spec_review_model,
            source="spec.review_model",
        )
        verifier_kind = infer_runner_kind(verifier_runner)
        same_runner_kind = verifier_kind == reviewer_identity.runner_kind
        verifier_ctor_model = infer_runner_default_model(verifier_runner)
        reviewer_ctor_model = infer_runner_default_model(self.runner)

        if policy.skeptic_verifier_model is not None:
            skeptic_model: str | None = policy.skeptic_verifier_model
            verifier_identity = resolve_effective_runner_identity_for_instance(
                verifier_runner,
                requested_model=skeptic_model,
                source="review_policy.skeptic_verifier_model",
            )
        elif self.skeptic_verifier_runner is None or (
            same_runner_kind
            and verifier_ctor_model == reviewer_ctor_model
            and spec_review_model is not None
        ):
            skeptic_model = spec_review_model
            verifier_identity = resolve_effective_runner_identity_for_instance(
                verifier_runner,
                requested_model=skeptic_model,
                source="inherited_review_model",
            )
        else:
            skeptic_model = None
            verifier_identity = resolve_effective_runner_identity_for_instance(
                verifier_runner,
                requested_model=None,
                source="runner_default",
            )

        if policy.skeptic_verifier_effort is not None:
            skeptic_effort: ReasoningEffort | None = policy.skeptic_verifier_effort
        elif self.skeptic_verifier_runner is None or (
            same_runner_kind
            and getattr(verifier_runner, "effort", None) == getattr(self.runner, "effort", None)
        ):
            skeptic_effort = spec_review_effort
        else:
            skeptic_effort = None

        relation = classify_runner_identity_relation(reviewer_identity, verifier_identity)
        return reviewer_identity, verifier_identity, skeptic_model, skeptic_effort, relation

    def _select_skeptic_candidates(
        self,
        findings: list[ReviewFinding],
        *,
        policy: ReviewPolicyConfig,
        verifier_runner: AgentRunner,
        spec: SpecContract | None = None,
        relation: RunnerRelation | None = None,
    ) -> list[ReviewFinding]:
        mode = policy.skeptic_verifier_mode
        if mode == "off":
            return []
        if mode == "all":
            candidates = [
                item for item in findings if item.disposition == FindingDisposition.ACTIVE
            ]
        else:
            candidates = [
                item
                for item in findings
                if item.disposition == FindingDisposition.ACTIVE and item.severity.blocks_merge
            ]
        if not candidates:
            return []
        if mode == "auto":
            from forgecruise.engine._helpers import infer_runner_kind

            if (
                isinstance(verifier_runner, MockRunner)
                or infer_runner_kind(verifier_runner) == "mock"
            ):
                return []
            resolved_relation = relation
            if resolved_relation is None:
                _, _, _, _, resolved_relation = self._resolve_skeptic_identities(
                    spec=spec,
                    policy=policy,
                    verifier_runner=verifier_runner,
                )
            if resolved_relation not in {"heterogeneous_runner", "heterogeneous_model"}:
                return []
            return candidates
        # Explicit "blocking_only" or "all" operator overrides run even for MockRunner / same-model.
        return candidates

    def _assign_stage_round_ids(
        self,
        findings: Sequence[ReviewFinding],
        *,
        run_id: str,
        round_num: int,
        stage: str | None,
        start_index: int = 1,
    ) -> list[ReviewFinding]:
        """Assign deterministic stage/round finding IDs before Skeptic dispatch."""
        prefix = f"{run_id}-{stage}-r{round_num}" if stage else f"{run_id}-r{round_num}"
        return [
            item.model_copy(
                update={
                    "id": f"{prefix}-f{idx}",
                    "run_id": run_id,
                    "round_num": round_num,
                }
            )
            for idx, item in enumerate(findings, start=start_index)
        ]

    def _dedupe_new_findings(
        self,
        new_findings: Sequence[ReviewFinding],
        *,
        retained_ledger: Sequence[ReviewFinding],
    ) -> list[ReviewFinding]:
        """Deduplicate newly discovered findings without ever dropping retained ledger items."""
        deduped: list[ReviewFinding] = []
        for finding in new_findings:
            if any(_findings_are_duplicates(retained, finding) for retained in retained_ledger):
                continue
            matched_idx: int | None = None
            for idx, existing in enumerate(deduped):
                if _findings_are_duplicates(existing, finding):
                    matched_idx = idx
                    break
            if matched_idx is not None:
                deduped[matched_idx] = _merge_two_findings(deduped[matched_idx], finding)
            else:
                deduped.append(finding)
        return deduped

    def _run_readonly_review_call(
        self,
        runner: AgentRunner,
        request: ReviewRequest,
        *,
        worktree_path: Path,
        round_num: int,
        label: str,
        stop_event: threading.Event | None = None,
    ) -> ReviewResult:
        """Invoke a read-only review call with worktree snapshot immutability verification."""
        before_snapshot = self.sandbox.snapshot_worktree_state(worktree_path)
        call_exc: Exception | None = None
        result: ReviewResult | None = None
        try:
            result = self._invoke_review(runner, request, stop_event=stop_event)
        except Exception as exc:
            call_exc = exc

        after_snapshot = self.sandbox.snapshot_worktree_state(worktree_path)
        assert_readonly_worktree_unchanged(
            before_snapshot,
            after_snapshot,
            label=label,
            round_num=round_num,
            cause=call_exc,
        )
        if call_exc is not None:
            raise call_exc
        assert result is not None
        return result

    def _resolve_pinned_manifest(
        self,
        *,
        worktree_path: Path,
        from_sha: str,
        to_sha: str | None,
    ) -> list[DiffManifestEntry]:
        """Fetch native hook-disabled `--raw -z` / `--numstat -z` manifest when supported."""
        getter = getattr(self.sandbox, "get_diff_manifest", None)
        if not callable(getter):
            return []
        return list(getter(worktree_path, from_sha, to_sha))

    def _resolve_boundary_policy(self) -> BoundaryPolicyConfig:
        raw = getattr(self.sandbox, "boundary_policy", None)
        if isinstance(raw, BoundaryPolicyConfig):
            return raw
        return BoundaryPolicyConfig()

    def _resolve_working_tree_scope(
        self,
        *,
        worktree_path: Path,
        head_sha: str,
        include_working_tree: bool | None,
    ) -> tuple[bool, list[str]]:
        """Explicitly distinguish dirty working-tree review from committed two-SHA review."""
        if include_working_tree is not True:
            return False, []
        inspect_wt = getattr(self.sandbox, "inspect_working_tree_changes", None)
        if callable(inspect_wt):
            raw = inspect_wt(worktree_path)
            if isinstance(raw, tuple) and len(raw) == 2:
                _dirty, untracked = raw
                return True, list(untracked)
        return True, []

    def _build_council_judge_bindings(
        self,
        *,
        spec: SpecContract,
        active_policy: ReviewPolicyConfig,
        council_member_targets: Sequence[BoundCouncilTarget],
        council_result: CouncilExecutionResult | None,
    ) -> tuple[list[_JudgeBinding], bool]:
        """Build ordered headless Judge bindings: explicit verifier first, then bound members.

        Returns `(bindings, skipped_mock_only)` where `skipped_mock_only` is True when at least
        one candidate binding was skipped solely because `mode == "auto"` excludes `MockRunner`.
        """
        from forgecruise.ade.orca import OrcaAgentRunner
        from forgecruise.council import _bind_runner_without_ctor_leakage
        from forgecruise.engine._helpers import _clean_optional_model, infer_runner_kind

        mode = active_policy.skeptic_verifier_mode
        bindings: list[_JudgeBinding] = []
        seen_keys: set[tuple[int, str, str | None, str | None]] = set()
        saw_mock_skipped = False

        def _is_headless_allowed(
            runner: Any, declared_kind: str | None = None
        ) -> tuple[bool, bool]:
            if runner is None or isinstance(runner, OrcaAgentRunner):
                return False, False
            actual_kind = infer_runner_kind(runner).strip().lower()
            # A preset cannot turn the primary into a peer of a different kind.
            if actual_kind == "orca" or (
                declared_kind is not None and actual_kind != declared_kind
            ):
                return False, False
            if mode == "auto" and (isinstance(runner, MockRunner) or actual_kind == "mock"):
                return False, True
            return True, False

        has_explicit_verifier = (
            self.skeptic_verifier_runner is not None
            or active_policy.skeptic_verifier_runner is not None
            or active_policy.skeptic_verifier_model is not None
        )
        if has_explicit_verifier:
            verifier_runner = self.skeptic_verifier_runner or self.runner
            allowed, was_mock = _is_headless_allowed(verifier_runner)
            saw_mock_skipped = saw_mock_skipped or was_mock
            if allowed:
                _rev_id, verifier_id, skeptic_model, skeptic_effort, _rel = (
                    self._resolve_skeptic_identities(
                        spec=spec,
                        policy=active_policy,
                        verifier_runner=verifier_runner,
                    )
                )
                key = (
                    id(verifier_runner),
                    verifier_id.runner_kind.strip().lower(),
                    _clean_optional_model(skeptic_model),
                    skeptic_effort.value if skeptic_effort is not None else None,
                )
                if key not in seen_keys:
                    seen_keys.add(key)
                    bindings.append(
                        _JudgeBinding(
                            key=key,
                            runner=verifier_runner,
                            model=skeptic_model,
                            effort=skeptic_effort,
                            identity=verifier_id,
                            source="explicit_verifier",
                        )
                    )

        for target in council_member_targets:
            if target.runner is None:
                continue
            if council_result is not None and _is_target_unavailable_in_council_round(
                target, council_result
            ):
                continue
            declared_kind = target.member.runner_kind.strip().lower()
            allowed, was_mock = _is_headless_allowed(target.runner, declared_kind=declared_kind)
            saw_mock_skipped = saw_mock_skipped or was_mock
            if not allowed:
                continue
            bound_runner = _bind_runner_without_ctor_leakage(target.runner, target.member)
            clean_model = _clean_optional_model(target.member.model)
            member_identity = EffectiveRunnerIdentity(
                runner_kind=declared_kind,
                requested_model=clean_model,
                identity_certainty="known" if clean_model is not None else "unknown",
                source=f"council_member_{target.source}",
            )
            key = (
                id(bound_runner),
                declared_kind,
                clean_model,
                target.member.effort.value if target.member.effort is not None else None,
            )
            if key not in seen_keys:
                seen_keys.add(key)
                bindings.append(
                    _JudgeBinding(
                        key=key,
                        runner=bound_runner,
                        model=clean_model,
                        effort=target.member.effort,
                        identity=member_identity,
                        source=f"council_member_{target.source}",
                    )
                )

        return bindings, (saw_mock_skipped and not bindings)

    def _run_council_judge_pass(
        self,
        grounded_findings: list[ReviewFinding],
        *,
        raw_candidates: list[ReviewFinding],
        grounding_logs: list[str],
        run_id: str,
        spec: SpecContract,
        worktree_path: Path,
        base_sha: str,
        head_sha: str,
        round_num: int,
        stage: str | None,
        diff_text: str,
        changed_files: list[str],
        prev_head_sha: str | None,
        use_delta: bool,
        allow_worktree_head: bool,
        untracked_files: Sequence[str],
        effective_review_timeout: int | None,
        active_policy: ReviewPolicyConfig,
        stop_event: threading.Event | None,
        council_result: CouncilExecutionResult | None,
        council_member_targets: Sequence[BoundCouncilTarget],
        protected_finding_ids: Collection[str],
        delta_diff_text: str = "",
    ) -> tuple[
        list[ReviewFinding],
        list[FindingVerificationVerdict],
        int,
        list[str],
        SkepticExecutionSummary | None,
    ]:
        """Run per-finding all-contributor heterogeneous Council Judge with batch isolation."""
        from forgecruise.engine._helpers import (
            _clean_optional_model,
            resolve_effective_runner_identity_for_instance,
        )

        mode = active_policy.skeptic_verifier_mode
        protected = set(protected_finding_ids)
        logs = list(grounding_logs)

        if mode == "off":
            return (
                grounded_findings,
                [],
                0,
                logs,
                SkepticExecutionSummary(
                    mode=mode,
                    invoked=False,
                    completed=False,
                    candidate_count=len(raw_candidates),
                    confirmed_count=0,
                    refuted_count=0,
                    unchanged_confirmed_count=0,
                    severity_reduced_count=0,
                    unadjudicated_count=len(raw_candidates),
                    skip_reason="mode_off",
                    unadjudicated_finding_ids=[f.id for f in raw_candidates],
                    unadjudicated_reasons={f.id: "mode_off" for f in raw_candidates},
                ),
            )

        candidate_bindings, skipped_mock_only = self._build_council_judge_bindings(
            spec=spec,
            active_policy=active_policy,
            council_member_targets=council_member_targets,
            council_result=council_result,
        )

        fallback_reviewer_id = resolve_effective_runner_identity_for_instance(
            self.runner,
            requested_model=spec.review_model,
            source="delta_attack_reviewer" if council_result is None else "spec.review_model",
        )

        def _contributors_for_finding(finding: ReviewFinding) -> list[EffectiveRunnerIdentity]:
            if council_result is not None:
                raw_pairs = (
                    council_result.contributors_for_findings([finding])
                    or council_result.executed_reviewer_identities
                )
                if raw_pairs:
                    return [
                        EffectiveRunnerIdentity(
                            runner_kind=kind.strip().lower(),
                            requested_model=_clean_optional_model(model),
                            identity_certainty=(
                                "known" if _clean_optional_model(model) is not None else "unknown"
                            ),
                            source="council_seat_executed",
                        )
                        for kind, model in raw_pairs
                    ]
            return [fallback_reviewer_id]

        grouped_bindings: dict[tuple[int, str, str | None, str | None], _JudgeBinding] = {}
        grouped_items: dict[
            tuple[int, str, str | None, str | None], list[tuple[ReviewFinding, RunnerRelation]]
        ] = {}
        unadjudicated_ids: list[str] = []
        unadjudicated_reasons: dict[str, str] = {}
        observed_contributors: list[EffectiveRunnerIdentity] = []
        observed_reject_relations: list[RunnerRelation] = []

        for finding in raw_candidates:
            contributors = _contributors_for_finding(finding)
            for cid in contributors:
                if cid not in observed_contributors:
                    observed_contributors.append(cid)

            chosen_binding: _JudgeBinding | None = None
            chosen_rel: RunnerRelation | None = None
            reject_rels: list[RunnerRelation] = []
            for binding in candidate_bindings:
                ok, rel = _evaluate_binding_independence(binding.identity, contributors)
                if ok:
                    chosen_binding = binding
                    chosen_rel = rel
                    break
                reject_rels.append(rel)

            if chosen_binding is None or chosen_rel is None:
                if skipped_mock_only:
                    reason = "mock_runner"
                elif "same_model" in reject_rels:
                    reason = "same_model"
                    observed_reject_relations.append("same_model")
                elif "unknown_default" in reject_rels:
                    reason = "unknown_default"
                    observed_reject_relations.append("unknown_default")
                else:
                    reason = "no_independent_judge"
                unadjudicated_ids.append(finding.id)
                unadjudicated_reasons[finding.id] = reason
                contrib_desc = ", ".join(
                    f"{c.runner_kind}/{c.requested_model or 'default'}" for c in contributors
                )
                logs.append(
                    f"[Council Judge] Preserved {finding.id} unadjudicated "
                    f"(reason={reason}, contributors=[{contrib_desc}])."
                )
                continue

            grouped_bindings.setdefault(chosen_binding.key, chosen_binding)
            grouped_items.setdefault(chosen_binding.key, []).append((finding, chosen_rel))

        uniform_reviewer_id = observed_contributors[0] if len(observed_contributors) == 1 else None

        if not grouped_items:
            unique_reasons = list(dict.fromkeys(unadjudicated_reasons.values()))
            skip_reason = unique_reasons[0] if len(unique_reasons) == 1 else "no_independent_judge"
            skip_relation: RunnerRelation | None = (
                observed_reject_relations[0]
                if observed_reject_relations and len(set(observed_reject_relations)) == 1
                else None
            )
            single_candidate_ver_id = (
                candidate_bindings[0].identity if len(candidate_bindings) == 1 else None
            )
            return (
                grounded_findings,
                [],
                0,
                logs,
                SkepticExecutionSummary(
                    mode=mode,
                    invoked=False,
                    completed=False,
                    candidate_count=len(raw_candidates),
                    confirmed_count=0,
                    refuted_count=0,
                    unchanged_confirmed_count=0,
                    severity_reduced_count=0,
                    unadjudicated_count=len(unadjudicated_ids),
                    skip_reason=skip_reason,
                    relation=skip_relation,
                    reviewer_identity=uniform_reviewer_id,
                    verifier_identity=single_candidate_ver_id,
                    unadjudicated_finding_ids=unadjudicated_ids,
                    unadjudicated_reasons=unadjudicated_reasons,
                ),
            )

        current_findings = list(grounded_findings)
        all_finding_ids = {item.id for item in current_findings}
        all_accepted_verdicts: list[FindingVerificationVerdict] = []
        verdict_rationales: dict[str, str] = {}
        batch_summaries: list[SkepticBatchSummary] = []
        total_duration_ms = 0
        total_unchanged = 0
        total_reduced = 0
        total_refuted = 0
        mode_only_paths = (
            _mode_only_delta_paths(diff_text) if use_delta and "\nold mode " in diff_text else set()
        )

        for b_key, routed_pairs in grouped_items.items():
            binding = grouped_bindings[b_key]
            batch_candidates = [f for f, _rel in routed_pairs]
            batch_rels = [rel for _f, rel in routed_pairs]
            batch_relation: RunnerRelation | None = (
                batch_rels[0] if len(set(batch_rels)) == 1 else "heterogeneous_model"
            )

            batch_diff, batch_files, missing_context_ids = _extract_skeptic_context_for_findings(
                diff_text,
                batch_candidates,
                fallback_changed_files=changed_files,
                sandbox=self.sandbox,
                worktree_path=worktree_path,
                head_sha=head_sha,
                base_sha=base_sha,
                prev_head_sha=prev_head_sha,
                allow_worktree_head=allow_worktree_head,
                delta_diff_text=delta_diff_text,
            )
            if use_delta:
                # A current blob cannot replace a missing incremental hunk, especially
                # when a fix deletes code introduced after the original base.
                hunks = extract_delta_hunk_lines(batch_diff)
                delta_paths = {_normalize_rel_path(path) for path in changed_files}
                for candidate in batch_candidates:
                    path = _normalize_rel_path(candidate.file_path)
                    if path in delta_paths and (
                        not path or (path not in mode_only_paths and not any(hunks.get(path, ())))
                    ):
                        missing_context_ids.add(candidate.id)
            if missing_context_ids:
                for fid in sorted(missing_context_ids):
                    unadjudicated_ids.append(fid)
                    unadjudicated_reasons[fid] = "missing_context"
                logs.append(
                    "[Council Judge] Preserved "
                    f"{len(missing_context_ids)} candidate(s) without refutation due to "
                    f"unavailable file context ({', '.join(sorted(missing_context_ids))})."
                )

            batch_eligible = [f for f in batch_candidates if f.id not in missing_context_ids]
            if not batch_eligible:
                continue

            submitted_ids = [f.id for f in batch_eligible]
            submitted_id_set = set(submitted_ids)
            judge_label = (
                f"{binding.identity.runner_kind}/{binding.identity.requested_model or 'default'}"
            )

            # Skeptic prompts and their read-only patch files both use diff_text.
            if use_delta:
                batch_diff = f"# Incremental delta {prev_head_sha}..{head_sha}\n{batch_diff}"
            batch_request = ReviewRequest(
                run_id=run_id,
                spec=spec,
                worktree_path=worktree_path,
                base_sha=base_sha,
                head_sha=head_sha,
                round_num=round_num,
                diff_text=batch_diff,
                changed_files=batch_files,
                target_branch=spec.target_branch,
                include_working_tree=allow_worktree_head,
                untracked_files=list(untracked_files) if allow_worktree_head else [],
                review_mode=ReviewMode.SKEPTIC_VERIFY,
                stage=stage,
                prev_head_sha=prev_head_sha,
                prior_findings=batch_eligible,
                timeout_sec=effective_review_timeout,
                model=binding.model,
                effort=binding.effort,
            )

            batch_before = self.sandbox.snapshot_worktree_state(worktree_path)
            batch_exc: Exception | None = None
            batch_result: ReviewResult | None = None
            try:
                batch_result = self._invoke_review(
                    binding.runner, batch_request, stop_event=stop_event, retry_transient=False
                )
            except Exception as exc:
                batch_exc = exc

            batch_after = self.sandbox.snapshot_worktree_state(worktree_path)
            assert_readonly_worktree_unchanged(
                batch_before,
                batch_after,
                label=f"Council Judge ({judge_label})",
                round_num=round_num,
                cause=batch_exc,
            )

            if isinstance(batch_exc, ReadOnlyReviewViolationError):
                raise batch_exc
            immediate = resolve_subprocess_stop_event(stop_event)
            if immediate is not None and immediate.is_set():
                raise RuntimeError("Council Judge review cancelled") from batch_exc

            if batch_exc is not None:
                safe_err = redact_text(str(batch_exc)) or type(batch_exc).__name__
                logs.append(
                    f"[Council Judge ({judge_label})] Fail-safe fallback preserved "
                    f"{len(batch_eligible)} candidate(s) after error: {safe_err}"
                )
                for fid in submitted_ids:
                    unadjudicated_ids.append(fid)
                    unadjudicated_reasons[fid] = "batch_error"
                batch_summaries.append(
                    SkepticBatchSummary(
                        verifier_identity=binding.identity,
                        relation=batch_relation,
                        submitted_finding_ids=submitted_ids,
                        completed=False,
                        unadjudicated_count=len(submitted_ids),
                        error=safe_err,
                    )
                )
                continue

            if batch_result is None:
                safe_err = "Judge returned None ReviewResult"
                logs.append(
                    f"[Council Judge ({judge_label})] Fail-safe fallback preserved "
                    f"{len(batch_eligible)} candidate(s): {safe_err}"
                )
                for fid in submitted_ids:
                    unadjudicated_ids.append(fid)
                    unadjudicated_reasons[fid] = "batch_error"
                batch_summaries.append(
                    SkepticBatchSummary(
                        verifier_identity=binding.identity,
                        relation=batch_relation,
                        submitted_finding_ids=submitted_ids,
                        completed=False,
                        unadjudicated_count=len(submitted_ids),
                        error=safe_err,
                    )
                )
                continue

            total_duration_ms += batch_result.duration_ms
            if batch_result.completion_status != ReviewCompletionStatus.COMPLETE:
                reason = redact_text(
                    batch_result.incomplete_reason
                    or batch_result.summary
                    or f"status={batch_result.completion_status.value}"
                )
                logs.append(
                    f"[Council Judge ({judge_label})] Fail-safe fallback preserved "
                    f"{len(batch_eligible)} candidate(s) after non-complete status "
                    f"({batch_result.completion_status.value}): {reason}"
                )
                for fid in submitted_ids:
                    unadjudicated_ids.append(fid)
                    unadjudicated_reasons[fid] = "batch_incomplete"
                batch_summaries.append(
                    SkepticBatchSummary(
                        verifier_identity=binding.identity,
                        relation=batch_relation,
                        submitted_finding_ids=submitted_ids,
                        completed=False,
                        unadjudicated_count=len(submitted_ids),
                        error=reason,
                    )
                )
                continue

            # Strict batch validation: reject malformed batches with duplicate finding_ids.
            seen_verdict_ids: set[str] = set()
            dup_verdict_ids: list[str] = []
            for raw_v in batch_result.verdicts:
                fid = raw_v.finding_id.strip()
                if fid in seen_verdict_ids and fid not in dup_verdict_ids:
                    dup_verdict_ids.append(fid)
                seen_verdict_ids.add(fid)

            if dup_verdict_ids:
                dup_err = (
                    "Malformed Judge batch rejected: duplicate verdict finding_id(s) "
                    f"({', '.join(dup_verdict_ids)})."
                )
                logs.append(f"[Council Judge ({judge_label})] {dup_err}")
                for fid in submitted_ids:
                    unadjudicated_ids.append(fid)
                    unadjudicated_reasons[fid] = "malformed_batch_duplicate_id"
                batch_summaries.append(
                    SkepticBatchSummary(
                        verifier_identity=binding.identity,
                        relation=batch_relation,
                        submitted_finding_ids=submitted_ids,
                        completed=False,
                        unadjudicated_count=len(submitted_ids),
                        error=dup_err,
                    )
                )
                continue

            # Batch isolation: accept ONLY unique verdicts for IDs submitted to THIS batch.
            accepted_batch_verdicts: list[FindingVerificationVerdict] = []
            ignored_wrong_batch_ids: list[str] = []
            for raw_v in batch_result.verdicts:
                fid = raw_v.finding_id.strip()
                if fid not in submitted_id_set or fid in protected:
                    ignored_wrong_batch_ids.append(fid)
                    continue
                accepted_batch_verdicts.append(raw_v)

            if ignored_wrong_batch_ids:
                logs.append(
                    f"[Council Judge ({judge_label})] Ignored out-of-batch verdict(s) for "
                    f"finding_id(s): {', '.join(ignored_wrong_batch_ids)}."
                )

            other_ids = all_finding_ids - submitted_id_set
            current_findings = apply_skeptic_verdicts(
                current_findings,
                accepted_batch_verdicts,
                protected_finding_ids=other_ids | protected,
            )
            all_accepted_verdicts.extend(accepted_batch_verdicts)

            accepted_by_id = {v.finding_id.strip(): v for v in accepted_batch_verdicts}
            b_unchanged = 0
            b_reduced = 0
            b_refuted = 0
            b_unadjudicated = 0
            rationale_notes: list[str] = []

            for f_before in batch_eligible:
                verdict = accepted_by_id.get(f_before.id)
                if verdict is None:
                    b_unadjudicated += 1
                    unadjudicated_ids.append(f_before.id)
                    unadjudicated_reasons[f_before.id] = "omitted_by_judge"
                    continue
                redacted_rat = redact_text(verdict.rationale.strip())
                verdict_rationales[f_before.id] = redacted_rat
                if not verdict.confirmed:
                    b_refuted += 1
                    outcome_tag = "refuted"
                elif (
                    verdict.adjusted_severity is not None
                    and _SEVERITY_RANK[verdict.adjusted_severity]
                    < _SEVERITY_RANK[f_before.severity]
                ):
                    b_reduced += 1
                    outcome_tag = (
                        f"reduced({f_before.severity.value}->{verdict.adjusted_severity.value})"
                    )
                else:
                    b_unchanged += 1
                    outcome_tag = "confirmed"
                rationale_notes.append(
                    f"{f_before.id}={outcome_tag}" + (f": {redacted_rat}" if redacted_rat else "")
                )

            total_unchanged += b_unchanged
            total_reduced += b_reduced
            total_refuted += b_refuted

            batch_summaries.append(
                SkepticBatchSummary(
                    verifier_identity=binding.identity,
                    relation=batch_relation,
                    submitted_finding_ids=submitted_ids,
                    completed=True,
                    unchanged_confirmed_count=b_unchanged,
                    severity_reduced_count=b_reduced,
                    refuted_count=b_refuted,
                    unadjudicated_count=b_unadjudicated,
                )
            )
            batch_body = redact_text(
                batch_result.output_log.strip() or batch_result.summary.strip()
            )
            detail_tail = "; ".join(rationale_notes)
            log_line = (
                f"[Council Judge ({judge_label})] "
                f"{b_unchanged} unchanged confirmed, {b_reduced} severity reduced, "
                f"{b_refuted} refuted, {b_unadjudicated} unadjudicated"
            )
            if detail_tail:
                log_line = f"{log_line} | {detail_tail}"
            elif batch_body:
                log_line = f"{log_line} | {batch_body}"
            logs.append(log_line)

        if not batch_summaries:
            unique_reasons = list(dict.fromkeys(unadjudicated_reasons.values()))
            skip_reason = unique_reasons[0] if len(unique_reasons) == 1 else "missing_context"
            return (
                current_findings,
                [],
                total_duration_ms,
                logs,
                SkepticExecutionSummary(
                    mode=mode,
                    invoked=False,
                    completed=False,
                    candidate_count=len(raw_candidates),
                    confirmed_count=0,
                    refuted_count=0,
                    unchanged_confirmed_count=0,
                    severity_reduced_count=0,
                    unadjudicated_count=len(unadjudicated_ids),
                    skip_reason=skip_reason,
                    reviewer_identity=uniform_reviewer_id,
                    unadjudicated_finding_ids=unadjudicated_ids,
                    unadjudicated_reasons=unadjudicated_reasons,
                ),
            )

        single_batch = len(batch_summaries) == 1
        summary_verifier_id = batch_summaries[0].verifier_identity if single_batch else None
        unique_batch_rels = {b.relation for b in batch_summaries}
        summary_relation = batch_summaries[0].relation if len(unique_batch_rels) == 1 else None
        summary = SkepticExecutionSummary(
            mode=mode,
            invoked=True,
            completed=all(b.completed for b in batch_summaries),
            candidate_count=len(raw_candidates),
            confirmed_count=total_unchanged + total_reduced,
            refuted_count=total_refuted,
            unchanged_confirmed_count=total_unchanged,
            severity_reduced_count=total_reduced,
            unadjudicated_count=len(unadjudicated_ids),
            skip_reason=None,
            relation=summary_relation,
            reviewer_identity=uniform_reviewer_id,
            verifier_identity=summary_verifier_id,
            batches=batch_summaries,
            unadjudicated_finding_ids=unadjudicated_ids,
            unadjudicated_reasons=unadjudicated_reasons,
            verdict_rationales=verdict_rationales,
        )
        return current_findings, all_accepted_verdicts, total_duration_ms, logs, summary

    def _run_skeptic_pass(
        self,
        findings: list[ReviewFinding],
        *,
        run_id: str,
        spec: SpecContract,
        worktree_path: Path,
        base_sha: str,
        head_sha: str,
        round_num: int,
        stage: str | None,
        diff_text: str,
        changed_files: list[str],
        prev_head_sha: str | None,
        use_delta: bool,
        include_working_tree: bool = False,
        untracked_files: Sequence[str] = (),
        effective_review_timeout: int | None,
        active_policy: ReviewPolicyConfig,
        stop_event: threading.Event | None,
        council_result: CouncilExecutionResult | None = None,
        delta_diff_text: str = "",
        council_member_targets: Sequence[BoundCouncilTarget] | None = None,
        council_judge_mode: bool = False,
        protected_finding_ids: Collection[str] = (),
    ) -> tuple[
        list[ReviewFinding],
        list[FindingVerificationVerdict],
        int,
        list[str],
        SkepticExecutionSummary | None,
    ]:
        """Run always-on deterministic grounding followed by eligible Skeptic/Judge pass."""
        allow_worktree_head = bool(include_working_tree and (not use_delta))
        grounded_findings, grounding_logs = ground_candidate_blocking_findings(
            findings,
            sandbox=self.sandbox,
            worktree_path=worktree_path,
            head_sha=head_sha,
            base_sha=base_sha,
            prev_head_sha=prev_head_sha,
            diff_text=diff_text,
            allow_worktree_head=allow_worktree_head,
        )

        protected = set(protected_finding_ids)
        mode = active_policy.skeptic_verifier_mode
        raw_candidates = (
            [
                item
                for item in grounded_findings
                if item.disposition == FindingDisposition.ACTIVE and item.id not in protected
            ]
            if mode == "all"
            else [
                item
                for item in grounded_findings
                if item.disposition == FindingDisposition.ACTIVE
                and item.severity.blocks_merge
                and item.id not in protected
            ]
        )

        if council_judge_mode or council_result is not None:
            if not raw_candidates:
                return grounded_findings, [], 0, grounding_logs, None
            return self._run_council_judge_pass(
                grounded_findings,
                raw_candidates=raw_candidates,
                grounding_logs=grounding_logs,
                run_id=run_id,
                spec=spec,
                worktree_path=worktree_path,
                base_sha=base_sha,
                head_sha=head_sha,
                round_num=round_num,
                stage=stage,
                diff_text=diff_text,
                changed_files=changed_files,
                prev_head_sha=prev_head_sha,
                use_delta=use_delta,
                allow_worktree_head=allow_worktree_head,
                untracked_files=untracked_files,
                effective_review_timeout=effective_review_timeout,
                active_policy=active_policy,
                stop_event=stop_event,
                council_result=council_result,
                council_member_targets=tuple(council_member_targets or ()),
                protected_finding_ids=protected,
                delta_diff_text=delta_diff_text,
            )

        verifier_runner = self.skeptic_verifier_runner or self.runner
        reviewer_id, verifier_id, skeptic_model, skeptic_effort, relation = (
            self._resolve_skeptic_identities(
                spec=spec,
                policy=active_policy,
                verifier_runner=verifier_runner,
            )
        )

        skeptic_candidates = self._select_skeptic_candidates(
            grounded_findings,
            policy=active_policy,
            verifier_runner=verifier_runner,
            spec=spec,
            relation=relation,
        )
        if not skeptic_candidates:
            if not raw_candidates:
                return grounded_findings, [], 0, grounding_logs, None

            if mode == "off":
                skip_reason = "mode_off"
            else:
                from forgecruise.engine._helpers import infer_runner_kind

                if (
                    isinstance(verifier_runner, MockRunner)
                    or infer_runner_kind(verifier_runner) == "mock"
                ):
                    skip_reason = "mock_runner"
                else:
                    skip_reason = relation

            skip_logs = list(grounding_logs)
            if mode == "auto" and skip_reason in {"same_model", "unknown_default"}:
                rev_model_label = reviewer_id.requested_model or "default"
                ver_model_label = verifier_id.requested_model or "default"
                skip_logs.append(
                    f"[Skeptic Verifier] Skipped self-audit (reason={skip_reason}, "
                    f"reviewer={reviewer_id.runner_kind}/{rev_model_label} "
                    f"[identity_certainty={reviewer_id.identity_certainty}], "
                    f"verifier={verifier_id.runner_kind}/{ver_model_label} "
                    f"[identity_certainty={verifier_id.identity_certainty}], "
                    f"candidates={len(raw_candidates)})."
                )
            skip_summary = SkepticExecutionSummary(
                mode=mode,
                invoked=False,
                completed=False,
                candidate_count=len(raw_candidates),
                confirmed_count=0,
                refuted_count=0,
                skip_reason=skip_reason,
                relation=relation,
                reviewer_identity=reviewer_id,
                verifier_identity=verifier_id,
            )
            return grounded_findings, [], 0, skip_logs, skip_summary

        skeptic_diff, skeptic_files, missing_context_ids = _extract_skeptic_context_for_findings(
            diff_text,
            skeptic_candidates,
            fallback_changed_files=changed_files,
            sandbox=self.sandbox,
            worktree_path=worktree_path,
            head_sha=head_sha,
            base_sha=base_sha,
            prev_head_sha=prev_head_sha,
            allow_worktree_head=allow_worktree_head,
            delta_diff_text=delta_diff_text,
        )
        context_logs = list(grounding_logs)
        if missing_context_ids:
            context_logs.append(
                "[Skeptic Verifier] Preserved "
                f"{len(missing_context_ids)} candidate(s) without refutation due to unavailable "
                f"file context ({', '.join(sorted(missing_context_ids))})."
            )

        eligible_candidates = [
            item for item in skeptic_candidates if item.id not in missing_context_ids
        ]
        if not eligible_candidates:
            skip_summary = SkepticExecutionSummary(
                mode=mode,
                invoked=False,
                completed=False,
                candidate_count=len(skeptic_candidates),
                confirmed_count=0,
                refuted_count=0,
                skip_reason="missing_context",
                relation=relation,
                reviewer_identity=reviewer_id,
                verifier_identity=verifier_id,
            )
            return grounded_findings, [], 0, context_logs, skip_summary

        skeptic_request = ReviewRequest(
            run_id=run_id,
            spec=spec,
            worktree_path=worktree_path,
            base_sha=base_sha,
            head_sha=head_sha,
            round_num=round_num,
            diff_text=skeptic_diff,
            changed_files=skeptic_files,
            target_branch=spec.target_branch,
            include_working_tree=allow_worktree_head,
            untracked_files=list(untracked_files) if allow_worktree_head else [],
            review_mode=ReviewMode.SKEPTIC_VERIFY,
            stage=stage,
            prev_head_sha=prev_head_sha,
            delta_diff_text="",
            delta_changed_files=[],
            prior_findings=eligible_candidates,
            timeout_sec=effective_review_timeout,
            model=skeptic_model,
            effort=skeptic_effort,
        )
        skeptic_before = self.sandbox.snapshot_worktree_state(worktree_path)
        skeptic_exc: Exception | None = None
        skeptic_result: ReviewResult | None = None
        try:
            skeptic_result = self._invoke_review(
                verifier_runner, skeptic_request, stop_event=stop_event
            )
        except Exception as exc:
            skeptic_exc = exc

        skeptic_after = self.sandbox.snapshot_worktree_state(worktree_path)
        assert_readonly_worktree_unchanged(
            skeptic_before,
            skeptic_after,
            label="Skeptic Verifier",
            round_num=round_num,
            cause=skeptic_exc,
        )

        immediate = resolve_subprocess_stop_event(stop_event)
        if immediate is not None and immediate.is_set():
            raise RuntimeError("Skeptic review cancelled") from skeptic_exc
        if skeptic_exc is not None:
            context_logs.append(
                "[Skeptic Verifier] Fail-safe fallback preserved original findings after "
                f"error: {skeptic_exc}"
            )
            failed_summary = SkepticExecutionSummary(
                mode=mode,
                invoked=True,
                completed=False,
                candidate_count=len(eligible_candidates),
                confirmed_count=0,
                refuted_count=0,
                skip_reason=None,
                relation=relation,
                reviewer_identity=reviewer_id,
                verifier_identity=verifier_id,
            )
            return grounded_findings, [], 0, context_logs, failed_summary
        if skeptic_result is None:
            return grounded_findings, [], 0, context_logs, None
        if skeptic_result.completion_status != ReviewCompletionStatus.COMPLETE:
            reason = (
                skeptic_result.incomplete_reason
                or skeptic_result.summary
                or f"status={skeptic_result.completion_status.value}"
            )
            context_logs.append(
                "[Skeptic Verifier] Fail-safe fallback preserved original findings after "
                f"non-complete status ({skeptic_result.completion_status.value}): {reason}"
            )
            incomplete_summary = SkepticExecutionSummary(
                mode=mode,
                invoked=True,
                completed=False,
                candidate_count=len(eligible_candidates),
                confirmed_count=0,
                refuted_count=0,
                skip_reason=None,
                relation=relation,
                reviewer_identity=reviewer_id,
                verifier_identity=verifier_id,
            )
            return (
                grounded_findings,
                [],
                skeptic_result.duration_ms,
                context_logs,
                incomplete_summary,
            )

        verdicts = list(skeptic_result.verdicts)
        updated = apply_skeptic_verdicts(
            grounded_findings,
            verdicts,
            protected_finding_ids=missing_context_ids | protected,
        )
        eligible_ids = {item.id for item in eligible_candidates}
        first_verdict_by_id: dict[str, FindingVerificationVerdict] = {}
        for verdict in verdicts:
            if verdict.finding_id in eligible_ids:
                first_verdict_by_id.setdefault(verdict.finding_id, verdict)
        unchanged_count = 0
        reduced_count = 0
        verdict_rationales: dict[str, str] = {}
        for cand in eligible_candidates:
            v = first_verdict_by_id.get(cand.id)
            if v is None:
                continue
            verdict_rationales[cand.id] = redact_text(v.rationale.strip())
            if v.confirmed:
                if (
                    v.adjusted_severity is not None
                    and _SEVERITY_RANK[v.adjusted_severity] < _SEVERITY_RANK[cand.severity]
                ):
                    reduced_count += 1
                else:
                    unchanged_count += 1
        confirmed_count = unchanged_count + reduced_count
        refuted_count = sum(
            1
            for item in updated
            if item.id in eligible_ids
            and item.disposition == FindingDisposition.REFUTED_BY_VERIFIER
        )
        omitted_ids = [
            cand.id for cand in eligible_candidates if cand.id not in first_verdict_by_id
        ]
        skeptic_body = skeptic_result.output_log.strip() or skeptic_result.summary.strip()
        if skeptic_body:
            context_logs.append(f"[Skeptic Verifier] {skeptic_body}")
        completed_summary = SkepticExecutionSummary(
            mode=mode,
            invoked=True,
            completed=True,
            candidate_count=len(eligible_candidates),
            confirmed_count=confirmed_count,
            refuted_count=refuted_count,
            unchanged_confirmed_count=unchanged_count,
            severity_reduced_count=reduced_count,
            unadjudicated_count=len(omitted_ids),
            skip_reason=None,
            relation=relation,
            reviewer_identity=reviewer_id,
            verifier_identity=verifier_id,
            unadjudicated_finding_ids=omitted_ids,
            unadjudicated_reasons={fid: "omitted_by_judge" for fid in omitted_ids},
            verdict_rationales=verdict_rationales,
        )
        return updated, verdicts, skeptic_result.duration_ms, context_logs, completed_summary

    def _annotate_review_summary(
        self,
        final_result: ReviewResult,
        *,
        raw_summary: str,
        raw_passed: bool,
        use_delta: bool,
        retained_ledger_count: int = 0,
        closed_ledger_count: int = 0,
    ) -> ReviewResult:
        """Build accurate control-plane summary reflecting closures, downgrades, and refutations."""
        final_findings = final_result.findings
        downgraded_oos = sum(
            1
            for item in final_findings
            if item.disposition == FindingDisposition.DOWNGRADED_OUT_OF_SCOPE
        )
        downgraded_missing_evidence = sum(
            1
            for item in final_findings
            if item.disposition == FindingDisposition.ACTIVE
            and item.original_severity is not None
            and item.disposition_reason == _MISSING_EVIDENCE_REASON
        )
        downgraded_by_grounding = sum(
            1
            for item in final_findings
            if item.disposition == FindingDisposition.ACTIVE
            and item.original_severity is not None
            and item.disposition_reason.startswith(_DETERMINISTIC_GROUNDING_FAILURE_PREFIX)
        )
        refuted_count = sum(
            1
            for item in final_findings
            if item.disposition == FindingDisposition.REFUTED_BY_VERIFIER
        )
        downgraded_by_verifier = sum(
            1
            for item in final_findings
            if item.disposition == FindingDisposition.ACTIVE
            and item.original_severity is not None
            and item.disposition_reason != _MISSING_EVIDENCE_REASON
            and not item.disposition_reason.startswith(_DETERMINISTIC_GROUNDING_FAILURE_PREFIX)
            and _SEVERITY_RANK[item.severity] < _SEVERITY_RANK[item.original_severity]
        )

        notes: list[str] = []
        if closed_ledger_count > 0:
            notes.append(f"{closed_ledger_count} prior finding(s) resolved")
        if retained_ledger_count > 0:
            notes.append(f"{retained_ledger_count} prior finding(s) retained unresolved")
        if downgraded_oos > 0:
            notes.append(f"{downgraded_oos} out-of-scope finding(s) downgraded")
        if downgraded_missing_evidence > 0:
            notes.append(
                f"{downgraded_missing_evidence} finding(s) downgraded for missing evidence"
            )
        if downgraded_by_grounding > 0:
            notes.append(
                f"{downgraded_by_grounding} finding(s) downgraded by deterministic grounding"
            )
        if refuted_count > 0:
            notes.append(f"{refuted_count} finding(s) refuted by Skeptic Verifier")
        if downgraded_by_verifier > 0:
            notes.append(f"{downgraded_by_verifier} finding(s) downgraded by Skeptic Verifier")

        if notes:
            note_text = "; ".join(notes)
            if final_result.passed and not raw_passed:
                label = "Follow-up review" if use_delta else "Independent review"
                summary = f"{label} passed ({note_text}). Original reviewer note: {raw_summary}"
            elif not final_result.passed and raw_passed and retained_ledger_count > 0:
                summary = (
                    f"Follow-up review blocked ({note_text}). Original reviewer note: {raw_summary}"
                )
            else:
                summary = f"{raw_summary} [{note_text}]"
            return final_result.model_copy(update={"summary": summary})
        return final_result

    def execute_review(
        self,
        *,
        run_id: str,
        spec: SpecContract,
        worktree_path: Path,
        base_sha: str,
        head_sha: str,
        round_num: int,
        diff_text: str,
        changed_files: list[str],
        stage: str | None = None,
        prev_head_sha: str | None = None,
        prior_findings: list[ReviewFinding] | None = None,
        policy: ReviewPolicyConfig | None = None,
        review_mode: ReviewMode | None = None,
        omitted_tier1_files: Sequence[str] | None = None,
        omitted_tier1_intervals: Mapping[str, Sequence[tuple[int, int]]] | None = None,
        boundary_check: PathBoundaryCheck | None = None,
        test_integrity_mode: TestIntegrityMode | None = None,
        include_working_tree: bool | None = None,
        stop_event: threading.Event | None = None,
        council_plan: CouncilExecutionPlan | None = None,
        council_runner_resolver: Callable[[int, ResolvedCouncilMember], AgentRunner] | None = None,
        council_member_targets: Sequence[BoundCouncilTarget] | None = None,
        council_primary_target: BoundCouncilTarget | None = None,
        on_council_completed: Callable[[CouncilExecutionResult], None] | None = None,
        prior_review_verified: bool = False,
    ) -> ReviewResult:
        """Execute a strictly 0-Lessons unified discovery review + optional Skeptic Judge."""
        from forgecruise.council import (
            BoundCouncilTarget,
            CouncilExecutionResult,
            CouncilIncompleteError,
            _extract_runner_executable,
            build_engine_seat_spec,
            compute_engine_council_verdict,
            execute_council_seats,
        )

        _ = (omitted_tier1_files, omitted_tier1_intervals)
        wall_start = time.monotonic()
        active_policy = policy or self.policy
        effective_review_timeout = spec.review_timeout_sec or self.review_timeout_sec
        effective_test_integrity_mode = (
            test_integrity_mode
            if test_integrity_mode is not None
            else self._resolve_boundary_policy().test_integrity_mode
        )
        immediate = resolve_subprocess_stop_event(stop_event)

        if include_working_tree is False:
            validate_rev = getattr(self.sandbox, "_validate_pinned_rev", None)
            if callable(validate_rev):
                validate_rev(head_sha, label="head_sha")
            get_head = getattr(self.sandbox, "get_head_sha", None)
            inspect_wt = getattr(self.sandbox, "inspect_working_tree_changes", None)
            if callable(get_head) and callable(inspect_wt):
                checked_out_head = str(get_head(worktree_path) or "").strip()
                if checked_out_head and checked_out_head != head_sha:
                    reason = (
                        f"Committed review aborted: worktree HEAD `{checked_out_head}` does "
                        f"not match pinned candidate `{head_sha}`."
                    )
                    return ReviewResult(
                        summary=reason,
                        findings=[],
                        completion_status=ReviewCompletionStatus.INCOMPLETE,
                        incomplete_reason=reason,
                    )
                wt_state = inspect_wt(worktree_path)
                if isinstance(wt_state, tuple) and len(wt_state) == 2 and bool(wt_state[0]):
                    reason = (
                        "Committed review aborted: worktree has uncommitted or untracked "
                        f"changes on top of pinned candidate `{head_sha}`."
                    )
                    return ReviewResult(
                        summary=reason,
                        findings=[],
                        completion_status=ReviewCompletionStatus.INCOMPLETE,
                        incomplete_reason=reason,
                    )

        explicit_full_reset = review_mode == ReviewMode.FULL
        blocking_council_active = (
            stage == "converge"
            and review_mode in (None, ReviewMode.DISCOVERY, ReviewMode.FULL)
            and council_plan is not None
            and council_plan.is_blocking
        )
        effective_council_targets: tuple[BoundCouncilTarget, ...] = ()
        if blocking_council_active and council_plan is not None:
            if council_member_targets is not None:
                effective_council_targets = tuple(council_member_targets)
            else:
                resolver = council_runner_resolver or (lambda _idx, _member: self.runner)
                effective_council_targets = tuple(
                    BoundCouncilTarget(
                        source=member.source,
                        member_index=idx,
                        member=member,
                        runner=(resolved_runner := resolver(idx, member)),
                        executable=_extract_runner_executable(resolved_runner),
                    )
                    for idx, member in enumerate(council_plan.members)
                )

        ledger = build_issue_ledger(prior_findings or [])
        use_council_frozen_delta = (
            blocking_council_active
            and not explicit_full_reset
            and active_policy.scope_policy == ReviewScopePolicy.FROZEN_DELTA
            and round_num >= 1
            and prev_head_sha is not None
            and prior_findings is not None
            and prior_review_verified
        )
        use_blocking_council = blocking_council_active and not use_council_frozen_delta
        use_delta = use_council_frozen_delta or (
            not blocking_council_active
            and not explicit_full_reset
            and round_num >= 1
            and active_policy.scope_policy == ReviewScopePolicy.FROZEN_DELTA
            and prev_head_sha is not None
        )

        delta_diff_text = ""
        delta_changed_files: list[str] = []
        if prev_head_sha:
            delta_diff_text, delta_changed_files = self.sandbox.get_diff_between(
                worktree_path, prev_head_sha, head_sha
            )

        if use_delta:
            assert prev_head_sha is not None
            is_dirty_tree = False
            untracked_files: list[str] = []
            manifest_from = prev_head_sha
            manifest_to: str | None = head_sha
        else:
            is_dirty_tree, untracked_files = self._resolve_working_tree_scope(
                worktree_path=worktree_path,
                head_sha=head_sha,
                include_working_tree=include_working_tree,
            )
            manifest_from = base_sha
            manifest_to = None if is_dirty_tree else head_sha

        pinned_manifest = self._resolve_pinned_manifest(
            worktree_path=worktree_path,
            from_sha=manifest_from,
            to_sha=manifest_to,
        )
        effective_delta_files = sorted(
            {
                norm
                for raw in (
                    *delta_changed_files,
                    *(entry.path for entry in (pinned_manifest if use_delta else ())),
                )
                if (norm := _normalize_rel_path(raw)) is not None
            }
        )
        full_delta_manifest: list[DiffManifestEntry] = []
        if use_delta:
            effective_boundary, _ = self._merge_incremental_boundary_evidence(
                spec=spec,
                worktree_path=worktree_path,
                head_sha=head_sha,
                prev_head_sha=prev_head_sha,
                boundary_check=boundary_check,
                test_integrity_mode=effective_test_integrity_mode,
                delta_manifest=pinned_manifest,
                delta_changed_files=effective_delta_files or delta_changed_files,
            )
        elif not use_blocking_council and prev_head_sha:
            effective_boundary, full_delta_manifest = self._merge_incremental_boundary_evidence(
                spec=spec,
                worktree_path=worktree_path,
                head_sha=head_sha,
                prev_head_sha=prev_head_sha,
                boundary_check=boundary_check,
                test_integrity_mode=effective_test_integrity_mode,
            )
        else:
            effective_boundary = boundary_check

        def _preserve_ledger(reason: str) -> list[ReviewFinding]:
            return self._assign_stage_round_ids(
                [
                    item.model_copy(
                        update={
                            "origin_finding_id": item.origin_finding_id or item.id,
                            "disposition": FindingDisposition.ACTIVE,
                            "disposition_reason": reason,
                        }
                    )
                    for item in ledger
                ],
                run_id=run_id,
                round_num=round_num,
                stage=stage,
            )

        before_snapshot = self.sandbox.snapshot_worktree_state(worktree_path)
        review_exc: Exception | None = None
        raw_result: ReviewResult | None = None
        council_result: CouncilExecutionResult | None = None
        try:
            if use_blocking_council:
                assert council_plan is not None and council_plan.trigger is not None
                trigger_reason = council_plan.trigger

                def _check_worktree_integrity() -> str | None:
                    current = self.sandbox.snapshot_worktree_state(worktree_path)
                    try:
                        assert_readonly_worktree_unchanged(
                            before_snapshot,
                            current,
                            label="Independent reviewer",
                            round_num=round_num,
                        )
                    except ReadOnlyReviewViolationError as err:
                        return str(err)
                    return None

                delivered = threading.Event()
                council_result = execute_council_seats(
                    plan=council_plan,
                    run_id=run_id,
                    round_num=round_num,
                    worktree_path=worktree_path,
                    base_sha=base_sha,
                    head_sha=head_sha,
                    diff_text=diff_text,
                    changed_files=changed_files,
                    diff_manifest=pinned_manifest,
                    target_branch=spec.target_branch,
                    include_working_tree=is_dirty_tree,
                    untracked_files=untracked_files,
                    timeout_sec=effective_review_timeout,
                    build_seat_spec_fn=lambda charter, member: build_engine_seat_spec(
                        spec,
                        charter,
                        trigger=trigger_reason,
                        member_model=member.model,
                        member_effort=member.effort,
                    ),
                    member_targets=effective_council_targets,
                    primary_target=council_primary_target,
                    invoke_fn=self.council_invoker(
                        spec=spec,
                        worktree_path=worktree_path,
                        head_sha=head_sha,
                        boundary_check=effective_boundary,
                        test_integrity_mode=effective_test_integrity_mode,
                        prev_head_sha=prev_head_sha,
                        delivered=delivered,
                        delta_diff_text=delta_diff_text,
                    ),
                    stop_event=stop_event,
                    agent_call_semaphore=self.agent_call_semaphore,
                    worktree_integrity_check=_check_worktree_integrity,
                    transient_retry_delays=_REVIEW_RETRY_DELAYS,
                )
                if (
                    council_result.complete
                    and effective_boundary is not None
                    and not delivered.is_set()
                ):
                    raise RuntimeError("Council completed without delivering boundary evidence")
                raw_result = council_result.merged_result
            else:
                request = ReviewRequest(
                    run_id=run_id,
                    spec=spec,
                    worktree_path=worktree_path,
                    base_sha=base_sha,
                    head_sha=head_sha,
                    round_num=round_num,
                    diff_text=diff_text,
                    changed_files=list(changed_files),
                    diff_manifest=[] if use_delta else list(pinned_manifest),
                    delta_diff_manifest=(
                        list(pinned_manifest) if use_delta else list(full_delta_manifest)
                    ),
                    target_branch=spec.target_branch,
                    include_working_tree=is_dirty_tree,
                    untracked_files=list(untracked_files),
                    review_mode=ReviewMode.DISCOVERY,
                    scoped_followup=use_delta,
                    stage=stage,
                    prev_head_sha=prev_head_sha,
                    delta_diff_text=delta_diff_text,
                    delta_changed_files=list(effective_delta_files or delta_changed_files),
                    prior_findings=list(ledger) if use_delta else [],
                    timeout_sec=effective_review_timeout,
                    model=spec.review_model,
                    effort=spec.review_effort,
                    boundary_check=effective_boundary,
                    test_integrity_mode=effective_test_integrity_mode,
                )
                raw_result = self._invoke_review(self.runner, request, stop_event=stop_event)
        except Exception as exc:
            review_exc = exc

        after_snapshot = self.sandbox.snapshot_worktree_state(worktree_path)
        assert_readonly_worktree_unchanged(
            before_snapshot,
            after_snapshot,
            label="Independent reviewer",
            round_num=round_num,
            cause=review_exc,
        )
        if review_exc is not None:
            if (
                use_delta
                and isinstance(review_exc, RunnerExecutionError)
                and not (immediate is not None and immediate.is_set())
            ):
                diag = f"Follow-up review protocol failure: {review_exc}"
                return ReviewResult(
                    summary=f"Follow-up review failed protocol validation: {review_exc}",
                    findings=_preserve_ledger(diag),
                    completion_status=ReviewCompletionStatus.FAILED,
                    incomplete_reason=diag,
                    output_log=f"[DISCOVERY] {diag}",
                    duration_ms=0,
                    wall_duration_ms=int((time.monotonic() - wall_start) * 1000),
                )
            raise review_exc
        if use_blocking_council and council_result is not None and not council_result.complete:
            if on_council_completed is not None:
                on_council_completed(council_result)
            raise CouncilIncompleteError(
                council_result.error_summary,
                execution_result=council_result,
            )
        assert raw_result is not None

        total_duration_ms = raw_result.duration_ms
        log_parts: list[str] = []
        if raw_result.output_log.strip():
            log_parts.append(raw_result.output_log.strip())

        if use_delta:
            if raw_result.completion_status != ReviewCompletionStatus.COMPLETE:
                diag = (
                    raw_result.incomplete_reason
                    or f"Follow-up review returned non-complete status "
                    f"({raw_result.completion_status.value})."
                )
                return ReviewResult(
                    summary=f"Follow-up review incomplete: {diag}",
                    findings=_preserve_ledger(diag),
                    completion_status=raw_result.completion_status,
                    incomplete_reason=diag,
                    output_log="\n\n".join(log_parts),
                    duration_ms=total_duration_ms,
                    wall_duration_ms=int((time.monotonic() - wall_start) * 1000),
                )

            retained_ledger, new_candidates, closed_ids, protocol_error = reconcile_prior_findings(
                ledger,
                raw_result,
                round_num=round_num,
                allow_implicit_mock_closure=isinstance(self.runner, MockRunner),
            )
            if protocol_error is not None:
                preserved = self._assign_stage_round_ids(
                    retained_ledger,
                    run_id=run_id,
                    round_num=round_num,
                    stage=stage,
                )
                return ReviewResult(
                    summary=protocol_error,
                    findings=preserved,
                    completion_status=ReviewCompletionStatus.FAILED,
                    incomplete_reason=protocol_error,
                    output_log="\n\n".join([*log_parts, f"[DISCOVERY] {protocol_error}"]),
                    duration_ms=total_duration_ms,
                    wall_duration_ms=int((time.monotonic() - wall_start) * 1000),
                )

            scoped_new = enforce_frozen_delta_scope(
                new_candidates,
                ledger=[],
                delta_changed_files=effective_delta_files or delta_changed_files,
            )
            deduped_new = self._dedupe_new_findings(scoped_new, retained_ledger=retained_ledger)
            id_assigned_new = self._assign_stage_round_ids(
                deduped_new,
                run_id=run_id,
                round_num=round_num,
                stage=stage,
                start_index=1,
            )

            # Skeptic/Judge runs ONLY on newly discovered findings, NEVER retained prior blockers.
            verified_new, skeptic_verdicts, skeptic_ms, skeptic_logs, skeptic_summary = (
                self._run_skeptic_pass(
                    id_assigned_new,
                    run_id=run_id,
                    spec=spec,
                    worktree_path=worktree_path,
                    base_sha=base_sha,
                    head_sha=head_sha,
                    round_num=round_num,
                    stage=stage,
                    diff_text=delta_diff_text if use_council_frozen_delta else diff_text,
                    changed_files=(
                        (effective_delta_files or delta_changed_files)
                        if use_council_frozen_delta
                        else changed_files
                    ),
                    prev_head_sha=prev_head_sha,
                    use_delta=True,
                    include_working_tree=False,
                    untracked_files=(),
                    effective_review_timeout=effective_review_timeout,
                    active_policy=active_policy,
                    stop_event=stop_event,
                    delta_diff_text=delta_diff_text,
                    council_member_targets=(
                        effective_council_targets if use_council_frozen_delta else None
                    ),
                    council_judge_mode=use_council_frozen_delta,
                )
            )
            total_duration_ms += skeptic_ms
            log_parts.extend(skeptic_logs)

            id_assigned_retained = self._assign_stage_round_ids(
                retained_ledger,
                run_id=run_id,
                round_num=round_num,
                stage=stage,
                start_index=len(verified_new) + 1,
            )
            final_findings = [*verified_new, *id_assigned_retained]
            wall_ms = int((time.monotonic() - wall_start) * 1000)
            final_result = ReviewResult(
                summary=raw_result.summary,
                findings=final_findings,
                resolved_finding_ids=closed_ids,
                verdicts=skeptic_verdicts,
                completion_status=ReviewCompletionStatus.COMPLETE,
                incomplete_reason=None,
                output_log="\n\n".join(log_parts),
                duration_ms=total_duration_ms,
                wall_duration_ms=wall_ms,
                skeptic_summary=skeptic_summary,
            )
            return self._annotate_review_summary(
                final_result,
                raw_summary=raw_result.summary,
                raw_passed=raw_result.passed and not retained_ledger,
                use_delta=True,
                retained_ledger_count=len(id_assigned_retained),
                closed_ledger_count=len(closed_ids),
            )

        final_findings = self._assign_stage_round_ids(
            list(raw_result.findings),
            run_id=run_id,
            round_num=round_num,
            stage=stage,
        )

        skeptic_summary = None
        if raw_result.completion_status == ReviewCompletionStatus.COMPLETE:
            (
                final_findings,
                skeptic_verdicts,
                skeptic_ms,
                skeptic_logs,
                skeptic_summary,
            ) = self._run_skeptic_pass(
                final_findings,
                run_id=run_id,
                spec=spec,
                worktree_path=worktree_path,
                base_sha=base_sha,
                head_sha=head_sha,
                round_num=round_num,
                stage=stage,
                diff_text=diff_text,
                changed_files=changed_files,
                prev_head_sha=prev_head_sha,
                use_delta=False,
                include_working_tree=is_dirty_tree,
                untracked_files=untracked_files,
                effective_review_timeout=effective_review_timeout,
                active_policy=active_policy,
                stop_event=stop_event,
                council_result=council_result,
                delta_diff_text=delta_diff_text,
                council_member_targets=(
                    effective_council_targets if use_blocking_council else None
                ),
                council_judge_mode=use_blocking_council,
            )
            total_duration_ms += skeptic_ms
            log_parts.extend(skeptic_logs)
        else:
            skeptic_verdicts = []

        wall_ms = int((time.monotonic() - wall_start) * 1000)
        final_result = raw_result.model_copy(
            update={
                "findings": final_findings,
                "verdicts": skeptic_verdicts,
                "duration_ms": total_duration_ms,
                "wall_duration_ms": wall_ms,
                "output_log": "\n\n".join(log_parts),
                "skeptic_summary": skeptic_summary,
            }
        )
        final_out = self._annotate_review_summary(
            final_result,
            raw_summary=raw_result.summary,
            raw_passed=raw_result.passed,
            use_delta=False,
        )

        if use_blocking_council and council_result is not None and on_council_completed is not None:
            final_complete = final_out.completion_status == ReviewCompletionStatus.COMPLETE
            final_verdict = compute_engine_council_verdict(
                complete=final_complete,
                findings=final_out.findings,
            )
            final_error_summary = (
                ""
                if final_complete
                else redact_text(final_out.incomplete_reason or final_out.summary)
            )
            on_council_completed(
                CouncilExecutionResult(
                    plan=council_result.plan,
                    seat_results=council_result.seat_results,
                    contributing_seats=council_result.contributing_seats,
                    findings=list(final_out.findings),
                    merged_result=final_out,
                    verdict=final_verdict,
                    complete=final_complete,
                    duration_ms=final_out.duration_ms,
                    error_summary=final_error_summary,
                )
            )

        return final_out
