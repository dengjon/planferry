"""Unit tests for FIX-007: identity, grounding, skeptic gating, and diagnostics."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient
from forgecruise.api.app import create_workspace_app
from forgecruise.config import (
    HostKind,
    OrcaConfig,
    ProjectConfig,
    ReviewPolicyConfig,
    RunnerKind,
    WorkspaceConfig,
    load_config,
    load_workspace_project_context,
    save_config,
    save_workspace_config,
)
from forgecruise.doctor import run_doctor
from forgecruise.engine._helpers import (
    classify_runner_identity_relation,
    resolve_effective_runner_identity,
    resolve_effective_runner_identity_for_instance,
)
from forgecruise.models import (
    CodeAnchor,
    CodingRequest,
    CodingResult,
    EffectiveRunnerIdentity,
    FindingDisposition,
    FindingSeverity,
    FindingVerificationVerdict,
    LedgerResolutionVerdict,
    Lesson,
    ReasoningEffort,
    ReviewFinding,
    ReviewMode,
    ReviewRequest,
    ReviewResult,
    RunDetail,
    RunPhase,
    RunRecord,
    SpecContract,
    SpecKind,
    SpecStatus,
)
from forgecruise.projections import (
    query_project_harness_snapshot,
    redact_ledger_resolution,
    redact_run_detail,
)
from forgecruise.review import (
    ReviewOrchestrator,
    extract_diff_slice_for_findings,
)
from forgecruise.runners.antigravity import AntigravityRunner
from forgecruise.runners.codex import CodexRunner
from forgecruise.runners.mock import MockFindingSpec, MockRunner, MockScenario
from forgecruise.specs import FilesystemSpecStore
from forgecruise.store import RuntimeStore
from forgecruise.workspace import GitWorktreeSandbox


def _sample_spec(
    *,
    spec_id: str = "FIX-007",
    coding_model: str | None = None,
    review_model: str | None = None,
    review_effort: ReasoningEffort | None = None,
) -> SpecContract:
    return SpecContract(
        id=spec_id,
        slug="identity-skeptic",
        title="Identity and Skeptic Gating",
        kind=SpecKind.FIX,
        status=SpecStatus.ACTIVE,
        target_branch="main",
        allowed_paths=["app/"],
        coding_model=coding_model,
        review_model=review_model,
        review_effort=review_effort,
        body_markdown="## Goal\nVerify identity resolution and skeptic gating.\n",
    )


def _make_finding(
    *,
    fid: str = "run-001-r0-f1",
    round_num: int = 0,
    severity: FindingSeverity = FindingSeverity.MAJOR,
    file_path: str | None = "app/calc.py",
    line: int | None = 1,
    title: str = "Candidate defect",
    detail: str = "Detailed bug explanation.",
    evidence_trace: str = "app/calc.py:1 -> buggy_call()",
    changed_anchor: CodeAnchor | None = None,
    impact_anchor: CodeAnchor | None = None,
) -> ReviewFinding:
    return ReviewFinding(
        id=fid,
        run_id="run-001",
        round_num=round_num,
        severity=severity,
        category="correctness",
        file_path=file_path,
        line=line,
        title=title,
        detail=detail,
        evidence_trace=evidence_trace,
        changed_anchor=changed_anchor,
        impact_anchor=impact_anchor,
    )


class _ScriptedLLMRunner:
    """Minimal non-mock LLM runner recording all calls for identity/skeptic tests."""

    def __init__(
        self,
        *,
        runner_kind: str = "antigravity",
        model: str | None = None,
        effort: ReasoningEffort | None = None,
        findings: list[ReviewFinding] | None = None,
        refute_all: bool = True,
        ledger_resolutions: list[LedgerResolutionVerdict] | None = None,
    ) -> None:
        self.runner_kind = runner_kind
        self.model = model
        self.effort = effort
        self.findings = list(findings or [])
        self.refute_all = refute_all
        self.ledger_resolutions = list(ledger_resolutions or [])
        self.calls: list[ReviewRequest] = []

    def run_coding(self, request: CodingRequest, lessons: list[Lesson]) -> CodingResult:
        _ = (request, lessons)
        return CodingResult(summary="noop")

    def run_review(self, request: ReviewRequest) -> ReviewResult:
        self.calls.append(request)
        if request.review_mode == ReviewMode.SKEPTIC_VERIFY:
            return ReviewResult(
                summary="Skeptic audited candidates",
                verdicts=[
                    FindingVerificationVerdict(
                        finding_id=item.id,
                        confirmed=not self.refute_all,
                        rationale="Audited candidate.",
                    )
                    for item in request.prior_findings
                ],
                duration_ms=20,
            )
        if request.review_mode == ReviewMode.LEDGER_AUDIT:
            return ReviewResult(
                summary="Ledger audited",
                ledger_resolutions=list(self.ledger_resolutions),
                duration_ms=15,
            )
        return ReviewResult(
            summary="Found candidate issues",
            findings=[
                item.model_copy(update={"run_id": request.run_id, "round_num": request.round_num})
                for item in self.findings
            ],
            duration_ms=30,
        )


def test_identity_resolution_matrix_and_relation_classification() -> None:
    """Centralized identity distinguishes same/heterogeneous/unknown_default honestly."""
    # 1. Exact same known model
    cfg_same = ProjectConfig(
        runner=RunnerKind.CODEX,
        coding_model="gpt-5.4",
        review_model=None,
    )
    coding_id = resolve_effective_runner_identity(cfg_same, "coding")
    review_id = resolve_effective_runner_identity(cfg_same, "review")
    skeptic_id = resolve_effective_runner_identity(cfg_same, "skeptic_verifier")
    assert coding_id == EffectiveRunnerIdentity(
        runner_kind="codex",
        requested_model="gpt-5.4",
        identity_certainty="known",
        source="config.coding_model",
    )
    assert review_id.requested_model == "gpt-5.4"
    assert review_id.identity_certainty == "known"
    assert skeptic_id.requested_model == "gpt-5.4"
    assert classify_runner_identity_relation(coding_id, review_id) == "same_model"
    assert classify_runner_identity_relation(review_id, skeptic_id) == "same_model"

    # 2. Unknown default (None) — NEVER claims exact sameness or proven diversity
    cfg_unknown = ProjectConfig(runner=RunnerKind.CODEX, coding_model=None, review_model=None)
    unk_coding = resolve_effective_runner_identity(cfg_unknown, "coding")
    unk_review = resolve_effective_runner_identity(cfg_unknown, "review")
    assert unk_coding.identity_certainty == "unknown"
    assert unk_coding.requested_model is None
    assert classify_runner_identity_relation(unk_coding, unk_review) == "unknown_default"

    # One known + one unknown on same runner -> still unknown_default
    one_known = EffectiveRunnerIdentity(
        runner_kind="codex",
        requested_model="gpt-5.4",
        identity_certainty="known",
        source="config.review_model",
    )
    assert classify_runner_identity_relation(one_known, unk_review) == "unknown_default"

    # 3. Same runner, known distinct models -> heterogeneous_model
    cfg_div_model = ProjectConfig(
        runner=RunnerKind.ANTIGRAVITY,
        coding_model="gemini-2.5-pro",
        review_model="claude-sonnet-4",
        review_policy=ReviewPolicyConfig(skeptic_verifier_model="gemini-2.5-flash"),
    )
    rev_m = resolve_effective_runner_identity(cfg_div_model, "review")
    sk_m = resolve_effective_runner_identity(cfg_div_model, "skeptic_verifier")
    assert classify_runner_identity_relation(rev_m, sk_m) == "heterogeneous_model"

    # 4. Distinct runner kinds -> heterogeneous_runner (distinct from proven distinct weights)
    cfg_div_runner = ProjectConfig(
        runner=RunnerKind.ANTIGRAVITY,
        review_runner=RunnerKind.CODEX,
        review_policy=ReviewPolicyConfig(skeptic_verifier_runner=RunnerKind.ANTIGRAVITY),
    )
    rev_r = resolve_effective_runner_identity(cfg_div_runner, "review")
    sk_r = resolve_effective_runner_identity(cfg_div_runner, "skeptic_verifier")
    assert rev_r.runner_kind == "codex"
    assert rev_r.identity_certainty == "unknown"
    assert sk_r.runner_kind == "antigravity"
    assert classify_runner_identity_relation(rev_r, sk_r) == "heterogeneous_runner"

    # 5. Per-Spec overrides take precedence & Orca pairs with implicit headless reviewer
    cfg_orca = ProjectConfig(
        runner=RunnerKind.ORCA,
        orca=OrcaConfig(coding_agent="codex"),
        coding_model="gpt-5.4",
    )
    spec_override = _sample_spec(coding_model="spec-code-m", review_model="spec-rev-m")
    orca_coding = resolve_effective_runner_identity(cfg_orca, "coding", spec=spec_override)
    assert orca_coding.requested_model == "spec-code-m"
    orca_rev = resolve_effective_runner_identity(cfg_orca, "review", spec=spec_override)
    assert orca_rev.runner_kind == "codex"
    assert orca_rev.requested_model == "spec-rev-m"
    assert orca_rev.source == "spec.review_model"

    # 6. Constructor defaults on live runner instances
    agy_inst = AntigravityRunner(model="gemini-pro")
    codex_inst = CodexRunner(model=None)
    assert resolve_effective_runner_identity_for_instance(agy_inst) == EffectiveRunnerIdentity(
        runner_kind="antigravity",
        requested_model="gemini-pro",
        identity_certainty="known",
        source="runner_constructor",
    )
    assert resolve_effective_runner_identity_for_instance(codex_inst) == EffectiveRunnerIdentity(
        runner_kind="codex",
        requested_model=None,
        identity_certainty="unknown",
        source="runner_default",
    )


def test_emitted_cli_model_flags_match_resolved_identity(tmp_path: Path) -> None:
    """Emitted CLI flags (`-m` / `--model`) match `EffectiveRunnerIdentity.requested_model`."""
    spec = _sample_spec()
    captured_argvs: list[list[str]] = []

    def _fake_codex(argv: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        captured_argvs.append(list(argv))
        events = (
            {"type": "thread.started", "thread_id": "t-id"},
            {"type": "turn.started"},
            {
                "type": "item.completed",
                "item": {
                    "type": "agent_message",
                    "text": json.dumps({"summary": "Clean", "findings": []}),
                },
            },
            {"type": "turn.completed"},
        )
        stdout = "\n".join(json.dumps(ev) for ev in events) + "\n"
        return subprocess.CompletedProcess(argv, 0, stdout=stdout, stderr="")

    def _fake_agy(argv: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        captured_argvs.append(list(argv))
        envelope = {
            "event": "result",
            "result": {
                "status": "SUCCESS",
                "response": json.dumps({"summary": "Clean", "findings": []}),
            },
        }
        return subprocess.CompletedProcess(argv, 0, stdout=json.dumps(envelope), stderr="")

    # Known model -> emitted flag matches resolved identity
    codex_known = CodexRunner(model="gpt-5.4", runner_fn=_fake_codex, supports_output_schema=False)
    id_codex_known = resolve_effective_runner_identity_for_instance(codex_known)
    assert id_codex_known.requested_model == "gpt-5.4"
    codex_known.run_review(
        ReviewRequest(
            run_id="r1",
            spec=spec,
            worktree_path=tmp_path,
            base_sha="a",
            head_sha="b",
            diff_text="",
        )
    )
    idx_m = captured_argvs[-1].index("-m")
    assert captured_argvs[-1][idx_m : idx_m + 2] == ["-m", "gpt-5.4"]

    # Unknown default model -> flag omitted, matching identity_certainty == "unknown"
    codex_unk = CodexRunner(model=None, runner_fn=_fake_codex, supports_output_schema=False)
    id_codex_unk = resolve_effective_runner_identity_for_instance(codex_unk)
    assert id_codex_unk.requested_model is None
    assert id_codex_unk.identity_certainty == "unknown"
    codex_unk.run_review(
        ReviewRequest(
            run_id="r2",
            spec=spec,
            worktree_path=tmp_path,
            base_sha="a",
            head_sha="b",
            diff_text="",
        )
    )
    assert "-m" not in captured_argvs[-1]

    # Antigravity request override beats constructor default
    agy = AntigravityRunner(model="default-m", runner_fn=_fake_agy)
    id_agy_override = resolve_effective_runner_identity_for_instance(
        agy, requested_model="override-m", source="spec.review_model"
    )
    assert id_agy_override.requested_model == "override-m"
    agy.run_review(
        ReviewRequest(
            run_id="r3",
            spec=spec,
            worktree_path=tmp_path,
            base_sha="a",
            head_sha="b",
            diff_text="",
            model="override-m",
        )
    )
    idx = captured_argvs[-1].index("--model")
    assert captured_argvs[-1][idx + 1] == "override-m"


def test_skeptic_gating_matrix_dedicated_same_kind_effort_only_and_explicit_overrides(
    temp_repo: Path,
) -> None:
    """Verify full Skeptic gating matrix under auto, blocking_only, all, and zero candidates."""
    cfg = load_config(temp_repo)
    sandbox = GitWorktreeSandbox(temp_repo, protected_paths=cfg.protected_paths)
    spec = _sample_spec()
    wt_path, base_sha = sandbox.prepare_worktree(spec.id, "fc/FIX-007-matrix", "main")
    try:
        (wt_path / "app" / "calc.py").write_text("VAL = 1\n", encoding="utf-8")
        head_sha = sandbox.commit_all(wt_path, "feat: add calc")
        diff_text = sandbox.get_diff(wt_path, base_sha)
        blocking = [_make_finding(file_path="app/calc.py", line=1)]

        # 1. Dedicated same-kind runner with identical model -> skipped under auto
        rev_same = _ScriptedLLMRunner(runner_kind="codex", model="gpt-5.4", findings=blocking)
        ver_same = _ScriptedLLMRunner(runner_kind="codex", model="gpt-5.4")
        orch_same = ReviewOrchestrator(
            sandbox=sandbox,
            runner=rev_same,
            skeptic_verifier_runner=ver_same,
            policy=ReviewPolicyConfig(skeptic_verifier_mode="auto"),
        )
        res_same = orch_same.execute_review(
            run_id="run-m1",
            spec=spec,
            worktree_path=wt_path,
            base_sha=base_sha,
            head_sha=head_sha,
            round_num=0,
            diff_text=diff_text,
            changed_files=["app/calc.py"],
        )
        assert res_same.passed is False
        assert len(ver_same.calls) == 0
        assert "reason=same_model" in res_same.output_log
        assert "identity_certainty=known" in res_same.output_log
        assert res_same.skeptic_summary is not None
        assert res_same.skeptic_summary.skip_reason == "same_model"

        # 2. Effort-only diff on same model -> NOT heterogeneous, skipped under auto
        rev_eff = _ScriptedLLMRunner(
            runner_kind="codex", model="gpt-5.4", effort=ReasoningEffort.HIGH, findings=blocking
        )
        ver_eff = _ScriptedLLMRunner(
            runner_kind="codex", model="gpt-5.4", effort=ReasoningEffort.LOW
        )
        orch_eff = ReviewOrchestrator(
            sandbox=sandbox,
            runner=rev_eff,
            skeptic_verifier_runner=ver_eff,
            policy=ReviewPolicyConfig(
                skeptic_verifier_mode="auto",
                skeptic_verifier_effort=ReasoningEffort.LOW,
            ),
        )
        res_eff = orch_eff.execute_review(
            run_id="run-m2",
            spec=spec.model_copy(update={"review_model": "gpt-5.4"}),
            worktree_path=wt_path,
            base_sha=base_sha,
            head_sha=head_sha,
            round_num=0,
            diff_text=diff_text,
            changed_files=["app/calc.py"],
        )
        assert len(ver_eff.calls) == 0
        assert res_eff.skeptic_summary is not None
        assert res_eff.skeptic_summary.skip_reason == "same_model"

        # 3. Dedicated same-kind runner with None model -> unknown_default, skipped under auto
        rev_unk = _ScriptedLLMRunner(runner_kind="codex", model="gpt-5.4", findings=blocking)
        ver_unk = _ScriptedLLMRunner(runner_kind="codex", model=None)
        orch_unk = ReviewOrchestrator(
            sandbox=sandbox,
            runner=rev_unk,
            skeptic_verifier_runner=ver_unk,
            policy=ReviewPolicyConfig(skeptic_verifier_mode="auto"),
        )
        res_unk = orch_unk.execute_review(
            run_id="run-m3",
            spec=spec,
            worktree_path=wt_path,
            base_sha=base_sha,
            head_sha=head_sha,
            round_num=0,
            diff_text=diff_text,
            changed_files=["app/calc.py"],
        )
        assert len(ver_unk.calls) == 0
        assert "reason=unknown_default" in res_unk.output_log
        assert res_unk.skeptic_summary is not None
        assert res_unk.skeptic_summary.skip_reason == "unknown_default"

        # 4. Distinct runner kinds -> heterogeneous_runner, runs under auto
        rev_div = _ScriptedLLMRunner(runner_kind="codex", model=None, findings=blocking)
        ver_div = _ScriptedLLMRunner(runner_kind="antigravity", model=None, refute_all=True)
        orch_div = ReviewOrchestrator(
            sandbox=sandbox,
            runner=rev_div,
            skeptic_verifier_runner=ver_div,
            policy=ReviewPolicyConfig(skeptic_verifier_mode="auto"),
        )
        res_div = orch_div.execute_review(
            run_id="run-m4",
            spec=spec,
            worktree_path=wt_path,
            base_sha=base_sha,
            head_sha=head_sha,
            round_num=0,
            diff_text=diff_text,
            changed_files=["app/calc.py"],
        )
        assert res_div.passed is True
        assert len(ver_div.calls) == 1
        assert res_div.skeptic_summary is not None
        assert res_div.skeptic_summary.invoked is True
        assert res_div.skeptic_summary.relation == "heterogeneous_runner"

        # 5. Explicit blocking_only / all overrides force-run even on MockRunner,
        #    and zero candidates forbid empty Skeptic calls.
        mock_force = MockRunner(
            {
                spec.id: MockScenario(
                    findings_by_round={
                        0: [
                            MockFindingSpec(
                                severity=FindingSeverity.MINOR,
                                file_path="app/calc.py",
                                line=1,
                                title="Minor style note",
                            )
                        ]
                    },
                    verifier_verdicts_by_round={
                        0: [
                            FindingVerificationVerdict(
                                finding_id="run-m5-r0-f1",
                                confirmed=False,
                                rationale="Not needed.",
                            )
                        ]
                    },
                )
            }
        )
        # blocking_only with only MINOR finding -> 0 candidates -> NO empty Skeptic call!
        orch_empty = ReviewOrchestrator(
            sandbox=sandbox,
            runner=mock_force,
            policy=ReviewPolicyConfig(skeptic_verifier_mode="blocking_only"),
        )
        orch_empty.execute_review(
            run_id="run-m5",
            spec=spec,
            worktree_path=wt_path,
            base_sha=base_sha,
            head_sha=head_sha,
            round_num=0,
            diff_text=diff_text,
            changed_files=["app/calc.py"],
        )
        assert [c.review_mode for c in mock_force.review_calls] == [ReviewMode.DISCOVERY]

        # mode="all" with MINOR finding -> force-runs Skeptic on MockRunner
        mock_force.review_calls.clear()
        orch_all = ReviewOrchestrator(
            sandbox=sandbox,
            runner=mock_force,
            policy=ReviewPolicyConfig(skeptic_verifier_mode="all"),
        )
        res_all = orch_all.execute_review(
            run_id="run-m5",
            spec=spec,
            worktree_path=wt_path,
            base_sha=base_sha,
            head_sha=head_sha,
            round_num=0,
            diff_text=diff_text,
            changed_files=["app/calc.py"],
        )
        assert [c.review_mode for c in mock_force.review_calls] == [
            ReviewMode.DISCOVERY,
            ReviewMode.SKEPTIC_VERIFY,
        ]
        assert res_all.findings[0].disposition == FindingDisposition.REFUTED_BY_VERIFIER
    finally:
        sandbox.cleanup_worktree(wt_path)


@pytest.mark.parametrize("skeptic_mode", ["off", "auto", "blocking_only"])
def test_always_on_deterministic_grounding_across_all_skeptic_modes(
    temp_repo: Path,
    skeptic_mode: str,
) -> None:
    """Zero-LLM deterministic anchor grounding runs unconditionally regardless of Skeptic mode."""
    cfg = load_config(temp_repo)
    sandbox = GitWorktreeSandbox(temp_repo, protected_paths=cfg.protected_paths)
    spec = _sample_spec()
    wt_path, base_sha = sandbox.prepare_worktree(spec.id, f"fc/FIX-007-g-{skeptic_mode}", "main")
    try:
        (wt_path / "app" / "calc.py").write_text(
            "def add(a, b):\n    return a + b\n", encoding="utf-8"
        )
        head_sha = sandbox.commit_all(wt_path, "feat: add calc")
        diff_text = sandbox.get_diff(wt_path, base_sha)

        findings = [
            # 1. Valid grounded finding
            _make_finding(
                fid="f-valid",
                file_path="app/calc.py",
                line=2,
                title="Valid grounded issue",
                changed_anchor=CodeAnchor(
                    side="head",
                    file_path="app/calc.py",
                    start_line=2,
                    end_line=2,
                    quote="return a + b",
                ),
            ),
            # 2. Fabricated quote in CodeAnchor -> downgraded deterministically
            _make_finding(
                fid="f-bad-quote",
                file_path="app/calc.py",
                line=2,
                title="Fabricated quote",
                changed_anchor=CodeAnchor(
                    side="head",
                    file_path="app/calc.py",
                    start_line=2,
                    end_line=2,
                    quote="return a * 999",
                ),
            ),
            # 3. Nonexistent file -> downgraded deterministically
            _make_finding(
                fid="f-missing-file",
                file_path="app/phantom_nonexistent.py",
                line=5,
                title="Hallucinated file",
            ),
            # 4. Bare out-of-bounds line on existing file -> annotated warning (fail-safe blocking)
            _make_finding(
                fid="f-oob-line",
                file_path="app/calc.py",
                line=99,
                title="Drifted line number",
            ),
        ]

        runner = _ScriptedLLMRunner(
            runner_kind="codex",
            model="gpt-5.4",
            findings=findings,
            refute_all=False,
        )
        orch = ReviewOrchestrator(
            sandbox=sandbox,
            runner=runner,
            policy=ReviewPolicyConfig(skeptic_verifier_mode=skeptic_mode),  # type: ignore[arg-type]
        )
        res = orch.execute_review(
            run_id="run-g1",
            spec=spec,
            worktree_path=wt_path,
            base_sha=base_sha,
            head_sha=head_sha,
            round_num=0,
            diff_text=diff_text,
            changed_files=["app/calc.py"],
        )
        assert "[Deterministic Grounding]" in res.output_log
        by_title = {item.title: item for item in res.findings}

        assert by_title["Valid grounded issue"].severity == FindingSeverity.MAJOR
        # Verbatim CodeAnchor quote matching was retired by REFACTOR-010; existing file stays active
        assert by_title["Fabricated quote"].severity == FindingSeverity.MAJOR
        assert by_title["Hallucinated file"].severity == FindingSeverity.MINOR
        assert "does not exist" in by_title["Hallucinated file"].disposition_reason
        assert by_title["Drifted line number"].severity == FindingSeverity.MAJOR
        assert "exceeds app/calc.py" in by_title["Drifted line number"].disposition_reason
        assert "deterministic grounding" in res.summary
    finally:
        sandbox.cleanup_worktree(wt_path)


def test_partial_match_slice_fetches_caller_protects_missing_context_and_ledger(
    temp_repo: Path,
) -> None:
    """Untouched caller context fetched; missing context unrefutable; ledger stays immune."""
    cfg = load_config(temp_repo)
    sandbox = GitWorktreeSandbox(temp_repo, protected_paths=cfg.protected_paths)
    spec = _sample_spec()
    wt_path, base_sha = sandbox.prepare_worktree(spec.id, "fc/FIX-007-ctx", "main")
    try:
        (wt_path / "app" / "caller.py").write_text(
            "from app.callee import compute\nRESULT = compute(1)\n", encoding="utf-8"
        )
        (wt_path / "app" / "callee.py").write_text(
            "def compute(x):\n    return x\n", encoding="utf-8"
        )
        prev_sha = sandbox.commit_all(wt_path, "feat: add caller and callee")

        # Round 1 changes ONLY callee.py (caller.py is untouched!)
        (wt_path / "app" / "callee.py").write_text(
            "def compute(x, y):\n    return x + y\n", encoding="utf-8"
        )
        head_sha = sandbox.commit_all(wt_path, "fix: add required parameter y")
        delta_diff, _ = sandbox.get_diff_between(wt_path, prev_sha, head_sha)

        f_changed = _make_finding(fid="f1", file_path="app/callee.py", line=1, title="Callee bug")
        f_caller = _make_finding(
            fid="f2",
            file_path="app/caller.py",
            line=2,
            title="Broken caller invocation",
            changed_anchor=CodeAnchor(
                side="head",
                file_path="app/callee.py",
                start_line=1,
                end_line=1,
                quote="def compute(x, y):",
            ),
            impact_anchor=CodeAnchor(
                side="head",
                file_path="app/caller.py",
                start_line=2,
                end_line=2,
                quote="RESULT = compute(1)",
            ),
        )
        # 1. Partial-match slice fetches untouched app/caller.py context explicitly
        sliced_diff, sliced_files = extract_diff_slice_for_findings(
            delta_diff,
            [f_changed, f_caller],
            sandbox=sandbox,
            worktree_path=wt_path,
            head_sha=head_sha,
        )
        assert "app/callee.py" in sliced_files
        assert "app/caller.py" in sliced_files
        assert "RESULT = compute(1)" in sliced_diff

        # 2. Missing candidate context forbids Skeptic refutation even when verifier refutes all
        ungrounded_on_diff = _make_finding(
            fid="f-missing-ctx",
            file_path="app/unreachable_context.py",
            line=3,
            title="Caller outside diff with unreadable context",
        )
        rev_runner = _ScriptedLLMRunner(
            runner_kind="codex", model="m1", findings=[f_changed, ungrounded_on_diff]
        )
        ver_runner = _ScriptedLLMRunner(runner_kind="antigravity", model="m2", refute_all=True)

        class _SelectiveSandbox(GitWorktreeSandbox):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, **kwargs)
                self._calls = 0

            def read_pinned_file_lines(
                self, worktree_path: Path, ref: str, file_path: str
            ) -> list[str] | None:
                if file_path == "app/unreachable_context.py":
                    self._calls += 1
                    if self._calls == 1:
                        return ["line1", "line2", "line3"]
                    return None
                return super().read_pinned_file_lines(worktree_path, ref, file_path)

        sel_sandbox = _SelectiveSandbox(temp_repo, protected_paths=cfg.protected_paths)
        orch_ctx = ReviewOrchestrator(
            sandbox=sel_sandbox,
            runner=rev_runner,
            skeptic_verifier_runner=ver_runner,
            policy=ReviewPolicyConfig(skeptic_verifier_mode="auto"),
        )
        res_ctx = orch_ctx.execute_review(
            run_id="run-ctx",
            spec=spec,
            worktree_path=wt_path,
            base_sha=prev_sha,
            head_sha=head_sha,
            round_num=0,
            diff_text=delta_diff,
            changed_files=["app/callee.py"],
        )
        by_title = {item.title: item for item in res_ctx.findings}
        # f_changed had diff context -> refuted by verifier
        assert by_title["Callee bug"].disposition == FindingDisposition.REFUTED_BY_VERIFIER
        # ungrounded_on_diff had missing context -> FORBIDDEN from refutation!
        missing_item = by_title["Caller outside diff with unreadable context"]
        assert missing_item.severity == FindingSeverity.MAJOR
        assert missing_item.disposition == FindingDisposition.ACTIVE
        assert "unavailable file context" in res_ctx.output_log

        # 3. Retained mandatory LEDGER_AUDIT obligations are NEVER passed to/downgraded by Skeptic
        prior_blocker = _make_finding(
            fid="run-led-r0-f1",
            round_num=0,
            severity=FindingSeverity.BLOCKER,
            file_path="app/callee.py",
            line=1,
            title="Mandatory unresolved ledger blocker",
        )
        rev_led = _ScriptedLLMRunner(
            runner_kind="codex",
            model="m1",
            findings=[_make_finding(file_path="app/callee.py", line=1, title="New delta issue")],
            ledger_resolutions=[
                LedgerResolutionVerdict(
                    finding_id="run-led-r0-f1",
                    status="unresolved",
                    rationale="Still broken.",
                )
            ],
        )
        ver_led = _ScriptedLLMRunner(runner_kind="antigravity", model="m2", refute_all=True)
        orch_led = ReviewOrchestrator(
            sandbox=sandbox,
            runner=rev_led,
            skeptic_verifier_runner=ver_led,
            policy=ReviewPolicyConfig(skeptic_verifier_mode="auto"),
        )
        res_led = orch_led.execute_review(
            run_id="run-led",
            spec=spec,
            worktree_path=wt_path,
            base_sha=base_sha,
            head_sha=head_sha,
            round_num=1,
            diff_text=sandbox.get_diff(wt_path, base_sha),
            changed_files=["app/callee.py", "app/caller.py"],
            prev_head_sha=prev_sha,
            prior_findings=[prior_blocker],
        )
        assert res_led.passed is False
        # Verifier saw ONLY the newly discovered delta finding, NEVER the retained ledger blocker
        assert len(ver_led.calls) == 1
        assert [f.title for f in ver_led.calls[0].prior_findings] == ["New delta issue"]
        retained = [f for f in res_led.findings if f.title == "Mandatory unresolved ledger blocker"]
        assert len(retained) == 1
        assert retained[0].severity == FindingSeverity.BLOCKER
        assert retained[0].disposition == FindingDisposition.ACTIVE
    finally:
        sandbox.cleanup_worktree(wt_path)


def test_projection_redaction_covers_anchor_quotes_and_ledger_resolutions() -> None:
    """`redact_run_detail` and `redact_ledger_resolution` scrub secrets in quotes/resolutions."""
    secret = "ghp_SecretAnchorToken9876543210"
    anchor = CodeAnchor(
        side="head",
        file_path="app/auth.py",
        start_line=1,
        end_line=1,
        quote=f"TOKEN = '{secret}'",
    )
    detail = RunDetail(
        id="run-001",
        spec_id="FIX-007",
        phase=RunPhase.NEEDS_HUMAN,
        branch_name="fc/FIX-007",
        target_branch="main",
        findings=[
            _make_finding(
                changed_anchor=anchor,
                impact_anchor=anchor.model_copy(update={"quote": f"use('{secret}')"}),
            )
        ],
    )
    redacted_detail = redact_run_detail(detail)
    changed_q = (
        redacted_detail.findings[0].changed_anchor.quote
        if redacted_detail.findings[0].changed_anchor
        else ""
    )
    impact_q = (
        redacted_detail.findings[0].impact_anchor.quote
        if redacted_detail.findings[0].impact_anchor
        else ""
    )
    assert secret not in changed_q
    assert "[REDACTED]" in changed_q
    assert secret not in impact_q

    res = LedgerResolutionVerdict(
        finding_id="f1",
        status="unresolved",
        rationale=f"Still exposing {secret}",
        still_blocking_detail=f"Header Authorization: Bearer {secret}",
        anchors=[anchor],
    )
    redacted_res = redact_ledger_resolution(res)
    assert secret not in redacted_res.rationale
    assert secret not in (redacted_res.still_blocking_detail or "")
    assert secret not in redacted_res.anchors[0].quote
    assert "[REDACTED]" in redacted_res.rationale
    assert "[REDACTED]" in (redacted_res.still_blocking_detail or "")
    assert "[REDACTED]" in redacted_res.anchors[0].quote


def test_dual_path_harness_denominators_advisories_cross_project_isolation_and_nonfatal_doctor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Skeptic denominators, >100 event cap bypass, dual-path Harness, non-fatal doctor."""
    monkeypatch.setattr("forgecruise.doctor.shutil.which", lambda name: f"/usr/bin/{name}")

    ws = tmp_path / "multi-ws"
    ws.mkdir()
    save_workspace_config(ws, WorkspaceConfig(runner=RunnerKind.CODEX, host=HostKind.LOCAL))

    # Project A: exact same known (codex, gpt-5.4), Tier-1 truncation, multi-round zero R1+
    repo_a = tmp_path / "repo-a"
    repo_a.mkdir()
    subprocess.run(
        ["/usr/bin/git", "init", "-b", "main"], cwd=repo_a, check=True, capture_output=True
    )
    proj_a_dir = ws / "projects" / "proj-a"
    proj_a_dir.mkdir(parents=True)
    (proj_a_dir / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "project_name": "proj-a",
                "repo_path": str(repo_a),
                "default_branch": "main",
                "runner": "codex",
                "coding_model": "gpt-5.4",
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    # Project B: unknown default model (codex, None) — NO same-model advisory or proj-a bleed
    repo_b = tmp_path / "repo-b"
    repo_b.mkdir()
    subprocess.run(
        ["/usr/bin/git", "init", "-b", "main"], cwd=repo_b, check=True, capture_output=True
    )
    proj_b_dir = ws / "projects" / "proj-b"
    proj_b_dir.mkdir(parents=True)
    (proj_b_dir / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "project_name": "proj-b",
                "repo_path": str(repo_b),
                "default_branch": "main",
                "runner": "codex",
                "coding_model": None,
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    ctx_a = load_workspace_project_context(ws, "proj-a")
    ctx_b = load_workspace_project_context(ws, "proj-b")
    FilesystemSpecStore(ctx_a.specs_root, repo_root=ctx_a.control_root).ensure_dirs()
    FilesystemSpecStore(ctx_b.specs_root, repo_root=ctx_b.control_root).ensure_dirs()

    with RuntimeStore(ctx_a.runtime_db) as store_a:
        for i in range(1, 4):
            run_id = f"run-00{i}"
            store_a.create_run(
                RunRecord(
                    id=run_id,
                    spec_id=f"FIX-00{i}",
                    phase=RunPhase.MERGED,
                    branch_name=f"fc/FIX-00{i}",
                    target_branch="main",
                    autofix_round=1,
                    review_ms=120,
                )
            )
            store_a.add_findings(
                [
                    _make_finding(
                        fid=f"{run_id}-r0-f1",
                        round_num=0,
                        severity=FindingSeverity.MAJOR,
                    ).model_copy(update={"run_id": run_id})
                ]
            )
        # Push >130 unrelated events first so `list_events(limit=100)` would miss later events!
        for n in range(130):
            store_a.append_event("run.heartbeat", f"Noise {n}", run_id="run-001")

        # Attempted + completed Skeptic (1 confirmed, 1 refuted out of 2)
        store_a.append_event(
            "review.skeptic_verified",
            "Verified 2 candidates",
            spec_id="FIX-001",
            run_id="run-001",
            payload={"candidates": 2, "confirmed": 1, "refuted": 1, "verdicts_total": 2},
        )
        # Attempted + errored Skeptic (3 attempted, 0 completed -> no distortion!)
        store_a.append_event(
            "review.skeptic_verified",
            "Errored Skeptic attempt",
            spec_id="FIX-002",
            run_id="run-002",
            payload={
                "candidates": 3,
                "completed": False,
                "confirmed": 0,
                "refuted": 0,
                "verdicts_total": 0,
            },
        )
        # Skipped same_model (4 candidates -> no distortion!)
        store_a.append_event(
            "review.skeptic_skipped",
            "Skipped same model",
            spec_id="FIX-003",
            run_id="run-003",
            payload={"skip_reason": "same_model", "candidates": 4},
        )
        # Recurring Tier-1 truncation (None ratio -> never fabricates 1.0!)
        store_a.append_event(
            "review.coverage_truncated",
            "Truncated 1",
            spec_id="FIX-001",
            run_id="run-001",
            payload={
                "tier1_truncated_bytes": 512,
                "tier1_coverage_ratio": None,
                "fail_closed": False,
            },
        )
        store_a.append_event(
            "review.coverage_truncated",
            "Truncated 2",
            spec_id="FIX-002",
            run_id="run-002",
            payload={
                "tier1_truncated_bytes": 256,
                "tier1_coverage_ratio": None,
                "fail_closed": True,
            },
        )

    with RuntimeStore(ctx_b.runtime_db) as store_b:
        store_b.create_run(
            RunRecord(
                id="run-001",  # Deliberate same run_id collision across projects!
                spec_id="FIX-001",
                phase=RunPhase.MERGED,
                branch_name="fc/FIX-001",
                target_branch="main",
                autofix_round=0,
                review_ms=80,
            )
        )
        store_b.append_event(
            "review.skeptic_skipped",
            "Skipped unknown model",
            spec_id="FIX-001",
            run_id="run-001",
            payload={"skip_reason": "unknown_default", "candidates": 2},
        )

    # 1. Verify projections.query_project_harness_snapshot in strict mode=ro
    with RuntimeStore(ctx_a.runtime_db, read_only=True) as ro_a:
        snap_a = query_project_harness_snapshot(ctx_a, store=ro_a, redact=True)
    assert snap_a.telemetry.skeptic_invoked_findings == 5  # 2 + 3 attempted
    assert snap_a.telemetry.skeptic_confirmed == 1
    assert snap_a.telemetry.skeptic_refuted == 1
    assert snap_a.telemetry.skeptic_skipped_same_model == 4
    assert snap_a.telemetry.skeptic_skipped_unknown_model == 0
    # Refutation rate uses completed verdicts (1 / (1 + 1) = 0.5)
    assert snap_a.telemetry.false_positive_filter_rate == 0.5

    titles_a = [s.title for s in snap_a.suggestions]
    assert any("heterogeneous review_runner" in t for t in titles_a)
    assert any("Tier-1 review diff truncation" in t for t in titles_a)
    assert any("zero-finding Round-1+" in t for t in titles_a)
    # Unknown historical coverage reported honestly as None/unknown, NEVER fabricated as 100%/1.0
    trunc_sug = next(s for s in snap_a.suggestions if "Tier-1 review diff truncation" in s.title)
    assert "unknown (None)" in trunc_sug.evidence
    assert "100.0%" not in trunc_sug.evidence

    # Project B has unknown_default -> NO false same-model advisory and ZERO proj-a contamination!
    with RuntimeStore(ctx_b.runtime_db, read_only=True) as ro_b:
        snap_b = query_project_harness_snapshot(ctx_b, store=ro_b, redact=True)
    assert snap_b.telemetry.skeptic_invoked_findings == 0
    assert snap_b.telemetry.skeptic_skipped_same_model == 0
    assert snap_b.telemetry.skeptic_skipped_unknown_model == 2
    assert not any("heterogeneous review_runner" in s.title for s in snap_b.suggestions)
    assert not any("Tier-1 review diff truncation" in s.title for s in snap_b.suggestions)

    # 2. Verify multi-project FastAPI GET /api/harness parity + zero cross-project contamination
    ws_app = create_workspace_app(ws, web_dist_dir=tmp_path / "no-dist")
    with TestClient(ws_app) as client:
        all_harness = client.get("/api/harness").json()
        assert all_harness["telemetry"]["skeptic_invoked_findings"] == 5
        assert all_harness["telemetry"]["skeptic_confirmed"] == 1
        assert all_harness["telemetry"]["skeptic_refuted"] == 1
        assert all_harness["telemetry"]["skeptic_skipped_same_model"] == 4
        assert all_harness["telemetry"]["skeptic_skipped_unknown_model"] == 2
        assert all_harness["telemetry"]["false_positive_filter_rate"] == 0.5
        # Only proj-a suggestions carry the same-model/truncation advisories, never [proj-b]
        assert any(
            s["title"].startswith("[proj-a]") and "heterogeneous review_runner" in s["title"]
            for s in all_harness["suggestions"]
        )
        assert not any(
            s["title"].startswith("[proj-b]") and "heterogeneous review_runner" in s["title"]
            for s in all_harness["suggestions"]
        )

        # Single-project filtered GET /api/harness matches projections helper identically
        proj_a_api = client.get("/api/harness", params={"project": "proj-a"}).json()
        assert proj_a_api == snap_a.model_dump(mode="json")

    # 3. Verify `doctor` advisories are strictly non-fatal (`exit_code == 0`) & honest
    doc_a = run_doctor(ws, project="proj-a")
    assert doc_a.exit_code == 0
    assert doc_a.report["ok"] is True
    assert doc_a.report["coding_review_relation"] == "same_model"
    assert doc_a.report["historical_tier1_coverage"] is None
    adv_codes_a = {a["code"] for a in doc_a.report["advisories"]}
    assert {
        "same_model_coding_review",
        "recurring_tier1_coverage_truncation",
        "persistent_zero_finding_round1_plus",
    } <= adv_codes_a

    doc_b = run_doctor(ws, project="proj-b")
    assert doc_b.exit_code == 0
    assert doc_b.report["ok"] is True
    assert doc_b.report["coding_review_relation"] == "unknown_default"
    assert doc_b.report["effective_runners"]["coding"]["identity_certainty"] == "unknown"
    assert doc_b.report["advisories"] == []


def test_doctor_strictly_readonly_never_creates_missing_db(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`run_doctor` opens runtime.db strictly in mode=ro and never creates a missing DB."""
    monkeypatch.setattr("forgecruise.doctor.shutil.which", lambda name: f"/usr/bin/{name}")
    from forgecruise.config import runtime_db_path

    repo = tmp_path / "fresh-doc-repo"
    repo.mkdir()
    subprocess.run(
        ["/usr/bin/git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True
    )
    save_config(
        repo,
        ProjectConfig(
            project_name="fresh-doc",
            runner=RunnerKind.CODEX,
            coding_model="gpt-5.4",
            default_branch="main",
        ),
    )
    db_file = runtime_db_path(repo)
    assert not db_file.exists()

    result = run_doctor(repo)
    assert result.exit_code == 0
    assert not db_file.exists(), "doctor must never create or write runtime.db"
    assert any(a["code"] == "same_model_coding_review" for a in result.report["advisories"])


def test_skeptic_incomplete_status_duplicate_verdicts_and_single_pinned_anchor_read(
    tmp_path: Path,
) -> None:
    """Non-complete Skeptic fails safe, duplicate verdicts dedupe, and anchor reads once."""
    from forgecruise.harness.telemetry import compute_telemetry
    from forgecruise.models import ReviewCompletionStatus, RuntimeEvent
    from forgecruise.review import ground_candidate_blocking_findings

    repo = tmp_path / "grounding-read-repo"
    repo.mkdir()
    (repo / "src").mkdir()
    (repo / "src" / "app.py").write_text("def run():\n    return 1\n", encoding="utf-8")

    def _git(*args: str) -> str:
        proc = subprocess.run(
            ["/usr/bin/git", *args],
            cwd=repo,
            check=True,
            capture_output=True,
            text=True,
        )
        return proc.stdout.strip()

    _git("init", "-b", "main")
    _git("config", "user.email", "dev@example.com")
    _git("config", "user.name", "Dev")
    _git("add", ".")
    _git("commit", "-m", "init")
    base_sha = _git("rev-parse", "HEAD")

    (repo / "src" / "app.py").write_text("def run():\n    return 2\n", encoding="utf-8")
    _git("add", ".")
    _git("commit", "-m", "update")
    head_sha = _git("rev-parse", "HEAD")

    sandbox = GitWorktreeSandbox(repo, protected_paths=[])
    diff_text = sandbox.get_diff(repo, base_sha)
    spec = _sample_spec(spec_id="FIX-707")

    # 1. Single pinned read per anchor (`prev` side reads `prev_head_sha` directly once)
    read_calls: list[tuple[str, str]] = []
    orig_read = sandbox.read_pinned_file_lines

    def _counting_read(worktree: Path, ref: str, rel_path: str) -> list[str] | None:
        read_calls.append((ref, rel_path))
        return orig_read(worktree, ref, rel_path)

    sandbox.read_pinned_file_lines = _counting_read  # type: ignore[method-assign]
    anchored_finding = _make_finding(
        fid="f-anchor",
        file_path="src/app.py",
        line=2,
        changed_anchor=CodeAnchor(
            file_path="src/app.py",
            side="prev",
            start_line=2,
            end_line=2,
            quote="return 1",
        ),
    )
    grounded, _logs = ground_candidate_blocking_findings(
        [anchored_finding],
        sandbox=sandbox,
        worktree_path=repo,
        head_sha=head_sha,
        base_sha=base_sha,
        prev_head_sha=base_sha,
        diff_text=diff_text,
        allow_worktree_head=False,
    )
    assert grounded[0].severity == FindingSeverity.MAJOR
    # Head-side file-existence grounding reads `head_sha` once (no verbatim prev-quote matching)
    assert read_calls.count((head_sha, "src/app.py")) == 1

    # Restore unmodified sandbox for orchestrator checks
    sandbox = GitWorktreeSandbox(repo, protected_paths=[])

    # 2. Non-complete Skeptic result fails safe and records invoked=True, completed=False
    reviewer = _ScriptedLLMRunner(
        runner_kind="codex",
        model="gpt-5.4",
        findings=[_make_finding(fid="f-inc", file_path="src/app.py", line=2)],
    )

    class _IncompleteSkeptic(_ScriptedLLMRunner):
        def run_review(self, request: ReviewRequest) -> ReviewResult:
            self.calls.append(request)
            return ReviewResult(
                summary="truncated skeptic response",
                findings=[],
                verdicts=[
                    FindingVerificationVerdict(
                        finding_id=request.prior_findings[0].id,
                        confirmed=False,
                        rationale="should not be applied when incomplete",
                    )
                ],
                completion_status=ReviewCompletionStatus.INCOMPLETE,
                incomplete_reason="skeptic stdout truncated",
                duration_ms=25,
            )

    inc_verifier = _IncompleteSkeptic(runner_kind="antigravity", model="gemini-3.1-pro")
    orch_inc = ReviewOrchestrator(
        sandbox=sandbox,
        runner=reviewer,
        skeptic_verifier_runner=inc_verifier,
        policy=ReviewPolicyConfig(skeptic_verifier_mode="auto"),
    )
    res_inc = orch_inc.execute_review(
        run_id="run-inc",
        spec=spec,
        worktree_path=repo,
        base_sha=base_sha,
        head_sha=head_sha,
        round_num=0,
        diff_text=diff_text,
        changed_files=["src/app.py"],
    )
    assert len(inc_verifier.calls) == 1
    assert res_inc.passed is False
    assert res_inc.findings[0].disposition == FindingDisposition.ACTIVE
    assert res_inc.skeptic_summary is not None
    assert res_inc.skeptic_summary.invoked is True
    assert res_inc.skeptic_summary.completed is False
    assert res_inc.skeptic_summary.candidate_count == 1
    assert res_inc.skeptic_summary.confirmed_count == 0
    assert res_inc.skeptic_summary.refuted_count == 0

    # Telemetry ignores confirmed/refuted on events explicitly flagged completed=False
    run_rec = RunRecord(
        id="run-inc",
        spec_id=spec.id,
        branch_name="fc/fix-707",
        target_branch="main",
        phase=RunPhase.NEEDS_HUMAN,
        review_ms=100,
    )
    tel = compute_telemetry(
        [run_rec],
        [],
        events=[
            RuntimeEvent(
                id=1,
                event_type="review.skeptic_verified",
                spec_id=spec.id,
                run_id="run-inc",
                message="incomplete skeptic",
                payload={
                    "completed": False,
                    "candidates": 2,
                    "confirmed": 1,
                    "refuted": 1,
                },
            )
        ],
    )
    assert tel.skeptic_invoked_findings == 2
    assert tel.skeptic_confirmed == 0
    assert tel.skeptic_refuted == 0
    assert tel.false_positive_filter_rate == 0.0

    # 3. Duplicate verdicts for the same finding_id are counted once
    class _DupVerdictSkeptic(_ScriptedLLMRunner):
        def run_review(self, request: ReviewRequest) -> ReviewResult:
            self.calls.append(request)
            fid = request.prior_findings[0].id
            return ReviewResult(
                summary="duplicate verdicts",
                findings=[],
                verdicts=[
                    FindingVerificationVerdict(finding_id=fid, confirmed=True, rationale="first"),
                    FindingVerificationVerdict(finding_id=fid, confirmed=True, rationale="dup"),
                ],
                duration_ms=15,
            )

    dup_verifier = _DupVerdictSkeptic(runner_kind="antigravity", model="gemini-3.1-pro")
    orch_dup = ReviewOrchestrator(
        sandbox=sandbox,
        runner=reviewer,
        skeptic_verifier_runner=dup_verifier,
        policy=ReviewPolicyConfig(skeptic_verifier_mode="auto"),
    )
    res_dup = orch_dup.execute_review(
        run_id="run-dup",
        spec=spec,
        worktree_path=repo,
        base_sha=base_sha,
        head_sha=head_sha,
        round_num=0,
        diff_text=diff_text,
        changed_files=["src/app.py"],
    )
    assert res_dup.skeptic_summary is not None
    assert res_dup.skeptic_summary.invoked is True
    assert res_dup.skeptic_summary.completed is True
    assert res_dup.skeptic_summary.candidate_count == 1
    assert res_dup.skeptic_summary.confirmed_count == 1
    assert res_dup.skeptic_summary.refuted_count == 0
