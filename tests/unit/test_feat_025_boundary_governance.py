"""Comprehensive unit & integration tests for FEAT-025 boundary governance, grants, and v5 DB."""

from __future__ import annotations

import sqlite3
import stat
import subprocess
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient
from forgecruise.ade.orca import OrcaWorktreeSandbox
from forgecruise.api.app import create_app, create_workspace_app
from forgecruise.config import (
    BoundaryPolicyConfig,
    ConfigError,
    ProjectConfig,
    SandboxKind,
    WorkspaceConfig,
    WorkspaceContext,
    WorkspaceMode,
    compute_boundary_policy_digest,
    load_workspace_project_context,
    save_project_config,
    save_workspace_config,
)
from forgecruise.demo import create_demo_workspace
from forgecruise.factory import build_sandbox
from forgecruise.models import (
    AllowedPathsMode,
    ApprovedPathBlob,
    BoundaryApprovalGrant,
    BoundaryNonWaivableReason,
    ChangedFileStatus,
    ControlIntentKind,
    FileChangeKind,
    HandoffEnvelope,
    HandoffStage,
    HandoffState,
    NeedsHumanGate,
    PathBoundaryCheck,
    RunDetail,
    RunPhase,
    RunRecord,
    RunStage,
    SpecContract,
    SpecKind,
    SpecStatus,
    SpecView,
    compute_spec_sha,
)
from forgecruise.models import TestIntegrityMode as IntegrityMode
from forgecruise.projections import (
    build_spec_views,
    open_readonly_runtime_store,
    project_spec_views,
    redact_run_detail,
    redact_run_record,
    redact_spec_view,
)
from forgecruise.specs import FilesystemSpecStore
from forgecruise.store import LATEST_SCHEMA_VERSION, RuntimeStore
from forgecruise.workspace import (
    GitWorktreeSandbox,
    evaluate_path_boundaries,
    paths_may_overlap,
    snapshot_path_blobs,
    verify_boundary_grant,
)
from pydantic import ValidationError


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["/usr/bin/git", "-c", "core.hooksPath=/dev/null", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


# ---------------------------------------------------------------------------
# 1. Declarative BoundaryPolicyConfig, Layering, Digest, Factory & Demo
# ---------------------------------------------------------------------------


def test_boundary_policy_config_defaults_layering_null_clearing_and_digest(
    tmp_path: Path,
) -> None:
    # 1. Fail-closed backward-compatible defaults
    cfg = ProjectConfig()
    assert cfg.protected_paths == ["tests/", ".github/", ".forgecruise/"]
    assert cfg.boundary_policy.allowed_paths_mode == AllowedPathsMode.HARD
    assert cfg.boundary_policy.test_integrity_mode == IntegrityMode.AUDIT
    assert "tests/" in cfg.boundary_policy.test_paths
    assert "**/conftest.py" in cfg.boundary_policy.verification_control_paths
    assert cfg.boundary_policy.max_files_warning == 25
    assert cfg.boundary_policy.max_lines_warning == 1200

    # 2. `boundary_policy: null` normalizes cleanly to defaults
    null_cfg = ProjectConfig.model_validate({"project_name": "demo", "boundary_policy": None})
    assert null_cfg.boundary_policy == BoundaryPolicyConfig()

    # 3. Unknown key or non-mapping fails cleanly
    with pytest.raises(ValidationError):
        ProjectConfig.model_validate({"boundary_policy": {"bogus_key": True}})
    with pytest.raises(ConfigError, match="boundary_policy"):
        ProjectConfig.model_validate({"boundary_policy": True})

    # 4. Deterministic digest changes on policy or protected_paths mutation & ignores list order
    d1 = compute_boundary_policy_digest(
        [".github/", "tests/"],
        BoundaryPolicyConfig(allowed_paths_mode=AllowedPathsMode.HARD),
    )
    d2 = compute_boundary_policy_digest(
        ["tests/", ".github/"],
        BoundaryPolicyConfig(allowed_paths_mode=AllowedPathsMode.HARD),
    )
    d3 = compute_boundary_policy_digest(
        ["tests/", ".github/"],
        BoundaryPolicyConfig(allowed_paths_mode=AllowedPathsMode.ADVISORY),
    )
    assert d1 == d2
    assert d1 != d3

    # 5. Multi-layer workspace.yaml -> project config.yaml -> local.yaml global & per-project
    ws_root = tmp_path / "ws"
    repo_dir = tmp_path / "target-repo"
    repo_dir.mkdir()
    ws_cfg = WorkspaceConfig(
        boundary_policy=BoundaryPolicyConfig(
            allowed_paths_mode=AllowedPathsMode.ADVISORY,
            test_integrity_mode=IntegrityMode.HARD,
            max_files_warning=40,
            max_lines_warning=2000,
        )
    )
    save_workspace_config(ws_root, ws_cfg)
    assert ws_cfg.boundary_policy.allowed_paths_mode == AllowedPathsMode.ADVISORY

    proj_dir = ws_root / "projects" / "alpha"
    proj_dir.mkdir(parents=True)
    (proj_dir / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "project_name": "alpha",
                "repo_path": str(repo_dir),
                "boundary_policy": {"max_files_warning": 30},
            }
        ),
        encoding="utf-8",
    )
    ctx_no_local = load_workspace_project_context(ws_root, "alpha")
    assert ctx_no_local.config.boundary_policy.allowed_paths_mode == AllowedPathsMode.ADVISORY
    assert ctx_no_local.config.boundary_policy.test_integrity_mode == IntegrityMode.HARD
    assert ctx_no_local.config.boundary_policy.max_files_warning == 30
    assert ctx_no_local.config.boundary_policy.max_lines_warning == 2000

    (ws_root / ".forgecruise" / "local.yaml").write_text(
        yaml.safe_dump(
            {
                "boundary_policy": {"test_integrity_mode": "audit", "max_lines_warning": None},
                "projects": {
                    "alpha": {
                        "boundary_policy": {"max_files_warning": 15},
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    ctx_local = load_workspace_project_context(ws_root, "alpha")
    assert ctx_local.config.boundary_policy.allowed_paths_mode == AllowedPathsMode.ADVISORY
    assert ctx_local.config.boundary_policy.test_integrity_mode == IntegrityMode.AUDIT
    assert ctx_local.config.boundary_policy.max_files_warning == 15
    assert ctx_local.config.boundary_policy.max_lines_warning == 1200  # null restored default

    # Unknown nested key in local.yaml raises ConfigError
    (ws_root / ".forgecruise" / "local.yaml").write_text(
        yaml.safe_dump({"boundary_policy": {"unknown_setting": 1}}),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="boundary_policy"):
        load_workspace_project_context(ws_root, "alpha")


def test_factory_wires_boundary_policy_and_demo_gate2_stays_deterministic(tmp_path: Path) -> None:
    policy = BoundaryPolicyConfig(
        allowed_paths_mode=AllowedPathsMode.ADVISORY,
        test_integrity_mode=IntegrityMode.HARD,
        max_files_warning=12,
    )
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    base_ctx = WorkspaceContext(
        mode=WorkspaceMode.SINGLE_REPO,
        workspace_root=repo_dir,
        control_root=repo_dir,
        config=ProjectConfig(boundary_policy=policy),
        specs_root=repo_dir / "specs",
        lessons_dir=repo_dir / "specs" / "lessons",
        state_dir=repo_dir / ".forgecruise" / "state",
        runtime_db=repo_dir / ".forgecruise" / "state" / "runtime.db",
        worktrees_dir=repo_dir / ".forgecruise" / "state" / "worktrees",
        target_repo=repo_dir,
    )
    git_sb = build_sandbox(base_ctx)
    assert isinstance(git_sb, GitWorktreeSandbox)
    assert git_sb.boundary_policy == policy

    orca_ctx = base_ctx.model_copy(
        update={"config": ProjectConfig(sandbox=SandboxKind.ORCA, boundary_policy=policy)}
    )
    orca_sb = build_sandbox(orca_ctx)
    assert isinstance(orca_sb, OrcaWorktreeSandbox)
    assert orca_sb.boundary_policy == policy

    # Demo workspace Gate #2 fixture pauses cleanly at PATH_BOUNDARY_VIOLATION
    demo_repo = create_demo_workspace(tmp_path / "demo")
    with RuntimeStore(demo_repo / ".forgecruise" / "state" / "runtime.db", read_only=True) as st:
        runs = st.list_runs()
        gate2 = [r for r in runs if r.needs_human_gate == NeedsHumanGate.PATH_BOUNDARY_VIOLATION]
        assert len(gate2) == 1
        assert gate2[0].phase == RunPhase.NEEDS_HUMAN


# ---------------------------------------------------------------------------
# 2. Content-Addressed Literal-Only BoundaryApprovalGrant Verification
# ---------------------------------------------------------------------------


def test_boundary_approval_grant_literal_matching_content_deletion_chmod_and_descendant(
    temp_repo: Path,
) -> None:
    policy = BoundaryPolicyConfig(
        allowed_paths_mode=AllowedPathsMode.HARD,
        test_integrity_mode=IntegrityMode.AUDIT,
    )
    protected = ["tests/", ".github/", ".forgecruise/"]
    sandbox = GitWorktreeSandbox(
        temp_repo,
        protected_paths=protected,
        boundary_policy=policy,
    )
    spec = SpecContract(
        id="FEAT-250",
        slug="grant-test",
        title="Verify literal content-addressed grants",
        kind=SpecKind.FEAT,
        allowed_paths=["app/"],
    )
    spec_sha = compute_spec_sha(spec)
    policy_digest = compute_boundary_policy_digest(protected, policy)

    wt, base_sha = sandbox.prepare_worktree(spec.id, "fc/FEAT-250-grant-test", "main")
    try:
        # Create a literal wildcard-named file AND a sibling file matching the glob
        literal_star = "tests/test_*.py"
        literal_qmark = "tests/test_?.py"
        sibling_test = "tests/test_alpha.py"
        (wt / literal_star).write_text("def test_star():\n    assert True\n", encoding="utf-8")
        (wt / literal_qmark).write_text("def test_q():\n    assert True\n", encoding="utf-8")
        (wt / sibling_test).write_text("def test_alpha():\n    assert True\n", encoding="utf-8")
        head_1 = sandbox.commit_all(wt, "feat: add test files")

        # Snapshot ONLY literal `tests/test_*.py` and `tests/test_?.py` (NOT `tests/test_alpha.py`)
        blobs = snapshot_path_blobs(wt, base_sha, head_1, [literal_star, literal_qmark])
        assert [b.path for b in blobs] == sorted([literal_star, literal_qmark])
        for entry in blobs:
            assert entry.base_blob_oid is None
            assert entry.base_mode is None
            assert entry.head_blob_oid is not None
            assert entry.head_mode == "100644"

        grant = BoundaryApprovalGrant(
            run_id="run-001",
            base_sha=base_sha,
            head_sha=head_1,
            spec_sha=spec_sha,
            policy_digest=policy_digest,
            approved_entries=blobs,
        )

        # (a) Wildcard filenames match ONLY exact literal names, NEVER glob-matched siblings!
        verified = verify_boundary_grant(wt, base_sha, head_1, spec_sha, policy_digest, grant)
        assert verified == {literal_star, literal_qmark}
        assert sibling_test not in verified

        check_1 = sandbox.check_path_boundaries(wt, base_sha, spec, grant=grant, spec_sha=spec_sha)
        assert check_1.passed is False
        assert check_1.unauthorized_protected == [sibling_test]
        assert literal_star not in check_1.unauthorized_protected
        assert literal_qmark not in check_1.unauthorized_protected
        assert check_1.waivable is True

        # Grant covering all three passes cleanly at head_1
        all_blobs = snapshot_path_blobs(
            wt, base_sha, head_1, [literal_star, literal_qmark, sibling_test]
        )
        full_grant = grant.model_copy(update={"approved_entries": all_blobs})
        check_full = sandbox.check_path_boundaries(
            wt, base_sha, spec, grant=full_grant, spec_sha=spec_sha
        )
        assert check_full.passed is True
        assert check_full.waivable is False

        # (b) Unrelated sibling edit on descendant commit keeps grant valid!
        (wt / "app" / "sibling.py").write_text("SIBLING = 1\n", encoding="utf-8")
        head_desc = sandbox.commit_all(wt, "feat: unrelated app sibling edit")
        check_desc = sandbox.check_path_boundaries(
            wt, base_sha, spec, grant=full_grant, spec_sha=spec_sha
        )
        assert check_desc.passed is True
        assert verify_boundary_grant(
            wt, base_sha, head_desc, spec_sha, policy_digest, full_grant
        ) == {literal_star, literal_qmark, sibling_test}

        # (c) Uncommitted tampering of an approved file cannot ride on committed grant!
        (wt / sibling_test).write_text("def test_alpha():\n    assert False\n", encoding="utf-8")
        check_dirty = sandbox.check_path_boundaries(
            wt, base_sha, spec, grant=full_grant, spec_sha=spec_sha
        )
        assert check_dirty.passed is False
        assert sibling_test in check_dirty.unauthorized_protected

        # (d) Same-file content replacement committed on descendant invalidates that path!
        head_edited = sandbox.commit_all(wt, "feat: tamper approved test content")
        verified_edited = verify_boundary_grant(
            wt, base_sha, head_edited, spec_sha, policy_digest, full_grant
        )
        assert sibling_test not in verified_edited
        assert literal_star in verified_edited
        check_edited = sandbox.check_path_boundaries(
            wt, base_sha, spec, grant=full_grant, spec_sha=spec_sha
        )
        assert check_edited.passed is False
        assert check_edited.unauthorized_protected == [sibling_test]

        # (e) chmod (+x mode change 100644 -> 100755) invalidates literal_star!
        star_file = wt / literal_star
        star_file.chmod(star_file.stat().st_mode | stat.S_IEXEC)
        head_chmod = sandbox.commit_all(wt, "chore: chmod approved file")
        verified_chmod = verify_boundary_grant(
            wt, base_sha, head_chmod, spec_sha, policy_digest, full_grant
        )
        assert literal_star not in verified_chmod
        assert literal_qmark in verified_chmod

        # (f) Deletion of approved file invalidates literal_qmark!
        (wt / literal_qmark).unlink()
        head_deleted = sandbox.commit_all(wt, "chore: delete approved file")
        verified_deleted = verify_boundary_grant(
            wt, base_sha, head_deleted, spec_sha, policy_digest, full_grant
        )
        assert literal_qmark not in verified_deleted

        # (g) Wrong spec_sha, policy_digest, base_sha, or non-descendant head fails closed!
        assert (
            verify_boundary_grant(wt, base_sha, head_desc, "wrong-spec", policy_digest, full_grant)
            == set()
        )
        assert (
            verify_boundary_grant(wt, base_sha, head_desc, spec_sha, "wrong-digest", full_grant)
            == set()
        )
        assert (
            verify_boundary_grant(wt, "0" * 40, head_desc, spec_sha, policy_digest, full_grant)
            == set()
        )
        # Rewind to base_sha (not a descendant of head_1)
        assert (
            verify_boundary_grant(wt, base_sha, base_sha, spec_sha, policy_digest, full_grant)
            == set()
        )
    finally:
        sandbox.cleanup_worktree(wt)


# ---------------------------------------------------------------------------
# 3. Operation-Aware Test Integrity, Verification Control Paths & Advisory Mode
# ---------------------------------------------------------------------------


def test_verification_control_paths_and_operation_aware_test_integrity_modes() -> None:
    # Opted-in layered setup where `tests/` is removed from `protected_paths`
    protected = [".github/", ".forgecruise/"]
    statuses = [
        ChangedFileStatus(path="app/feature.py", change_kind=FileChangeKind.MODIFIED),
        ChangedFileStatus(path="tests/test_new_feature.py", change_kind=FileChangeKind.ADDED),
        ChangedFileStatus(path="tests/conftest.py", change_kind=FileChangeKind.ADDED),
        ChangedFileStatus(path="pyproject.toml", change_kind=FileChangeKind.MODIFIED),
        ChangedFileStatus(path="web/vite.config.ts", change_kind=FileChangeKind.MODIFIED),
        ChangedFileStatus(path="docs/notes.md", change_kind=FileChangeKind.ADDED),
    ]
    changed = [s.path for s in statuses]

    # (a) AUDIT + ADVISORY: populates signals without failing passed
    audit_policy = BoundaryPolicyConfig(
        allowed_paths_mode=AllowedPathsMode.ADVISORY,
        test_integrity_mode=IntegrityMode.AUDIT,
    )
    audit_res = evaluate_path_boundaries(
        changed_files=changed,
        protected_paths=protected,
        allowed_paths=["app/"],
        authorized_protected_paths=[],
        file_statuses=statuses,
        boundary_policy=audit_policy,
    )
    assert audit_res.passed is True
    assert audit_res.added_test_files == ["tests/test_new_feature.py"]
    assert audit_res.modified_or_deleted_test_files == []
    assert audit_res.verification_control_files == [
        "pyproject.toml",
        "tests/conftest.py",
        "web/vite.config.ts",
    ]
    assert "docs/notes.md" in audit_res.advisory_outside_allowed
    assert audit_res.outside_allowed == []

    # (b) HARD + ADVISORY: added ordinary test passes, while added conftest.py / pyproject /
    # vite.config.ts fail as unauthorized_protected!
    hard_policy = BoundaryPolicyConfig(
        allowed_paths_mode=AllowedPathsMode.ADVISORY,
        test_integrity_mode=IntegrityMode.HARD,
    )
    hard_added_only = evaluate_path_boundaries(
        changed_files=["app/feature.py", "tests/test_new_feature.py"],
        protected_paths=protected,
        allowed_paths=["app/"],
        authorized_protected_paths=[],
        file_statuses=[
            ChangedFileStatus(path="app/feature.py", change_kind=FileChangeKind.MODIFIED),
            ChangedFileStatus(path="tests/test_new_feature.py", change_kind=FileChangeKind.ADDED),
        ],
        boundary_policy=hard_policy,
    )
    assert hard_added_only.passed is True
    assert hard_added_only.added_test_files == ["tests/test_new_feature.py"]

    hard_verif = evaluate_path_boundaries(
        changed_files=changed,
        protected_paths=protected,
        allowed_paths=["app/"],
        authorized_protected_paths=[],
        file_statuses=statuses,
        boundary_policy=hard_policy,
    )
    assert hard_verif.passed is False
    assert hard_verif.waivable is True
    assert hard_verif.unauthorized_protected == [
        "pyproject.toml",
        "tests/conftest.py",
        "web/vite.config.ts",
    ]
    assert "tests/test_new_feature.py" not in hard_verif.unauthorized_protected

    # Modified / deleted ordinary test files fail in HARD mode but are audited in AUDIT mode
    mod_del_statuses = [
        ChangedFileStatus(path="tests/test_existing.py", change_kind=FileChangeKind.MODIFIED),
        ChangedFileStatus(path="web/src/App.test.tsx", change_kind=FileChangeKind.DELETED),
    ]
    hard_mod_del = evaluate_path_boundaries(
        changed_files=[s.path for s in mod_del_statuses],
        protected_paths=protected,
        allowed_paths=["app/"],
        authorized_protected_paths=[],
        file_statuses=mod_del_statuses,
        boundary_policy=hard_policy,
    )
    assert hard_mod_del.passed is False
    assert hard_mod_del.modified_or_deleted_test_files == [
        "tests/test_existing.py",
        "web/src/App.test.tsx",
    ]
    assert hard_mod_del.unauthorized_protected == [
        "tests/test_existing.py",
        "web/src/App.test.tsx",
    ]

    # (c) OFF mode suppresses test_paths and verification_control_paths signals
    off_policy = BoundaryPolicyConfig(
        allowed_paths_mode=AllowedPathsMode.ADVISORY,
        test_integrity_mode=IntegrityMode.OFF,
    )
    off_res = evaluate_path_boundaries(
        changed_files=changed,
        protected_paths=protected,
        allowed_paths=["app/"],
        authorized_protected_paths=[],
        file_statuses=statuses,
        boundary_policy=off_policy,
    )
    assert off_res.passed is True
    assert off_res.added_test_files == []
    assert off_res.modified_or_deleted_test_files == []
    assert off_res.verification_control_files == []


def test_paths_may_overlap_includes_authorized_protected_paths() -> None:
    assert paths_may_overlap(["app/"], ["web/"]) is False
    assert (
        paths_may_overlap(
            ["app/"],
            ["web/"],
            authorized_protected_a=["tests/test_shared.py"],
            authorized_protected_b=["tests/"],
        )
        is True
    )
    assert (
        paths_may_overlap(
            ["app/"],
            ["web/"],
            authorized_protected_a=["tests/test_a.py"],
            authorized_protected_b=["tests/test_b.py"],
        )
        is False
    )


# ---------------------------------------------------------------------------
# 4. Fail-Closed Non-Waivable Reasons (Symlink Replacement, Type-Change T,
#    Gitlink 160000, Untrusted Ignored File with Unchanged .gitignore)
# ---------------------------------------------------------------------------


def test_fail_closed_nonwaivable_reasons_symlink_t_gitlink_and_unchanged_gitignore(
    temp_repo: Path, tmp_path: Path
) -> None:
    # Add an ignored pattern to committed .gitignore so .gitignore stays UNCHANGED in tests
    gi = temp_repo / ".gitignore"
    gi.write_text(
        gi.read_text(encoding="utf-8") + "*.secret\ndist/\nnode_modules/\n",
        encoding="utf-8",
    )
    _git(temp_repo, "add", ".gitignore")
    _git(temp_repo, "commit", "-m", "chore: add static gitignore patterns")

    outside = tmp_path / "outside_target.txt"
    outside.write_text("SECRET_CONTENT\n", encoding="utf-8")

    sandbox = GitWorktreeSandbox(temp_repo, protected_paths=[".github/", ".forgecruise/"])
    spec = SpecContract(
        id="FEAT-251",
        slug="nonwaivable",
        title="Verify fail-closed non-waivable checks",
        kind=SpecKind.FIX,
        allowed_paths=["app/"],
    )

    # (a) Replacing a tracked file with a symlink to external file -> SYMLINK_ESCAPE +
    # UNSUPPORTED_GIT_ENTRY (type-change T), waivable=False
    wt_sym, base_sym = sandbox.prepare_worktree("FEAT-251-SYM", "fc/FEAT-251-sym", "main")
    try:
        (wt_sym / "app" / "service.py").unlink()
        (wt_sym / "app" / "service.py").symlink_to(outside)
        res = sandbox.check_path_boundaries(wt_sym, base_sym, spec)
        assert res.passed is False
        assert res.waivable is False
        assert BoundaryNonWaivableReason.SYMLINK_ESCAPE in res.nonwaivable_reasons
        assert BoundaryNonWaivableReason.UNSUPPORTED_GIT_ENTRY in res.nonwaivable_reasons
    finally:
        sandbox.cleanup_worktree(wt_sym)

    # (b) Git type-change (T) to in-worktree symlink still fails closed with UNSUPPORTED_GIT_ENTRY
    wt_t, base_t = sandbox.prepare_worktree("FEAT-251-T", "fc/FEAT-251-t", "main")
    try:
        (wt_t / "app" / "service.py").unlink()
        (wt_t / "app" / "service.py").symlink_to("__init__.py")
        res_t = sandbox.check_path_boundaries(wt_t, base_t, spec)
        assert res_t.passed is False
        assert res_t.waivable is False
        assert BoundaryNonWaivableReason.UNSUPPORTED_GIT_ENTRY in res_t.nonwaivable_reasons
    finally:
        sandbox.cleanup_worktree(wt_t)

    # (c) Gitlink (mode 160000) fails closed with UNSUPPORTED_GIT_ENTRY
    wt_gl, base_gl = sandbox.prepare_worktree("FEAT-251-GL", "fc/FEAT-251-gl", "main")
    try:
        _git(wt_gl, "update-index", "--add", "--cacheinfo", f"160000,{base_gl},app/submod")
        res_gl = sandbox.check_path_boundaries(wt_gl, base_gl, spec)
        assert res_gl.passed is False
        assert res_gl.waivable is False
        assert BoundaryNonWaivableReason.UNSUPPORTED_GIT_ENTRY in res_gl.nonwaivable_reasons
    finally:
        sandbox.cleanup_worktree(wt_gl)

    # (d) Standard `.gitignore`-ignored build directories (including `web/node_modules/.bin`
    # symlinks and `web/dist`) do not falsely trip `untrusted_ignored_input` / `symlink_escape`,
    # while untracked symlink escapes and unauthorized `.gitignore` edits remain strictly enforced.
    wt_ign, base_ign = sandbox.prepare_worktree("FEAT-251-IGN", "fc/FEAT-251-ign", "main")
    try:
        (wt_ign / "web" / "dist").mkdir(parents=True)
        (wt_ign / "web" / "dist" / "bundle.js").write_text("console.log('ok');\n", encoding="utf-8")
        (wt_ign / "web" / "node_modules" / ".bin").mkdir(parents=True)
        (wt_ign / "web" / "node_modules" / "vite.js").write_text("// vite\n", encoding="utf-8")
        (wt_ign / "web" / "node_modules" / ".bin" / "vite").symlink_to("../vite.js")
        res_build_dirs = sandbox.check_path_boundaries(wt_ign, base_ign, spec)
        assert res_build_dirs.passed is True
        assert BoundaryNonWaivableReason.UNTRUSTED_IGNORED_INPUT not in (
            res_build_dirs.nonwaivable_reasons
        )
        assert BoundaryNonWaivableReason.SYMLINK_ESCAPE not in res_build_dirs.nonwaivable_reasons

        # Escaping symlink smuggled inside ignored `web/node_modules/` MUST fail closed!
        (wt_ign / "web" / "node_modules" / "escape").symlink_to(outside)
        res_ign_sym_escape = sandbox.check_path_boundaries(wt_ign, base_ign, spec)
        assert res_ign_sym_escape.passed is False
        assert res_ign_sym_escape.waivable is False
        assert BoundaryNonWaivableReason.SYMLINK_ESCAPE in res_ign_sym_escape.nonwaivable_reasons
        assert (
            BoundaryNonWaivableReason.UNTRUSTED_IGNORED_INPUT
            in res_ign_sym_escape.nonwaivable_reasons
        )
        (wt_ign / "web" / "node_modules" / "escape").unlink()

        # Ordinary ignored file matching unchanged .gitignore (`*.secret`) fails closed!
        (wt_ign / "app" / "hidden.secret").write_text("sneaky\n", encoding="utf-8")
        res_secret = sandbox.check_path_boundaries(wt_ign, base_ign, spec)
        assert res_secret.passed is False
        assert res_secret.waivable is False
        assert BoundaryNonWaivableReason.UNTRUSTED_IGNORED_INPUT in res_secret.nonwaivable_reasons
        (wt_ign / "app" / "hidden.secret").unlink()

        # Untracked symlink escaping worktree still fails closed with SYMLINK_ESCAPE
        (wt_ign / "app" / "escape_link").symlink_to(outside)
        res_sym_escape = sandbox.check_path_boundaries(wt_ign, base_ign, spec)
        assert res_sym_escape.passed is False
        assert res_sym_escape.waivable is False
        assert BoundaryNonWaivableReason.SYMLINK_ESCAPE in res_sym_escape.nonwaivable_reasons
        (wt_ign / "app" / "escape_link").unlink()

        # Unauthorized `.gitignore` edit is still surfaced natively and blocked
        (wt_ign / ".gitignore").write_text(
            (wt_ign / ".gitignore").read_text(encoding="utf-8") + "\n*.tmp\n",
            encoding="utf-8",
        )
        res_gi = sandbox.check_path_boundaries(wt_ign, base_ign, spec)
        assert res_gi.passed is False
        assert ".gitignore" in res_gi.outside_allowed
    finally:
        sandbox.cleanup_worktree(wt_ign)


# ---------------------------------------------------------------------------
# 5. Diff Budget Stats & Legacy PathBoundaryCheck Compatibility
# ---------------------------------------------------------------------------


def test_diff_budget_stats_and_legacy_dot_typo_roots_compat(temp_repo: Path) -> None:
    # Commit tracked `.github/`, `.forgecruise/`, and pre-existing `forgecruise/`
    (temp_repo / ".github" / "workflows").mkdir(parents=True)
    (temp_repo / ".github" / "workflows" / "ci.yml").write_text("name: ci\n", encoding="utf-8")
    (temp_repo / ".forgecruise").mkdir(exist_ok=True)
    (temp_repo / ".forgecruise" / "marker.txt").write_text("tracked\n", encoding="utf-8")
    (temp_repo / "forgecruise").mkdir(exist_ok=True)
    (temp_repo / "forgecruise" / "__init__.py").write_text("", encoding="utf-8")
    _git(temp_repo, "add", ".github", ".forgecruise/marker.txt", "forgecruise")
    _git(temp_repo, "commit", "-m", "chore: seed dotted and pre-existing roots")

    sandbox = GitWorktreeSandbox(
        temp_repo,
        protected_paths=[".github/", ".forgecruise/"],
        boundary_policy=BoundaryPolicyConfig(
            allowed_paths_mode=AllowedPathsMode.ADVISORY,
            max_files_warning=2,
            max_lines_warning=50,
        ),
    )
    spec = SpecContract(
        id="FEAT-252",
        slug="diff-budget",
        title="Verify diff budget telemetry without dot_typo_roots",
        kind=SpecKind.FEAT,
        allowed_paths=["forgecruise/", "app/"],
    )

    wt, base_sha = sandbox.prepare_worktree(spec.id, "fc/FEAT-252-diff-budget", "main")
    try:
        (wt / ".vscode").mkdir()
        (wt / ".vscode" / "settings.json").write_text("{}\n", encoding="utf-8")
        (wt / "vscode").mkdir()
        (wt / "vscode" / "ext.json").write_text("{}\n", encoding="utf-8")

        (wt / "forgecruise" / "new_mod.py").write_text(
            "".join(f"X_{idx} = {idx}\n" for idx in range(55)),
            encoding="utf-8",
        )

        # Legitimate `github/` directory alongside tracked `.github/` is NOT blocked or flagged
        (wt / "github" / "workflows").mkdir(parents=True)
        (wt / "github" / "workflows" / "ci.yml").write_text(
            "name: client\non: push\njobs:\n  a: {}\n", encoding="utf-8"
        )
        # Untracked binary file counted as binary without decoding error
        (wt / "app" / "blob.bin").write_bytes(b"\x00\x01\x02binary\x00data")

        check = sandbox.check_path_boundaries(wt, base_sha, spec)
        assert not hasattr(check, "dot_typo_roots")
        assert "dot_typo_roots" not in PathBoundaryCheck.model_fields
        assert check.diff_stats.files_changed >= 4
        assert check.diff_stats.insertions >= 59
        assert check.diff_stats.binary_files == 1
        assert check.diff_stats.exceeds_budget is True

        # Legacy persisted SQLite boundary_check_json payloads containing `dot_typo_roots`
        # still deserialize cleanly without dropping boundary evidence.
        legacy_payload = check.model_dump()
        legacy_payload["dot_typo_roots"] = ["github/"]
        restored = PathBoundaryCheck.model_validate(legacy_payload)
        assert restored.passed == check.passed
        assert restored.diff_stats == check.diff_stats
        assert not hasattr(restored, "dot_typo_roots")
    finally:
        sandbox.cleanup_worktree(wt)


# ---------------------------------------------------------------------------
# 6. SQLite v4 -> v5 Migration, Pre-Migration mode=ro Safety, Pause Revision,
#    Bounded Projections, Redaction & Multi-Project Overview
# ---------------------------------------------------------------------------


def test_sqlite_v4_to_v5_migration_ro_resilience_pause_revision_and_projections(
    tmp_path: Path,
) -> None:
    assert LATEST_SCHEMA_VERSION >= 5
    db_path = tmp_path / "v4_runtime.db"

    # Bootstrap a DB, then recreate `runs` without v5 columns & set user_version = 4
    with RuntimeStore(db_path) as st:
        st.create_run(
            RunRecord(
                id="run-001",
                spec_id="FEAT-253",
                phase=RunPhase.NEEDS_HUMAN,
                stage=RunStage.FULL,
                branch_name="fc/FEAT-253-legacy",
                target_branch="main",
                head_sha="a" * 40,
                needs_human_gate=NeedsHumanGate.PATH_BOUNDARY_VIOLATION,
                status_reason="Legacy boundary pause without JSON evidence",
            )
        )
        st.record_verification("run-001", "fp-v4-preserved")

    raw = sqlite3.connect(str(db_path))
    try:
        raw.execute("PRAGMA foreign_keys=OFF;")
        raw.execute(
            """
            CREATE TABLE runs_v4 AS SELECT
                id, spec_id, phase, stage, branch_name, target_branch,
                worktree_path, base_sha, head_sha,
                autofix_round, max_autofix_rounds,
                pr_number, pr_url, pr_approved, merge_sha,
                needs_human_gate, status_reason, suggested_cli,
                executor_host, ade_provider, ade_workspace_ref, coding_session_ref,
                lessons_used_json, changed_files_json,
                coding_ms, review_ms, autofix_ms, verify_ms,
                had_human_intervention, lease_expires_at, lease_owner_pid,
                started_at, updated_at, finished_at
            FROM runs
            """
        )
        raw.execute("DROP TABLE runs")
        raw.execute("ALTER TABLE runs_v4 RENAME TO runs")
        raw.execute("PRAGMA user_version = 4;")
        raw.commit()
    finally:
        raw.close()

    spec = SpecContract(
        id="FEAT-253",
        slug="legacy",
        title="Legacy paused spec",
        kind=SpecKind.FEAT,
        status=SpecStatus.READY,
        spec_review=False,
    )

    # 1. Pre-migration mode=ro open runs zero writes, returns defaults, and NEVER infers waivable
    with RuntimeStore(db_path, read_only=True) as ro:
        assert ro.schema_version() == 4
        executed_sql: list[str] = []
        ro._conn.set_trace_callback(executed_sql.append)  # noqa: SLF001
        legacy_run = ro.get_run("run-001")
        views = build_spec_views(ro, [spec])
        ro._conn.set_trace_callback(None)  # noqa: SLF001

        assert legacy_run is not None
        assert legacy_run.boundary_check is None
        assert legacy_run.boundary_approval is None
        assert legacy_run.pause_revision == 0
        assert len(views) == 1
        assert views[0].boundary_pause is not None
        assert views[0].boundary_pause.waivable is False
        assert views[0].boundary_pause.nonwaivable_reasons == [
            BoundaryNonWaivableReason.MISSING_BOUNDARY_EVIDENCE
        ]
        assert views[0].suggested_cli == "forgecruise run retry FEAT-253"
        assert all(
            not any(
                kw in sql.upper() for kw in ("CREATE ", "ALTER ", "INSERT ", "UPDATE ", "BEGIN")
            )
            for sql in executed_sql
        )

    ro_res = open_readonly_runtime_store(db_path)
    assert ro_res.status == "migration_required"
    assert (
        ro_res.error is not None
        and "v4" in ro_res.error
        and f"v{LATEST_SCHEMA_VERSION}" in ro_res.error
    )

    # 2. Read-write open migrates v4 -> latest idempotently and supports structured persistence +
    # monotonic pause_revision + ControlIntentKind.APPROVE_BOUNDARY
    with RuntimeStore(db_path) as migrated:
        assert migrated.schema_version() == LATEST_SCHEMA_VERSION
        assert migrated.verification_matches("run-001", "fp-v4-preserved") is True

        intent = migrated.enqueue_intent(
            kind=ControlIntentKind.APPROVE_BOUNDARY,
            spec_id="FEAT-253",
            expected_run_id="run-001",
        )
        assert intent.kind == ControlIntentKind.APPROVE_BOUNDARY

        # Create a run, transition into NEEDS_HUMAN twice -> pause_revision increments 0 -> 1 -> 2
        offending_25 = [f"tests/test_{idx:02d}.py" for idx in range(25)]
        bc = PathBoundaryCheck(
            passed=False,
            changed_files=offending_25,
            unauthorized_protected=offending_25,
            reason="Touched protected_paths with token ghp_secret1234567890abcd",
        )
        assert bc.waivable is True
        grant = BoundaryApprovalGrant(
            run_id="run-002",
            base_sha="b" * 40,
            head_sha="c" * 40,
            spec_sha="d" * 64,
            policy_digest="e" * 64,
            approved_entries=[
                ApprovedPathBlob(
                    path="tests/approved_prior.py",
                    base_blob_oid=None,
                    base_mode=None,
                    head_blob_oid="f" * 40,
                    head_mode="100644",
                )
            ],
        )
        run2 = migrated.create_run(
            RunRecord(
                id="run-002",
                spec_id="FEAT-253",
                phase=RunPhase.CODING,
                branch_name="fc/FEAT-253-v5",
                target_branch="main",
                base_sha="b" * 40,
                head_sha="c" * 40,
                executor_host="host-ghp_secret1234567890abcd",
            )
        )
        assert run2.pause_revision == 0

        paused1 = migrated.update_run(
            run2.model_copy(
                update={
                    "phase": RunPhase.NEEDS_HUMAN,
                    "needs_human_gate": NeedsHumanGate.PATH_BOUNDARY_VIOLATION,
                    "status_reason": bc.reason,
                    "boundary_check": bc,
                    "boundary_approval": grant,
                }
            )
        )
        assert paused1.pause_revision == 1
        # Updating while still in NEEDS_HUMAN does not spuriously bump pause_revision
        still_paused = migrated.update_run(paused1.model_copy(update={"pr_number": 7}))
        assert still_paused.pause_revision == 1
        # Resuming and re-entering NEEDS_HUMAN increments pause_revision -> 2
        resumed = migrated.update_run(
            still_paused.model_copy(update={"phase": RunPhase.AUTO_FIXING})
        )
        assert resumed.pause_revision == 1
        paused2 = migrated.update_run(resumed.model_copy(update={"phase": RunPhase.NEEDS_HUMAN}))
        assert paused2.pause_revision == 2

        loaded = migrated.get_run("run-002")
        assert loaded is not None
        assert loaded.pause_revision == 2
        assert loaded.boundary_check is not None
        assert loaded.boundary_check.waivable is True
        assert loaded.boundary_approval == grant

        # Bounded projection caps offending_paths at 20 while preserving offending_count == 25
        views_v5 = project_spec_views(
            [spec],
            latest_runs_by_spec={"FEAT-253": loaded},
            run_counts_by_spec={"FEAT-253": 2},
            spec_updated_by_id={},
        )
        pause = views_v5[0].boundary_pause
        assert pause is not None
        assert pause.run_id == "run-002"
        assert pause.waivable is True
        assert len(pause.offending_paths) == 20
        assert pause.offending_count == 25
        assert pause.has_active_approval is True

        # Redaction scrubs secrets in boundary_pause and boundary_check
        redacted_view = redact_spec_view(views_v5[0])
        assert redacted_view.boundary_pause is not None
        assert "ghp_" not in (redacted_view.boundary_pause.executor_host or "")
        redacted_run = redact_run_record(loaded)
        assert redacted_run.boundary_check is not None
        assert "ghp_" not in redacted_run.boundary_check.reason
        redacted_detail = redact_run_detail(RunDetail(**loaded.model_dump()))
        assert redacted_detail.boundary_check is not None
        assert "ghp_" not in redacted_detail.boundary_check.reason


def test_overview_api_single_multi_project_mixed_and_empty_contexts(tmp_path: Path) -> None:
    # 1. Multi-project workspace with ZERO registered projects (empty contexts fallback)
    ws_root = tmp_path / "multi-ws"
    save_workspace_config(
        ws_root,
        WorkspaceConfig(
            boundary_policy=BoundaryPolicyConfig(
                allowed_paths_mode=AllowedPathsMode.ADVISORY,
                test_integrity_mode=IntegrityMode.HARD,
            )
        ),
    )
    app_empty = create_workspace_app(ws_root, web_dist_dir=tmp_path / "no-dist")
    with TestClient(app_empty) as client:
        resp_empty = client.get("/api/overview")
        assert resp_empty.status_code == 200
        body_empty = resp_empty.json()
        assert body_empty["allowed_paths_mode"] == "advisory"
        assert body_empty["test_integrity_mode"] == "hard"

    # 2. Register two projects with diverging boundary policies -> "mixed" aggregate
    repo_a = tmp_path / "repo-a"
    repo_b = tmp_path / "repo-b"
    repo_a.mkdir()
    repo_b.mkdir()

    proj_a_dir = ws_root / "projects" / "alpha"
    proj_b_dir = ws_root / "projects" / "beta"
    save_project_config(
        proj_a_dir,
        ProjectConfig(
            project_name="alpha",
            repo_path=str(repo_a),
            boundary_policy=BoundaryPolicyConfig(
                allowed_paths_mode=AllowedPathsMode.HARD,
                test_integrity_mode=IntegrityMode.AUDIT,
            ),
        ),
    )
    save_project_config(
        proj_b_dir,
        ProjectConfig(
            project_name="beta",
            repo_path=str(repo_b),
            boundary_policy=BoundaryPolicyConfig(
                allowed_paths_mode=AllowedPathsMode.ADVISORY,
                test_integrity_mode=IntegrityMode.HARD,
            ),
        ),
    )
    FilesystemSpecStore(proj_a_dir / "specs", repo_root=proj_a_dir).ensure_dirs()
    FilesystemSpecStore(proj_b_dir / "specs", repo_root=proj_b_dir).ensure_dirs()

    app_multi = create_workspace_app(ws_root, web_dist_dir=tmp_path / "no-dist")
    with TestClient(app_multi) as client:
        agg = client.get("/api/overview")
        assert agg.status_code == 200
        assert agg.json()["allowed_paths_mode"] == "mixed"
        assert agg.json()["test_integrity_mode"] == "mixed"

        only_a = client.get("/api/overview?project=alpha")
        assert only_a.status_code == 200
        assert only_a.json()["allowed_paths_mode"] == "hard"
        assert only_a.json()["test_integrity_mode"] == "audit"

        only_b = client.get("/api/overview?project=beta")
        assert only_b.status_code == 200
        assert only_b.json()["allowed_paths_mode"] == "advisory"
        assert only_b.json()["test_integrity_mode"] == "hard"

    # 3. Single-repo app surfaces exact configured modes
    single_repo = tmp_path / "single"
    single_repo.mkdir()
    save_project_config(single_repo / ".forgecruise", ProjectConfig(project_name="single"))
    FilesystemSpecStore(single_repo / "specs", repo_root=single_repo).ensure_dirs()
    app_single = create_app(single_repo, web_dist_dir=tmp_path / "no-dist")
    with TestClient(app_single) as client:
        res = client.get("/api/overview")
        assert res.status_code == 200
        assert res.json()["allowed_paths_mode"] == "hard"
        assert res.json()["test_integrity_mode"] == "audit"


def test_handoff_boundary_pause_projection_fails_closed_on_stale_or_foreign_run() -> None:
    spec = SpecContract(
        id="FEAT-254",
        slug="handoff-boundary",
        title="Handoff boundary pause projection",
        kind=SpecKind.FEAT,
        status=SpecStatus.READY,
        spec_review=False,
    )
    head_sha = "a" * 40
    base_sha = "b" * 40
    spec_sha = compute_spec_sha(spec)
    waivable_check = PathBoundaryCheck(
        passed=False,
        changed_files=["protected/secret.py"],
        unauthorized_protected=["protected/secret.py"],
        reason="Touched protected path",
    )
    assert waivable_check.waivable is True
    passing_check = PathBoundaryCheck(passed=True, changed_files=["app/ok.py"])

    def _project(run: RunRecord, env: HandoffEnvelope) -> SpecView:
        views = project_spec_views(
            [spec],
            latest_runs_by_spec={"FEAT-254": run},
            run_counts_by_spec={"FEAT-254": 1},
            spec_updated_by_id={},
            handoff_envelopes={"FEAT-254": env},
        )
        assert len(views) == 1
        return views[0]

    # 1. Remote Gate #2 pause with envelope.head_sha=None must NEVER match an older local run
    stale_aborted = RunRecord(
        id="run-local-aborted",
        spec_id="FEAT-254",
        phase=RunPhase.ABORTED,
        branch_name="fc/FEAT-254",
        target_branch="main",
        base_sha=base_sha,
        head_sha=head_sha,
        executor_host="host-local",
        needs_human_gate=NeedsHumanGate.PATH_BOUNDARY_VIOLATION,
        boundary_check=waivable_check,
        updated_at="2026-01-01T00:00:00Z",
    )
    remote_null_head = HandoffEnvelope(
        project_id="demo",
        spec_id="FEAT-254",
        spec_sha=spec_sha,
        executor_host="host-remote",
        stage=HandoffStage.CONVERGE,
        state=HandoffState.NEEDS_HUMAN,
        gate=NeedsHumanGate.PATH_BOUNDARY_VIOLATION,
        reason="Pre-commit boundary violation on remote host",
        head_sha=None,
        updated_at="2026-01-01T00:05:00Z",
    )
    v1 = _project(stale_aborted, remote_null_head)
    assert v1.boundary_pause is not None
    assert v1.boundary_pause.run_id == ""
    assert v1.boundary_pause.head_sha is None
    assert v1.boundary_pause.executor_host == "host-remote"
    assert v1.boundary_pause.waivable is False
    assert v1.boundary_pause.nonwaivable_reasons == [
        BoundaryNonWaivableReason.MISSING_BOUNDARY_EVIDENCE
    ]
    assert v1.boundary_pause.offending_paths == []
    assert v1.boundary_pause.offending_count == 0

    # 2. Matching head_sha on a local HANDED_OFF run from another host with passed=True fails closed
    handed_off_passed = RunRecord(
        id="run-local-handed-off",
        spec_id="FEAT-254",
        phase=RunPhase.HANDED_OFF,
        branch_name="fc/FEAT-254",
        target_branch="main",
        base_sha=base_sha,
        head_sha=head_sha,
        executor_host="host-local",
        boundary_check=passing_check,
        updated_at="2026-01-01T00:00:00Z",
    )
    remote_with_head = HandoffEnvelope(
        project_id="demo",
        spec_id="FEAT-254",
        spec_sha=spec_sha,
        executor_host="host-remote",
        stage=HandoffStage.CONVERGE,
        state=HandoffState.NEEDS_HUMAN,
        gate=NeedsHumanGate.PATH_BOUNDARY_VIOLATION,
        reason="Remote boundary pause",
        head_sha=head_sha,
        updated_at="2026-01-01T00:05:00Z",
    )
    v2 = _project(handed_off_passed, remote_with_head)
    assert v2.boundary_pause is not None
    assert v2.boundary_pause.run_id == ""
    assert v2.boundary_pause.head_sha == head_sha
    assert v2.boundary_pause.executor_host == "host-remote"
    assert v2.boundary_pause.waivable is False
    assert v2.boundary_pause.nonwaivable_reasons == [
        BoundaryNonWaivableReason.MISSING_BOUNDARY_EVIDENCE
    ]

    # 3. Matching head_sha + NEEDS_HUMAN + PATH_BOUNDARY_VIOLATION from another host fails closed
    foreign_host_paused = RunRecord(
        id="run-foreign-host",
        spec_id="FEAT-254",
        phase=RunPhase.NEEDS_HUMAN,
        branch_name="fc/FEAT-254",
        target_branch="main",
        base_sha=base_sha,
        head_sha=head_sha,
        executor_host="host-local",
        needs_human_gate=NeedsHumanGate.PATH_BOUNDARY_VIOLATION,
        boundary_check=waivable_check,
        updated_at="2026-01-01T00:00:00Z",
    )
    v3 = _project(foreign_host_paused, remote_with_head)
    assert v3.boundary_pause is not None
    assert v3.boundary_pause.run_id == ""
    assert v3.boundary_pause.waivable is False
    assert v3.boundary_pause.nonwaivable_reasons == [
        BoundaryNonWaivableReason.MISSING_BOUNDARY_EVIDENCE
    ]

    # 4. Same host + same head_sha, but wrong phase / wrong gate / passed=True all fail closed
    for bad_run in (
        foreign_host_paused.model_copy(
            update={"executor_host": "host-remote", "phase": RunPhase.HANDED_OFF}
        ),
        foreign_host_paused.model_copy(
            update={
                "executor_host": "host-remote",
                "needs_human_gate": NeedsHumanGate.CIRCUIT_BREAKER_TRIPPED,
            }
        ),
        foreign_host_paused.model_copy(
            update={"executor_host": "host-remote", "boundary_check": passing_check}
        ),
    ):
        vx = _project(bad_run, remote_with_head)
        assert vx.boundary_pause is not None
        assert vx.boundary_pause.run_id == ""
        assert vx.boundary_pause.waivable is False
        assert vx.boundary_pause.nonwaivable_reasons == [
            BoundaryNonWaivableReason.MISSING_BOUNDARY_EVIDENCE
        ]

    # 5. Exact same-host match (non-null head_sha, NEEDS_HUMAN, Gate #2, not passed) reuses evidence
    same_host_paused = foreign_host_paused.model_copy(update={"executor_host": "host-remote"})
    v5 = _project(same_host_paused, remote_with_head)
    assert v5.boundary_pause is not None
    assert v5.boundary_pause.run_id == "run-foreign-host"
    assert v5.boundary_pause.head_sha == head_sha
    assert v5.boundary_pause.executor_host == "host-remote"
    assert v5.boundary_pause.waivable is True
    assert v5.boundary_pause.nonwaivable_reasons == []
    assert v5.boundary_pause.offending_paths == ["protected/secret.py"]
    assert v5.boundary_pause.offending_count == 1

    # 6. Local (non-handoff) Gate #2 pause with stale passing boundary_check fails closed
    local_stale_passed = RunRecord(
        id="run-local-stale-passed",
        spec_id="FEAT-254",
        phase=RunPhase.NEEDS_HUMAN,
        branch_name="fc/FEAT-254",
        target_branch="main",
        base_sha=base_sha,
        head_sha=head_sha,
        executor_host="host-local",
        needs_human_gate=NeedsHumanGate.PATH_BOUNDARY_VIOLATION,
        boundary_check=passing_check,
        updated_at="2026-01-01T00:05:00Z",
    )
    local_views = project_spec_views(
        [spec],
        latest_runs_by_spec={"FEAT-254": local_stale_passed},
        run_counts_by_spec={"FEAT-254": 1},
        spec_updated_by_id={},
    )
    assert local_views[0].boundary_pause is not None
    assert local_views[0].boundary_pause.waivable is False
    assert local_views[0].boundary_pause.nonwaivable_reasons == [
        BoundaryNonWaivableReason.MISSING_BOUNDARY_EVIDENCE
    ]
