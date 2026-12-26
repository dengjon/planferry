"""Read-only runner capability prober and trusted repository environment detector."""

from __future__ import annotations

import ast
import configparser
import json
import os
import re
import shlex
import shutil
import threading
import tomllib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

import yaml
from pydantic import BaseModel, ConfigDict, Field

from forgecruise.config import RunnerKind
from forgecruise.models import validate_git_branch_name
from forgecruise.workspace import (
    SENSITIVE_ENV_KEYS,
    BoundedSubprocessResult,
    build_sanitized_env,
    run_subprocess_bounded,
)

PROBE_TIMEOUT_SEC: float = 5.0
HOST_TOOLCHAIN_ENV_EXCLUSIONS: frozenset[str] = frozenset({"CARGO_HOME", "GOPATH", "RUSTUP_HOME"})

_MAX_STATIC_READ_BYTES = 1024 * 1024
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_MAKEFILE_TEST_TARGET_RE = re.compile(r"^test\s*:(?!=)", re.MULTILINE)
_PTH_IMPORT_RE = re.compile(r"^\s*import\s+([A-Za-z_][A-Za-z0-9_]*)")
_PYTEST_DEP_RE = re.compile(r"^\s*pytest(?:[^A-Za-z0-9_-]|$)", re.IGNORECASE)
_SENSITIVE_KEY_SUBSTRINGS = ("API_KEY", "SECRET", "TOKEN", "PASSWORD")

_SKIP_SCAN_DIRS = frozenset(
    {
        "__pycache__",
        "build",
        "dist",
        "docs",
        "examples",
        "fixtures",
        "node_modules",
        "scripts",
        "target",
        "testdata",
        "tests",
        "vendor",
        "venv",
    }
)
_MONOREPO_CONTAINER_DIRS = frozenset(
    {"apps", "backend", "crates", "frontend", "libs", "modules", "packages", "services"}
)
_NODE_LOCKFILES = (
    ("package-lock.json", "npm test"),
    ("pnpm-lock.yaml", "pnpm test"),
    ("yarn.lock", "yarn test"),
    ("bun.lockb", "bun test"),
    ("bun.lock", "bun test"),
)
_PYTHON_LOCKFILES = (
    ("uv.lock", "uv run pytest -q"),
    ("poetry.lock", "poetry run pytest -q"),
    ("pdm.lock", "pdm run pytest -q"),
    ("Pipfile.lock", "pipenv run pytest -q"),
)
_NODE_PM_COMMANDS = {"npm": "npm test", "pnpm": "pnpm test", "yarn": "yarn test", "bun": "bun test"}


class RunnerCapabilities(BaseModel):
    """Probed CLI capability summary for a coding/review runner."""

    model_config = ConfigDict(extra="forbid")

    runner: str
    binary: str | None = None
    version: str | None = None
    available: bool = False
    coding_flags: list[str] = Field(default_factory=list)
    review_flags: list[str] = Field(default_factory=list)
    supports_readonly_review: bool = False
    requires_explicit_consent: bool = False
    error: str | None = None


class DetectedVerifyCandidate(BaseModel):
    """Static read-only verification command candidate discovered from repo manifests."""

    model_config = ConfigDict(extra="forbid")

    command: str = Field(min_length=1)
    source: str = Field(min_length=1)
    trust_required: bool = True
    warnings: list[str] = Field(default_factory=list)


class DetectedSoloEnvironment(BaseModel):
    """Read-only repository, config, verify, and runner environment summary for solo mode."""

    model_config = ConfigDict(extra="forbid")

    repo_root: Path | None = None
    git_common_dir: Path | None = None
    base_branch: str | None = None
    base_sha: str | None = None
    is_dirty: bool = False
    precondition_error: str | None = None
    explicit_config_keys: list[str] = Field(default_factory=list)
    explicit_runner: str | None = None
    explicit_review_runner: str | None = None
    explicit_verify_cmd: str | None = None
    explicit_protected_paths: list[str] | None = None
    verify_candidates: list[DetectedVerifyCandidate] = Field(default_factory=list)
    ambiguous_candidates: list[DetectedVerifyCandidate] = Field(default_factory=list)
    recommended_verify: DetectedVerifyCandidate | None = None
    recommended_runner: str | None = None
    recommended_review_runner: str | None = None
    runner_capabilities: dict[str, RunnerCapabilities] = Field(default_factory=dict)
    python_import_warnings: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


_PROBE_CACHE_LOCK = threading.Lock()
_PROBE_CACHE: dict[tuple[str, str], RunnerCapabilities] = {}


def clear_runner_capability_cache() -> None:
    """Clear the process-wide runner capability probe cache (primarily for tests)."""
    with _PROBE_CACHE_LOCK:
        _PROBE_CACHE.clear()


def strip_host_toolchain_env(env: Mapping[str, str]) -> dict[str, str]:
    """Return a copy of `env` excluding host `CARGO_HOME`, `GOPATH`, and `RUSTUP_HOME`."""
    return {k: v for k, v in env.items() if k not in HOST_TOOLCHAIN_ENV_EXCLUSIONS}


def _is_sensitive_env_key(key: str) -> bool:
    upper = key.upper()
    return (
        key in SENSITIVE_ENV_KEYS
        or upper in SENSITIVE_ENV_KEYS
        or any(part in upper for part in _SENSITIVE_KEY_SUBSTRINGS)
    )


def build_probe_env(
    base_env: Mapping[str, str] | None = None,
    *,
    extra_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build a minimal sanitized environment for read-only CLI probes and Git queries."""
    raw = dict(os.environ) if base_env is None else dict(base_env)
    sanitized = build_sanitized_env(
        base_env=strip_host_toolchain_env(raw), include_engine_python=False
    )
    merged = {
        **sanitized,
        "NO_COLOR": "1",
        "AGY_CLI_DISABLE_AUTO_UPDATE": "1",
        **(dict(extra_env) if extra_env else {}),
    }
    return {
        k: v
        for k, v in merged.items()
        if k not in HOST_TOOLCHAIN_ENV_EXCLUSIONS and not _is_sensitive_env_key(k)
    }


def _run_probe_command(
    argv: list[str],
    *,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
    timeout_sec: float | None = None,
) -> BoundedSubprocessResult:
    try:
        return run_subprocess_bounded(
            argv,
            cwd=cwd,
            env=build_probe_env() if env is None else strip_host_toolchain_env(env),
            timeout_sec=PROBE_TIMEOUT_SEC if timeout_sec is None else timeout_sec,
            supervise=False,
        )
    except OSError as exc:
        return BoundedSubprocessResult(
            returncode=127, stdout="", stderr=str(exc), duration_ms=0, timed_out=False
        )


def _first_nonempty_line(stdout: str, stderr: str = "") -> str | None:
    for block in (stdout, stderr):
        for line in _ANSI_ESCAPE_RE.sub("", block).splitlines():
            if stripped := line.strip():
                return stripped
    return None


def _has_flag(text: str, token: str) -> bool:
    return re.search(rf"(?<![\w-]){re.escape(token)}(?![\w-])", text) is not None


def _resolve_executable(requested: str) -> str | None:
    cleaned = requested.strip()
    if not cleaned:
        return None
    if os.sep in cleaned or (os.altsep is not None and os.altsep in cleaned):
        cand = Path(cleaned).expanduser()
        return str(cand.resolve()) if cand.is_file() and os.access(cand, os.X_OK) else None
    found = shutil.which(cleaned)
    return str(Path(found).resolve()) if found else None


def normalize_runner_name(runner_kind: str | RunnerKind) -> str:
    """Normalize runner names and aliases (`agy` -> `antigravity`)."""
    raw = runner_kind.value if isinstance(runner_kind, RunnerKind) else str(runner_kind)
    normalized = raw.strip().lower()
    return RunnerKind.ANTIGRAVITY.value if normalized == "agy" else normalized


_normalize_runner_kind = normalize_runner_name


def _resolve_codex_profile(help_text: str) -> tuple[list[str], list[str], bool, list[str]]:
    errors: list[str] = []
    has_ephemeral = _has_flag(help_text, "--ephemeral")
    if _has_flag(help_text, "--approve-for-me"):
        coding = ["--approve-for-me", *(["--ephemeral"] if has_ephemeral else [])]
    elif _has_flag(help_text, "--full-auto"):
        coding = ["--full-auto"]
    else:
        coding = []
        errors.append(
            "Unsupported `codex exec` coding flags: `--help` advertises neither "
            "`--approve-for-me` nor `--full-auto`."
        )

    ro = _has_flag(help_text, "--sandbox") and _has_flag(help_text, "read-only")
    review = (
        [
            "--sandbox",
            "read-only",
            *(["--ephemeral"] if has_ephemeral else []),
            *(["--ignore-rules"] if _has_flag(help_text, "--ignore-rules") else []),
        ]
        if ro
        else []
    )
    if not ro:
        errors.append(
            "Codex read-only review sandbox is unavailable: `--help` does not advertise "
            "`--sandbox` with `read-only`."
        )
    return coding, review, ro, errors


def _resolve_antigravity_profile(help_text: str) -> tuple[list[str], list[str], bool, list[str]]:
    errors: list[str] = []
    coding = (
        ["--dangerously-skip-permissions"]
        if _has_flag(help_text, "--dangerously-skip-permissions")
        else []
    )
    if not coding:
        errors.append(
            "Antigravity CLI does not advertise `--dangerously-skip-permissions` for "
            "non-interactive coding mode."
        )
    ro = _has_flag(help_text, "--sandbox")
    if not ro:
        errors.append("Antigravity CLI does not advertise `--sandbox` for review mode.")
    return coding, (["--sandbox"] if ro else []), ro, errors


@dataclass(frozen=True)
class _CliProbeProfile:
    default_bin: str
    display_name: str
    cli_name: str
    help_args: tuple[str, ...]
    requires_explicit_consent: bool
    resolve_flags: Callable[[str], tuple[list[str], list[str], bool, list[str]]]


_CLI_PROFILES: dict[str, _CliProbeProfile] = {
    RunnerKind.CODEX.value: _CliProbeProfile(
        "codex", "Codex", "codex", ("exec", "--help"), False, _resolve_codex_profile
    ),
    RunnerKind.ANTIGRAVITY.value: _CliProbeProfile(
        "agy", "Antigravity", "agy", ("--help",), True, _resolve_antigravity_profile
    ),
}


def _probe_cli_binary(
    canonical: str, resolved_bin: str, profile: _CliProbeProfile
) -> RunnerCapabilities:
    env, timeout = build_probe_env(), PROBE_TIMEOUT_SEC
    ver = _run_probe_command([resolved_bin, "--version"], env=env, timeout_sec=timeout)
    if ver.timed_out:
        return RunnerCapabilities(
            runner=canonical,
            binary=resolved_bin,
            requires_explicit_consent=profile.requires_explicit_consent,
            error=f"Timed out probing `{profile.cli_name} --version` ({timeout:.0f}s limit)",
        )
    version = _first_nonempty_line(ver.stdout, ver.stderr) if ver.returncode == 0 else None
    help_cmd = f"{profile.cli_name} {' '.join(profile.help_args)}"
    hlp = _run_probe_command([resolved_bin, *profile.help_args], env=env, timeout_sec=timeout)
    if hlp.timed_out or hlp.returncode != 0:
        err = (
            f"Timed out probing `{help_cmd}` ({timeout:.0f}s limit)"
            if hlp.timed_out
            else f"`{help_cmd}` failed: "
            f"{_first_nonempty_line(hlp.stderr, hlp.stdout) or f'exit {hlp.returncode}'}"
        )
        return RunnerCapabilities(
            runner=canonical,
            binary=resolved_bin,
            version=version,
            requires_explicit_consent=profile.requires_explicit_consent,
            error=err,
        )
    coding, review, ro, errors = profile.resolve_flags(
        _ANSI_ESCAPE_RE.sub("", f"{hlp.stdout}\n{hlp.stderr}")
    )
    return RunnerCapabilities(
        runner=canonical,
        binary=resolved_bin,
        version=version,
        available=bool(coding),
        coding_flags=coding,
        review_flags=review,
        supports_readonly_review=ro,
        requires_explicit_consent=profile.requires_explicit_consent,
        error="; ".join(errors) if errors else None,
    )


def probe_runner_capabilities(
    runner_kind: str | RunnerKind,
    *,
    binary: str | None = None,
    bypass_cache: bool = False,
) -> RunnerCapabilities:
    """Probe CLI capabilities via bounded read-only version/help capability profiles."""
    canonical = normalize_runner_name(runner_kind)
    if canonical == RunnerKind.MOCK.value:
        return RunnerCapabilities(
            runner=RunnerKind.MOCK.value,
            version="builtin",
            available=True,
            supports_readonly_review=True,
        )
    profile = _CLI_PROFILES.get(canonical)
    if profile is None:
        return RunnerCapabilities(
            runner=canonical or "unknown",
            error=f"Unsupported runner kind for capability probe: {runner_kind!r}",
        )

    requested = (binary or profile.default_bin).strip() or profile.default_bin
    resolved = _resolve_executable(requested)
    cache_key = (canonical, resolved or f"missing:{requested}")
    if not bypass_cache:
        with _PROBE_CACHE_LOCK:
            if (cached := _PROBE_CACHE.get(cache_key)) is not None:
                return cached.model_copy(deep=True)

    result = (
        RunnerCapabilities(
            runner=canonical,
            requires_explicit_consent=profile.requires_explicit_consent,
            error=f"{profile.display_name} binary {requested!r} not found in PATH",
        )
        if resolved is None
        else _probe_cli_binary(canonical, resolved, profile)
    )
    with _PROBE_CACHE_LOCK:
        _PROBE_CACHE[cache_key] = result.model_copy(deep=True)
    return result


def _run_git_readonly(git_bin: str, args: list[str], *, cwd: Path) -> BoundedSubprocessResult:
    return _run_probe_command(
        [
            git_bin,
            "--no-optional-locks",
            "-c",
            "core.hooksPath=/dev/null",
            "-c",
            "core.fsmonitor=false",
            *args,
        ],
        cwd=cwd,
        env=build_probe_env(),
    )


def _read_bounded_text(path: Path, *, repo_root: Path) -> str | None:
    try:
        if not path.is_file():
            return None
        resolved = path.resolve()
        if (
            not resolved.is_relative_to(repo_root.resolve())
            or resolved.stat().st_size > _MAX_STATIC_READ_BYTES
        ):
            return None
        return resolved.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def _inspect_explicit_config(
    repo_root: Path, warnings: list[str]
) -> tuple[list[str], str | None, str | None, str | None, list[str] | None]:
    config_path = repo_root / ".forgecruise" / "config.yaml"
    if not config_path.exists():
        return [], None, None, None, None
    raw_text = _read_bounded_text(config_path, repo_root=repo_root)
    if raw_text is None:
        warnings.append(f"Unable to read {config_path.relative_to(repo_root)} safely.")
        return [], None, None, None, None
    try:
        parsed: Any = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        warnings.append(f"Invalid YAML in .forgecruise/config.yaml: {exc}")
        return [], None, None, None, None
    if parsed is None:
        return [], None, None, None, None
    if not isinstance(parsed, dict):
        warnings.append("Invalid .forgecruise/config.yaml: top-level document must be a mapping.")
        return [], None, None, None, None

    def _opt(key: str, *, runner: bool = False) -> str | None:
        val = parsed.get(key)
        cleaned = str(val).strip() if val is not None else ""
        return (normalize_runner_name(cleaned) if runner else cleaned) if cleaned else None

    explicit_protected: list[str] | None = None
    if (raw_prot := parsed.get("protected_paths")) is not None:
        if isinstance(raw_prot, list):
            explicit_protected = [str(item).strip() for item in raw_prot if str(item).strip()]
        else:
            warnings.append(
                "Ignoring non-list `protected_paths` entry in .forgecruise/config.yaml."
            )

    return (
        sorted(str(k) for k in parsed),
        _opt("runner", runner=True),
        _opt("review_runner", runner=True),
        _opt("default_verify_cmd"),
        explicit_protected,
    )


def _pyproject_mentions_pytest(parsed: dict[str, Any]) -> bool:
    tool = parsed.get("tool")
    if isinstance(tool, dict):
        if "pytest" in tool:
            return True
        if isinstance(poetry := tool.get("poetry"), dict):
            groups = poetry.get("group")
            dep_maps = [
                poetry.get("dev-dependencies"),
                *(
                    g.get("dependencies")
                    for g in (groups.values() if isinstance(groups, dict) else ())
                    if isinstance(g, dict)
                ),
            ]
            if any(
                isinstance(m, dict) and any(str(d).lower() == "pytest" for d in m) for m in dep_maps
            ):
                return True
    proj = parsed.get("project")
    return any(
        isinstance(container, dict)
        and any(
            isinstance(deps, list) and any(_PYTEST_DEP_RE.match(str(item)) for item in deps)
            for deps in container.values()
        )
        for container in (
            proj.get("optional-dependencies") if isinstance(proj, dict) else None,
            parsed.get("dependency-groups"),
        )
    )


def _has_python_tests_in_dir(base_dir: Path) -> bool:
    if (base_dir / "tests").is_dir():
        return True
    try:
        return any(
            c.is_file() and c.name.startswith("test_") and c.suffix == ".py"
            for c in base_dir.iterdir()
        )
    except OSError:
        return False


def _wrap_cmd(rel_dir: str | None, cmd: str) -> str:
    return f"(cd {shlex.quote(rel_dir)} && {cmd})" if rel_dir else cmd


def _src(rel_dir: str | None, name: str) -> str:
    return f"{rel_dir}/{name}" if rel_dir else name


def _discover_python_candidates(
    base_dir: Path, *, repo_root: Path, rel_dir: str | None, warnings: list[str]
) -> list[DetectedVerifyCandidate]:
    sources: list[str] = []
    if (
        pyproject_text := _read_bounded_text(base_dir / "pyproject.toml", repo_root=repo_root)
    ) is not None:
        try:
            parsed = tomllib.loads(pyproject_text)
        except tomllib.TOMLDecodeError as exc:
            warnings.append(f"Failed to parse {_src(rel_dir, 'pyproject.toml')}: {exc}")
            parsed = {}
        if _pyproject_mentions_pytest(parsed) or _has_python_tests_in_dir(base_dir):
            sources.append(_src(rel_dir, "pyproject.toml"))

    pytest_ini = base_dir / "pytest.ini"
    if pytest_ini.is_file() and not pytest_ini.is_symlink():
        sources.append(_src(rel_dir, "pytest.ini"))

    if (setup_cfg := _read_bounded_text(base_dir / "setup.cfg", repo_root=repo_root)) is not None:
        parser = configparser.ConfigParser()
        try:
            parser.read_string(setup_cfg)
            if parser.has_section("tool:pytest"):
                sources.append(_src(rel_dir, "setup.cfg"))
        except configparser.Error:
            pass

    has_venv_pytest = (base_dir / ".venv" / "bin" / "pytest").is_file()
    if has_venv_pytest and (sources or _has_python_tests_in_dir(base_dir)):
        sources.append(_src(rel_dir, ".venv"))
    if not sources:
        return []

    found_locks = [(n, c) for n, c in _PYTHON_LOCKFILES if (base_dir / n).is_file()]
    if len(found_locks) > 1 and not has_venv_pytest:
        return [
            DetectedVerifyCandidate(
                command=_wrap_cmd(rel_dir, lc), source=f"{sources[0]} + {_src(rel_dir, ln)}"
            )
            for ln, lc in found_locks
        ]
    cmd = ".venv/bin/pytest -q" if has_venv_pytest else "pytest -q"
    return [DetectedVerifyCandidate(command=_wrap_cmd(rel_dir, cmd), source=" + ".join(sources))]


def _discover_node_candidates(
    base_dir: Path, *, repo_root: Path, rel_dir: str | None, warnings: list[str]
) -> list[DetectedVerifyCandidate]:
    if (pkg_text := _read_bounded_text(base_dir / "package.json", repo_root=repo_root)) is None:
        return []
    try:
        parsed: Any = json.loads(pkg_text)
    except json.JSONDecodeError as exc:
        warnings.append(f"Failed to parse {_src(rel_dir, 'package.json')}: {exc}")
        return []
    scripts = parsed.get("scripts") if isinstance(parsed, dict) else None
    raw_test = scripts.get("test") if isinstance(scripts, dict) else None
    if not isinstance(raw_test, str) or not raw_test.strip():
        return []
    if "no test specified" in raw_test.lower():
        warnings.append(
            f"Ignored default npm placeholder test script in {_src(rel_dir, 'package.json')}."
        )
        return []

    pkg_src = _src(rel_dir, "package.json")
    locks = list(
        {
            cmd: name for name, cmd in reversed(_NODE_LOCKFILES) if (base_dir / name).is_file()
        }.items()
    )
    if locks:
        return [
            DetectedVerifyCandidate(
                command=_wrap_cmd(rel_dir, cmd), source=f"{pkg_src} + {_src(rel_dir, name)}"
            )
            for cmd, name in reversed(locks)
        ]
    raw_pm = parsed.get("packageManager")
    pm_cmd = _NODE_PM_COMMANDS.get(
        raw_pm.strip().lower().split("@", 1)[0] if isinstance(raw_pm, str) else "", "npm test"
    )
    return [DetectedVerifyCandidate(command=_wrap_cmd(rel_dir, pm_cmd), source=pkg_src)]


def _iter_monorepo_subdirs(repo_root: Path) -> list[tuple[str, Path]]:
    resolved_root = repo_root.resolve()

    def _valid(parent: Path) -> list[Path]:
        try:
            entries = sorted(parent.iterdir(), key=lambda p: p.name)
        except OSError:
            return []
        return [
            e
            for e in entries
            if not e.name.startswith(".")
            and e.name not in _SKIP_SCAN_DIRS
            and not e.is_symlink()
            and e.is_dir()
            and e.resolve().is_relative_to(resolved_root)
        ]

    out: list[tuple[str, Path]] = []
    for entry in _valid(repo_root):
        out.append((entry.name, entry))
        if entry.name in _MONOREPO_CONTAINER_DIRS:
            out.extend((f"{entry.name}/{n.name}", n) for n in _valid(entry))
    return out


def _discover_verify_candidates(
    repo_root: Path, warnings: list[str]
) -> tuple[
    list[DetectedVerifyCandidate], list[DetectedVerifyCandidate], DetectedVerifyCandidate | None
]:
    candidates: list[DetectedVerifyCandidate] = []
    root_is_cargo_ws = False

    for rel_dir, scan_dir in [(None, repo_root), *_iter_monorepo_subdirs(repo_root)]:
        candidates.extend(
            _discover_python_candidates(
                scan_dir, repo_root=repo_root, rel_dir=rel_dir, warnings=warnings
            )
        )
        candidates.extend(
            _discover_node_candidates(
                scan_dir, repo_root=repo_root, rel_dir=rel_dir, warnings=warnings
            )
        )
        if (rel_dir is None or not root_is_cargo_ws) and (
            cargo_text := _read_bounded_text(scan_dir / "Cargo.toml", repo_root=repo_root)
        ) is not None:
            try:
                parsed_cargo = tomllib.loads(cargo_text)
            except tomllib.TOMLDecodeError as exc:
                warnings.append(f"Failed to parse {_src(rel_dir, 'Cargo.toml')}: {exc}")
                parsed_cargo = {}
            is_ws = isinstance(parsed_cargo.get("workspace"), dict)
            if is_ws or isinstance(parsed_cargo.get("package"), dict):
                candidates.append(
                    DetectedVerifyCandidate(
                        command=_wrap_cmd(rel_dir, "cargo test"),
                        source=_src(rel_dir, "Cargo.toml"),
                    )
                )
            if rel_dir is None:
                root_is_cargo_ws = is_ws
        if _read_bounded_text(scan_dir / "go.mod", repo_root=repo_root) is not None:
            candidates.append(
                DetectedVerifyCandidate(
                    command=_wrap_cmd(rel_dir, "go test ./..."), source=_src(rel_dir, "go.mod")
                )
            )
        if rel_dir is None:
            for mk in ("Makefile", "GNUmakefile", "makefile"):
                if (mk_text := _read_bounded_text(scan_dir / mk, repo_root=repo_root)) is not None:
                    if _MAKEFILE_TEST_TARGET_RE.search(mk_text):
                        candidates.append(DetectedVerifyCandidate(command="make test", source=mk))
                    break

    deduped = list({(c.command, c.source): c for c in candidates}.values())
    if len(deduped) == 1:
        return deduped, [], deduped[0]
    if len(deduped) > 1:
        warnings.append(
            "Multiple verification candidates detected across languages, lockfiles, or "
            "subprojects; leaving recommended_verify unset instead of guessing."
        )
        return deduped, list(deduped), None
    return [], [], None


def _is_path_inside(target: Path, parent: Path) -> bool:
    try:
        rt, rp = target.resolve(), parent.resolve()
    except OSError:
        return False
    return rt == rp or rt.is_relative_to(rp)


def _pyproject_uses_src_layout(parsed: dict[str, Any]) -> bool:
    tool = parsed.get("tool")
    if not isinstance(tool, dict):
        return False
    setuptools_cfg = tool.get("setuptools")
    if isinstance(setuptools_cfg, dict):
        pkg_dir = setuptools_cfg.get("package-dir")
        if isinstance(pkg_dir, dict) and any(
            str(v).strip().strip("/") == "src" for v in pkg_dir.values()
        ):
            return True
        pkgs = setuptools_cfg.get("packages")
        find_cfg = pkgs.get("find") if isinstance(pkgs, dict) else None
        where = find_cfg.get("where") if isinstance(find_cfg, dict) else None
        if isinstance(where, list) and any(str(i).strip().strip("/") == "src" for i in where):
            return True
    poetry_cfg = tool.get("poetry")
    if isinstance(poetry_cfg, dict):
        pkgs = poetry_cfg.get("packages")
        if isinstance(pkgs, list) and any(
            isinstance(i, dict) and str(i.get("from", "")).strip().strip("/") == "src" for i in pkgs
        ):
            return True
    hatch_cfg = tool.get("hatch")
    build_cfg = hatch_cfg.get("build") if isinstance(hatch_cfg, dict) else None
    targets = build_cfg.get("targets") if isinstance(build_cfg, dict) else None
    if isinstance(targets, dict):
        for tv in targets.values():
            packages = tv.get("packages") if isinstance(tv, dict) else None
            if isinstance(packages, list) and any(
                str(p).strip().startswith("src/") for p in packages
            ):
                return True
    return False


def _has_python_src_layout(base_dir: Path) -> bool:
    src_dir = base_dir / "src"
    if not src_dir.is_dir() or src_dir.is_symlink():
        return False
    pyproject_text = _read_bounded_text(base_dir / "pyproject.toml", repo_root=base_dir)
    if pyproject_text is not None:
        try:
            parsed = tomllib.loads(pyproject_text)
        except tomllib.TOMLDecodeError:
            parsed = {}
        if isinstance(parsed, dict) and _pyproject_uses_src_layout(parsed):
            return True
    try:
        children = list(src_dir.iterdir())
    except OSError:
        return False
    for child in children:
        if child.name.startswith(".") or child.is_symlink():
            continue
        if child.is_file() and child.suffix == ".py":
            return True
        if child.is_dir():
            if (child / "__init__.py").is_file():
                return True
            try:
                if any(
                    s.is_file() and not s.is_symlink() and s.suffix == ".py"
                    for s in child.iterdir()
                ):
                    return True
            except OSError:
                continue
    return False


def _extract_finder_mapping_paths(finder_file: Path) -> list[Path]:
    """Statically extract `MAPPING`/`NAMESPACES` string paths from a PEP 660 finder module."""
    source = _read_text_safe(finder_file)
    if not source:
        return []
    try:
        tree = ast.parse(source, filename=str(finder_file))
    except SyntaxError:
        return []
    paths: list[Path] = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            names = [t.id for t in node.targets if isinstance(t, ast.Name)]
            value: ast.expr | None = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names = [node.target.id]
            value = node.value
        else:
            continue
        if value is None or not any(n in {"MAPPING", "NAMESPACES"} for n in names):
            continue
        try:
            literal = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            continue
        if isinstance(literal, dict):
            for val in literal.values():
                items = [val] if isinstance(val, str) else (val if isinstance(val, list) else [])
                paths.extend(Path(s.strip()) for s in items if isinstance(s, str) and s.strip())
    return paths


def _read_text_safe(path: Path) -> str:
    try:
        if path.is_file() and path.stat().st_size <= _MAX_STATIC_READ_BYTES:
            return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        pass
    return ""


def _iter_site_packages(venv_candidates: list[Path]) -> list[tuple[Path, Path]]:
    seen_venvs: set[Path] = set()
    seen_sp: set[Path] = set()
    results: list[tuple[Path, Path]] = []
    for raw_venv in venv_candidates:
        if not raw_venv.is_dir():
            continue
        try:
            rv = raw_venv.resolve()
        except OSError:
            continue
        if rv in seen_venvs:
            continue
        seen_venvs.add(rv)
        for sp in [*sorted(rv.glob("lib*/python*/site-packages")), rv / "Lib" / "site-packages"]:
            if not sp.is_dir():
                continue
            try:
                rsp = sp.resolve()
            except OSError:
                continue
            if rsp not in seen_sp:
                seen_sp.add(rsp)
                results.append((rv, rsp))
    return results


def check_python_import_shadowing(
    repo_root: Path,
    worktree_path: Path | None = None,
    venv_path: Path | None = None,
) -> list[str]:
    """Detect Python `src/` layouts and `.venv` editable links pointing back to `repo_root`."""
    warnings: list[str] = []
    resolved_repo = repo_root.expanduser().resolve()
    resolved_wt = worktree_path.expanduser().resolve() if worktree_path is not None else None

    if _has_python_src_layout(resolved_repo) or (
        resolved_wt is not None and _has_python_src_layout(resolved_wt)
    ):
        warnings.append(
            f"Detected Python `src/` layout at {resolved_repo / 'src'}: prepend "
            "`<worktree>/src` to PYTHONPATH (or use a worktree-local virtualenv) so "
            "verification does not import stale main-repo modules."
        )

    venv_candidates = (
        [venv_path.expanduser()]
        if venv_path is not None
        else [
            resolved_repo / ".venv",
            *([resolved_wt / ".venv"] if resolved_wt and resolved_wt != resolved_repo else []),
        ]
    )
    reported: set[tuple[str, str]] = set()

    def _record(
        label: str, venv: Path, target: Path, kind: str, *, check_containment: bool = False
    ) -> None:
        if (
            resolved_wt is not None and _is_path_inside(target, resolved_wt)
        ) or not _is_path_inside(target, resolved_repo):
            return
        try:
            rt = target.resolve()
        except OSError:
            return
        if check_containment and any(
            Path(t) == rt or Path(t).is_relative_to(rt) for _, t in reported
        ):
            return
        key = (label, str(rt))
        if key not in reported:
            reported.add(key)
            warnings.append(
                f"{kind} `{label}` in {venv} points to main repo path `{rt}`, which can "
                "shadow worktree imports and produce false PASS verification results."
            )

    for resolved_venv, sp in _iter_site_packages(venv_candidates):
        for egg in sorted(sp.glob("*.egg-link"), key=lambda p: p.name):
            if first := next(
                (ln.strip() for ln in _read_text_safe(egg).splitlines() if ln.strip()), ""
            ):
                t = Path(first)
                _record(egg.name, resolved_venv, t if t.is_absolute() else sp / t, "Editable")

        for pth in sorted(sp.glob("*.pth"), key=lambda p: p.name):
            for line in (ln.strip() for ln in _read_text_safe(pth).splitlines()):
                if not line or line.startswith("#"):
                    continue
                if line.startswith(("import ", "import\t")):
                    if match := _PTH_IMPORT_RE.match(line):
                        for mapped in _extract_finder_mapping_paths(sp / f"{match.group(1)}.py"):
                            _record(
                                pth.name,
                                resolved_venv,
                                mapped if mapped.is_absolute() else sp / mapped,
                                "Editable `.pth`",
                            )
                    continue
                t = Path(line)
                _record(
                    pth.name, resolved_venv, t if t.is_absolute() else sp / t, "Editable `.pth`"
                )

        for dist in sorted(sp.glob("*.dist-info"), key=lambda p: p.name):
            if not (raw_json := _read_text_safe(dist / "direct_url.json")):
                continue
            try:
                payload: Any = json.loads(raw_json)
            except json.JSONDecodeError:
                continue
            if (
                isinstance(payload, dict)
                and isinstance(dir_info := payload.get("dir_info"), dict)
                and dir_info.get("editable")
                and isinstance(raw_url := payload.get("url"), str)
                and raw_url.startswith("file://")
                and (raw_path := unquote(urlparse(raw_url).path))
                and Path(raw_path).is_absolute()
            ):
                _record(
                    dist.name,
                    resolved_venv,
                    Path(raw_path),
                    "Editable distribution",
                    check_containment=True,
                )

    return warnings


def _select_safe_default_runners(
    *,
    explicit_runner: str | None,
    explicit_review_runner: str | None,
    capabilities: dict[str, RunnerCapabilities],
    warnings: list[str],
) -> tuple[str | None, str | None]:
    codex = capabilities.get(RunnerKind.CODEX.value)
    agy = capabilities.get(RunnerKind.ANTIGRAVITY.value)
    rec_runner = explicit_runner
    if rec_runner is None:
        if codex and codex.available and not codex.requires_explicit_consent:
            rec_runner = RunnerKind.CODEX.value
        elif agy and agy.available:
            warnings.append(
                "Antigravity (`agy`) is installed but requires explicit consent for "
                "non-interactive auto-approval; pass `--runner antigravity` or configure "
                "`runner: antigravity` explicitly."
            )
    rec_review = explicit_review_runner
    if (
        rec_review is None
        and codex
        and codex.supports_readonly_review
        and not codex.requires_explicit_consent
    ):
        rec_review = RunnerKind.CODEX.value
    return rec_runner, rec_review


def _resolve_local_branch_sha(git_bin: str, repo_root: Path, branch: str) -> str | None:
    res = _run_git_readonly(
        git_bin,
        ["rev-parse", "--verify", "--quiet", f"refs/heads/{branch}^{{commit}}"],
        cwd=repo_root,
    )
    return res.stdout.strip() or None if res.returncode == 0 else None


def _resolve_git_branch_state(
    git_bin: str, repo_root: Path, explicit_branch: str | None
) -> tuple[str | None, str | None, str | None]:
    cleaned_branch: str | None = None
    if explicit_branch and explicit_branch.strip():
        try:
            cleaned_branch = validate_git_branch_name(explicit_branch, field_name="explicit_branch")
        except ValueError as exc:
            return None, None, str(exc)

    sym = _run_git_readonly(git_bin, ["symbolic-ref", "--quiet", "--short", "HEAD"], cwd=repo_root)
    head = _run_git_readonly(
        git_bin, ["rev-parse", "--verify", "--quiet", "HEAD^{commit}"], cwd=repo_root
    )
    head_sha = head.stdout.strip() or None if head.returncode == 0 else None
    current_branch = sym.stdout.strip() or None if sym.returncode == 0 else None

    if head_sha is None:
        base_branch = cleaned_branch or current_branch
        if cleaned_branch and (
            base_sha := _resolve_local_branch_sha(git_bin, repo_root, cleaned_branch)
        ):
            return base_branch, base_sha, None
        err = (
            f"Repository has an unborn HEAD (0 commits) and local branch "
            f"`refs/heads/{cleaned_branch}` has no commits; create an initial commit first."
            if cleaned_branch
            else "Repository has an unborn HEAD (0 commits); create an initial commit before "
            "running solo mode."
        )
        return base_branch, None, err

    if current_branch is None and cleaned_branch is None:
        return (
            None,
            None,
            "Repository is in detached HEAD state; pass an explicit local branch "
            "(e.g. `--branch <name>`) or check out a branch first.",
        )

    base_branch = cleaned_branch or current_branch
    assert base_branch is not None
    base_sha = _resolve_local_branch_sha(git_bin, repo_root, base_branch)
    if base_sha is None:
        prefix = "Detached HEAD: local branch" if current_branch is None else "Local branch"
        return (
            base_branch,
            None,
            f"{prefix} `refs/heads/{base_branch}` does not exist; solo mode pins "
            "base_sha strictly to a local branch.",
        )
    return base_branch, base_sha, None


def detect_solo_environment(
    start_dir: Path, *, explicit_branch: str | None = None
) -> DetectedSoloEnvironment:
    """Validate Git preconditions and inspect repository config, verify commands, and runners."""
    warnings: list[str] = []
    resolved_start = start_dir.expanduser().resolve()
    runner_caps: dict[str, RunnerCapabilities] = {
        RunnerKind.CODEX.value: probe_runner_capabilities(RunnerKind.CODEX),
        RunnerKind.ANTIGRAVITY.value: probe_runner_capabilities(RunnerKind.ANTIGRAVITY),
    }

    def _fail_env(error: str, *, git_common_dir: Path | None = None) -> DetectedSoloEnvironment:
        rec_r, rec_rev = _select_safe_default_runners(
            explicit_runner=None,
            explicit_review_runner=None,
            capabilities=runner_caps,
            warnings=warnings,
        )
        return DetectedSoloEnvironment(
            git_common_dir=git_common_dir,
            precondition_error=error,
            recommended_runner=rec_r,
            recommended_review_runner=rec_rev,
            runner_capabilities=runner_caps,
            warnings=warnings,
        )

    if not resolved_start.is_dir():
        return _fail_env(f"Start path is not an existing directory: {resolved_start}")
    if (git_bin := _resolve_executable("git")) is None:
        return _fail_env("Git binary not found in PATH.")

    probe = _run_git_readonly(
        git_bin,
        [
            "rev-parse",
            "--is-bare-repository",
            "--is-inside-work-tree",
            "--path-format=absolute",
            "--git-common-dir",
        ],
        cwd=resolved_start,
    )
    if probe.returncode != 0:
        probe = _run_git_readonly(
            git_bin,
            ["rev-parse", "--is-bare-repository", "--is-inside-work-tree", "--git-common-dir"],
            cwd=resolved_start,
        )
    lines = [ln.strip() for ln in probe.stdout.splitlines() if ln.strip()]
    if probe.returncode != 0 or len(lines) < 3:
        return _fail_env(f"Not a Git repository: {resolved_start}")

    raw_common = Path(lines[2])
    git_common_dir = (
        raw_common.resolve()
        if raw_common.is_absolute()
        else (resolved_start / raw_common).resolve()
    )
    if lines[0].lower() == "true":
        return _fail_env(
            "Bare Git repository is not supported for solo mode "
            f"(working tree required): {resolved_start}",
            git_common_dir=git_common_dir,
        )
    if lines[1].lower() != "true":
        return _fail_env(
            f"Path is inside Git metadata rather than a working tree: {resolved_start}",
            git_common_dir=git_common_dir,
        )

    toplevel = _run_git_readonly(git_bin, ["rev-parse", "--show-toplevel"], cwd=resolved_start)
    if toplevel.returncode != 0 or not toplevel.stdout.strip():
        return _fail_env(
            f"Unable to resolve Git repository root from {resolved_start}.",
            git_common_dir=git_common_dir,
        )
    repo_root = Path(toplevel.stdout.strip()).resolve()
    status_res = _run_git_readonly(git_bin, ["status", "--porcelain"], cwd=repo_root)
    is_dirty = status_res.returncode == 0 and bool(status_res.stdout.strip())
    base_branch, base_sha, precondition_error = _resolve_git_branch_state(
        git_bin, repo_root, explicit_branch
    )
    if is_dirty and precondition_error is None and base_branch and base_sha:
        warnings.append(
            f"Working tree has uncommitted changes; solo mode will branch from local "
            f"`refs/heads/{base_branch}` ({base_sha[:12]}) without including dirty edits."
        )

    cfg_keys, exp_runner, exp_review, exp_verify, exp_protected = _inspect_explicit_config(
        repo_root, warnings
    )
    if RunnerKind.MOCK.value in {exp_runner, exp_review}:
        runner_caps[RunnerKind.MOCK.value] = probe_runner_capabilities(RunnerKind.MOCK)
    rec_runner, rec_review = _select_safe_default_runners(
        explicit_runner=exp_runner,
        explicit_review_runner=exp_review,
        capabilities=runner_caps,
        warnings=warnings,
    )

    py_warnings = check_python_import_shadowing(repo_root)
    if git_common_dir.name == ".git" and git_common_dir.parent.resolve() != repo_root:
        py_warnings.extend(
            w
            for w in check_python_import_shadowing(
                git_common_dir.parent.resolve(), worktree_path=repo_root
            )
            if w not in py_warnings
        )

    verify_cands, ambig_cands, rec_verify = _discover_verify_candidates(repo_root, warnings)
    if py_warnings:
        for cand in verify_cands:
            if "pytest" in cand.command:
                cand.warnings.extend(w for w in py_warnings if w not in cand.warnings)

    return DetectedSoloEnvironment(
        repo_root=repo_root,
        git_common_dir=git_common_dir,
        base_branch=base_branch,
        base_sha=base_sha,
        is_dirty=is_dirty,
        precondition_error=precondition_error,
        explicit_config_keys=cfg_keys,
        explicit_runner=exp_runner,
        explicit_review_runner=exp_review,
        explicit_verify_cmd=exp_verify,
        explicit_protected_paths=exp_protected,
        verify_candidates=verify_cands,
        ambiguous_candidates=ambig_cands,
        recommended_verify=rec_verify,
        recommended_runner=rec_runner,
        recommended_review_runner=rec_review,
        runner_capabilities=runner_caps,
        python_import_warnings=py_warnings,
        warnings=warnings,
    )


__all__ = [
    "HOST_TOOLCHAIN_ENV_EXCLUSIONS",
    "PROBE_TIMEOUT_SEC",
    "DetectedSoloEnvironment",
    "DetectedVerifyCandidate",
    "RunnerCapabilities",
    "build_probe_env",
    "check_python_import_shadowing",
    "clear_runner_capability_cache",
    "detect_solo_environment",
    "normalize_runner_name",
    "probe_runner_capabilities",
    "strip_host_toolchain_env",
]
