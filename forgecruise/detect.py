"""Read-only runner capability prober and trusted repository environment detector."""

from __future__ import annotations

import configparser
import json
import os
import re
import shlex
import shutil
import sys
import threading
import tomllib
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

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


@dataclass(frozen=True)
class _FlagProfile:
    coding: tuple[str, ...]
    review: tuple[str, ...]


# Version selects the invocation. Help can veto it, never select a fallback.
_CODEX_LEGACY = _FlagProfile(("--full-auto",), ("--sandbox", "read-only"))
_CODEX_MODERN = _FlagProfile(
    ("--approve-for-me", "--ephemeral"),
    ("--sandbox", "read-only", "--ephemeral", "--ignore-rules"),
)
_AGY = _FlagProfile(("--dangerously-skip-permissions",), ("--sandbox",))
_OPTIONAL_FLAGS = {"--ephemeral", "--ignore-rules"}
_CLI_BINARIES: dict[str, str] = {RunnerKind.CODEX: "codex", RunnerKind.ANTIGRAVITY: "agy"}


def _flag_profile(runner: str, version: str | None) -> _FlagProfile | None:
    prefix = r"(?:codex(?:-cli)? )?" if runner == RunnerKind.CODEX else r"(?:agy )?"
    match = re.fullmatch(prefix + r"v?(\d{1,4})\.(\d{1,4})\.\d+(?:[-+ ].+)?", version or "")
    if not match:
        return None
    major, minor = map(int, match.groups())
    if runner == RunnerKind.CODEX and major == 0 and minor >= 105:
        return _CODEX_MODERN if minor >= 178 else _CODEX_LEGACY
    if runner == RunnerKind.ANTIGRAVITY and (major, minor) == (1, 6):
        return _AGY
    return None


def _declared_options(help_text: str) -> set[str]:
    """Smoke-check option declarations and the sandbox enum, ignoring prose."""
    options: set[str] = set()
    sandbox = False
    for line in _ANSI_ESCAPE_RE.sub("", help_text).splitlines():
        line = line.strip().removeprefix("-s,").lstrip()
        if line.startswith("-"):
            words = line.split()
            sandbox = words[0] == "--sandbox"
            # Some wrappers print a single compact list of options and enum values.
            if all(
                w.startswith("--") or (sandbox and w in {"workspace-write", "read-only"})
                for w in words
            ):
                options.update(words)
                continue
            options.add(words[0])
        if not sandbox:
            continue
        # Accept an explicit value list on this declaration or its continuation.
        _, marker, tail = line.partition("[possible values:")
        if marker:
            values = tail.partition("]")[0]
        elif line.startswith("--sandbox <"):
            inline = line.removeprefix("--sandbox <")
            values = inline.partition("> (")[2].partition(")")[0] or inline.partition(">")[0]
        else:
            continue
        if "read-only" in map(str.strip, values.replace("|", ",").split(",")):
            options.add("read-only")
    return options


def _probe_cli_binary(caps: RunnerCapabilities, cli: str) -> None:
    assert caps.binary is not None
    env = build_probe_env()
    help_args = ["exec", "--help"] if caps.runner == RunnerKind.CODEX else ["--help"]
    for args in (["--version"], help_args):
        result = _run_probe_command([caps.binary, *args], env=env)
        cmd = " ".join([cli, *args])
        if result.timed_out:
            caps.error = f"Timed out probing `{cmd}` ({PROBE_TIMEOUT_SEC:.0f}s limit)"
            return
        if result.returncode:
            detail = _first_nonempty_line(result.stderr, result.stdout)
            caps.error = f"`{cmd}` failed: {detail or f'exit {result.returncode}'}"
            return
        if args == ["--version"]:
            caps.version = _first_nonempty_line(result.stdout, result.stderr)

    profile = _flag_profile(caps.runner, caps.version)
    if profile is None:
        caps.error = f"Unsupported {cli} version for coding or read-only review: {caps.version!r}"
        return
    declared = _declared_options(f"{result.stdout}\n{result.stderr}")
    errors = []

    def supported(flags: tuple[str, ...]) -> list[str]:
        if not declared.union(_OPTIONAL_FLAGS).issuperset(flags):
            return []
        return [flag for flag in flags if flag in declared]

    caps.coding_flags = supported(profile.coding)
    caps.review_flags = supported(profile.review)
    caps.available = bool(caps.coding_flags)
    caps.supports_readonly_review = bool(caps.review_flags)
    if not caps.available:
        errors.append(
            f"Unsupported coding flags: expected {profile.coding[0]} for {caps.version} "
            "(Codex requires --approve-for-me or legacy --full-auto)."
            if caps.runner == RunnerKind.CODEX
            else f"Missing {profile.coding[0]} for coding."
        )
    if not caps.supports_readonly_review:
        errors.append("Missing --sandbox support for read-only review.")
    caps.error = "; ".join(errors) or None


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
    cli = _CLI_BINARIES.get(canonical)
    if cli is None:
        return RunnerCapabilities(
            runner=canonical or "unknown",
            error=f"Unsupported runner kind for capability probe: {runner_kind!r}",
        )

    requested = (binary or cli).strip() or cli
    resolved = _resolve_executable(requested)
    cache_key = (canonical, resolved or f"missing:{requested}")
    if not bypass_cache:
        with _PROBE_CACHE_LOCK:
            if (cached := _PROBE_CACHE.get(cache_key)) is not None:
                return cached.model_copy(deep=True)

    result = RunnerCapabilities(
        runner=canonical,
        binary=resolved,
        requires_explicit_consent=canonical == RunnerKind.ANTIGRAVITY,
    )
    if resolved is None:
        result.error = f"{canonical.title()} binary {requested!r} not found in PATH"
    else:
        _probe_cli_binary(result, cli)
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
        try:
            if child.name.startswith(".") or child.is_symlink():
                continue
            if child.suffix == ".py" and child.is_file():
                return True
            if child.is_dir() and (
                (child / "__init__.py").is_file()
                or any(
                    item.suffix == ".py" and not item.is_symlink() and item.is_file()
                    for item in child.iterdir()
                )
            ):
                return True
        except OSError:
            continue
    return False


def _editable_origin(metadata: Path, venv: Path) -> Path | None:
    """Read the local PEP 610 origin without importing the backend's editable finder."""
    if not (text := _read_bounded_text(metadata, repo_root=venv)):
        return None
    try:
        data = json.loads(text)
        info = data.get("dir_info") if isinstance(data, dict) else None
        if not isinstance(info, dict) or info.get("editable") is not True:
            return None
        if not isinstance(url := data.get("url"), str):
            return None
        parsed = urlsplit(url)
        if parsed.scheme == "file" and parsed.netloc.lower() in ("", "localhost"):
            path = Path(unquote(parsed.path))
            if path.is_absolute():
                return path
    except (ValueError, RecursionError):
        pass
    return None


def _editable_key(stem: str) -> str:
    """Match normalized distribution names while retaining any version suffix."""
    name, sep, version = stem.rpartition("-")
    return re.sub(r"[-_.]+", "_", (name or stem).lower()) + (sep + version if sep else "")


def _venv_import_paths(venv: Path) -> Iterator[tuple[str, Path | None]]:
    """Include editable origins and literal path additions without running site hooks."""
    for site in (*venv.glob("lib*/python*/site-packages"), venv / "Lib" / "site-packages"):
        resolved_hooks: set[str] = set()
        for metadata in sorted(site.glob("*.dist-info/direct_url.json")):
            if origin := _editable_origin(metadata, venv):
                yield metadata.parent.name, origin
                # Only suppress the opaque-hook fallback for this distribution.
                dist = _editable_key(metadata.parent.stem)
                resolved_hooks.update((dist, dist.partition("-")[0]))
        for link in sorted((*site.glob("*.pth"), *site.glob("*.egg-link"))):
            text = _read_bounded_text(link, repo_root=venv)
            for raw in (text or "").splitlines():
                entry = raw.strip()
                if not entry or entry.startswith("#"):
                    continue
                if entry.startswith(("import ", "import\t")):
                    if (
                        entry.split()[1].startswith("__editable__")
                        and _editable_key(link.stem.removeprefix("__editable__."))
                        not in resolved_hooks
                    ):
                        yield link.name, None
                    continue
                yield link.name, site / entry
                if link.suffix == ".egg-link":
                    break


def check_python_import_shadowing(
    repo_root: Path,
    worktree_path: Path | None = None,
    venv_path: Path | None = None,
) -> list[str]:
    """Check import roots without importing project code or launching a repo interpreter."""
    repo = repo_root.expanduser().resolve()
    wt = worktree_path.expanduser().resolve() if worktree_path is not None else None
    roots = [repo, wt] if wt and wt != repo else [repo]
    warnings: list[str] = []
    if src := next((base / "src" for base in roots if _has_python_src_layout(base)), None):
        warnings.append(
            f"Detected Python `src/` layout at {src}: prepend `<worktree>/src` to PYTHONPATH "
            "or use a worktree-local virtualenv."
        )

    venvs = [venv_path.expanduser()] if venv_path else [base / ".venv" for base in roots]

    def check(label: str, target: Path) -> None:
        try:
            path = target.resolve()
        except (OSError, RuntimeError, ValueError):
            return
        if not path.is_relative_to(repo) or (wt and path.is_relative_to(wt)):
            return
        if any(path.is_relative_to(venv) for venv in venvs):
            return
        warnings.append(
            f"`{label}` points to main repo path `{path}`, which can shadow worktree imports. "
            "Prepend the worktree source directory to PYTHONPATH."
        )

    # Empty/relative entries follow the verification cwd, which is the worktree.
    for entry in sys.path:
        if entry and os.path.isabs(entry):
            check("sys.path", Path(entry))
    for venv in venvs:
        for label, target in _venv_import_paths(venv):
            if target is None:
                warnings.append(
                    f"Editable hook `{label}` in {venv} can shadow worktree imports. "
                    "Its origin cannot be confirmed without executing it."
                )
            else:
                check(label, target)
    return list(dict.fromkeys(warnings))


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
