"""Directory-relative and O_NOFOLLOW atomic I/O helpers for checkout and state files."""

from __future__ import annotations

import errno
import json
import os
import secrets
import stat
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any

MAX_NOFOLLOW_JSON_BYTES = 1024 * 1024  # 1 MiB safety cap for local state JSON files


@contextmanager
def _parent(root: Path, relative: Path, *, create: bool) -> Iterator[int]:
    if relative.is_absolute() or ".." in relative.parts or not relative.name:
        raise ValueError("Expected a checkout-relative filename")
    flags = os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW
    fd = os.open(root, flags)
    try:
        for name in relative.parts[:-1]:
            if create:
                with suppress(FileExistsError):
                    os.mkdir(name, dir_fd=fd)
            child = os.open(name, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def read_checked(root: Path, relative: Path) -> bytes | None:
    try:
        with _parent(root, relative, create=False) as parent:
            fd = os.open(relative.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
            with os.fdopen(fd, "rb") as stream:
                if not stat.S_ISREG(os.fstat(fd).st_mode):
                    raise OSError("Expected regular checkout file")
                return stream.read()
    except FileNotFoundError:
        return None


def replace_checked(root: Path, relative: Path, data: bytes, *, fsync: bool = False) -> None:
    with _parent(root, relative, create=True) as parent:
        with suppress(FileNotFoundError):
            if not stat.S_ISREG(
                os.stat(relative.name, dir_fd=parent, follow_symlinks=False).st_mode
            ):
                raise OSError("Unsafe checkout file")
        tmp = f".fc-{secrets.token_hex(12)}"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=parent)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(data)
                if fsync:
                    stream.flush()
                    os.fsync(stream.fileno())
            os.replace(tmp, relative.name, src_dir_fd=parent, dst_dir_fd=parent)
        finally:
            with suppress(FileNotFoundError):
                os.unlink(tmp, dir_fd=parent)


def ensure_private_dir(path: Path, *, mode: int = 0o700) -> None:
    """Create a non-symlink directory with restricted permissions."""
    if path.is_symlink():
        raise ValueError(f"Refusing to use symlinked state directory: {path}")
    path.mkdir(parents=True, exist_ok=True, mode=mode)
    os.chmod(path, mode)


def fsync_dir(path: Path) -> None:
    """Best-effort `os.fsync` on a directory descriptor."""
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_CLOEXEC", 0)
    with suppress(OSError):
        dir_fd = os.open(path, flags)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)


def validate_state_file_target(target_path: Path, *, state_dir: Path | None = None) -> Path:
    """Reject symlinks and parent-traversal escapes outside `state_dir`."""
    raw = Path(target_path).expanduser()
    if not raw.name or raw.name in {".", ".."}:
        raise ValueError(f"Invalid state file target name: {target_path}")
    if raw.is_symlink():
        raise ValueError(f"Refusing to write symlink state file: {raw}")

    resolved_parent = raw.parent.resolve()
    if state_dir is not None:
        raw_base = Path(state_dir).expanduser()
        base_dir = raw_base.resolve()
        if not resolved_parent.is_relative_to(base_dir):
            raise ValueError(f"Refusing to write outside state directory {base_dir}: {target_path}")
        cursor = base_dir
        for part in resolved_parent.relative_to(base_dir).parts:
            cursor = cursor / part
            if cursor.is_symlink():
                raise ValueError(f"Refusing to traverse symlink directory {cursor}")
        lex_base = raw_base
        try:
            lex_rel: Path | None = raw.parent.relative_to(raw_base)
        except ValueError:
            try:
                lex_rel = raw.parent.relative_to(base_dir)
                lex_base = base_dir
            except ValueError:
                lex_rel = None
        if lex_rel is not None:
            lex_cursor = lex_base
            for part in lex_rel.parts:
                if part in {"", "."}:
                    continue
                if part == "..":
                    raise ValueError(
                        f"Refusing parent traversal outside state directory {base_dir}: "
                        f"{target_path}"
                    )
                lex_cursor = lex_cursor / part
                if lex_cursor.is_symlink():
                    raise ValueError(f"Refusing to traverse symlink directory {lex_cursor}")

    safe_target = resolved_parent / raw.name
    if safe_target.is_symlink():
        raise ValueError(f"Refusing to write symlink state file: {safe_target}")
    if safe_target.exists() and not safe_target.is_file():
        raise ValueError(f"Refusing to overwrite non-regular state file: {safe_target}")
    return safe_target


def atomic_write_bytes_nofollow(
    target_path: Path,
    data: bytes,
    *,
    state_dir: Path | None = None,
    file_mode: int | None = None,
    dir_mode: int | None = None,
    sync_dir: bool = False,
) -> None:
    """Atomically write bytes via sibling temp file + `os.fsync` + 2-arg `os.replace`."""
    safe_target = validate_state_file_target(target_path, state_dir=state_dir)
    if dir_mode is not None:
        raw_parent = Path(target_path).expanduser().parent
        if raw_parent.is_symlink():
            raise ValueError(f"Refusing to use symlinked state directory: {raw_parent}")
        ensure_private_dir(safe_target.parent, mode=dir_mode)
    else:
        safe_target.parent.mkdir(parents=True, exist_ok=True)
    safe_target = validate_state_file_target(target_path, state_dir=state_dir)

    parent = safe_target.parent
    tmp_path = parent / f".{safe_target.name}.{secrets.token_hex(8)}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0)
    mode = file_mode if file_mode is not None else 0o600
    fd = os.open(tmp_path, flags, mode)
    replaced = False
    try:
        if file_mode is not None:
            os.fchmod(fd, file_mode)
        with os.fdopen(fd, "wb") as stream:
            fd = -1
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if safe_target.is_symlink():
            raise ValueError(f"Refusing to write symlink state file: {safe_target}")
        os.replace(tmp_path, safe_target)
        replaced = True
        if sync_dir:
            fsync_dir(parent)
    finally:
        if fd >= 0:
            with suppress(OSError):
                os.close(fd)
        if not replaced:
            with suppress(OSError):
                tmp_path.unlink()


def atomic_write_json_checked(
    target_path: Path,
    payload: dict[str, Any],
    *,
    state_dir: Path | None = None,
) -> None:
    """Atomically write JSON via sibling temp file + `os.fsync` + `os.replace` with guards."""
    encoded = (json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode(
        "utf-8"
    )
    atomic_write_bytes_nofollow(target_path, encoded, state_dir=state_dir)


def read_bytes_nofollow(
    path: Path,
    *,
    max_bytes: int | None = None,
) -> tuple[bytes | None, bool, str | None]:
    """Read raw bytes without following symlinks or creating files.

    Returns `(bytes_or_none, path_exists, error_or_none)`.
    """
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    try:
        fd = os.open(path, flags)
    except FileNotFoundError:
        return None, False, None
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            return None, True, f"Refusing to follow symlink: {path}"
        return None, os.path.lexists(path), str(exc)

    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return None, True, f"Path is not a regular file: {path}"
        if max_bytes is None:
            with os.fdopen(fd, "rb") as stream:
                fd = -1
                return stream.read(), True, None
        limit = max(1, max_bytes)
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, min(65536, limit + 1 - total))
            if not chunk:
                break
            total += len(chunk)
            if total > limit:
                return (
                    None,
                    True,
                    f"File exceeds maximum allowed size ({limit} bytes): {path}",
                )
            chunks.append(chunk)
        return b"".join(chunks), True, None
    except OSError as exc:
        return None, True, str(exc)
    finally:
        if fd >= 0:
            with suppress(OSError):
                os.close(fd)


def read_json_nofollow(
    path: Path,
    *,
    max_bytes: int = MAX_NOFOLLOW_JSON_BYTES,
) -> tuple[dict[str, Any] | None, bool, str | None]:
    """Read a JSON dict without following symlinks or creating files.

    Returns `(parsed_dict_or_none, path_exists, error_or_none)`.
    """
    raw_bytes, exists, err = read_bytes_nofollow(path, max_bytes=max_bytes)
    if err is not None:
        if "exceeds maximum allowed size" in err:
            err = err.replace("File exceeds", "JSON file exceeds", 1)
        return None, exists, err
    if raw_bytes is None:
        return None, False, None
    raw = raw_bytes.decode("utf-8", errors="replace").strip()
    if not raw:
        return None, True, "Empty JSON file"
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        return None, True, f"Invalid JSON: {exc}"
    if not isinstance(parsed, dict):
        return None, True, "JSON root is not an object"
    return parsed, True, None
