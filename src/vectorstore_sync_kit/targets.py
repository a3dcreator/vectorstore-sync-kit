"""
Pinecone target allowlist loading.

MCP and other callers should resolve destinations through friendly aliases
instead of accepting arbitrary index names. Secrets never belong in this file;
only safe metadata (index name, namespaces, embedding model, permissions).

Example ``targets.yaml``::

    environment: development
    read_only: true
    targets:
      example_kb:
        index_name: my-index
        allowed_namespaces: [products]
        embedding_model: text-embedding-3-small
        permissions:
          read: true
          write: false
        description: Example KB
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class TargetPermissions:
    """Read/write flags for one allowlisted target."""

    read: bool = True
    write: bool = False


@dataclass(frozen=True)
class VectorTarget:
    """
    One allowlisted Pinecone destination.

    Attributes:
        alias: Friendly name used by MCP tools (e.g. ``example_kb``).
        index_name: Real Pinecone index name.
        allowed_namespaces: Namespaces clients may use for this alias.
        embedding_model: Model that must match indexed vectors.
        permissions: Read/write capabilities for this target.
        description: Optional human-readable summary.
    """

    alias: str
    index_name: str
    allowed_namespaces: tuple[str, ...]
    embedding_model: str = "text-embedding-3-small"
    permissions: TargetPermissions = field(default_factory=TargetPermissions)
    description: str = ""


@dataclass(frozen=True)
class TargetsConfig:
    """Loaded allowlist plus global safety defaults."""

    environment: str
    read_only: bool
    targets: dict[str, VectorTarget]
    source_path: str | None = None

    def list_targets(self) -> list[VectorTarget]:
        """Return targets sorted by alias."""
        return [self.targets[k] for k in sorted(self.targets)]

    def get(self, alias: str) -> VectorTarget:
        """
        Resolve a target by alias.

        Raises:
            KeyError: If the alias is not in the allowlist.
        """
        key = (alias or "").strip()
        if key not in self.targets:
            known = ", ".join(sorted(self.targets)) or "(none)"
            raise KeyError(f"Target alias {alias!r} is not allowlisted. Known: {known}")
        return self.targets[key]

    def require_namespace(self, alias: str, namespace: str) -> VectorTarget:
        """
        Resolve a target and ensure ``namespace`` is permitted.

        Raises:
            KeyError: Unknown alias.
            ValueError: Namespace not on the allowlist for that alias.
        """
        target = self.get(alias)
        ns = (namespace or "").strip()
        if ns not in target.allowed_namespaces:
            allowed = ", ".join(target.allowed_namespaces) or "(none)"
            raise ValueError(
                f"Namespace {namespace!r} is not allowed for target {alias!r}. "
                f"Allowed: {allowed}"
            )
        return target


def _parse_permissions(raw: Any) -> TargetPermissions:
    if not isinstance(raw, dict):
        return TargetPermissions()
    return TargetPermissions(
        read=bool(raw.get("read", True)),
        write=bool(raw.get("write", False)),
    )


def _parse_target(alias: str, raw: Any) -> VectorTarget:
    if not isinstance(raw, dict):
        raise ValueError(f"Target {alias!r} must be a mapping")
    index_name = str(raw.get("index_name") or "").strip()
    if not index_name:
        raise ValueError(f"Target {alias!r} requires index_name")
    namespaces_raw = raw.get("allowed_namespaces") or []
    if not isinstance(namespaces_raw, list) or not namespaces_raw:
        raise ValueError(f"Target {alias!r} requires a non-empty allowed_namespaces list")
    namespaces = tuple(str(n).strip() for n in namespaces_raw if str(n).strip())
    if not namespaces:
        raise ValueError(f"Target {alias!r} has no valid allowed_namespaces")
    model = str(raw.get("embedding_model") or "text-embedding-3-small").strip()
    return VectorTarget(
        alias=alias,
        index_name=index_name,
        allowed_namespaces=namespaces,
        embedding_model=model,
        permissions=_parse_permissions(raw.get("permissions")),
        description=str(raw.get("description") or "").strip(),
    )


def load_targets_config(path: str | Path | None = None) -> TargetsConfig:
    """
    Load the target allowlist from YAML.

    Resolution order for the path:
    1. Explicit ``path`` argument
    2. ``VECTOR_SYNC_TARGETS_PATH`` environment variable
    3. ``config/targets.yaml`` then ``config/targets.example.yaml`` under cwd

    Global ``read_only`` can also be forced via ``VECTOR_SYNC_READ_ONLY=true|false``.
    """
    resolved = _resolve_targets_path(path)
    data: dict[str, Any] = {}
    source: str | None = None
    if resolved is not None:
        source = str(resolved)
        loaded = yaml.safe_load(resolved.read_text(encoding="utf-8"))
        if loaded is None:
            loaded = {}
        if not isinstance(loaded, dict):
            raise ValueError(f"Targets file must be a YAML mapping: {resolved}")
        data = loaded

    env_name = str(
        os.environ.get("VECTOR_SYNC_ENV")
        or data.get("environment")
        or "development"
    ).strip()

    read_only = bool(data.get("read_only", True))
    env_ro = os.environ.get("VECTOR_SYNC_READ_ONLY")
    if env_ro is not None and env_ro.strip() != "":
        read_only = env_ro.strip().lower() in ("1", "true", "yes", "on")

    targets_raw = data.get("targets") or {}
    if not isinstance(targets_raw, dict):
        raise ValueError("targets must be a mapping of alias -> config")

    targets: dict[str, VectorTarget] = {}
    for alias, raw in targets_raw.items():
        key = str(alias).strip()
        if not key:
            continue
        targets[key] = _parse_target(key, raw)

    return TargetsConfig(
        environment=env_name,
        read_only=read_only,
        targets=targets,
        source_path=source,
    )


def _resolve_targets_path(path: str | Path | None) -> Path | None:
    if path is not None:
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Targets file not found: {p}")
        return p

    env_path = (os.environ.get("VECTOR_SYNC_TARGETS_PATH") or "").strip()
    if env_path:
        p = Path(env_path)
        if not p.is_file():
            raise FileNotFoundError(f"VECTOR_SYNC_TARGETS_PATH not found: {p}")
        return p

    cwd = Path.cwd()
    for candidate in (cwd / "config" / "targets.yaml", cwd / "config" / "targets.example.yaml"):
        if candidate.is_file():
            return candidate
    return None


def target_to_public_dict(target: VectorTarget) -> dict[str, Any]:
    """Serialize a target for MCP responses (no secrets)."""
    return {
        "alias": target.alias,
        "index_name": target.index_name,
        "allowed_namespaces": list(target.allowed_namespaces),
        "embedding_model": target.embedding_model,
        "permissions": {
            "read": target.permissions.read,
            "write": target.permissions.write,
        },
        "description": target.description,
    }
