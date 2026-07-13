"""Tests for target allowlist loading."""

from pathlib import Path

import pytest
import yaml

from vectorstore_sync_kit.targets import load_targets_config, target_to_public_dict


def _write_targets(tmp_path: Path, data: dict) -> Path:
    path = tmp_path / "targets.yaml"
    path.write_text(yaml.dump(data), encoding="utf-8")
    return path


def test_load_targets_config_parses_aliases(tmp_path):
    path = _write_targets(
        tmp_path,
        {
            "environment": "test",
            "read_only": True,
            "targets": {
                "example_kb": {
                    "index_name": "idx-1",
                    "allowed_namespaces": ["products", "faq"],
                    "embedding_model": "text-embedding-3-small",
                    "permissions": {"read": True, "write": False},
                    "description": "demo",
                }
            },
        },
    )
    cfg = load_targets_config(path)
    assert cfg.environment == "test"
    assert cfg.read_only is True
    t = cfg.get("example_kb")
    assert t.index_name == "idx-1"
    assert t.allowed_namespaces == ("products", "faq")
    public = target_to_public_dict(t)
    assert "api_key" not in public
    assert public["alias"] == "example_kb"


def test_require_namespace_rejects_unknown(tmp_path):
    path = _write_targets(
        tmp_path,
        {
            "targets": {
                "a": {
                    "index_name": "idx",
                    "allowed_namespaces": ["ns1"],
                }
            }
        },
    )
    cfg = load_targets_config(path)
    with pytest.raises(ValueError, match="not allowed"):
        cfg.require_namespace("a", "other")


def test_vector_sync_read_only_env_override(tmp_path, monkeypatch):
    path = _write_targets(
        tmp_path,
        {
            "read_only": False,
            "targets": {
                "a": {"index_name": "idx", "allowed_namespaces": ["ns1"]},
            },
        },
    )
    monkeypatch.setenv("VECTOR_SYNC_READ_ONLY", "true")
    cfg = load_targets_config(path)
    assert cfg.read_only is True
