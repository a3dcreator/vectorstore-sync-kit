"""
MCP error helpers — consistent, machine-readable failures without secrets.
"""

from __future__ import annotations

from typing import Any


def mcp_error(
    code: str,
    message: str,
    *,
    retryable: bool = False,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Build a structured error payload for MCP tool responses.

    Example:
        >>> mcp_error("TARGET_NOT_ALLOWED", "Unknown alias", details={"alias": "x"})
        {'success': False, 'error': {...}}
    """
    return {
        "success": False,
        "error": {
            "code": code,
            "message": message,
            "retryable": retryable,
            "details": details or {},
        },
    }


def mcp_ok(data: dict[str, Any]) -> dict[str, Any]:
    """Wrap a successful tool payload."""
    return {"success": True, **data}
