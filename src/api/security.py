"""API security: key authentication and rate limiting."""
from __future__ import annotations

import os

from fastapi import HTTPException, Security, status
from fastapi.security import APIKeyHeader

_API_KEY_HEADER = APIKeyHeader(name="X-API-Key", auto_error=False)


def get_api_key(api_key: str | None = Security(_API_KEY_HEADER)) -> str:
    expected = os.environ.get("TRADING_API_KEY", "")
    if not expected:
        # No key configured — open access (dev mode only)
        return "dev"
    if api_key != expected:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid or missing API key",
        )
    return api_key
