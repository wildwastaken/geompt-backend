"""Runtime configuration, read from environment variables (and .env if present).

At the hackathon every one of these was a literal in the source: the Firebase
key file name, the storage bucket, the allowed origin, even the patient id.
Moving them here is what lets the same code run on a laptop with no cloud
account, in CI, and against a real Firebase project.
"""

from __future__ import annotations

import os
import re
import secrets
from dataclasses import dataclass, field
from typing import List

try:  # optional: load backend/.env when python-dotenv is installed
    from dotenv import load_dotenv

    load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))
except ImportError:  # pragma: no cover
    pass

# User ids and workout names end up in storage paths and Firestore collection
# names, so only plain identifiers are accepted.
_IDENTIFIER = re.compile(r"^[A-Za-z0-9_-]{1,80}$")


def is_identifier(value: object) -> bool:
    return isinstance(value, str) and bool(_IDENTIFIER.match(value))


def _split(value: str) -> List[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


@dataclass(frozen=True)
class Settings:
    # "local" keeps everything under data_dir and needs no credentials;
    # "firebase" uses Firebase Storage + Firestore like the original.
    storage: str = field(default_factory=lambda: os.getenv("GEOMPT_STORAGE", "local"))
    data_dir: str = field(
        default_factory=lambda: os.getenv(
            "GEOMPT_DATA_DIR", os.path.join(os.path.dirname(__file__), "data")
        )
    )
    firebase_credentials: str = field(default_factory=lambda: os.getenv("FIREBASE_CREDENTIALS", ""))
    firebase_bucket: str = field(default_factory=lambda: os.getenv("FIREBASE_STORAGE_BUCKET", ""))
    # How long a link to a patient's snapshot or clip stays valid (firebase).
    media_url_ttl_minutes: int = field(
        default_factory=lambda: int(os.getenv("GEOMPT_MEDIA_URL_TTL_MINUTES", "15"))
    )
    allowed_origins: List[str] = field(
        default_factory=lambda: _split(
            os.getenv("GEOMPT_ALLOWED_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000")
        )
    )
    # Where browsers reach this server; used to build links to locally stored media.
    public_url: str = field(
        default_factory=lambda: os.getenv("GEOMPT_PUBLIC_URL", "http://127.0.0.1:5001").rstrip("/")
    )
    host: str = field(default_factory=lambda: os.getenv("GEOMPT_HOST", "127.0.0.1"))
    # 5001, not Flask's usual 5000: macOS has AirPlay Receiver listening on 5000.
    port: int = field(default_factory=lambda: int(os.getenv("GEOMPT_PORT", "5001")))
    # No default secret in source: random per process unless one is supplied.
    secret_key: str = field(
        default_factory=lambda: os.getenv("GEOMPT_SECRET_KEY") or secrets.token_hex(32)
    )
    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", ""))
    gemini_model: str = field(default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-2.5-flash"))
