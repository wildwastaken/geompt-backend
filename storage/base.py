"""What the server needs from a place to keep measurements and media.

Two implementations exist: ``LocalStorage`` (files on disk; no account needed,
used for development, demos and tests) and ``FirebaseStorage`` (what the
hackathon version was hard-wired to).

Media is addressed by a storage *key*, never by a public URL. A URL is only
minted when a client asks for a measurement, so access can expire and can be
revoked; the hackathon version made every patient image and clip world-readable
forever by calling ``blob.make_public()`` at upload time.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Protocol


class Storage(Protocol):
    name: str

    def save_media(self, user_id: str, kind: str, filename: str, data: bytes, content_type: str) -> str:
        """Store bytes; return the key to retrieve them later."""

    def media_url(self, key: str) -> str:
        """A URL a browser can load the media from, right now."""

    def save_measurement(self, user_id: str, workout: str, measurement_id: str, record: Dict) -> None: ...

    def list_measurements(self, user_id: str, workout: str) -> List[Dict]: ...

    def get_user(self, user_id: str) -> Optional[Dict]: ...

    def add_user(self, name: str, role: str, related_ids: List[str]) -> Dict: ...


def present(storage: Storage, record: Dict) -> Dict:
    """Turn a stored measurement into what the API returns.

    Records written by this version hold ``imageKey`` / ``videoKey``; records
    written by the hackathon version hold permanent public ``imageUrl`` /
    ``videoUrl`` and are passed through unchanged.
    """
    out = {k: v for k, v in record.items() if k not in ("imageKey", "videoKey")}
    if record.get("imageKey"):
        out["imageUrl"] = storage.media_url(record["imageKey"])
    if record.get("videoKey"):
        out["videoUrl"] = storage.media_url(record["videoKey"])
    return out
