"""Pluggable persistence for measurements and media."""

from __future__ import annotations

from .base import Storage, present
from .local import LocalStorage


def create_storage(settings) -> Storage:
    if settings.storage == "local":
        return LocalStorage(settings.data_dir, settings.public_url)
    if settings.storage == "firebase":
        from .firebase import FirebaseStorage  # imported lazily: needs firebase-admin

        return FirebaseStorage(
            settings.firebase_credentials, settings.firebase_bucket, settings.media_url_ttl_minutes
        )
    raise ValueError(f"Unknown GEOMPT_STORAGE={settings.storage!r} (expected 'local' or 'firebase')")


__all__ = ["LocalStorage", "Storage", "create_storage", "present"]
