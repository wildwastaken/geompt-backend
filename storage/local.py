"""Filesystem storage: run GeomPT end to end with no cloud account."""

from __future__ import annotations

import json
import os
import threading
import uuid
from datetime import datetime, timezone
from typing import Dict, List, Optional


class LocalStorage:
    name = "local"

    def __init__(self, data_dir: str, public_url: str) -> None:
        self.data_dir = os.path.abspath(data_dir)
        self.media_dir = os.path.join(self.data_dir, "media")
        self.public_url = public_url.rstrip("/")
        self._lock = threading.Lock()  # measurements are saved from background tasks
        os.makedirs(self.media_dir, exist_ok=True)
        if not os.path.exists(self._users_path()):
            # A ready-made account so a fresh checkout can be tried at once:
            # sign in as "demo" in the frontend.
            self._write(self._users_path(), {"demo": dict(userId="demo", name="Demo", role="patient", relatedIds=[])})

    # ------------------------------------------------------------- media

    def save_media(self, user_id: str, kind: str, filename: str, data: bytes, content_type: str) -> str:
        key = f"{kind}/{user_id}/{filename}"
        path = os.path.join(self.media_dir, key)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as handle:
            handle.write(data)
        return key

    def media_url(self, key: str) -> str:
        return f"{self.public_url}/media/{key}"

    # ------------------------------------------------------ measurements

    def _measurements_path(self, user_id: str, workout: str) -> str:
        return os.path.join(self.data_dir, "measurements", user_id, f"{workout}.json")

    def save_measurement(self, user_id: str, workout: str, measurement_id: str, record: Dict) -> None:
        path = self._measurements_path(user_id, workout)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with self._lock:
            records = self._read(path, {})
            records[measurement_id] = record
            self._write(path, records)

    def list_measurements(self, user_id: str, workout: str) -> List[Dict]:
        return list(self._read(self._measurements_path(user_id, workout), {}).values())

    # -------------------------------------------------------------- users

    def _users_path(self) -> str:
        return os.path.join(self.data_dir, "users.json")

    def get_user(self, user_id: str) -> Optional[Dict]:
        return self._read(self._users_path(), {}).get(user_id)

    def add_user(self, name: str, role: str, related_ids: List[str]) -> Dict:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        user = dict(
            userId=f"{name}_{uuid.uuid4().hex[:8]}",
            name=name,
            role=role,
            relatedIds=related_ids,
            createdAt=now,
            updatedAt=now,
        )
        with self._lock:
            users = self._read(self._users_path(), {})
            users[user["userId"]] = user
            self._write(self._users_path(), users)
        return user

    # ------------------------------------------------------------ helpers

    @staticmethod
    def _read(path: str, default):
        if not os.path.exists(path):
            return default
        with open(path) as handle:
            return json.load(handle)

    @staticmethod
    def _write(path: str, value) -> None:
        # Write-then-rename so a crash mid-write cannot corrupt the file.
        temporary = f"{path}.{uuid.uuid4().hex}.tmp"
        with open(temporary, "w") as handle:
            json.dump(value, handle, indent=1)
        os.replace(temporary, path)
