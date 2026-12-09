"""Firebase Storage + Firestore, as used at HackMIT, with two changes.

1. Nothing happens at import time. The original initialised Firebase when the
   module was imported, so the server could not even start (or be tested)
   without the team's private key file sitting in the working directory.
2. Media is private. Uploads are no longer followed by ``blob.make_public()``;
   the API hands out short-lived signed URLs instead.

Not exercised against a live Firebase project in this fork (no credentials on
the development machine); covered by ``tests/test_storage_firebase.py`` with a
fake client.
"""

from __future__ import annotations

import uuid
from datetime import timedelta
from typing import Dict, List, Optional


class FirebaseStorage:
    name = "firebase"

    def __init__(self, credentials_path: str, bucket_name: str, url_ttl_minutes: int = 15) -> None:
        if not credentials_path or not bucket_name:
            raise ValueError(
                "GEOMPT_STORAGE=firebase needs FIREBASE_CREDENTIALS (path to the service "
                "account JSON) and FIREBASE_STORAGE_BUCKET."
            )
        import firebase_admin
        from firebase_admin import credentials, firestore, storage

        try:
            app = firebase_admin.get_app()
        except ValueError:
            app = firebase_admin.initialize_app(
                credentials.Certificate(credentials_path), {"storageBucket": bucket_name}
            )
        self._bucket = storage.bucket(app=app)
        self._db = firestore.client(app=app)
        self._server_timestamp = firestore.SERVER_TIMESTAMP
        self._url_ttl = timedelta(minutes=url_ttl_minutes)

    def save_media(self, user_id: str, kind: str, filename: str, data: bytes, content_type: str) -> str:
        blob = self._bucket.blob(f"{kind}/{user_id}/{filename}")
        blob.upload_from_string(data, content_type=content_type)
        return blob.name

    def media_url(self, key: str) -> str:
        return self._bucket.blob(key).generate_signed_url(
            version="v4", expiration=self._url_ttl, method="GET"
        )

    def save_measurement(self, user_id: str, workout: str, measurement_id: str, record: Dict) -> None:
        (
            self._db.collection("users")
            .document(user_id)
            .collection(workout)
            .document(measurement_id)
            .set(record)
        )

    def list_measurements(self, user_id: str, workout: str) -> List[Dict]:
        documents = self._db.collection("users").document(user_id).collection(workout).get()
        return [document.to_dict() for document in documents]

    def get_user(self, user_id: str) -> Optional[Dict]:
        document = self._db.collection("users").document(user_id).get()
        return document.to_dict() if document.exists else None

    def add_user(self, name: str, role: str, related_ids: List[str]) -> Dict:
        user = dict(
            userId=f"{name}_{uuid.uuid4().hex[:8]}",
            name=name,
            role=role,
            relatedIds=related_ids,
        )
        self._db.collection("users").document(user["userId"]).set(
            dict(user, createdAt=self._server_timestamp, updatedAt=self._server_timestamp)
        )
        return user
