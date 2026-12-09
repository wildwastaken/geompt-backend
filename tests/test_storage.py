import sys
import types

import pytest

from config import Settings
from storage import LocalStorage, create_storage, present


def test_local_round_trip(tmp_path):
    storage = LocalStorage(str(tmp_path), "http://127.0.0.1:5000")
    key = storage.save_media("demo", "image", "a.jpg", b"jpeg-bytes", "image/jpeg")
    assert key == "image/demo/a.jpg"
    assert (tmp_path / "media" / "image" / "demo" / "a.jpg").read_bytes() == b"jpeg-bytes"
    assert storage.media_url(key) == "http://127.0.0.1:5000/media/image/demo/a.jpg"

    storage.save_measurement("demo", "knee", "m1", {"value": 90.0, "imageKey": key})
    storage.save_measurement("demo", "knee", "m2", {"value": 95.0})
    storage.save_measurement("demo", "elbow", "m3", {"value": 10.0})
    assert [r["value"] for r in storage.list_measurements("demo", "knee")] == [90.0, 95.0]
    assert storage.list_measurements("someone-else", "knee") == []

    # A second instance over the same directory sees the same data.
    assert len(LocalStorage(str(tmp_path), "http://x").list_measurements("demo", "knee")) == 2


def test_local_seeds_a_demo_user_and_adds_more(tmp_path):
    storage = LocalStorage(str(tmp_path), "http://x")
    assert storage.get_user("demo")["name"] == "Demo"
    user = storage.add_user("Pat", "patient", [])
    assert user["userId"].startswith("Pat_")
    assert storage.get_user(user["userId"])["role"] == "patient"
    assert storage.get_user("nobody") is None


def test_present_mints_urls_and_hides_keys(tmp_path):
    storage = LocalStorage(str(tmp_path), "http://x")
    shown = present(storage, {"value": 1.0, "imageKey": "image/u/a.jpg", "videoKey": "video/u/a.mp4"})
    assert shown == {"value": 1.0, "imageUrl": "http://x/media/image/u/a.jpg", "videoUrl": "http://x/media/video/u/a.mp4"}


def test_present_passes_hackathon_era_records_through(tmp_path):
    old = {"value": 88.0, "imageUrl": "https://storage.googleapis.com/b/i.jpg", "videoUrl": "https://storage.googleapis.com/b/v.mp4", "timestamp": "2024-09-15T07:22:17Z"}
    assert present(LocalStorage(str(tmp_path), "http://x"), old) == old


def test_unknown_backend_is_rejected():
    with pytest.raises(ValueError):
        create_storage(Settings(storage="s3"))


# ---------------------------------------------------------------- firebase


class FakeBlob:
    def __init__(self, bucket, name):
        self.bucket, self.name = bucket, name

    def upload_from_string(self, data, content_type=None):
        self.bucket.uploads[self.name] = (data, content_type)

    def make_public(self):  # the hackathon code called this on every upload
        self.bucket.made_public.append(self.name)

    def generate_signed_url(self, version, expiration, method):
        self.bucket.signed.append((self.name, version, expiration.total_seconds(), method))
        return f"https://signed.example/{self.name}?expires={int(expiration.total_seconds())}"


class FakeBucket:
    def __init__(self):
        self.uploads, self.made_public, self.signed = {}, [], []

    def blob(self, name):
        return FakeBlob(self, name)


@pytest.fixture
def fake_firebase(monkeypatch):
    """A stand-in for firebase_admin so the adapter can be tested without credentials."""
    bucket, calls = FakeBucket(), {"initialised": 0}
    admin = types.ModuleType("firebase_admin")

    def get_app():
        if not calls["initialised"]:
            raise ValueError("no app")
        return "app"

    def initialize_app(credential, options):
        calls["initialised"] += 1
        calls["options"] = options
        return "app"

    admin.get_app, admin.initialize_app = get_app, initialize_app
    admin.credentials = types.SimpleNamespace(Certificate=lambda path: ("cert", path))
    admin.storage = types.SimpleNamespace(bucket=lambda app=None: bucket)
    admin.firestore = types.SimpleNamespace(client=lambda app=None: object(), SERVER_TIMESTAMP="now")
    for name in ("firebase_admin", "firebase_admin.credentials", "firebase_admin.storage", "firebase_admin.firestore"):
        monkeypatch.setitem(sys.modules, name, getattr(admin, name.split(".")[-1]) if "." in name else admin)
    return bucket, calls


def test_firebase_media_is_private_with_expiring_links(fake_firebase):
    from storage.firebase import FirebaseStorage

    bucket, calls = fake_firebase
    storage = FirebaseStorage("key.json", "my-bucket", url_ttl_minutes=15)
    assert calls["options"] == {"storageBucket": "my-bucket"}

    key = storage.save_media("demo", "video", "clip.mp4", b"mp4", "video/mp4")
    assert key == "video/demo/clip.mp4"
    assert bucket.uploads[key] == (b"mp4", "video/mp4")
    assert bucket.made_public == []  # never world-readable

    url = storage.media_url(key)
    assert url.startswith("https://signed.example/video/demo/clip.mp4")
    assert bucket.signed == [("video/demo/clip.mp4", "v4", 900.0, "GET")]


def test_firebase_requires_explicit_configuration():
    from storage.firebase import FirebaseStorage

    with pytest.raises(ValueError, match="FIREBASE_CREDENTIALS"):
        FirebaseStorage("", "")
