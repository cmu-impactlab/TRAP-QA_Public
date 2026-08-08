from __future__ import annotations

import os
from pathlib import Path


_REPO_ROOT = Path(__file__).resolve().parents[3]
_SERVICE_ACCOUNT_ENV_KEYS = (
    "FIREBASE_SERVICE_ACCOUNT",
    "GOOGLE_APPLICATION_CREDENTIALS",
    "FIREBASE_SERVICE_ACCOUNT_JSON",
)


def _local_env_values() -> dict[str, str]:
    """Read the repo's local-only .env without overwriting real environment values."""
    env_path = _REPO_ROOT / ".env"
    if not env_path.exists():
        return {}
    values: dict[str, str] = {}
    for line in env_path.read_text(encoding="utf-8").splitlines():
        clean = line.strip()
        if not clean or clean.startswith("#") or "=" not in clean:
            continue
        key, value = clean.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def default_service_account_path() -> str | None:
    """Return the configured service-account file, including the repo .env fallback."""
    local_env = _local_env_values()
    for key in _SERVICE_ACCOUNT_ENV_KEYS:
        value = os.getenv(key) or local_env.get(key)
        if not value:
            continue
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = _REPO_ROOT / path
        return str(path)
    return None


def firebase_modules():
    try:
        import firebase_admin
        from firebase_admin import credentials, firestore
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "firebase-admin is required for Firebase admin scripts. Install project requirements first: pip install -r requirements.txt"
        ) from exc
    return firebase_admin, credentials, firestore


def initialize_firestore(service_account: str | None = None):
    firebase_admin, credentials, firestore = firebase_modules()
    if firebase_admin._apps:
        return firestore.client()

    credential_path = service_account or default_service_account_path()
    if credential_path:
        cred = credentials.Certificate(str(Path(credential_path).expanduser()))
        firebase_admin.initialize_app(cred)
    else:
        firebase_admin.initialize_app()
    return firestore.client()


class BatchWriter:
    def __init__(self, db, limit: int = 450):
        self.db = db
        self.limit = limit
        self.batch = db.batch()
        self.count = 0
        self.total = 0

    def set(self, ref, data: dict, *, merge: bool = False):
        self.batch.set(ref, data, merge=merge)
        self.count += 1
        self.total += 1
        if self.count >= self.limit:
            self.commit()

    def commit(self):
        if self.count:
            self.batch.commit()
            self.batch = self.db.batch()
            self.count = 0


def document_exists(db, path: tuple[str, ...]) -> bool:
    return db.document(*path).get().exists


def iter_collection(db, path: tuple[str, ...]):
    yield from db.collection(*path).stream()
