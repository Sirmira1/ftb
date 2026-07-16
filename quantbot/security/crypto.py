"""Encryption for broker credentials.

Keys are encrypted at rest with Fernet (AES-128-CBC + HMAC) using
QB_ENCRYPTION_KEY from the environment. Plaintext secrets are never
written to the database or logs.
"""
from __future__ import annotations

import json

from quantbot.config import get_settings


class EncryptionUnavailable(RuntimeError):
    pass


def _fernet():
    try:
        from cryptography.fernet import Fernet
    except ImportError as exc:
        raise EncryptionUnavailable(
            "The 'cryptography' package is required to store broker credentials.") from exc
    key = get_settings().encryption_key
    if not key:
        raise EncryptionUnavailable(
            "QB_ENCRYPTION_KEY is not set. Generate one with:\n"
            '  python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"')
    return Fernet(key.encode())


def encrypt_credentials(payload: dict) -> str:
    return _fernet().encrypt(json.dumps(payload).encode()).decode()


def decrypt_credentials(token: str) -> dict:
    return json.loads(_fernet().decrypt(token.encode()).decode())


def store_broker_credentials(broker: str, payload: dict) -> None:
    from quantbot.db.database import init_db, session_scope
    from quantbot.db.models import AuditLog, BrokerCredential

    encrypted = encrypt_credentials(payload)
    init_db()
    with session_scope() as s:
        existing = s.query(BrokerCredential).filter_by(broker=broker).first()
        if existing:
            existing.encrypted_payload = encrypted
        else:
            s.add(BrokerCredential(broker=broker, encrypted_payload=encrypted))
        # Audit the fact keys changed — never the keys themselves.
        s.add(AuditLog(action="broker_credentials_updated", details={"broker": broker}))


def load_broker_credentials(broker: str) -> dict | None:
    from quantbot.db.database import init_db, session_scope
    from quantbot.db.models import BrokerCredential

    init_db()
    with session_scope() as s:
        row = s.query(BrokerCredential).filter_by(broker=broker).first()
        return decrypt_credentials(row.encrypted_payload) if row else None
