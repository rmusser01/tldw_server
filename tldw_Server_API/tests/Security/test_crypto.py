import base64

import pytest

from tldw_Server_API.app.core.Security import crypto

pytestmark = pytest.mark.unit


class _CapturingLogger:
    def __init__(self):
        self.records = []

    def error(self, message, *args, **kwargs):
        self.records.append(("error", message, args, dict(kwargs)))


@pytest.mark.skipif(not crypto._HAS_CRYPTO, reason="Crypto backend not available")
def test_decrypt_json_blob_invalid_base64_returns_none(monkeypatch):
    key = base64.b64encode(b"a" * 32).decode("ascii")
    monkeypatch.setenv("WORKFLOWS_ARTIFACT_ENC_KEY", key)
    envelope = {"_enc": "aesgcm:v1", "nonce": "abc", "ct": "abc", "tag": "abc"}
    assert crypto.decrypt_json_blob(envelope) is None


@pytest.mark.skipif(not crypto._HAS_CRYPTO, reason="Crypto backend not available")
def test_decrypt_json_blob_with_key_invalid_base64_returns_none():
    key = base64.b64encode(b"b" * 32).decode("ascii")
    envelope = {"_enc": "aesgcm:v1", "nonce": "abc", "ct": "abc", "tag": "abc"}
    assert crypto.decrypt_json_blob_with_key(envelope, key) is None


@pytest.mark.skipif(not crypto._HAS_CRYPTO, reason="Crypto backend not available")
def test_encrypt_json_blob_rejects_invalid_env_key(monkeypatch):
    logger = _CapturingLogger()
    monkeypatch.setattr(crypto, "logger", logger)
    monkeypatch.setenv("WORKFLOWS_ARTIFACT_ENC_KEY", "not-a-valid-base64-key")

    assert crypto.encrypt_json_blob({"label": "value"}) is None
    assert logger.records
    assert "WORKFLOWS_ARTIFACT_ENC_KEY is set but invalid" in logger.records[0][1]


@pytest.mark.skipif(not crypto._HAS_CRYPTO, reason="Crypto backend not available")
def test_encrypt_json_blob_with_key_rejects_wrong_length_key():
    short_key = base64.b64encode(b"short").decode("ascii")

    assert crypto.encrypt_json_blob_with_key({"label": "value"}, short_key) is None


# Written by the pre-refactor adapter at 11e5f6fce9e7 with bytes(range(32)).
_V1 = {
    "_enc": "aesgcm:v1",
    "nonce": "Xsay0lfPzRsUK+14",
    "ct": "dr2gh1s6xiHGIN/rcHtXqxKfcJyjpe7fyg4=",
    "tag": "wgqSlL5cRWbtKUEJ03Jugg==",
}
_DATA = {"job": 37, "label": "v1"}
_RAW = bytes(range(32))
_KEY = base64.b64encode(_RAW).decode("ascii")
_PRIMARY = "WORKFLOWS_ARTIFACT_ENC_KEY"
_SECONDARY = "JOBS_CRYPTO_SECONDARY_KEY"


@pytest.mark.skipif(not crypto._HAS_CRYPTO, reason="Crypto backend not available")
def test_existing_envelope_during_rotation(monkeypatch: pytest.MonkeyPatch) -> None:
    """The old key remains read-only when a different primary is configured."""
    new_key = base64.b64encode(bytes(reversed(_RAW))).decode("ascii")
    monkeypatch.setenv(_PRIMARY, new_key)
    monkeypatch.setenv(_SECONDARY, _KEY)
    assert crypto.decrypt_json_blob(_V1) == _DATA
    assert crypto.decrypt_json_blob_with_key(_V1, _KEY) == _DATA
    assert crypto.decrypt_json_blob_with_key(_V1, new_key) is None
    written = crypto.encrypt_json_blob(_DATA)
    assert written is not None and written.keys() == _V1.keys()
    assert crypto.decrypt_json_blob_with_key(written, new_key) == _DATA
    assert crypto.decrypt_json_blob_with_key(written, _KEY) is None
    monkeypatch.delenv(_PRIMARY)
    assert crypto.decrypt_json_blob(_V1) == _DATA
    assert crypto.encrypt_json_blob(_DATA) is None


@pytest.mark.skipif(not crypto._HAS_CRYPTO, reason="Crypto backend not available")
def test_resolved_keys_share_v1_with_both_public_readers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Key selection stays outside the codec and preserves environment-only trimming."""
    monkeypatch.setenv(_PRIMARY, f" {_KEY} ")
    monkeypatch.delenv(_SECONDARY, raising=False)
    assert crypto.decrypt_json_blob_with_key(_V1, f" {_KEY} ") is None
    for envelope in (crypto._encrypt_envelope(_DATA, _RAW), crypto.encrypt_json_blob_with_key(_DATA, _KEY)):
        assert envelope is not None
        assert crypto.decrypt_json_blob(envelope) == _DATA
        assert crypto.decrypt_json_blob_with_key(envelope, _KEY) == _DATA
        assert crypto._decrypt_envelope(envelope, (bytes(32), _RAW)) == _DATA


@pytest.mark.parametrize(
    "key",
    ["", "legacy passphrase", base64.b64encode(bytes(16)).decode(), base64.b64encode(bytes(24)).decode()],
)
def test_key_sources_require_strict_aes256(monkeypatch: pytest.MonkeyPatch, key: str) -> None:
    monkeypatch.setenv(_PRIMARY, key)
    monkeypatch.delenv(_SECONDARY, raising=False)
    assert crypto.encrypt_json_blob(_DATA) is None
    assert crypto.encrypt_json_blob_with_key(_DATA, key) is None
    assert crypto.decrypt_json_blob(_V1) is None
    assert crypto.decrypt_json_blob_with_key(_V1, key) is None
    with pytest.raises(ValueError):
        crypto.rotation_changes_key(key, _KEY)


@pytest.mark.parametrize("field", ["tag", "ct", "nonce", "_enc"])
def test_invalid_envelopes_return_no_plaintext(monkeypatch: pytest.MonkeyPatch, field: str) -> None:
    monkeypatch.setenv(_PRIMARY, _KEY)
    monkeypatch.delenv(_SECONDARY, raising=False)
    damaged = {**_V1, field: base64.b64encode(bytes(16)).decode()}
    assert crypto.decrypt_json_blob(damaged) is None
    assert crypto.decrypt_json_blob_with_key(damaged, _KEY) is None


def test_disabled_backend_and_unset_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(_PRIMARY, raising=False)
    monkeypatch.delenv(_SECONDARY, raising=False)
    assert crypto.encrypt_json_blob(_DATA) is None
    assert crypto.decrypt_json_blob(_V1) is None
    monkeypatch.setenv(_PRIMARY, _KEY)
    monkeypatch.setattr(crypto, "_HAS_CRYPTO", False)
    assert crypto.encrypt_json_blob(_DATA) is None
    assert crypto.encrypt_json_blob_with_key(_DATA, _KEY) is None
    assert crypto.decrypt_json_blob(_V1) is None
    assert crypto.decrypt_json_blob_with_key(_V1, _KEY) is None
