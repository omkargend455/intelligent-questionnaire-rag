"""Phase 13.1 tests: secure temporary session management, auth, expiry, leases, and safety."""

from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi import status
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.core.config import Settings, settings
from app.main import app
from app.services.session_manager import (
    SessionAuthError,
    SessionBusyError,
    SessionCapacityError,
    SessionManager,
    SessionStorageError,
    _hash_token,
    session_manager,
)


def _enable_sessions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    **overrides,
) -> Path:
    storage_dir = tmp_path / "session_store"
    monkeypatch.setattr(settings, "SESSION_MODE_ENABLED", True)
    monkeypatch.setattr(settings, "SESSION_STORAGE_DIR", str(storage_dir))
    for key, value in overrides.items():
        monkeypatch.setattr(settings, key, value)
    return storage_dir


def test_session_settings_defaults_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Phase 13.1 defaults and idle <= max lifetime validation."""
    monkeypatch.delenv("SESSION_MODE_ENABLED", raising=False)
    defaults = Settings(_env_file=None)
    assert defaults.SESSION_MODE_ENABLED is False
    assert defaults.SESSION_STORAGE_DIR == "session_store"
    assert defaults.SESSION_IDLE_TIMEOUT_SECONDS == 3600
    assert defaults.SESSION_MAX_LIFETIME_SECONDS == 14400
    assert defaults.MAX_ACTIVE_SESSIONS == 10
    assert defaults.SESSION_CLEANUP_INTERVAL_SECONDS == 300
    assert defaults.MAX_DOCUMENTS_PER_SESSION == 5
    assert defaults.MAX_VECTORS_PER_SESSION == 5000
    assert defaults.MAX_CONCURRENT_OPS_PER_SESSION == 1
    assert defaults.RATE_LIMIT_SESSION_CREATE_PER_MINUTE == 10

    with pytest.raises(ValidationError, match="SESSION_IDLE_TIMEOUT_SECONDS"):
        Settings(
            _env_file=None,
            SESSION_IDLE_TIMEOUT_SECONDS=7200,
            SESSION_MAX_LIFETIME_SECONDS=3600,
        )


def test_session_mode_disabled_returns_404_and_preserves_api_auth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify session endpoints return 404 when disabled and still require X-API-Key when on."""
    monkeypatch.setattr(settings, "SESSION_MODE_ENABLED", False)
    monkeypatch.setattr(settings, "API_AUTH_ENABLED", False)
    client = TestClient(app)

    assert client.post("/api/v1/sessions").status_code == status.HTTP_404_NOT_FOUND
    assert client.get("/api/v1/sessions/current").status_code == status.HTTP_404_NOT_FOUND
    assert client.delete("/api/v1/sessions/current").status_code == status.HTTP_404_NOT_FOUND

    monkeypatch.setattr(settings, "API_AUTH_ENABLED", True)
    monkeypatch.setattr(settings, "API_KEY", "backend-key")
    assert client.post("/api/v1/sessions").status_code == status.HTTP_401_UNAUTHORIZED
    r_authed = client.post("/api/v1/sessions", headers={"X-API-Key": "backend-key"})
    assert r_authed.status_code == status.HTTP_404_NOT_FOUND


def test_session_create_unique_ids_tokens_hashed_storage_and_current_info(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify unique CSPRNG IDs/tokens, hashed token storage, and token omission on GET."""
    storage_dir = _enable_sessions(tmp_path, monkeypatch)
    client = TestClient(app)

    r1 = client.post("/api/v1/sessions")
    r2 = client.post("/api/v1/sessions")
    assert r1.status_code == status.HTTP_201_CREATED
    assert r2.status_code == status.HTTP_201_CREATED

    s1, s2 = r1.json(), r2.json()
    assert s1["session_id"].startswith("sess_")
    assert s1["session_id"] != s2["session_id"]
    assert s1["session_token"] != s2["session_token"]
    assert len(s1["session_token"]) >= 32
    assert (storage_dir / s1["session_id"]).is_dir()
    assert (storage_dir / s2["session_id"]).is_dir()

    # Plaintext token must NEVER be stored inside SessionRecord
    record = session_manager._sessions[s1["session_id"]]
    assert record.token_hash == _hash_token(s1["session_token"])
    assert s1["session_token"] not in repr(record)
    assert record.token_hash not in repr(record)

    # GET /current returns metadata without secret token
    info_resp = client.get(
        "/api/v1/sessions/current",
        headers={"X-Session-ID": s1["session_id"], "X-Session-Token": s1["session_token"]},
    )
    assert info_resp.status_code == status.HTTP_200_OK
    info = info_resp.json()
    assert info["session_id"] == s1["session_id"]
    assert "session_token" not in info
    assert info["max_documents"] == 5
    assert info["max_vectors"] == 5000
    assert info["max_concurrent_ops"] == 1


def test_session_auth_missing_invalid_impersonation_and_api_key_layering(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify both X-API-Key and X-Session-ID+X-Session-Token are enforced with generic 401s."""
    _enable_sessions(
        tmp_path,
        monkeypatch,
        API_AUTH_ENABLED=True,
        API_KEY="shared-backend-key",
    )
    client = TestClient(app)
    api_headers = {"X-API-Key": "shared-backend-key"}

    # Missing backend API key -> 401 even when trying to create session
    assert client.post("/api/v1/sessions").status_code == status.HTTP_401_UNAUTHORIZED

    s1 = client.post("/api/v1/sessions", headers=api_headers).json()
    s2 = client.post("/api/v1/sessions", headers=api_headers).json()

    # Missing X-API-Key with valid session credentials -> 401
    r_no_api = client.get(
        "/api/v1/sessions/current",
        headers={"X-Session-ID": s1["session_id"], "X-Session-Token": s1["session_token"]},
    )
    assert r_no_api.status_code == status.HTTP_401_UNAUTHORIZED

    # Session ID alone, token alone, wrong token, unknown ID, cross-session impersonation
    invalid_cases = [
        {"X-Session-ID": s1["session_id"]},
        {"X-Session-Token": s1["session_token"]},
        {"X-Session-ID": s1["session_id"], "X-Session-Token": "wrong-token-value-12345"},
        {"X-Session-ID": s1["session_id"], "X-Session-Token": s2["session_token"]},
        {"X-Session-ID": "sess_" + "0" * 32, "X-Session-Token": s1["session_token"]},
        {"X-Session-ID": "../evil", "X-Session-Token": s1["session_token"]},
    ]
    details = set()
    for extra_headers in invalid_cases:
        resp = client.get("/api/v1/sessions/current", headers={**api_headers, **extra_headers})
        assert resp.status_code == status.HTTP_401_UNAUTHORIZED
        assert s1["session_token"] not in resp.text
        assert s1["session_id"] not in resp.text
        details.add(resp.json()["detail"])
    # Anti-enumeration: identical generic error detail for all invalid auth cases
    assert len(details) == 1


def test_session_idle_and_absolute_lifetime_expiry_with_deterministic_clock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify idle timeout refreshes on activity, while absolute lifetime always expires."""
    _enable_sessions(
        tmp_path,
        monkeypatch,
        SESSION_IDLE_TIMEOUT_SECONDS=60,
        SESSION_MAX_LIFETIME_SECONDS=150,
    )
    mono = [1000.0]
    wall = [datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC)]
    mgr = SessionManager(monotonic_clock=lambda: mono[0], wall_clock=lambda: wall[0])

    # Idle expiry check
    idle_s = mgr.create_session()
    mono[0] += 50.0
    wall[0] += timedelta(seconds=50)
    # Activity refreshes idle window
    refreshed = mgr.authenticate(idle_s.session_id, idle_s.session_token, touch=True)
    assert refreshed.last_activity_at == wall[0]

    mono[0] += 60.0
    wall[0] += timedelta(seconds=60)
    with pytest.raises(SessionAuthError):
        mgr.authenticate(idle_s.session_id, idle_s.session_token)

    # Absolute max lifetime expiry even with continuous activity
    abs_s = mgr.create_session()
    for _ in range(2):
        mono[0] += 50.0
        wall[0] += timedelta(seconds=50)
        mgr.authenticate(abs_s.session_id, abs_s.session_token, touch=True)

    mono[0] += 50.0  # total age = 150s == max_lifetime
    wall[0] += timedelta(seconds=50)
    with pytest.raises(SessionAuthError):
        mgr.authenticate(abs_s.session_id, abs_s.session_token)


def test_session_capacity_limit_and_lazy_reclamation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify MAX_ACTIVE_SESSIONS blocks excess sessions and reclaims expired idle ones."""
    _enable_sessions(
        tmp_path,
        monkeypatch,
        MAX_ACTIVE_SESSIONS=2,
        SESSION_IDLE_TIMEOUT_SECONDS=60,
        SESSION_MAX_LIFETIME_SECONDS=300,
    )
    mono = [10.0]
    mgr = SessionManager(monotonic_clock=lambda: mono[0])

    s1 = mgr.create_session()
    s2 = mgr.create_session()
    assert mgr.active_session_count() == 2

    with pytest.raises(SessionCapacityError):
        mgr.create_session()

    # Expire s1 and s2 -> new session succeeds by lazily reclaiming expired idle sessions
    mono[0] += 61.0
    s3 = mgr.create_session()
    assert mgr.active_session_count() == 1
    assert not mgr.resolve_session_dir(s1.session_id).exists()
    assert not mgr.resolve_session_dir(s2.session_id).exists()
    assert mgr.resolve_session_dir(s3.session_id).exists()


def test_concurrent_session_creation_respects_max_active_sessions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify thread-safe creation never exceeds MAX_ACTIVE_SESSIONS under contention."""
    _enable_sessions(tmp_path, monkeypatch, MAX_ACTIVE_SESSIONS=5)
    mgr = SessionManager()

    def _try_create(_: int) -> str | None:
        try:
            return mgr.create_session().session_id
        except SessionCapacityError:
            return None

    with ThreadPoolExecutor(max_workers=10) as pool:
        results = list(pool.map(_try_create, range(12)))

    created = [sid for sid in results if sid is not None]
    assert len(created) == 5
    assert len(set(created)) == 5
    assert mgr.active_session_count() == 5


def test_session_creation_rate_limiting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify POST /api/v1/sessions enforces RATE_LIMIT_SESSION_CREATE_PER_MINUTE."""
    _enable_sessions(
        tmp_path,
        monkeypatch,
        RATE_LIMIT_ENABLED=True,
        RATE_LIMIT_SESSION_CREATE_PER_MINUTE=2,
        MAX_ACTIVE_SESSIONS=10,
    )
    client = TestClient(app)

    assert client.post("/api/v1/sessions").status_code == status.HTTP_201_CREATED
    assert client.post("/api/v1/sessions").status_code == status.HTTP_201_CREATED
    limited = client.post("/api/v1/sessions")
    assert limited.status_code == status.HTTP_429_TOO_MANY_REQUESTS
    assert int(limited.headers["Retry-After"]) >= 1
    assert limited.json()["error_code"] == "http_429"


def test_session_delete_and_cannot_be_reused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify DELETE invalidates session, removes dedicated dir, and blocks reuse."""
    storage_dir = _enable_sessions(tmp_path, monkeypatch)
    client = TestClient(app)

    created = client.post("/api/v1/sessions").json()
    headers = {
        "X-Session-ID": created["session_id"],
        "X-Session-Token": created["session_token"],
    }
    session_dir = storage_dir / created["session_id"]
    (session_dir / "temp.txt").write_text("user temp data", encoding="utf-8")

    deleted = client.delete("/api/v1/sessions/current", headers=headers)
    assert deleted.status_code == status.HTTP_200_OK
    assert deleted.json() == {"session_id": created["session_id"], "status": "deleted"}
    assert not session_dir.exists()

    # Cannot reuse or re-delete invalidated session
    assert client.get("/api/v1/sessions/current", headers=headers).status_code == 401
    assert client.delete("/api/v1/sessions/current", headers=headers).status_code == 401


def test_cleanup_safety_defers_deletion_during_active_operation_lease(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify active operation leases block both DELETE and purge_expired_sessions cleanup."""
    _enable_sessions(
        tmp_path,
        monkeypatch,
        SESSION_IDLE_TIMEOUT_SECONDS=60,
        SESSION_MAX_LIFETIME_SECONDS=120,
        MAX_CONCURRENT_OPS_PER_SESSION=1,
    )
    mono = [500.0]
    mgr = SessionManager(monotonic_clock=lambda: mono[0])
    s = mgr.create_session()
    s_dir = mgr.resolve_session_dir(s.session_id)
    marker = s_dir / "active.dat"
    marker.write_text("in-use", encoding="utf-8")

    with mgr.operation_lease(s.session_id, s.session_token):
        # Second concurrent lease in same session blocked (MAX_CONCURRENT_OPS_PER_SESSION=1)
        with pytest.raises(SessionBusyError):
            mgr.acquire_operation_lease(s.session_id, s.session_token)

        # Explicit delete refused while lease is held
        with pytest.raises(SessionBusyError):
            mgr.delete_session(s.session_id, s.session_token)
        assert marker.exists()

        # Even if expired mid-operation, purge defers cleanup while lease is active
        mono[0] += 200.0
        cleaned, deferred = mgr.purge_expired_sessions()
        assert cleaned == []
        assert deferred == 1
        assert marker.exists()

    # Once lease is released, purge cleans up the expired session safely
    cleaned_after, deferred_after = mgr.purge_expired_sessions()
    assert cleaned_after == [s.session_id]
    assert deferred_after == 0
    assert not s_dir.exists()


def test_path_traversal_and_vector_store_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify malformed IDs and overlapping VECTOR_STORE_DIR configs are rejected."""
    _enable_sessions(tmp_path, monkeypatch)
    mgr = SessionManager()

    for bad_id in ("../vector_store", "sess_../../etc", "sess_INVALID", "", "foo/bar"):
        with pytest.raises(SessionStorageError):
            mgr.resolve_session_dir(bad_id)

    # Refuse SESSION_STORAGE_DIR overlapping VECTOR_STORE_DIR
    monkeypatch.setattr(settings, "SESSION_STORAGE_DIR", settings.VECTOR_STORE_DIR)
    with pytest.raises(SessionStorageError, match="separate from VECTOR_STORE_DIR"):
        mgr.create_session()

    monkeypatch.setattr(
        settings,
        "SESSION_STORAGE_DIR",
        str(Path(settings.VECTOR_STORE_DIR) / "nested"),
    )
    with pytest.raises(SessionStorageError, match="separate from VECTOR_STORE_DIR"):
        mgr.create_session()
