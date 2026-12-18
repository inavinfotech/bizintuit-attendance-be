from types import SimpleNamespace
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from app.db.supabase_client import (
    KioskAuthContext,
    WorkspaceAuthContext,
    get_service_client,
    require_hr_staff,
    require_kiosk_auth,
    require_workspace_member,
)
from app.main import app
from app.services.face_engine import FaceExtractionResult, get_face_engine


def _fake_hr_ctx():
    return WorkspaceAuthContext(
        user_id="user-hr-1",
        email="hr@acme.com",
        workspace_id="ws-1",
        member_id="mem-hr-1",
        department="hr",
        role_level="department_head",
    )


def _fake_employee_ctx():
    return WorkspaceAuthContext(
        user_id="user-emp-1",
        email="emp@acme.com",
        workspace_id="ws-1",
        member_id="mem-emp-1",
        department="sales",
        role_level="employee",
    )


def _fake_kiosk_ctx():
    return KioskAuthContext(
        kiosk_id="kiosk-1",
        workspace_id="ws-1",
        name="Main Gate Tablet",
        location_label="Lobby",
    )


def _make_query_chain(data=None):
    chain = MagicMock()
    for method in (
        "select",
        "insert",
        "update",
        "upsert",
        "eq",
        "neq",
        "gte",
        "lte",
        "in_",
        "order",
        "limit",
        "maybe_single",
        "single",
    ):
        getattr(chain, method).return_value = chain
    chain.execute.return_value = SimpleNamespace(data=data)
    return chain


def test_health():
    client = TestClient(app)
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_employee_cannot_enroll_face_without_hr_role():
    app.dependency_overrides[require_workspace_member] = _fake_employee_ctx
    app.dependency_overrides[get_service_client] = lambda: MagicMock()
    try:
        client = TestClient(app)
        res = client.post(
            "/api/v1/face/enroll",
            data={"member_id": "mem-emp-1", "consent_accepted": "true"},
            files={"image": ("face.jpg", b"fake-bytes", "image/jpeg")},
        )
        assert res.status_code == 403
    finally:
        app.dependency_overrides.clear()


def test_hr_enroll_face_success():
    mock_db = MagicMock()

    def table_side_effect(name):
        if name == "workspace_members":
            return _make_query_chain(
                {"id": "mem-emp-1", "user_id": "user-emp-1", "is_active": True, "profiles": {"full_name": "Priya Nair"}}
            )
        if name == "employee_face_profiles":
            return _make_query_chain(
                [
                    {
                        "id": "fp-1",
                        "member_id": "mem-emp-1",
                        "user_id": "user-emp-1",
                        "status": "active",
                        "model_version": "insightface_buffalo_l",
                        "consent_given_at": "2026-12-16T12:00:00Z",
                    }
                ]
            )
        return _make_query_chain([])

    mock_db.table.side_effect = table_side_effect
    mock_db.storage.from_.return_value.upload.return_value = None

    mock_engine = MagicMock()
    mock_engine.extract_embedding.return_value = FaceExtractionResult(
        embedding=[0.01] * 512,
        liveness_score=0.88,
        sharpness=110.5,
        brightness=128.0,
        model_version="insightface_buffalo_l",
    )

    app.dependency_overrides[require_hr_staff] = _fake_hr_ctx
    app.dependency_overrides[get_service_client] = lambda: mock_db
    app.dependency_overrides[get_face_engine] = lambda: mock_engine
    try:
        client = TestClient(app)
        res = client.post(
            "/api/v1/face/enroll",
            data={"member_id": "mem-emp-1", "consent_accepted": "true", "consent_version": "v1"},
            files={"image": ("face.jpg", b"fake-jpeg", "image/jpeg")},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "active"
        assert body["employee_name"] == "Priya Nair"
    finally:
        app.dependency_overrides.clear()


def test_kiosk_punch_matches_and_logs_check_in():
    mock_db = MagicMock()

    def table_side_effect(name):
        if name == "attendance_settings":
            return _make_query_chain(
                {
                    "workspace_id": "ws-1",
                    "timezone": "Asia/Kolkata",
                    "allow_kiosk_punch": True,
                    "face_match_threshold": 0.5,
                    "review_band_delta": 0.06,
                    "min_liveness_score": 0.45,
                    "cooldown_seconds": 60,
                }
            )
        if name == "attendance_logs":
            return _make_query_chain([])
        return _make_query_chain([])

    def rpc_side_effect(fn_name, _params):
        chain = MagicMock()
        if fn_name == "match_workspace_face":
            chain.execute.return_value = SimpleNamespace(
                data=[
                    {
                        "member_id": "mem-emp-1",
                        "user_id": "user-emp-1",
                        "full_name": "Priya Nair",
                        "department": "sales",
                        "job_title": "Account Executive",
                        "similarity": 0.81,
                    }
                ]
            )
        elif fn_name == "recompute_daily_attendance":
            chain.execute.return_value = SimpleNamespace(data={"status": "present"})
        return chain

    mock_db.table.side_effect = table_side_effect
    mock_db.rpc.side_effect = rpc_side_effect
    mock_db.storage.from_.return_value.upload.return_value = None

    mock_engine = MagicMock()
    mock_engine.verify_burst_and_extract.return_value = FaceExtractionResult(
        embedding=[0.02] * 512,
        liveness_score=0.91,
        sharpness=130.0,
        brightness=125.0,
        model_version="insightface_buffalo_l",
        antispoof_score=0.94,
        blink_detected=True,
    )

    app.dependency_overrides[require_kiosk_auth] = _fake_kiosk_ctx
    app.dependency_overrides[get_service_client] = lambda: mock_db
    app.dependency_overrides[get_face_engine] = lambda: mock_engine
    try:
        client = TestClient(app)
        res = client.post(
            "/api/v1/face/kiosk-punch",
            files=[
                ("images", ("f1.jpg", b"fake-jpeg-1", "image/jpeg")),
                ("images", ("f2.jpg", b"fake-jpeg-2", "image/jpeg")),
                ("images", ("f3.jpg", b"fake-jpeg-3", "image/jpeg")),
            ],
        )
        assert res.status_code == 200
        body = res.json()
        assert body["matched"] is True
        assert body["employee_name"] == "Priya Nair"
        assert body["punch_type"] == "punch"
        assert body["is_first_punch"] is True
        assert body["review_status"] == "verified"
        assert body["blink_detected"] is True
        assert body["antispoof_score"] == 0.94
        assert mock_db.storage.from_.return_value.upload.call_count == 0
    finally:
        app.dependency_overrides.clear()


def test_kiosk_punch_uploads_snapshot_only_when_needs_review():
    mock_db = MagicMock()

    def table_side_effect(name):
        if name == "attendance_settings":
            return _make_query_chain(
                {
                    "workspace_id": "ws-1",
                    "timezone": "Asia/Kolkata",
                    "allow_kiosk_punch": True,
                    "face_match_threshold": 0.5,
                    "review_band_delta": 0.06,
                    "min_liveness_score": 0.45,
                    "cooldown_seconds": 60,
                }
            )
        if name == "attendance_logs":
            return _make_query_chain([])
        return _make_query_chain([])

    def rpc_side_effect(fn_name, _params):
        chain = MagicMock()
        if fn_name == "match_workspace_face":
            chain.execute.return_value = SimpleNamespace(
                data=[
                    {
                        "member_id": "mem-emp-1",
                        "user_id": "user-emp-1",
                        "full_name": "Priya Nair",
                        "department": "sales",
                        "job_title": "Account Executive",
                        "similarity": 0.46,
                    }
                ]
            )
        elif fn_name == "recompute_daily_attendance":
            chain.execute.return_value = SimpleNamespace(data={"status": "present"})
        return chain

    mock_db.table.side_effect = table_side_effect
    mock_db.rpc.side_effect = rpc_side_effect
    mock_db.storage.from_.return_value.upload.return_value = None

    mock_engine = MagicMock()
    mock_engine.verify_burst_and_extract.return_value = FaceExtractionResult(
        embedding=[0.02] * 512,
        liveness_score=0.91,
        sharpness=130.0,
        brightness=125.0,
        model_version="insightface_buffalo_l",
        antispoof_score=0.94,
        blink_detected=True,
    )

    app.dependency_overrides[require_kiosk_auth] = _fake_kiosk_ctx
    app.dependency_overrides[get_service_client] = lambda: mock_db
    app.dependency_overrides[get_face_engine] = lambda: mock_engine
    try:
        client = TestClient(app)
        res = client.post(
            "/api/v1/face/kiosk-punch",
            files=[("images", ("f1.jpg", b"fake-jpeg-1", "image/jpeg"))],
        )
        assert res.status_code == 200
        body = res.json()
        assert body["matched"] is True
        assert body["review_status"] == "needs_review"
        assert mock_db.storage.from_.return_value.upload.call_count == 1
    finally:
        app.dependency_overrides.clear()


def test_kiosk_punch_subsequent_scan_stays_unified_without_toggle():
    from datetime import datetime, timedelta, timezone

    mock_db = MagicMock()
    earlier = (datetime.now(timezone.utc) - timedelta(hours=8)).isoformat()

    def table_side_effect(name):
        if name == "attendance_settings":
            return _make_query_chain(
                {
                    "workspace_id": "ws-1",
                    "timezone": "Asia/Kolkata",
                    "allow_kiosk_punch": True,
                    "face_match_threshold": 0.5,
                    "review_band_delta": 0.06,
                    "min_liveness_score": 0.45,
                    "cooldown_seconds": 60,
                }
            )
        if name == "attendance_logs":
            return _make_query_chain(
                [{"id": "log-1", "punch_type": "punch", "punched_at": earlier}]
            )
        return _make_query_chain([])

    def rpc_side_effect(fn_name, _params):
        chain = MagicMock()
        if fn_name == "match_workspace_face":
            chain.execute.return_value = SimpleNamespace(
                data=[
                    {
                        "member_id": "mem-emp-1",
                        "user_id": "user-emp-1",
                        "full_name": "Priya Nair",
                        "department": "sales",
                        "job_title": "Account Executive",
                        "similarity": 0.85,
                    }
                ]
            )
        elif fn_name == "recompute_daily_attendance":
            chain.execute.return_value = SimpleNamespace(data={"status": "present"})
        return chain

    mock_db.table.side_effect = table_side_effect
    mock_db.rpc.side_effect = rpc_side_effect
    mock_db.storage.from_.return_value.upload.return_value = None

    mock_engine = MagicMock()
    mock_engine.verify_burst_and_extract.return_value = FaceExtractionResult(
        embedding=[0.02] * 512,
        liveness_score=0.91,
        sharpness=130.0,
        brightness=125.0,
        model_version="insightface_buffalo_l",
        antispoof_score=0.94,
        blink_detected=True,
    )

    app.dependency_overrides[require_kiosk_auth] = _fake_kiosk_ctx
    app.dependency_overrides[get_service_client] = lambda: mock_db
    app.dependency_overrides[get_face_engine] = lambda: mock_engine
    try:
        client = TestClient(app)
        res = client.post(
            "/api/v1/face/kiosk-punch",
            files=[("images", ("f1.jpg", b"fake-jpeg-1", "image/jpeg"))],
        )
        assert res.status_code == 200
        body = res.json()
        assert body["matched"] is True
        assert body["punch_type"] == "punch"
        assert body["is_first_punch"] is False
        assert "Punch recorded" in body["message"]
    finally:
        app.dependency_overrides.clear()


def test_kiosk_punch_rejects_spoof_attempt():
    from app.services.face_engine import FaceEngineError

    mock_db = MagicMock()
    mock_db.table.return_value = _make_query_chain({"allow_kiosk_punch": True})

    mock_engine = MagicMock()
    mock_engine.verify_burst_and_extract.side_effect = FaceEngineError(
        "Spoof attempt detected (printed photo or phone screen)."
    )

    app.dependency_overrides[require_kiosk_auth] = _fake_kiosk_ctx
    app.dependency_overrides[get_service_client] = lambda: mock_db
    app.dependency_overrides[get_face_engine] = lambda: mock_engine
    try:
        client = TestClient(app)
        res = client.post(
            "/api/v1/face/kiosk-punch",
            files=[("images", ("f1.jpg", b"fake-jpeg", "image/jpeg"))],
        )
        assert res.status_code == 422
        assert "Spoof attempt" in res.json()["detail"]
    finally:
        app.dependency_overrides.clear()


def test_sqlite_timing_logs_recorded_for_kiosk_punch_and_process(tmp_path, monkeypatch):
    from app.config import get_settings
    from app.db.timing_log_db import get_timing_log_db, reset_timing_log_db

    db_file = tmp_path / "db" / "test_face_timings.sqlite3"
    monkeypatch.setenv("TIMING_DB_PATH", str(db_file))
    get_settings.cache_clear()
    reset_timing_log_db()

    mock_db = MagicMock()

    def table_side_effect(name):
        if name == "attendance_settings":
            return _make_query_chain(
                {
                    "workspace_id": "ws-1",
                    "timezone": "Asia/Kolkata",
                    "allow_kiosk_punch": True,
                    "face_match_threshold": 0.5,
                    "review_band_delta": 0.06,
                    "min_liveness_score": 0.45,
                    "cooldown_seconds": 60,
                }
            )
        return _make_query_chain([])

    def rpc_side_effect(fn_name, _params):
        chain = MagicMock()
        if fn_name == "match_workspace_face":
            chain.execute.return_value = SimpleNamespace(
                data=[
                    {
                        "member_id": "mem-emp-1",
                        "user_id": "user-emp-1",
                        "full_name": "Priya Nair",
                        "department": "sales",
                        "job_title": "Account Executive",
                        "similarity": 0.85,
                    }
                ]
            )
        elif fn_name == "recompute_daily_attendance":
            chain.execute.return_value = SimpleNamespace(data={"status": "present"})
        return chain

    mock_db.table.side_effect = table_side_effect
    mock_db.rpc.side_effect = rpc_side_effect
    mock_db.storage.from_.return_value.upload.return_value = None

    mock_engine = MagicMock()
    mock_engine.verify_burst_and_extract.return_value = FaceExtractionResult(
        embedding=[0.02] * 512,
        liveness_score=0.92,
        sharpness=130.0,
        brightness=125.0,
        model_version="insightface_buffalo_l",
        antispoof_score=0.95,
        blink_detected=True,
        timings_ms={
            "decode_ms": 12.4,
            "detection_embedding_ms": 84.1,
            "quality_ms": 3.2,
            "antispoof_ms": 21.5,
            "liveness_ms": 4.0,
            "total_engine_ms": 125.2,
        },
    )

    app.dependency_overrides[require_kiosk_auth] = _fake_kiosk_ctx
    app.dependency_overrides[get_service_client] = lambda: mock_db
    app.dependency_overrides[get_face_engine] = lambda: mock_engine
    try:
        client = TestClient(app)
        res = client.post(
            "/api/v1/face/kiosk-punch",
            files=[
                ("images", ("f1.jpg", b"fake-jpeg-1", "image/jpeg")),
                ("images", ("f2.jpg", b"fake-jpeg-2", "image/jpeg")),
            ],
        )
        assert res.status_code == 200
        assert db_file.is_file()

        timing_db = get_timing_log_db()
        face_logs = timing_db.fetch_recent_face_logs(limit=10)
        assert len(face_logs) == 1
        row = face_logs[0]
        assert row["operation"] == "kiosk_punch"
        assert row["outcome"] == "matched"
        assert row["decode_ms"] == 12.4
        assert row["detection_embedding_ms"] == 84.1
        assert row["antispoof_ms"] == 21.5
        assert row["face_search_ms"] is not None
        assert row["total_ms"] >= 0

        proc_logs = timing_db.fetch_recent_process_logs(limit=10)
        assert len(proc_logs) == 1
        assert proc_logs[0]["path"] == "/api/v1/face/kiosk-punch"
        assert proc_logs[0]["status_code"] == 200
    finally:
        app.dependency_overrides.clear()
        reset_timing_log_db()
        monkeypatch.delenv("TIMING_DB_PATH", raising=False)
        get_settings.cache_clear()


def test_face_engine_uses_lean_allowed_modules_and_det_size(monkeypatch):
    import sys
    from app.config import get_settings
    from app.services.face_engine import FaceEngine

    captured = {}

    class FakeFaceAnalysis:
        def __init__(self, **kwargs):
            captured["init"] = kwargs

        def prepare(self, **kwargs):
            captured["prepare"] = kwargs

    fake_insightface_app = SimpleNamespace(FaceAnalysis=FakeFaceAnalysis)
    fake_insightface = SimpleNamespace(app=fake_insightface_app)
    monkeypatch.setitem(sys.modules, "insightface", fake_insightface)
    monkeypatch.setitem(sys.modules, "insightface.app", fake_insightface_app)
    get_settings.cache_clear()

    engine = FaceEngine(model_name="buffalo_l")
    engine.warm_up()

    assert captured["init"]["name"] == "buffalo_l"
    assert captured["init"]["allowed_modules"] == ["detection", "recognition", "landmark_2d_106"]
    assert captured["init"]["providers"] == ["CPUExecutionProvider"]
    assert captured["prepare"] == {"ctx_id": -1, "det_size": (480, 480)}


def _fake_geofenced_kiosk_ctx():
    return KioskAuthContext(
        kiosk_id="kiosk-geo-1",
        workspace_id="ws-1",
        name="Delhi Gate Tablet",
        location_label="Main Gate",
        latitude=28.613939,
        longitude=77.209021,
        geofence_radius_meters=100,
        geofence_enabled=True,
    )


def test_geofenced_kiosk_blocks_missing_location_and_out_of_range():
    mock_db = MagicMock()
    mock_db.table.return_value = _make_query_chain({"allow_kiosk_punch": True})
    mock_engine = MagicMock()

    app.dependency_overrides[require_kiosk_auth] = _fake_geofenced_kiosk_ctx
    app.dependency_overrides[get_service_client] = lambda: mock_db
    app.dependency_overrides[get_face_engine] = lambda: mock_engine
    try:
        client = TestClient(app)
        res_missing = client.post(
            "/api/v1/face/kiosk-punch",
            files=[("images", ("f1.jpg", b"fake-jpeg", "image/jpeg"))],
        )
        assert res_missing.status_code == 422
        assert "Location access is required" in res_missing.json()["detail"]
        assert mock_engine.verify_burst_and_extract.call_count == 0

        # ~1.1 km away from (28.613939, 77.209021)
        res_far = client.post(
            "/api/v1/face/kiosk-punch",
            data={"latitude": "28.623939", "longitude": "77.209021"},
            files=[("images", ("f1.jpg", b"fake-jpeg", "image/jpeg"))],
        )
        assert res_far.status_code == 422
        assert "Outside allowed kiosk zone" in res_far.json()["detail"]
        assert mock_engine.verify_burst_and_extract.call_count == 0
    finally:
        app.dependency_overrides.clear()


def test_geofenced_kiosk_allows_punch_inside_radius():
    mock_db = MagicMock()

    def table_side_effect(name):
        if name == "attendance_settings":
            return _make_query_chain(
                {
                    "workspace_id": "ws-1",
                    "timezone": "Asia/Kolkata",
                    "allow_kiosk_punch": True,
                    "face_match_threshold": 0.5,
                    "review_band_delta": 0.06,
                    "min_liveness_score": 0.45,
                    "cooldown_seconds": 60,
                }
            )
        return _make_query_chain([])

    def rpc_side_effect(fn_name, _params):
        chain = MagicMock()
        if fn_name == "match_workspace_face":
            chain.execute.return_value = SimpleNamespace(
                data=[
                    {
                        "member_id": "mem-emp-1",
                        "user_id": "user-emp-1",
                        "full_name": "Priya Nair",
                        "department": "sales",
                        "job_title": "Account Executive",
                        "similarity": 0.84,
                    }
                ]
            )
        elif fn_name == "recompute_daily_attendance":
            chain.execute.return_value = SimpleNamespace(data={"status": "present"})
        return chain

    mock_db.table.side_effect = table_side_effect
    mock_db.rpc.side_effect = rpc_side_effect

    mock_engine = MagicMock()
    mock_engine.verify_burst_and_extract.return_value = FaceExtractionResult(
        embedding=[0.02] * 512,
        liveness_score=0.92,
        sharpness=130.0,
        brightness=125.0,
        model_version="insightface_buffalo_l",
        antispoof_score=0.94,
        blink_detected=True,
    )

    app.dependency_overrides[require_kiosk_auth] = _fake_geofenced_kiosk_ctx
    app.dependency_overrides[get_service_client] = lambda: mock_db
    app.dependency_overrides[get_face_engine] = lambda: mock_engine
    try:
        client = TestClient(app)
        # ~22 meters away from (28.613939, 77.209021)
        res = client.post(
            "/api/v1/face/kiosk-punch",
            data={"latitude": "28.614139", "longitude": "77.209021"},
            files=[("images", ("f1.jpg", b"fake-jpeg", "image/jpeg"))],
        )
        assert res.status_code == 200
        body = res.json()
        assert body["matched"] is True
        assert body["distance_meters"] is not None
        assert body["distance_meters"] < 100
    finally:
        app.dependency_overrides.clear()
