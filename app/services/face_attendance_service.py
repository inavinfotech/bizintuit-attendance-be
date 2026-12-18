import logging
import math
import time
from datetime import datetime, timezone
from typing import Literal, Optional
from zoneinfo import ZoneInfo

logger = logging.getLogger(__name__)

from fastapi import HTTPException, status
from supabase import Client

from app.config import Settings
from app.db.supabase_client import (
    KioskAuthContext,
    WorkspaceAuthContext,
    create_signed_photo_url,
    generate_kiosk_token,
    hash_kiosk_token,
    upload_attendance_photo,
)
from app.db.timing_log_db import get_timing_log_db
from app.schemas.face import FaceReviewDecision, KioskCreateRequest, KioskPunchResponse
from app.services.attendance_service import get_workspace_settings
from app.services.face_engine import FaceEngine, FaceEngineError


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _ms(start_ts: float) -> float:
    return round((time.perf_counter() - start_ts) * 1000.0, 2)


def _vector_literal(vec: list[float]) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in vec) + "]"


def hr_login_for_kiosk(
    anon: Client, db: Client, email: str, password: str
) -> dict:
    """Authenticate an HR/Admin user with their BizIntuit email/password for tablet setup/enrollment."""
    try:
        auth_res = anon.auth.sign_in_with_password({"email": email.strip(), "password": password})
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid BizIntuit email or password.",
        ) from exc

    session = getattr(auth_res, "session", None)
    user = getattr(auth_res, "user", None)
    if not session or not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Could not establish a session.",
        )

    memberships_res = (
        db.table("workspace_members")
        .select("id, workspace_id, department, role_level, is_active, workspaces(id, name, slug, logo_url)")
        .eq("user_id", str(user.id))
        .execute()
    )
    hr_workspaces = []
    for m in memberships_res.data or []:
        if m.get("is_active") is False:
            continue
        dept = str(m.get("department", "")).lower()
        role = str(m.get("role_level", "")).lower()
        is_hr = (
            role == "owner"
            or (dept == "admin" and role == "department_head")
            or (dept == "hr" and role != "intern")
        )
        if is_hr and m.get("workspaces"):
            ws = m["workspaces"]
            hr_workspaces.append(
                {
                    "workspace_id": ws["id"],
                    "workspace_name": ws["name"],
                    "slug": ws.get("slug"),
                    "logo_url": ws.get("logo_url"),
                    "role_level": role,
                    "department": dept,
                }
            )

    if not hr_workspaces:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only HR staff, Admin department heads, or workspace owners can unlock the kiosk.",
        )

    return {
        "access_token": session.access_token,
        "user": {"id": str(user.id), "email": getattr(user, "email", email)},
        "workspaces": hr_workspaces,
    }


def list_members_with_face_status(db: Client, workspace_id: str) -> list[dict]:
    members_res = (
        db.table("workspace_members")
        .select("id, user_id, department, role_level, job_title, is_active, profiles!user_id(full_name, email, avatar_url)")
        .eq("workspace_id", workspace_id)
        .execute()
    )
    faces_res = (
        db.table("employee_face_profiles")
        .select("member_id, status, model_version, consent_given_at, consent_version, updated_at")
        .eq("workspace_id", workspace_id)
        .execute()
    )
    face_by_member = {str(f["member_id"]): f for f in (faces_res.data or [])}

    result = []
    for m in members_res.data or []:
        if m.get("is_active") is False:
            continue
        prof = m.get("profiles") or {}
        face = face_by_member.get(str(m["id"]))
        result.append(
            {
                "member_id": str(m["id"]),
                "user_id": str(m["user_id"]),
                "full_name": prof.get("full_name") or "Staff Member",
                "email": prof.get("email"),
                "avatar_url": prof.get("avatar_url"),
                "department": m.get("department"),
                "role_level": m.get("role_level"),
                "job_title": m.get("job_title"),
                "face_status": face["status"] if face else "not_enrolled",
                "model_version": face.get("model_version") if face else None,
                "consent_given_at": face.get("consent_given_at") if face else None,
                "face_updated_at": face.get("updated_at") if face else None,
            }
        )
    result.sort(key=lambda x: (x["full_name"] or "").lower())
    return result


def enroll_member_face(
    db: Client,
    ctx: WorkspaceAuthContext,
    face_engine: FaceEngine,
    settings: Settings,
    member_id: str,
    consent_accepted: bool,
    consent_version: str,
    image_bytes: bytes,
) -> dict:
    if not consent_accepted:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Employee biometric consent is required before registering a face.",
        )

    t_total = time.perf_counter()
    timings: dict[str, float] = {}
    outcome = "error"
    error_message: Optional[str] = None
    extracted = None

    try:
        t0 = time.perf_counter()
        member_res = (
            db.table("workspace_members")
            .select("id, user_id, is_active, profiles!user_id(full_name)")
            .eq("id", member_id)
            .eq("workspace_id", ctx.workspace_id)
            .maybe_single()
            .execute()
        )
        timings["member_lookup_ms"] = _ms(t0)
        member = member_res.data
        if not member or member.get("is_active") is False:
            error_message = "Active workspace member not found."
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=error_message,
            )

        t0 = time.perf_counter()
        try:
            extracted = face_engine.extract_embedding(image_bytes, for_enrollment=True)
        except FaceEngineError as exc:
            timings["face_engine_ms"] = _ms(t0)
            for k, v in (getattr(exc, "timings_ms", None) or {}).items():
                timings[k] = v
            error_message = str(exc)
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=error_message) from exc
        timings["face_engine_ms"] = _ms(t0)
        for k, v in (getattr(extracted, "timings_ms", None) or {}).items():
            timings[k] = v

        user_id = str(member["user_id"])
        t0 = time.perf_counter()
        photo_ref = upload_attendance_photo(
            db=db,
            bucket=settings.private_bucket,
            workspace_id=ctx.workspace_id,
            user_id=user_id,
            kind="enroll",
            image_bytes=image_bytes,
        )
        timings["photo_upload_ms"] = _ms(t0)

        now_iso = _now_utc().isoformat()
        payload = {
            "workspace_id": ctx.workspace_id,
            "member_id": member_id,
            "user_id": user_id,
            "embedding": _vector_literal(extracted.embedding),
            "model_version": extracted.model_version,
            "consent_given_at": now_iso,
            "consent_version": consent_version or "v1",
            "enrollment_photo_ref": photo_ref,
            "status": "active",
            "enrolled_by": ctx.user_id,
            "revoked_by": None,
            "revoked_at": None,
            "updated_at": now_iso,
        }
        t0 = time.perf_counter()
        res = (
            db.table("employee_face_profiles")
            .upsert(payload, on_conflict="workspace_id,member_id")
            .execute()
        )
        timings["db_write_ms"] = _ms(t0)
        row = res.data[0]
        prof = member.get("profiles") or {}
        outcome = "enrolled"
        return {
            "id": row["id"],
            "member_id": member_id,
            "user_id": user_id,
            "employee_name": prof.get("full_name"),
            "status": row["status"],
            "model_version": row["model_version"],
            "consent_given_at": row["consent_given_at"],
            "liveness_score": extracted.liveness_score,
            "sharpness": extracted.sharpness,
        }
    except HTTPException as exc:
        if not error_message:
            error_message = str(exc.detail)
        raise
    except Exception as exc:
        error_message = str(exc)
        raise
    finally:
        get_timing_log_db().log_face_analysis(
            operation="enroll",
            outcome=outcome,
            total_ms=_ms(t_total),
            workspace_id=ctx.workspace_id,
            member_id=member_id,
            frame_count=1 if image_bytes else 0,
            liveness_score=extracted.liveness_score if extracted else None,
            antispoof_score=extracted.antispoof_score if extracted else None,
            timings_ms=timings,
            error_message=error_message,
        )


def revoke_member_face(
    db: Client, ctx: WorkspaceAuthContext, member_id: str
) -> dict:
    existing = (
        db.table("employee_face_profiles")
        .select("id")
        .eq("workspace_id", ctx.workspace_id)
        .eq("member_id", member_id)
        .maybe_single()
        .execute()
    )
    if not existing.data:
        raise HTTPException(status_code=404, detail="No face profile registered for this member.")

    now_iso = _now_utc().isoformat()
    res = (
        db.table("employee_face_profiles")
        .update(
            {
                "status": "revoked",
                "revoked_by": ctx.user_id,
                "revoked_at": now_iso,
                "updated_at": now_iso,
            }
        )
        .eq("workspace_id", ctx.workspace_id)
        .eq("member_id", member_id)
        .execute()
    )
    row = res.data[0]
    return {"member_id": member_id, "status": row["status"], "revoked_at": row["revoked_at"]}


def _haversine_distance_meters(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    earth_radius_m = 6371000.0
    d_lat = math.radians(lat2 - lat1)
    d_lon = math.radians(lon2 - lon1)
    a = (
        math.sin(d_lat / 2.0) ** 2
        + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(d_lon / 2.0) ** 2
    )
    return 2.0 * earth_radius_m * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def create_kiosk(
    db: Client, ctx: WorkspaceAuthContext, payload: KioskCreateRequest
) -> dict:
    if payload.geofence_enabled and (payload.latitude is None or payload.longitude is None):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Latitude and longitude are required when geofencing is enabled.",
        )

    raw_token = generate_kiosk_token()
    token_hash = hash_kiosk_token(raw_token)
    res = (
        db.table("attendance_kiosks")
        .insert(
            {
                "workspace_id": ctx.workspace_id,
                "name": payload.name.strip(),
                "location_label": payload.location_label.strip() if payload.location_label else None,
                "latitude": payload.latitude,
                "longitude": payload.longitude,
                "geofence_radius_meters": payload.geofence_radius_meters,
                "geofence_enabled": payload.geofence_enabled,
                "device_token_hash": token_hash,
                "is_active": True,
                "created_by": ctx.user_id,
            }
        )
        .execute()
    )
    kiosk = res.data[0]
    return {
        "id": kiosk["id"],
        "workspace_id": kiosk["workspace_id"],
        "name": kiosk["name"],
        "location_label": kiosk.get("location_label"),
        "latitude": kiosk.get("latitude"),
        "longitude": kiosk.get("longitude"),
        "geofence_radius_meters": kiosk.get("geofence_radius_meters", 100),
        "geofence_enabled": bool(kiosk.get("geofence_enabled", False)),
        "is_active": kiosk["is_active"],
        "created_at": kiosk["created_at"],
        "device_token": raw_token,  # Shown once upon pairing
    }


def list_kiosks(db: Client, workspace_id: str) -> list[dict]:
    res = (
        db.table("attendance_kiosks")
        .select(
            "id, workspace_id, name, location_label, latitude, longitude, "
            "geofence_radius_meters, geofence_enabled, is_active, last_seen_at, created_at, revoked_at"
        )
        .eq("workspace_id", workspace_id)
        .order("created_at", desc=True)
        .execute()
    )
    return res.data or []


def revoke_kiosk(db: Client, ctx: WorkspaceAuthContext, kiosk_id: str) -> dict:
    existing = (
        db.table("attendance_kiosks")
        .select("id")
        .eq("id", kiosk_id)
        .eq("workspace_id", ctx.workspace_id)
        .maybe_single()
        .execute()
    )
    if not existing.data:
        raise HTTPException(status_code=404, detail="Kiosk device not found.")
    now_iso = _now_utc().isoformat()
    res = (
        db.table("attendance_kiosks")
        .update(
            {
                "is_active": False,
                "revoked_by": ctx.user_id,
                "revoked_at": now_iso,
                "updated_at": now_iso,
            }
        )
        .eq("id", kiosk_id)
        .eq("workspace_id", ctx.workspace_id)
        .execute()
    )
    return res.data[0]


def get_kiosk_info(db: Client, kiosk: KioskAuthContext) -> dict:
    ws = (
        db.table("workspaces")
        .select("id, name, logo_url")
        .eq("id", kiosk.workspace_id)
        .single()
        .execute()
    ).data
    ws_settings = get_workspace_settings(db, kiosk.workspace_id)
    return {
        "kiosk_id": kiosk.kiosk_id,
        "kiosk_name": kiosk.name,
        "location_label": kiosk.location_label,
        "latitude": kiosk.latitude,
        "longitude": kiosk.longitude,
        "geofence_radius_meters": kiosk.geofence_radius_meters,
        "geofence_enabled": kiosk.geofence_enabled,
        "workspace_id": kiosk.workspace_id,
        "workspace_name": ws.get("name") if ws else "BizIntuit Workspace",
        "logo_url": ws.get("logo_url") if ws else None,
        "timezone": ws_settings.get("timezone", "Asia/Kolkata"),
        "allow_kiosk_punch": ws_settings.get("allow_kiosk_punch", True),
        "cooldown_seconds": ws_settings.get("cooldown_seconds", 60),
    }


def process_kiosk_punch(
    db: Client,
    kiosk: KioskAuthContext,
    face_engine: FaceEngine,
    app_settings: Settings,
    image_frames: list[bytes],
    punch_type: Literal["auto", "punch", "check_in", "check_out"] = "punch",
    punch_latitude: Optional[float] = None,
    punch_longitude: Optional[float] = None,
) -> KioskPunchResponse:
    t_total = time.perf_counter()
    timings: dict[str, float] = {}
    outcome = "error"
    error_message: Optional[str] = None
    matched_member_id: Optional[str] = None
    similarity: Optional[float] = None
    extracted = None

    try:
        t0 = time.perf_counter()
        ws_settings = get_workspace_settings(db, kiosk.workspace_id)
        timings["settings_fetch_ms"] = _ms(t0)

        if not ws_settings.get("allow_kiosk_punch", True):
            error_message = "Kiosk punches are currently disabled by HR/Admin."
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=error_message,
            )

        # Validate coordinates and enforce kiosk geofence before running heavy face inference
        if (punch_latitude is None) != (punch_longitude is None):
            error_message = "Both latitude and longitude must be provided together."
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=error_message)
        if punch_latitude is not None and not (-90.0 <= punch_latitude <= 90.0):
            error_message = "Invalid latitude coordinate."
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=error_message)
        if punch_longitude is not None and not (-180.0 <= punch_longitude <= 180.0):
            error_message = "Invalid longitude coordinate."
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=error_message)

        distance_meters: Optional[float] = None
        if (
            kiosk.latitude is not None
            and kiosk.longitude is not None
            and punch_latitude is not None
            and punch_longitude is not None
        ):
            distance_meters = round(
                _haversine_distance_meters(
                    kiosk.latitude,
                    kiosk.longitude,
                    punch_latitude,
                    punch_longitude,
                ),
                2,
            )

        if kiosk.geofence_enabled and kiosk.latitude is not None and kiosk.longitude is not None:
            if punch_latitude is None or punch_longitude is None:
                outcome = "geofence_location_missing"
                error_message = "Location access is required to punch at this geofenced kiosk. Please enable GPS/Location permission."
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=error_message,
                )
            max_radius = int(kiosk.geofence_radius_meters or 100)
            if distance_meters is not None and distance_meters > max_radius:
                outcome = "geofence_blocked"
                error_message = (
                    f"Outside allowed kiosk zone ({round(distance_meters)}m away; "
                    f"maximum {max_radius}m allowed)."
                )
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=error_message,
                )

        t0 = time.perf_counter()
        try:
            extracted = face_engine.verify_burst_and_extract(image_frames)
        except FaceEngineError as exc:
            timings["face_engine_ms"] = _ms(t0)
            for k, v in (getattr(exc, "timings_ms", None) or {}).items():
                timings[k] = v
            error_message = str(exc)
            logger.warning("[kiosk-punch 422] %s", exc)
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=error_message) from exc
        timings["face_engine_ms"] = _ms(t0)
        for k, v in (getattr(extracted, "timings_ms", None) or {}).items():
            timings[k] = v

        image_bytes = image_frames[0]

        min_liveness = float(ws_settings.get("min_liveness_score", app_settings.min_liveness_score))
        if extracted.liveness_score < min_liveness:
            outcome = "liveness_failed"
            error_message = (
                f"liveness_score {extracted.liveness_score:.4f} < min_liveness {min_liveness:.4f}"
            )
            logger.warning(
                "[kiosk-punch 422] liveness_score %.4f < min_liveness %.4f (antispoof=%s, blink=%s)",
                extracted.liveness_score,
                min_liveness,
                extracted.antispoof_score,
                extracted.blink_detected,
            )
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Liveness check failed. Please look directly at the camera in clear light (no printed photos or screens).",
            )

        t0 = time.perf_counter()
        matches = (
            db.rpc(
                "match_workspace_face",
                {
                    "p_workspace_id": kiosk.workspace_id,
                    "p_embedding": _vector_literal(extracted.embedding),
                    "p_limit": 3,
                },
            )
            .execute()
            .data
            or []
        )
        timings["face_search_ms"] = _ms(t0)

        threshold = float(ws_settings.get("face_match_threshold", app_settings.default_face_threshold))
        review_delta = float(ws_settings.get("review_band_delta", 0.06))
        min_review_threshold = max(0.30, threshold - review_delta)

        if not matches or float(matches[0]["similarity"]) < min_review_threshold:
            best_score = round(float(matches[0]["similarity"]), 4) if matches else 0.0
            similarity = best_score
            outcome = "not_recognized"
            return KioskPunchResponse(
                matched=False,
                match_score=best_score,
                liveness_score=extracted.liveness_score,
                antispoof_score=extracted.antispoof_score,
                blink_detected=extracted.blink_detected,
                message="Face not recognized. Please try again or ask HR to register your face.",
            )

        best = matches[0]
        similarity = round(float(best["similarity"]), 4)
        member_id = str(best["member_id"])
        matched_member_id = member_id
        user_id = str(best["user_id"])
        review_status = "verified" if similarity >= threshold else "needs_review"

        tz_name = ws_settings.get("timezone", "Asia/Kolkata")
        now_utc = _now_utc()
        local_dt = now_utc.astimezone(ZoneInfo(tz_name))
        work_date_str = local_dt.date().isoformat()

        # Check cooldown & whether this is the member's first punch today
        cooldown_sec = int(ws_settings.get("cooldown_seconds", 60))
        t0 = time.perf_counter()
        today_logs = (
            db.table("attendance_logs")
            .select("id, punch_type, punched_at")
            .eq("workspace_id", kiosk.workspace_id)
            .eq("member_id", member_id)
            .eq("work_date", work_date_str)
            .neq("review_status", "rejected")
            .order("punched_at", desc=True)
            .limit(5)
            .execute()
            .data
            or []
        )
        timings["cooldown_check_ms"] = _ms(t0)

        if today_logs:
            last_log = today_logs[0]
            last_ts = datetime.fromisoformat(str(last_log["punched_at"]).replace("Z", "+00:00"))
            elapsed = (now_utc - last_ts).total_seconds()
            if elapsed < cooldown_sec:
                outcome = "cooldown_skipped"
                return KioskPunchResponse(
                    matched=True,
                    member_id=member_id,
                    user_id=user_id,
                    employee_name=best["full_name"],
                    department=best.get("department"),
                    job_title=best.get("job_title"),
                    punch_type=last_log["punch_type"],
                    is_first_punch=False,
                    punched_at=last_log["punched_at"],
                    work_date=work_date_str,
                    match_score=similarity,
                    liveness_score=extracted.liveness_score,
                    antispoof_score=extracted.antispoof_score,
                    blink_detected=extracted.blink_detected,
                    review_status=review_status,
                    distance_meters=distance_meters,
                    cooldown_skipped=True,
                    message=f"Already punched recently, {best['full_name']}.",
                )

        # Unified punch type: no Check In / Check Out split; DB treats earliest punch as First In and latest as Last Out
        is_first_punch = len(today_logs) == 0
        resolved_type: Literal["punch"] = "punch"

        # Save kiosk photo only for borderline matches (`needs_review`) to avoid unwanted storage & upload latency
        snapshot_ref: Optional[str] = None
        if review_status == "needs_review":
            t0 = time.perf_counter()
            snapshot_ref = upload_attendance_photo(
                db=db,
                bucket=app_settings.private_bucket,
                workspace_id=kiosk.workspace_id,
                user_id=user_id,
                kind=f"kiosk_{resolved_type}",
                image_bytes=image_bytes,
            )
            timings["photo_upload_ms"] = _ms(t0)
        else:
            timings["photo_upload_ms"] = 0.0

        t0 = time.perf_counter()
        db.table("attendance_logs").insert(
            {
                "workspace_id": kiosk.workspace_id,
                "member_id": member_id,
                "user_id": user_id,
                "work_date": work_date_str,
                "punch_type": resolved_type,
                "punched_at": now_utc.isoformat(),
                "source": "face_kiosk",
                "kiosk_id": kiosk.kiosk_id,
                "match_score": similarity,
                "liveness_score": extracted.liveness_score,
                "liveness_passed": True,
                "punch_latitude": punch_latitude,
                "punch_longitude": punch_longitude,
                "distance_meters": distance_meters,
                "snapshot_ref": snapshot_ref,
                "review_status": review_status,
            }
        ).execute()

        daily = (
            db.rpc(
                "recompute_daily_attendance",
                {
                    "p_workspace_id": kiosk.workspace_id,
                    "p_member_id": member_id,
                    "p_work_date": work_date_str,
                },
            )
            .execute()
            .data
        )
        timings["db_write_ms"] = _ms(t0)

        outcome = "needs_review" if review_status == "needs_review" else "matched"

        time_label = local_dt.strftime("%I:%M %p").lstrip("0")
        msg = (
            f"Punch at {time_label} (flagged for HR visual check)"
            if review_status == "needs_review"
            else f"Welcome, {best['full_name']}! First punch (In) at {time_label}"
            if is_first_punch
            else f"Punch recorded for {best['full_name']} at {time_label}"
        )

        return KioskPunchResponse(
            matched=True,
            member_id=member_id,
            user_id=user_id,
            employee_name=best["full_name"],
            department=best.get("department"),
            job_title=best.get("job_title"),
            punch_type=resolved_type,
            is_first_punch=is_first_punch,
            punched_at=now_utc.isoformat(),
            work_date=work_date_str,
            daily_status=daily.get("status") if isinstance(daily, dict) else None,
            match_score=similarity,
            liveness_score=extracted.liveness_score,
            antispoof_score=extracted.antispoof_score,
            blink_detected=extracted.blink_detected,
            review_status=review_status,
            distance_meters=distance_meters,
            cooldown_skipped=False,
            message=msg,
        )
    except HTTPException as exc:
        if not error_message:
            error_message = str(exc.detail)
        raise
    except Exception as exc:
        error_message = str(exc)
        raise
    finally:
        get_timing_log_db().log_face_analysis(
            operation="kiosk_punch",
            outcome=outcome,
            total_ms=_ms(t_total),
            workspace_id=kiosk.workspace_id,
            kiosk_id=kiosk.kiosk_id,
            member_id=matched_member_id,
            frame_count=len([b for b in (image_frames or []) if b]),
            match_score=similarity,
            liveness_score=extracted.liveness_score if extracted else None,
            antispoof_score=extracted.antispoof_score if extracted else None,
            blink_detected=extracted.blink_detected if extracted else None,
            timings_ms=timings,
            error_message=error_message,
        )


def list_face_review_queue(db: Client, workspace_id: str) -> list[dict]:
    logs = (
        db.table("attendance_logs")
        .select("*")
        .eq("workspace_id", workspace_id)
        .eq("review_status", "needs_review")
        .order("punched_at", desc=True)
        .limit(100)
        .execute()
        .data
        or []
    )
    if not logs:
        return []
    members = (
        db.table("workspace_members")
        .select("id, department, profiles!user_id(full_name, avatar_url)")
        .eq("workspace_id", workspace_id)
        .execute()
        .data
        or []
    )
    by_member = {str(m["id"]): m for m in members}
    for row in logs:
        m = by_member.get(str(row["member_id"])) or {}
        prof = m.get("profiles") or {}
        row["employee_name"] = prof.get("full_name")
        row["department"] = m.get("department")
        row["snapshot_url"] = create_signed_photo_url(db, row.get("snapshot_ref"))
    return logs


def resolve_face_review(
    db: Client,
    ctx: WorkspaceAuthContext,
    log_id: str,
    payload: FaceReviewDecision,
) -> dict:
    existing = (
        db.table("attendance_logs")
        .select("*")
        .eq("id", log_id)
        .eq("workspace_id", ctx.workspace_id)
        .maybe_single()
        .execute()
    )
    log = existing.data
    if not log:
        raise HTTPException(status_code=404, detail="Attendance log not found.")

    now_iso = _now_utc().isoformat()
    upd = (
        db.table("attendance_logs")
        .update(
            {
                "review_status": payload.decision,
                "reviewed_by": ctx.user_id,
                "reviewed_at": now_iso,
                "notes": payload.notes.strip() if payload.notes else log.get("notes"),
            }
        )
        .eq("id", log_id)
        .eq("workspace_id", ctx.workspace_id)
        .execute()
    )
    db.rpc(
        "recompute_daily_attendance",
        {
            "p_workspace_id": ctx.workspace_id,
            "p_member_id": log["member_id"],
            "p_work_date": log["work_date"],
        },
    ).execute()
    return upd.data[0]
