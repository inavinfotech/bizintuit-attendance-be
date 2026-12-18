from typing import Literal, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from supabase import Client

from app.config import Settings, get_settings
from app.db.supabase_client import (
    KioskAuthContext,
    WorkspaceAuthContext,
    get_anon_client,
    get_service_client,
    require_hr_staff,
    require_kiosk_auth,
)
from app.schemas.face import (
    FaceReviewDecision,
    HRLoginRequest,
    KioskCreateRequest,
    KioskPunchResponse,
)
from app.services import face_attendance_service
from app.services.face_engine import FaceEngine, get_face_engine

router = APIRouter(prefix="/api/v1/face", tags=["Face-Based Attendance & Kiosk"])


@router.post("/hr-login")
def hr_login(
    payload: HRLoginRequest,
    anon: Client = Depends(get_anon_client),
    db: Client = Depends(get_service_client),
):
    """Used by the entrance tablet's HR-unlocked drawer to pair or enroll staff on-site."""
    return face_attendance_service.hr_login_for_kiosk(
        anon, db, payload.email, payload.password
    )


@router.get("/members")
def list_face_members(
    ctx: WorkspaceAuthContext = Depends(require_hr_staff),
    db: Client = Depends(get_service_client),
):
    return face_attendance_service.list_members_with_face_status(db, ctx.workspace_id)


@router.post("/enroll")
async def enroll_face(
    member_id: str = Form(...),
    consent_accepted: bool = Form(...),
    consent_version: str = Form("v1"),
    image: UploadFile = File(...),
    ctx: WorkspaceAuthContext = Depends(require_hr_staff),
    db: Client = Depends(get_service_client),
    face_engine: FaceEngine = Depends(get_face_engine),
    settings: Settings = Depends(get_settings),
):
    image_bytes = await image.read()
    return face_attendance_service.enroll_member_face(
        db=db,
        ctx=ctx,
        face_engine=face_engine,
        settings=settings,
        member_id=member_id,
        consent_accepted=consent_accepted,
        consent_version=consent_version,
        image_bytes=image_bytes,
    )


@router.delete("/revoke/{member_id}")
def revoke_face(
    member_id: str,
    ctx: WorkspaceAuthContext = Depends(require_hr_staff),
    db: Client = Depends(get_service_client),
):
    return face_attendance_service.revoke_member_face(db, ctx, member_id)


@router.post("/kiosks")
def create_kiosk(
    payload: KioskCreateRequest,
    ctx: WorkspaceAuthContext = Depends(require_hr_staff),
    db: Client = Depends(get_service_client),
):
    return face_attendance_service.create_kiosk(db, ctx, payload)


@router.get("/kiosks")
def list_kiosks(
    ctx: WorkspaceAuthContext = Depends(require_hr_staff),
    db: Client = Depends(get_service_client),
):
    return face_attendance_service.list_kiosks(db, ctx.workspace_id)


@router.delete("/kiosks/{kiosk_id}")
def revoke_kiosk(
    kiosk_id: str,
    ctx: WorkspaceAuthContext = Depends(require_hr_staff),
    db: Client = Depends(get_service_client),
):
    return face_attendance_service.revoke_kiosk(db, ctx, kiosk_id)


@router.get("/kiosk/me")
def get_kiosk_me(
    kiosk: KioskAuthContext = Depends(require_kiosk_auth),
    db: Client = Depends(get_service_client),
):
    return face_attendance_service.get_kiosk_info(db, kiosk)


@router.post("/kiosk-punch", response_model=KioskPunchResponse)
async def kiosk_punch(
    punch_type: Literal["auto", "punch", "check_in", "check_out"] = Form("punch"),
    latitude: Optional[float] = Form(default=None),
    longitude: Optional[float] = Form(default=None),
    images: list[UploadFile] = File(default=[]),
    image: Optional[UploadFile] = File(default=None),
    kiosk: KioskAuthContext = Depends(require_kiosk_auth),
    db: Client = Depends(get_service_client),
    face_engine: FaceEngine = Depends(get_face_engine),
    settings: Settings = Depends(get_settings),
):
    uploads = list(images or [])
    if image is not None:
        uploads.insert(0, image)
    if not uploads:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Please capture camera frames before punching.",
        )
    frame_bytes = [await f.read() for f in uploads[:6]]
    return face_attendance_service.process_kiosk_punch(
        db=db,
        kiosk=kiosk,
        face_engine=face_engine,
        app_settings=settings,
        image_frames=frame_bytes,
        punch_type=punch_type,
        punch_latitude=latitude,
        punch_longitude=longitude,
    )


@router.get("/review-queue")
def list_review_queue(
    ctx: WorkspaceAuthContext = Depends(require_hr_staff),
    db: Client = Depends(get_service_client),
):
    return face_attendance_service.list_face_review_queue(db, ctx.workspace_id)


@router.post("/review-queue/{log_id}/resolve")
def resolve_review_item(
    log_id: str,
    payload: FaceReviewDecision,
    ctx: WorkspaceAuthContext = Depends(require_hr_staff),
    db: Client = Depends(get_service_client),
):
    return face_attendance_service.resolve_face_review(db, ctx, log_id, payload)
