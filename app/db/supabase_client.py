import hashlib
import secrets
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

from fastapi import Depends, Header, HTTPException, status
from supabase import Client, create_client

from app.config import Settings, get_settings


@dataclass
class WorkspaceAuthContext:
    user_id: str
    email: str
    workspace_id: str
    member_id: str
    department: str
    role_level: str

    @property
    def is_hr_staff(self) -> bool:
        return (
            self.role_level == "owner"
            or (self.department == "admin" and self.role_level == "department_head")
            or (self.department == "hr" and self.role_level != "intern")
        )

    @property
    def is_people_manager(self) -> bool:
        return self.role_level == "owner" or (
            self.department in ("hr", "admin") and self.role_level == "department_head"
        )

    @property
    def is_payroll_staff(self) -> bool:
        return self.is_people_manager or (
            self.department == "accounts"
            and self.role_level in ("department_head", "senior")
        )


@dataclass
class KioskAuthContext:
    kiosk_id: str
    workspace_id: str
    name: str
    location_label: Optional[str]
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    geofence_radius_meters: int = 100
    geofence_enabled: bool = False


def hash_kiosk_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def generate_kiosk_token() -> str:
    return f"bz_kiosk_{secrets.token_urlsafe(32)}"


@lru_cache
def _cached_client(url: str, key: str) -> Client:
    return create_client(url, key)


def get_service_client(settings: Settings = Depends(get_settings)) -> Client:
    if not settings.supabase_url or not settings.supabase_service_role_key:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Supabase service credentials are not configured.",
        )
    return _cached_client(settings.supabase_url, settings.supabase_service_role_key)


def get_anon_client(settings: Settings = Depends(get_settings)) -> Client:
    if not settings.supabase_url or not settings.supabase_anon_key:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Supabase client credentials are not configured.",
        )
    return _cached_client(settings.supabase_url, settings.supabase_anon_key)


def _extract_bearer_token(authorization: Optional[str]) -> str:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid Bearer token.",
        )
    token = authorization[len("Bearer ") :].strip()
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Empty Bearer token.",
        )
    return token


def require_authenticated_user(
    authorization: Optional[str] = Header(default=None),
    anon: Client = Depends(get_anon_client),
) -> dict:
    token = _extract_bearer_token(authorization)
    try:
        res = anon.auth.get_user(token)
        user = getattr(res, "user", None)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Session expired or invalid token.",
        ) from exc

    if not user or not getattr(user, "id", None):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authenticated user could not be verified.",
        )
    return {"id": str(user.id), "email": getattr(user, "email", "") or ""}


def require_workspace_member(
    user: dict = Depends(require_authenticated_user),
    x_workspace_id: Optional[str] = Header(default=None),
    db: Client = Depends(get_service_client),
) -> WorkspaceAuthContext:
    if not x_workspace_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="X-Workspace-Id header is required.",
        )

    res = (
        db.table("workspace_members")
        .select("id, workspace_id, user_id, department, role_level, is_active")
        .eq("workspace_id", x_workspace_id)
        .eq("user_id", user["id"])
        .maybe_single()
        .execute()
    )
    member = res.data
    if not member or member.get("is_active") is False:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You are not an active member of this workspace.",
        )

    return WorkspaceAuthContext(
        user_id=user["id"],
        email=user["email"],
        workspace_id=x_workspace_id,
        member_id=str(member["id"]),
        department=str(member["department"]).lower(),
        role_level=str(member["role_level"]).lower(),
    )


def require_hr_staff(
    ctx: WorkspaceAuthContext = Depends(require_workspace_member),
) -> WorkspaceAuthContext:
    if not ctx.is_hr_staff:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only HR staff, Admin department head, or workspace owner can perform this action.",
        )
    return ctx


def require_kiosk_auth(
    x_kiosk_token: Optional[str] = Header(default=None),
    db: Client = Depends(get_service_client),
) -> KioskAuthContext:
    if not x_kiosk_token or not x_kiosk_token.strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="X-Kiosk-Token header is required.",
        )

    token_hash = hash_kiosk_token(x_kiosk_token.strip())
    res = (
        db.table("attendance_kiosks")
        .select(
            "id, workspace_id, name, location_label, latitude, longitude, "
            "geofence_radius_meters, geofence_enabled, is_active"
        )
        .eq("device_token_hash", token_hash)
        .maybe_single()
        .execute()
    )
    kiosk = res.data
    if not kiosk or not kiosk.get("is_active"):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or revoked kiosk device token.",
        )

    # Touch last_seen_at best-effort
    try:
        db.table("attendance_kiosks").update(
            {"last_seen_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        ).eq("id", kiosk["id"]).execute()
    except Exception:
        pass

    return KioskAuthContext(
        kiosk_id=str(kiosk["id"]),
        workspace_id=str(kiosk["workspace_id"]),
        name=str(kiosk["name"]),
        location_label=kiosk.get("location_label"),
        latitude=float(kiosk["latitude"]) if kiosk.get("latitude") is not None else None,
        longitude=float(kiosk["longitude"]) if kiosk.get("longitude") is not None else None,
        geofence_radius_meters=int(kiosk.get("geofence_radius_meters") or 100),
        geofence_enabled=bool(kiosk.get("geofence_enabled")),
    )


def upload_attendance_photo(
    db: Client,
    bucket: str,
    workspace_id: str,
    user_id: str,
    kind: str,
    image_bytes: bytes,
) -> Optional[str]:
    """Upload audit/enrollment photo into private bucket as storage://<bucket>/<path>."""
    if not image_bytes:
        return None
    ts = int(time.time() * 1000)
    path = f"{workspace_id}/attendance/{user_id}/{ts}_{kind}.jpg"
    try:
        db.storage.from_(bucket).upload(
            path,
            image_bytes,
            file_options={"content-type": "image/jpeg", "upsert": "false"},
        )
        return f"storage://{bucket}/{path}"
    except Exception:
        return None


def create_signed_photo_url(
    db: Client,
    storage_ref: Optional[str],
    expires_in: int = 600,
) -> Optional[str]:
    if not storage_ref or not storage_ref.startswith("storage://"):
        return storage_ref
    rest = storage_ref[len("storage://") :]
    slash = rest.find("/")
    if slash <= 0:
        return None
    bucket = rest[:slash]
    path = rest[slash + 1 :]
    try:
        res = db.storage.from_(bucket).create_signed_url(path, expires_in)
        if isinstance(res, dict):
            return res.get("signedURL") or res.get("signedUrl")
        return getattr(res, "signed_url", None)
    except Exception:
        return None
