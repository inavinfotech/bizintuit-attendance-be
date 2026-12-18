from typing import Literal, Optional
from pydantic import BaseModel, Field


class HRLoginRequest(BaseModel):
    email: str = Field(min_length=3, max_length=255)
    password: str = Field(min_length=1, max_length=255)


class KioskCreateRequest(BaseModel):
    name: str = Field(min_length=2, max_length=120)
    location_label: Optional[str] = Field(default=None, max_length=160)
    latitude: Optional[float] = Field(default=None, ge=-90.0, le=90.0)
    longitude: Optional[float] = Field(default=None, ge=-180.0, le=180.0)
    geofence_radius_meters: int = Field(default=100, ge=25, le=5000)
    geofence_enabled: bool = False


class FaceReviewDecision(BaseModel):
    decision: Literal["verified", "rejected"]
    notes: Optional[str] = Field(default=None, max_length=500)


class KioskPunchResponse(BaseModel):
    matched: bool
    member_id: Optional[str] = None
    user_id: Optional[str] = None
    employee_name: Optional[str] = None
    department: Optional[str] = None
    job_title: Optional[str] = None
    punch_type: Optional[Literal["punch", "check_in", "check_out"]] = None
    is_first_punch: Optional[bool] = None
    punched_at: Optional[str] = None
    work_date: Optional[str] = None
    daily_status: Optional[str] = None
    match_score: Optional[float] = None
    liveness_score: Optional[float] = None
    antispoof_score: Optional[float] = None
    blink_detected: Optional[bool] = None
    review_status: Optional[str] = None
    distance_meters: Optional[float] = None
    cooldown_skipped: bool = False
    message: str
