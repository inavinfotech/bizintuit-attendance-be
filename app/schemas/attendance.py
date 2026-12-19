from datetime import date, datetime, time
from typing import Literal, Optional
from pydantic import BaseModel, Field


class AttendanceSettingsUpdate(BaseModel):
    default_shift_id: Optional[str] = None
    timezone: Optional[str] = Field(default=None, min_length=2, max_length=64)
    allow_kiosk_punch: Optional[bool] = None
    allow_manual_hr_mark: Optional[bool] = None
    face_match_threshold: Optional[float] = Field(default=None, ge=0.30, le=0.95)
    review_band_delta: Optional[float] = Field(default=None, ge=0.0, le=0.25)
    min_liveness_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    cooldown_seconds: Optional[int] = Field(default=None, ge=5, le=3600)
    retain_audit_photos_days: Optional[int] = Field(default=None, ge=7, le=3650)


class ShiftCreate(BaseModel):
    name: str = Field(min_length=2, max_length=100)
    code: str = Field(min_length=1, max_length=30)
    start_time: time
    end_time: time
    grace_minutes: int = Field(default=15, ge=0, le=180)
    half_day_minutes: int = Field(default=240, ge=60, le=720)
    full_day_minutes: int = Field(default=480, ge=120, le=1440)
    overtime_after_minutes: int = Field(default=540, ge=120, le=1440)
    is_default: bool = False


class ShiftUpdate(BaseModel):
    name: Optional[str] = Field(default=None, min_length=2, max_length=100)
    start_time: Optional[time] = None
    end_time: Optional[time] = None
    grace_minutes: Optional[int] = Field(default=None, ge=0, le=180)
    half_day_minutes: Optional[int] = Field(default=None, ge=60, le=720)
    full_day_minutes: Optional[int] = Field(default=None, ge=120, le=1440)
    overtime_after_minutes: Optional[int] = Field(default=None, ge=120, le=1440)
    is_default: Optional[bool] = None
    is_active: Optional[bool] = None


class ShiftAssignmentCreate(BaseModel):
    member_id: str
    shift_id: str
    effective_from: date
    effective_to: Optional[date] = None


class HRManualMarkRequest(BaseModel):
    member_id: str
    work_date: date
    punch_in: Optional[datetime] = None
    punch_out: Optional[datetime] = None
    status_override: Optional[
        Literal["present", "late", "half_day", "absent", "on_leave", "wfh", "holiday", "week_off"]
    ] = None
    remarks: str = Field(min_length=2, max_length=500)


class RegularizationCreate(BaseModel):
    work_date: date
    requested_in: Optional[datetime] = None
    requested_out: Optional[datetime] = None
    requested_status: Literal["auto", "present", "half_day", "wfh"] = "auto"
    reason: str = Field(min_length=3, max_length=500)


class RegularizationDecision(BaseModel):
    decision: Literal["approved", "rejected"]
    decision_note: Optional[str] = Field(default=None, max_length=500)
