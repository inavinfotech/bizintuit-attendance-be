from datetime import date, timedelta
from typing import Optional

from fastapi import APIRouter, Depends, Query
from supabase import Client

from app.db.supabase_client import (
    WorkspaceAuthContext,
    get_service_client,
    require_hr_staff,
    require_workspace_member,
)
from app.schemas.attendance import (
    AttendanceSettingsUpdate,
    HRManualMarkRequest,
    RegularizationCreate,
    RegularizationDecision,
    ShiftAssignmentCreate,
    ShiftCreate,
    ShiftUpdate,
)
from app.services import attendance_service

router = APIRouter(prefix="/api/v1/attendance", tags=["Basic Attendance Management"])


@router.get("/settings")
def get_settings(
    ctx: WorkspaceAuthContext = Depends(require_workspace_member),
    db: Client = Depends(get_service_client),
):
    return attendance_service.get_workspace_settings(db, ctx.workspace_id)


@router.put("/settings")
def update_settings(
    payload: AttendanceSettingsUpdate,
    ctx: WorkspaceAuthContext = Depends(require_hr_staff),
    db: Client = Depends(get_service_client),
):
    return attendance_service.update_workspace_settings(db, ctx, payload)


@router.get("/shifts")
def list_shifts(
    ctx: WorkspaceAuthContext = Depends(require_workspace_member),
    db: Client = Depends(get_service_client),
):
    return attendance_service.list_shifts(db, ctx.workspace_id)


@router.post("/shifts")
def create_shift(
    payload: ShiftCreate,
    ctx: WorkspaceAuthContext = Depends(require_hr_staff),
    db: Client = Depends(get_service_client),
):
    return attendance_service.create_shift(db, ctx, payload)


@router.patch("/shifts/{shift_id}")
def update_shift(
    shift_id: str,
    payload: ShiftUpdate,
    ctx: WorkspaceAuthContext = Depends(require_hr_staff),
    db: Client = Depends(get_service_client),
):
    return attendance_service.update_shift(db, ctx, shift_id, payload)


@router.post("/shifts/assign")
def assign_shift(
    payload: ShiftAssignmentCreate,
    ctx: WorkspaceAuthContext = Depends(require_hr_staff),
    db: Client = Depends(get_service_client),
):
    return attendance_service.assign_member_shift(db, ctx, payload)


@router.get("/my/daily")
def my_daily_attendance(
    start_date: Optional[date] = Query(default=None),
    end_date: Optional[date] = Query(default=None),
    ctx: WorkspaceAuthContext = Depends(require_workspace_member),
    db: Client = Depends(get_service_client),
):
    end = end_date or date.today()
    start = start_date or (end - timedelta(days=30))
    return attendance_service.list_daily_attendance(db, ctx, start, end, own_only=True)


@router.get("/my/logs")
def my_attendance_logs(
    work_date: Optional[date] = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    ctx: WorkspaceAuthContext = Depends(require_workspace_member),
    db: Client = Depends(get_service_client),
):
    return attendance_service.list_attendance_logs(
        db, ctx, work_date=work_date, own_only=True, limit=limit
    )


@router.get("/daily")
def workspace_daily_attendance(
    start_date: Optional[date] = Query(default=None),
    end_date: Optional[date] = Query(default=None),
    member_id: Optional[str] = Query(default=None),
    ctx: WorkspaceAuthContext = Depends(require_workspace_member),
    db: Client = Depends(get_service_client),
):
    end = end_date or date.today()
    start = start_date or end
    return attendance_service.list_daily_attendance(
        db, ctx, start, end, member_id=member_id, own_only=False
    )


@router.get("/logs")
def workspace_attendance_logs(
    work_date: Optional[date] = Query(default=None),
    member_id: Optional[str] = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    ctx: WorkspaceAuthContext = Depends(require_workspace_member),
    db: Client = Depends(get_service_client),
):
    return attendance_service.list_attendance_logs(
        db, ctx, work_date=work_date, member_id=member_id, own_only=False, limit=limit
    )


@router.post("/hr/manual-mark")
def hr_manual_mark(
    payload: HRManualMarkRequest,
    ctx: WorkspaceAuthContext = Depends(require_hr_staff),
    db: Client = Depends(get_service_client),
):
    return attendance_service.hr_manual_mark(db, ctx, payload)


@router.post("/regularizations")
def submit_regularization(
    payload: RegularizationCreate,
    ctx: WorkspaceAuthContext = Depends(require_workspace_member),
    db: Client = Depends(get_service_client),
):
    return attendance_service.create_regularization(db, ctx, payload)


@router.get("/regularizations")
def list_regularizations(
    own_only: bool = Query(default=False),
    status_filter: Optional[str] = Query(default=None, alias="status"),
    ctx: WorkspaceAuthContext = Depends(require_workspace_member),
    db: Client = Depends(get_service_client),
):
    return attendance_service.list_regularizations(
        db, ctx, own_only=own_only, status_filter=status_filter
    )


@router.post("/regularizations/{reg_id}/decide")
def decide_regularization(
    reg_id: str,
    payload: RegularizationDecision,
    ctx: WorkspaceAuthContext = Depends(require_workspace_member),
    db: Client = Depends(get_service_client),
):
    return attendance_service.decide_regularization(db, ctx, reg_id, payload)


@router.get("/payroll-summary")
def payroll_attendance_summary(
    month: int = Query(ge=1, le=12),
    year: int = Query(ge=2000, le=2100),
    ctx: WorkspaceAuthContext = Depends(require_workspace_member),
    db: Client = Depends(get_service_client),
):
    return attendance_service.get_monthly_payroll_summary(db, ctx, month, year)
