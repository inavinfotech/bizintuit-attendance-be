from datetime import date, datetime, timezone
from typing import Optional
from zoneinfo import ZoneInfo

from fastapi import HTTPException, status
from supabase import Client

from app.db.supabase_client import WorkspaceAuthContext, create_signed_photo_url
from app.schemas.attendance import (
    AttendanceSettingsUpdate,
    HRManualMarkRequest,
    RegularizationCreate,
    RegularizationDecision,
    ShiftAssignmentCreate,
    ShiftCreate,
    ShiftUpdate,
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_workspace_settings(db: Client, workspace_id: str) -> dict:
    res = (
        db.table("attendance_settings")
        .select("*")
        .eq("workspace_id", workspace_id)
        .maybe_single()
        .execute()
    )
    if res.data:
        return res.data
    # Ensure defaults exist if workspace pre-dated migration trigger
    db.rpc("_ensure_attendance_defaults", {"p_workspace_id": workspace_id}).execute()
    res2 = (
        db.table("attendance_settings")
        .select("*")
        .eq("workspace_id", workspace_id)
        .single()
        .execute()
    )
    return res2.data


def update_workspace_settings(
    db: Client, ctx: WorkspaceAuthContext, payload: AttendanceSettingsUpdate
) -> dict:
    updates = {k: v for k, v in payload.model_dump(exclude_unset=True).items()}
    if "default_shift_id" in updates and updates["default_shift_id"]:
        shift = (
            db.table("attendance_shifts")
            .select("id")
            .eq("id", updates["default_shift_id"])
            .eq("workspace_id", ctx.workspace_id)
            .maybe_single()
            .execute()
        )
        if not shift.data:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Default shift not found in this workspace.",
            )
    if not updates:
        return get_workspace_settings(db, ctx.workspace_id)
    updates["updated_by"] = ctx.user_id
    updates["updated_at"] = _now_iso()
    res = (
        db.table("attendance_settings")
        .update(updates)
        .eq("workspace_id", ctx.workspace_id)
        .execute()
    )
    return res.data[0] if res.data else get_workspace_settings(db, ctx.workspace_id)


def list_shifts(db: Client, workspace_id: str) -> list[dict]:
    res = (
        db.table("attendance_shifts")
        .select("*")
        .eq("workspace_id", workspace_id)
        .order("is_default", desc=True)
        .order("name")
        .execute()
    )
    return res.data or []


def create_shift(db: Client, ctx: WorkspaceAuthContext, payload: ShiftCreate) -> dict:
    if payload.is_default:
        db.table("attendance_shifts").update({"is_default": False}).eq(
            "workspace_id", ctx.workspace_id
        ).eq("is_default", True).execute()

    data = {
        "workspace_id": ctx.workspace_id,
        "name": payload.name.strip(),
        "code": payload.code.strip().upper(),
        "start_time": payload.start_time.strftime("%H:%M:%S"),
        "end_time": payload.end_time.strftime("%H:%M:%S"),
        "grace_minutes": payload.grace_minutes,
        "half_day_minutes": payload.half_day_minutes,
        "full_day_minutes": payload.full_day_minutes,
        "overtime_after_minutes": payload.overtime_after_minutes,
        "is_default": payload.is_default,
        "is_active": True,
        "created_by": ctx.user_id,
    }
    try:
        res = db.table("attendance_shifts").insert(data).execute()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Could not create shift: {exc}",
        ) from exc

    shift = res.data[0]
    if payload.is_default:
        db.table("attendance_settings").update({"default_shift_id": shift["id"]}).eq(
            "workspace_id", ctx.workspace_id
        ).execute()
    return shift


def update_shift(
    db: Client, ctx: WorkspaceAuthContext, shift_id: str, payload: ShiftUpdate
) -> dict:
    existing = (
        db.table("attendance_shifts")
        .select("*")
        .eq("id", shift_id)
        .eq("workspace_id", ctx.workspace_id)
        .maybe_single()
        .execute()
    )
    if not existing.data:
        raise HTTPException(status_code=404, detail="Shift not found.")

    updates = payload.model_dump(exclude_unset=True)
    if "start_time" in updates and updates["start_time"] is not None:
        updates["start_time"] = updates["start_time"].strftime("%H:%M:%S")
    if "end_time" in updates and updates["end_time"] is not None:
        updates["end_time"] = updates["end_time"].strftime("%H:%M:%S")
    if updates.get("is_default") is True:
        db.table("attendance_shifts").update({"is_default": False}).eq(
            "workspace_id", ctx.workspace_id
        ).eq("is_default", True).neq("id", shift_id).execute()

    if not updates:
        return existing.data
    updates["updated_at"] = _now_iso()
    res = (
        db.table("attendance_shifts")
        .update(updates)
        .eq("id", shift_id)
        .eq("workspace_id", ctx.workspace_id)
        .execute()
    )
    updated = res.data[0]
    if updates.get("is_default") is True:
        db.table("attendance_settings").update({"default_shift_id": shift_id}).eq(
            "workspace_id", ctx.workspace_id
        ).execute()
    return updated


def assign_member_shift(
    db: Client, ctx: WorkspaceAuthContext, payload: ShiftAssignmentCreate
) -> dict:
    member = (
        db.table("workspace_members")
        .select("id")
        .eq("id", payload.member_id)
        .eq("workspace_id", ctx.workspace_id)
        .maybe_single()
        .execute()
    )
    if not member.data:
        raise HTTPException(status_code=404, detail="Member not found in workspace.")
    shift = (
        db.table("attendance_shifts")
        .select("id")
        .eq("id", payload.shift_id)
        .eq("workspace_id", ctx.workspace_id)
        .maybe_single()
        .execute()
    )
    if not shift.data:
        raise HTTPException(status_code=404, detail="Shift not found in workspace.")

    row = {
        "workspace_id": ctx.workspace_id,
        "member_id": payload.member_id,
        "shift_id": payload.shift_id,
        "effective_from": payload.effective_from.isoformat(),
        "effective_to": payload.effective_to.isoformat() if payload.effective_to else None,
        "created_by": ctx.user_id,
    }
    res = db.table("member_shift_assignments").insert(row).execute()
    return res.data[0]


def _attach_member_profiles(db: Client, workspace_id: str, rows: list[dict]) -> list[dict]:
    if not rows:
        return rows
    members_res = (
        db.table("workspace_members")
        .select("id, user_id, department, role_level, job_title, profiles!user_id(full_name, email, avatar_url)")
        .eq("workspace_id", workspace_id)
        .execute()
    )
    by_member = {str(m["id"]): m for m in (members_res.data or [])}
    for row in rows:
        m = by_member.get(str(row.get("member_id")))
        if m:
            prof = m.get("profiles") or {}
            row["employee_name"] = prof.get("full_name")
            row["employee_email"] = prof.get("email")
            row["avatar_url"] = prof.get("avatar_url")
            row["department"] = m.get("department")
            row["job_title"] = m.get("job_title")
    return rows


def list_daily_attendance(
    db: Client,
    ctx: WorkspaceAuthContext,
    start_date: date,
    end_date: date,
    member_id: Optional[str] = None,
    own_only: bool = False,
) -> list[dict]:
    q = (
        db.table("daily_attendance")
        .select("*")
        .eq("workspace_id", ctx.workspace_id)
        .gte("work_date", start_date.isoformat())
        .lte("work_date", end_date.isoformat())
        .order("work_date", desc=True)
    )
    if own_only:
        q = q.eq("member_id", ctx.member_id)
    elif member_id:
        q = q.eq("member_id", member_id)
    elif not (ctx.is_hr_staff or ctx.is_payroll_staff):
        # Reporting manager sees direct reports + self
        rep = (
            db.table("workspace_members")
            .select("id")
            .eq("workspace_id", ctx.workspace_id)
            .eq("reporting_to", ctx.member_id)
            .execute()
        )
        allowed_ids = [ctx.member_id] + [str(r["id"]) for r in (rep.data or [])]
        q = q.in_("member_id", allowed_ids)

    rows = q.execute().data or []
    return _attach_member_profiles(db, ctx.workspace_id, rows)


def list_attendance_logs(
    db: Client,
    ctx: WorkspaceAuthContext,
    work_date: Optional[date] = None,
    member_id: Optional[str] = None,
    own_only: bool = False,
    limit: int = 100,
) -> list[dict]:
    q = (
        db.table("attendance_logs")
        .select("*")
        .eq("workspace_id", ctx.workspace_id)
        .order("punched_at", desc=True)
        .limit(min(max(limit, 1), 500))
    )
    if work_date:
        q = q.eq("work_date", work_date.isoformat())
    if own_only:
        q = q.eq("member_id", ctx.member_id)
    elif member_id:
        q = q.eq("member_id", member_id)
    elif not ctx.is_hr_staff:
        rep = (
            db.table("workspace_members")
            .select("id")
            .eq("workspace_id", ctx.workspace_id)
            .eq("reporting_to", ctx.member_id)
            .execute()
        )
        allowed_ids = [ctx.member_id] + [str(r["id"]) for r in (rep.data or [])]
        q = q.in_("member_id", allowed_ids)

    rows = q.execute().data or []
    rows = _attach_member_profiles(db, ctx.workspace_id, rows)
    for row in rows:
        if row.get("snapshot_ref"):
            row["snapshot_url"] = create_signed_photo_url(db, row["snapshot_ref"])
    return rows


def hr_manual_mark(
    db: Client, ctx: WorkspaceAuthContext, payload: HRManualMarkRequest
) -> dict:
    if payload.requested_in is None and payload.requested_out is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Please provide at least Requested In or Requested Out time.",
        )

    settings = get_workspace_settings(db, ctx.workspace_id)
    if not settings.get("allow_manual_hr_mark", True):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Manual HR attendance marking is disabled for this workspace.",
        )

    member = (
        db.table("workspace_members")
        .select("id, user_id")
        .eq("id", payload.member_id)
        .eq("workspace_id", ctx.workspace_id)
        .maybe_single()
        .execute()
    )
    if not member.data:
        raise HTTPException(status_code=404, detail="Workspace member not found.")

    user_id = str(member.data["user_id"])
    work_date_str = payload.work_date.isoformat()

    for punch_type, ts in (("check_in", payload.punch_in), ("check_out", payload.punch_out)):
        if ts is not None:
            db.table("attendance_logs").insert(
                {
                    "workspace_id": ctx.workspace_id,
                    "member_id": payload.member_id,
                    "user_id": user_id,
                    "work_date": work_date_str,
                    "punch_type": punch_type,
                    "punched_at": ts.astimezone(timezone.utc).isoformat()
                    if ts.tzinfo
                    else ts.replace(tzinfo=ZoneInfo(settings.get("timezone", "Asia/Kolkata")))
                    .astimezone(timezone.utc)
                    .isoformat(),
                    "source": "hr_manual",
                    "liveness_passed": True,
                    "review_status": "verified",
                    "notes": payload.remarks.strip(),
                    "created_by": ctx.user_id,
                }
            ).execute()

    recomp = db.rpc(
        "recompute_daily_attendance",
        {
            "p_workspace_id": ctx.workspace_id,
            "p_member_id": payload.member_id,
            "p_work_date": work_date_str,
        },
    ).execute()
    daily = recomp.data

    if payload.status_override:
        upd = (
            db.table("daily_attendance")
            .update(
                {
                    "status": payload.status_override,
                    "is_regularized": True,
                    "source_summary": "hr_manual",
                    "remarks": payload.remarks.strip(),
                    "updated_by": ctx.user_id,
                    "updated_at": _now_iso(),
                }
            )
            .eq("workspace_id", ctx.workspace_id)
            .eq("member_id", payload.member_id)
            .eq("work_date", work_date_str)
            .execute()
        )
        if upd.data:
            daily = upd.data[0]
    elif daily:
        db.table("daily_attendance").update(
            {"remarks": payload.remarks.strip(), "updated_by": ctx.user_id}
        ).eq("id", daily["id"]).execute()

    return daily


def create_regularization(
    db: Client, ctx: WorkspaceAuthContext, payload: RegularizationCreate
) -> dict:
    existing = (
        db.table("attendance_regularizations")
        .select("id")
        .eq("workspace_id", ctx.workspace_id)
        .eq("member_id", ctx.member_id)
        .eq("work_date", payload.work_date.isoformat())
        .eq("status", "pending")
        .maybe_single()
        .execute()
    )
    if existing.data:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="You already have a pending regularization request for this date.",
        )

    if payload.requested_in is None and payload.requested_out is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Please provide at least Requested In or Requested Out time.",
        )

    settings = get_workspace_settings(db, ctx.workspace_id)
    tz = ZoneInfo(settings.get("timezone", "Asia/Kolkata"))

    def _to_utc(dt: Optional[datetime]) -> Optional[str]:
        if dt is None:
            return None
        aware = dt if dt.tzinfo else dt.replace(tzinfo=tz)
        return aware.astimezone(timezone.utc).isoformat()

    row = {
        "workspace_id": ctx.workspace_id,
        "member_id": ctx.member_id,
        "user_id": ctx.user_id,
        "work_date": payload.work_date.isoformat(),
        "requested_in": _to_utc(payload.requested_in),
        "requested_out": _to_utc(payload.requested_out),
        "requested_status": payload.requested_status,
        "reason": payload.reason.strip(),
        "status": "pending",
    }
    res = db.table("attendance_regularizations").insert(row).execute()
    return res.data[0]


def list_regularizations(
    db: Client,
    ctx: WorkspaceAuthContext,
    own_only: bool = False,
    status_filter: Optional[str] = None,
) -> list[dict]:
    q = (
        db.table("attendance_regularizations")
        .select("*")
        .eq("workspace_id", ctx.workspace_id)
        .order("created_at", desc=True)
    )
    if own_only:
        q = q.eq("member_id", ctx.member_id)
    elif not ctx.is_hr_staff:
        rep = (
            db.table("workspace_members")
            .select("id")
            .eq("workspace_id", ctx.workspace_id)
            .eq("reporting_to", ctx.member_id)
            .execute()
        )
        allowed_ids = [ctx.member_id] + [str(r["id"]) for r in (rep.data or [])]
        q = q.in_("member_id", allowed_ids)

    if status_filter:
        q = q.eq("status", status_filter)

    rows = q.execute().data or []
    return _attach_member_profiles(db, ctx.workspace_id, rows)


def decide_regularization(
    db: Client,
    ctx: WorkspaceAuthContext,
    reg_id: str,
    payload: RegularizationDecision,
) -> dict:
    reg_res = (
        db.table("attendance_regularizations")
        .select("*")
        .eq("id", reg_id)
        .eq("workspace_id", ctx.workspace_id)
        .maybe_single()
        .execute()
    )
    reg = reg_res.data
    if not reg:
        raise HTTPException(status_code=404, detail="Regularization request not found.")
    if reg["status"] != "pending":
        raise HTTPException(status_code=409, detail="This request has already been decided.")
    if str(reg["member_id"]) == ctx.member_id and ctx.role_level != "owner":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You cannot approve or reject your own regularization request.",
        )

    if not ctx.is_hr_staff:
        # Must be direct reporting manager of the requester
        target = (
            db.table("workspace_members")
            .select("reporting_to")
            .eq("id", reg["member_id"])
            .eq("workspace_id", ctx.workspace_id)
            .maybe_single()
            .execute()
        )
        if not target.data or str(target.data.get("reporting_to")) != ctx.member_id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Only HR staff or the employee's direct manager can decide this request.",
            )

    upd = (
        db.table("attendance_regularizations")
        .update(
            {
                "status": payload.decision,
                "decided_by": ctx.user_id,
                "decided_at": _now_iso(),
                "decision_note": payload.decision_note.strip() if payload.decision_note else None,
                "updated_at": _now_iso(),
            }
        )
        .eq("id", reg_id)
        .eq("workspace_id", ctx.workspace_id)
        .execute()
    )
    decided = upd.data[0]

    if payload.decision == "approved":
        for ts in (reg.get("requested_in"), reg.get("requested_out")):
            if ts:
                db.table("attendance_logs").insert(
                    {
                        "workspace_id": ctx.workspace_id,
                        "member_id": reg["member_id"],
                        "user_id": reg["user_id"],
                        "work_date": reg["work_date"],
                        "punch_type": "punch",
                        "punched_at": ts,
                        "source": "regularization",
                        "liveness_passed": True,
                        "review_status": "verified",
                        "notes": f"Regularization approved: {reg['reason']}",
                        "created_by": ctx.user_id,
                    }
                ).execute()

        db.rpc(
            "recompute_daily_attendance",
            {
                "p_workspace_id": ctx.workspace_id,
                "p_member_id": reg["member_id"],
                "p_work_date": reg["work_date"],
            },
        ).execute()

        daily_patch = {
            "is_regularized": True,
            "source_summary": "regularization",
            "remarks": reg["reason"],
            "updated_by": ctx.user_id,
            "updated_at": _now_iso(),
        }
        if (
            reg.get("requested_status") == "wfh"
            and not reg.get("requested_in")
            and not reg.get("requested_out")
        ):
            daily_patch["status"] = "wfh"

        db.table("daily_attendance").update(daily_patch).eq(
            "workspace_id", ctx.workspace_id
        ).eq("member_id", reg["member_id"]).eq("work_date", reg["work_date"]).execute()

    return decided


def get_monthly_payroll_summary(
    db: Client, ctx: WorkspaceAuthContext, month: int, year: int
) -> list[dict]:
    if not (ctx.is_hr_staff or ctx.is_payroll_staff):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only HR or Payroll staff can view monthly attendance summaries.",
        )
    res = db.rpc(
        "attendance_monthly_summary",
        {"p_workspace_id": ctx.workspace_id, "p_month": month, "p_year": year},
    ).execute()
    return res.data or []
