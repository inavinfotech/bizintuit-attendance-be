import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.db.timing_log_db import get_timing_log_db
from app.routers import basic_attendance, face_attendance
from app.services.face_engine import get_face_engine


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings = get_settings()
    if settings.timing_logs_enabled:
        get_timing_log_db().init_schema()
    if settings.preload_face_model:
        get_face_engine().warm_up()
    yield
    get_timing_log_db().close()


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="BizIntuit Attendance Management API",
        version="1.0.0",
        description=(
            "Dedicated attendance microservice for BizIntuit: "
            "Set 1 (Basic Attendance Management) and Set 2 (Face-Based Kiosk Attendance) "
            "backed directly by Supabase PostgreSQL + pgvector."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(basic_attendance.router)
    app.include_router(face_attendance.router)

    @app.middleware("http")
    async def timing_log_middleware(request: Request, call_next):
        t0 = time.perf_counter()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            return response
        finally:
            if request.url.path.startswith("/api/"):
                duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                get_timing_log_db().log_process(
                    method=request.method,
                    path=request.url.path,
                    status_code=status_code,
                    duration_ms=duration_ms,
                )

    @app.get("/health", tags=["Health"])
    def health():
        return {"status": "ok", "service": "bizintuit-attendance-api"}

    return app


app = create_app()
