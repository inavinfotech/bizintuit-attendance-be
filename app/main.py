from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.routers import basic_attendance, face_attendance
from app.services.face_engine import get_face_engine


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings = get_settings()
    if settings.preload_face_model:
        get_face_engine().warm_up()
    yield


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

    @app.get("/health", tags=["Health"])
    def health():
        return {"status": "ok", "service": "bizintuit-attendance-api"}

    return app


app = create_app()
