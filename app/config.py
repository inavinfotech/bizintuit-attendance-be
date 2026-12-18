from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Configuration for the BizIntuit Attendance Python Backend."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    supabase_url: str = ""
    supabase_anon_key: str = ""
    supabase_service_role_key: str = ""

    allowed_origins: str = "http://localhost:5173,http://localhost:5174"

    face_model_name: str = "buffalo_l"
    face_det_size: int = 480
    face_allowed_modules: str = "detection,recognition,landmark_2d_106"
    preload_face_model: bool = False
    default_face_threshold: float = 0.50
    min_liveness_score: float = 0.45
    require_multi_frame_liveness: bool = True
    anti_spoof_enabled: bool = True
    anti_spoof_require_model: bool = False
    anti_spoof_model_path: str = "models/2.7_80x80_MiniFASNetV2.onnx"
    anti_spoof_normalize: bool = False
    min_antispoof_score: float = 0.55
    private_bucket: str = "bizintuit-private"
    timing_logs_enabled: bool = True
    timing_db_path: str = "db/face_timing_logs.sqlite3"

    @property
    def cors_origins(self) -> list[str]:
        return [o.strip() for o in self.allowed_origins.split(",") if o.strip()]

    @property
    def allowed_face_modules(self) -> list[str] | None:
        modules = [m.strip() for m in self.face_allowed_modules.split(",") if m.strip()]
        return modules or None


@lru_cache
def get_settings() -> Settings:
    return Settings()
