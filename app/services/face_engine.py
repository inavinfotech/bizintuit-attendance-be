import ctypes
import gc
import time
from dataclasses import dataclass, field
from threading import Lock
from typing import Optional

import cv2
import numpy as np

from app.config import get_settings
from app.services.anti_spoof import AntiSpoofUnavailableError, get_anti_spoof


class FaceEngineError(ValueError):
    """Raised when an image or burst does not contain a valid, live single face."""

    def __init__(self, message: str, timings_ms: Optional[dict[str, float]] = None):
        super().__init__(message)
        self.timings_ms: dict[str, float] = timings_ms or {}


@dataclass
class FaceExtractionResult:
    embedding: list[float]
    liveness_score: float
    sharpness: float
    brightness: float
    model_version: str
    antispoof_score: Optional[float] = None
    blink_detected: Optional[bool] = None
    timings_ms: dict[str, float] = field(default_factory=dict)


@dataclass
class _AnalyzedFrame:
    embedding: np.ndarray
    liveness_score: float
    sharpness: float
    brightness: float
    antispoof_score: Optional[float]
    eye_ratio: Optional[float]
    pose: Optional[np.ndarray]
    face_crop_gray: np.ndarray
    timings_ms: dict[str, float] = field(default_factory=dict)


def _elapsed_ms(start_ts: float) -> float:
    return round((time.perf_counter() - start_ts) * 1000.0, 2)


def _merge_frame_timings(frames: list[_AnalyzedFrame]) -> dict[str, float]:
    keys = ("model_load_ms", "decode_ms", "detection_embedding_ms", "quality_ms", "antispoof_ms")
    merged: dict[str, float] = {}
    for k in keys:
        merged[k] = round(sum(float(f.timings_ms.get(k, 0.0)) for f in frames), 2)
    return merged


def _trim_process_memory() -> None:
    """Ask glibc to return freed ONNX model-load pages back to the OS."""
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass


class FaceEngine:
    """InsightFace + MiniFASNet ONNX + Multi-Frame Active Liveness engine."""

    def __init__(self, model_name: Optional[str] = None):
        self.model_name = model_name or get_settings().face_model_name
        self._app = None
        self._lock = Lock()

    def _ensure_loaded(self):
        if self._app is not None:
            return
        with self._lock:
            if self._app is not None:
                return
            from insightface.app import FaceAnalysis

            settings = get_settings()
            det_dim = max(160, int(settings.face_det_size))
            app = FaceAnalysis(
                name=self.model_name,
                allowed_modules=settings.allowed_face_modules,
                providers=["CPUExecutionProvider"],
            )
            app.prepare(ctx_id=-1, det_size=(det_dim, det_dim))
            self._app = app
            # Drop unused InsightFace modules (e.g., genderage / 3D pose) freed during init.
            _trim_process_memory()

    def warm_up(self) -> None:
        self._ensure_loaded()

    @staticmethod
    def decode_image(image_bytes: bytes) -> np.ndarray:
        if not image_bytes:
            raise FaceEngineError("Empty image uploaded.")
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise FaceEngineError("Invalid image format. Please capture a JPEG or PNG photo.")
        h, w = img.shape[:2]
        max_dim = max(h, w)
        if max_dim > 1280:
            scale = 1280.0 / max_dim
            img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        return img

    @staticmethod
    def _eye_openness_ratio(face) -> Optional[float]:
        lm = getattr(face, "landmark_2d_106", None)
        if lm is None or len(lm) < 97:
            return None
        ratios = []
        for pts in (lm[33:43], lm[87:97]):
            w = float(np.max(pts[:, 0]) - np.min(pts[:, 0]))
            h = float(np.max(pts[:, 1]) - np.min(pts[:, 1]))
            if w > 1.0:
                ratios.append(h / w)
        if not ratios:
            return None
        return float(sum(ratios) / len(ratios))

    @staticmethod
    def _compute_quality_and_liveness(img: np.ndarray, face) -> tuple[float, float, float, np.ndarray]:
        h, w = img.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in face.bbox]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        fw, fh = x2 - x1, y2 - y1
        if fw < 72 or fh < 72:
            raise FaceEngineError("Please move closer to the camera so your face is clearly visible.")

        crop = img[y1:y2, x1:x2]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        brightness = float(np.mean(gray))

        if brightness < 35.0:
            raise FaceEngineError("Lighting is too dark. Please face a brighter light.")
        if brightness > 240.0:
            raise FaceEngineError("Image is overexposed. Avoid direct glare behind you.")
        if sharpness < 30.0:
            raise FaceEngineError("Image is too blurry. Please hold still for a moment.")

        kps = getattr(face, "kps", None)
        pose_score = 1.0
        if kps is not None and len(kps) >= 3:
            left_eye, right_eye, nose = kps[0], kps[1], kps[2]
            eye_dx = float(right_eye[0] - left_eye[0])
            eye_dy = abs(float(right_eye[1] - left_eye[1]))
            if eye_dx <= 1.0 or (eye_dy / eye_dx) > 0.35:
                raise FaceEngineError("Please keep your head straight and level with the camera.")
            eye_mid_x = 0.5 * (float(left_eye[0]) + float(right_eye[0]))
            nose_offset = abs(float(nose[0]) - eye_mid_x) / eye_dx
            if nose_offset > 0.45:
                raise FaceEngineError("Please look straight at the camera.")
            pose_score = max(0.0, 1.0 - nose_offset)

        ycrcb = cv2.cvtColor(crop, cv2.COLOR_BGR2YCrCb)
        cr_std = float(np.std(ycrcb[:, :, 1]))
        cb_std = float(np.std(ycrcb[:, :, 2]))
        sharp_norm = min(1.0, sharpness / 180.0)
        color_norm = min(1.0, (cr_std + cb_std) / 28.0)
        liveness_score = round(0.45 * sharp_norm + 0.30 * color_norm + 0.25 * pose_score, 4)

        small_gray = cv2.resize(gray, (96, 96), interpolation=cv2.INTER_AREA)
        return liveness_score, round(sharpness, 2), round(brightness, 2), small_gray

    @staticmethod
    def _normalized_embedding(face) -> np.ndarray:
        emb = getattr(face, "normed_embedding", None)
        if emb is None:
            raw = np.asarray(face.embedding, dtype=np.float32)
            norm = float(np.linalg.norm(raw))
            emb = raw / norm if norm > 0 else raw
        arr = np.asarray(emb, dtype=np.float32)
        if arr.shape[0] != 512:
            raise FaceEngineError(f"Unexpected embedding dimension ({arr.shape[0]}); expected 512.")
        return arr

    def _analyze_frame(self, image_bytes: bytes, *, for_enrollment: bool = False) -> _AnalyzedFrame:
        timings: dict[str, float] = {}

        t0 = time.perf_counter()
        self._ensure_loaded()
        timings["model_load_ms"] = _elapsed_ms(t0)

        t0 = time.perf_counter()
        img = self.decode_image(image_bytes)
        timings["decode_ms"] = _elapsed_ms(t0)

        t0 = time.perf_counter()
        faces = self._app.get(img)
        if not faces:
            timings["detection_embedding_ms"] = _elapsed_ms(t0)
            raise FaceEngineError(
                "No face detected. Please stand directly in front of the camera.",
                timings_ms=timings,
            )
        if len(faces) > 1:
            timings["detection_embedding_ms"] = _elapsed_ms(t0)
            raise FaceEngineError(
                "Multiple faces detected. Only one person should be in front of the camera.",
                timings_ms=timings,
            )
        face = faces[0]
        embedding = self._normalized_embedding(face)
        timings["detection_embedding_ms"] = _elapsed_ms(t0)

        t0 = time.perf_counter()
        try:
            liveness_score, sharpness, brightness, small_gray = self._compute_quality_and_liveness(img, face)
            if for_enrollment and sharpness < 45.0:
                raise FaceEngineError("Enrollment photo needs sharper focus. Hold still in good lighting.")
        except FaceEngineError as exc:
            timings["quality_ms"] = _elapsed_ms(t0)
            raise FaceEngineError(str(exc), timings_ms=timings) from exc
        timings["quality_ms"] = _elapsed_ms(t0)

        settings = get_settings()
        antispoof_score: Optional[float] = None
        t0 = time.perf_counter()
        if settings.anti_spoof_enabled:
            try:
                antispoof_score = get_anti_spoof().predict_live_score(
                    img,
                    face.bbox,
                    required=settings.anti_spoof_require_model,
                )
            except AntiSpoofUnavailableError as exc:
                timings["antispoof_ms"] = _elapsed_ms(t0)
                raise FaceEngineError(str(exc), timings_ms=timings) from exc
        timings["antispoof_ms"] = _elapsed_ms(t0)

        pose_raw = getattr(face, "pose", None)
        pose = np.asarray(pose_raw, dtype=np.float32) if pose_raw is not None else None

        return _AnalyzedFrame(
            embedding=embedding,
            liveness_score=liveness_score,
            sharpness=sharpness,
            brightness=brightness,
            antispoof_score=antispoof_score,
            eye_ratio=self._eye_openness_ratio(face),
            pose=pose,
            face_crop_gray=small_gray,
            timings_ms=timings,
        )

    def extract_embedding(self, image_bytes: bytes, *, for_enrollment: bool = False) -> FaceExtractionResult:
        t_total = time.perf_counter()
        analyzed = self._analyze_frame(image_bytes, for_enrollment=for_enrollment)
        timings = dict(analyzed.timings_ms)
        settings = get_settings()
        if (
            analyzed.antispoof_score is not None
            and analyzed.antispoof_score < settings.min_antispoof_score
        ):
            timings["total_engine_ms"] = _elapsed_ms(t_total)
            raise FaceEngineError(
                "Spoof attempt detected (photo or screen replay). Please register a live person.",
                timings_ms=timings,
            )
        timings["total_engine_ms"] = _elapsed_ms(t_total)
        return FaceExtractionResult(
            embedding=[float(x) for x in analyzed.embedding.tolist()],
            liveness_score=analyzed.liveness_score,
            sharpness=analyzed.sharpness,
            brightness=analyzed.brightness,
            model_version=f"insightface_{self.model_name}",
            antispoof_score=analyzed.antispoof_score,
            timings_ms=timings,
        )

    def verify_burst_and_extract(self, frame_bytes_list: list[bytes]) -> FaceExtractionResult:
        """
        Verify a multi-frame kiosk burst using:
          1. InsightFace quality & single-face identity consistency across frames
          2. MiniFASNet ONNX anti-spoof classification (when model weights exist)
          3. Multi-Frame Active Liveness (pixel variance, eye blink EAR delta, 3D pose delta)
        """
        t_total = time.perf_counter()
        settings = get_settings()
        frames = [b for b in frame_bytes_list if b]
        if not frames:
            raise FaceEngineError("No camera frames received.")

        if settings.require_multi_frame_liveness and len(frames) < 2:
            raise FaceEngineError(
                "Multi-frame liveness check requires at least 2 camera frames. Please scan using the kiosk."
            )

        analyzed: list[_AnalyzedFrame] = []
        try:
            for b in frames:
                analyzed.append(self._analyze_frame(b, for_enrollment=False))
        except FaceEngineError as exc:
            merged_err = _merge_frame_timings(analyzed)
            for k, v in (exc.timings_ms or {}).items():
                merged_err[k] = round(merged_err.get(k, 0.0) + float(v), 2)
            merged_err["total_engine_ms"] = _elapsed_ms(t_total)
            raise FaceEngineError(str(exc), timings_ms=merged_err) from exc

        timings = _merge_frame_timings(analyzed)

        # 1. Anti-spoof ONNX evaluation across burst
        spoof_scores = [f.antispoof_score for f in analyzed if f.antispoof_score is not None]
        avg_antispoof: Optional[float] = None
        if spoof_scores:
            avg_antispoof = round(sum(spoof_scores) / len(spoof_scores), 4)
            if avg_antispoof < settings.min_antispoof_score:
                timings["total_engine_ms"] = _elapsed_ms(t_total)
                raise FaceEngineError(
                    "Spoof attempt detected (printed photo or phone screen). Please scan in person.",
                    timings_ms=timings,
                )

        # 2. Multi-frame identity + active blink/motion evaluation
        t_live = time.perf_counter()
        blink_detected: Optional[bool] = None
        base = analyzed[0]
        if len(analyzed) >= 2:
            max_crop_mad = 0.0
            for item in analyzed[1:]:
                pair_sim = float(np.dot(base.embedding, item.embedding))
                if pair_sim < 0.65:
                    timings["liveness_ms"] = _elapsed_ms(t_live)
                    timings["total_engine_ms"] = _elapsed_ms(t_total)
                    raise FaceEngineError(
                        "Face changed or moved out of frame during scan. Please hold steady and try again.",
                        timings_ms=timings,
                    )
                mad = float(
                    np.mean(
                        np.abs(
                            base.face_crop_gray.astype(np.float32)
                            - item.face_crop_gray.astype(np.float32)
                        )
                    )
                )
                if mad > max_crop_mad:
                    max_crop_mad = mad

            if max_crop_mad < 0.8:
                timings["liveness_ms"] = _elapsed_ms(t_live)
                timings["total_engine_ms"] = _elapsed_ms(t_total)
                raise FaceEngineError(
                    "Frozen or duplicate camera frames detected. Static images are not accepted.",
                    timings_ms=timings,
                )

            ears = [f.eye_ratio for f in analyzed if f.eye_ratio is not None]
            ear_delta = (max(ears) - min(ears)) if len(ears) >= 2 else 0.0
            blink_detected = ear_delta >= 0.035

            poses = [f.pose for f in analyzed if f.pose is not None]
            pose_delta = 0.0
            if len(poses) >= 2:
                pose_stack = np.stack(poses, axis=0)
                pose_delta = float(np.max(np.ptp(pose_stack, axis=0)))

            # If MiniFASNet ONNX verified live skin texture, allow subtle natural micro-motion;
            # without MiniFASNet, require clearer blink or head motion.
            if avg_antispoof is not None:
                if not blink_detected and pose_delta < 0.35 and max_crop_mad < 1.5:
                    timings["liveness_ms"] = _elapsed_ms(t_live)
                    timings["total_engine_ms"] = _elapsed_ms(t_total)
                    raise FaceEngineError(
                        "No natural movement detected. Please blink naturally or move slightly while scanning.",
                        timings_ms=timings,
                    )
            elif not blink_detected and pose_delta < 0.8:
                timings["liveness_ms"] = _elapsed_ms(t_live)
                timings["total_engine_ms"] = _elapsed_ms(t_total)
                raise FaceEngineError(
                    "No natural movement detected. Please blink naturally or turn your head slightly while scanning.",
                    timings_ms=timings,
                )

        # Average embeddings across the burst and re-normalize to unit length
        avg_emb = np.mean([f.embedding for f in analyzed], axis=0)
        norm = float(np.linalg.norm(avg_emb))
        if norm > 0:
            avg_emb = avg_emb / norm
        timings["liveness_ms"] = _elapsed_ms(t_live)
        timings["total_engine_ms"] = _elapsed_ms(t_total)

        avg_passive = sum(f.liveness_score for f in analyzed) / len(analyzed)
        if avg_antispoof is not None:
            combined_liveness = round(min(1.0, 0.45 * avg_passive + 0.55 * avg_antispoof), 4)
        elif blink_detected:
            combined_liveness = round(min(1.0, max(avg_passive, 0.78)), 4)
        else:
            combined_liveness = round(avg_passive, 4)

        return FaceExtractionResult(
            embedding=[float(x) for x in avg_emb.tolist()],
            liveness_score=combined_liveness,
            sharpness=round(sum(f.sharpness for f in analyzed) / len(analyzed), 2),
            brightness=round(sum(f.brightness for f in analyzed) / len(analyzed), 2),
            model_version=f"insightface_{self.model_name}",
            antispoof_score=avg_antispoof,
            blink_detected=blink_detected,
            timings_ms=timings,
        )


_face_engine: Optional[FaceEngine] = None


def get_face_engine() -> FaceEngine:
    global _face_engine
    if _face_engine is None:
        _face_engine = FaceEngine()
    return _face_engine
