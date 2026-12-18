import logging
from pathlib import Path
from threading import Lock
from typing import Optional

import cv2
import numpy as np

from app.config import get_settings

logger = logging.getLogger(__name__)


class AntiSpoofUnavailableError(RuntimeError):
    """Raised when anti-spoofing ONNX model is required but missing."""


class MiniFASNetAntiSpoof:
    """
    ONNX Runtime wrapper for Silent-Face-Anti-Spoofing (2.7_80x80_MiniFASNetV2).

    Outputs 3 classes [print_spoof, real_live, replay_spoof]; index 1 is the
    live-human probability in [0.0, 1.0].
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        scale: float = 2.7,
        normalize_255: Optional[bool] = None,
    ):
        settings = get_settings()
        raw_path = model_path or settings.anti_spoof_model_path
        path = Path(raw_path)
        if not path.is_absolute():
            # Resolve relative to attendance/backend/
            path = Path(__file__).resolve().parents[2] / path
        self.model_path = path
        self.scale = scale
        self.normalize_255 = settings.anti_spoof_normalize if normalize_255 is None else normalize_255
        self._session = None
        self._input_name: Optional[str] = None
        self._lock = Lock()
        self._warned_missing = False

    @property
    def is_model_present(self) -> bool:
        return self.model_path.is_file()

    def _ensure_loaded(self) -> bool:
        if self._session is not None:
            return True
        with self._lock:
            if self._session is not None:
                return True
            if not self.model_path.is_file():
                if not self._warned_missing:
                    logger.warning(
                        "MiniFASNet ONNX model not found at %s. "
                        "Run `python scripts/download_antispoof_model.py` to enable passive screen/print anti-spoofing.",
                        self.model_path,
                    )
                    self._warned_missing = True
                return False

            import onnxruntime as ort

            sess_options = ort.SessionOptions()
            sess_options.enable_cpu_mem_arena = False
            sess_options.enable_mem_pattern = False
            sess_options.intra_op_num_threads = 2
            sess_options.inter_op_num_threads = 1

            sess = ort.InferenceSession(
                str(self.model_path),
                sess_options=sess_options,
                providers=["CPUExecutionProvider"],
            )
            self._input_name = sess.get_inputs()[0].name
            self._session = sess
            return True

    def _crop_face(self, image: np.ndarray, bbox: np.ndarray) -> np.ndarray:
        src_h, src_w = image.shape[:2]
        x1_b, y1_b, x2_b, y2_b = [float(v) for v in bbox[:4]]
        w = max(1.0, x2_b - x1_b)
        h = max(1.0, y2_b - y1_b)

        scale = min(self.scale, (src_h - 1) / h, (src_w - 1) / w) if h > 0 and w > 0 else self.scale
        scale = max(1.0, scale)

        cx = x1_b + w * 0.5
        cy = y1_b + h * 0.5
        new_w = w * scale
        new_h = h * scale

        left = max(0, int(cx - new_w * 0.5))
        top = max(0, int(cy - new_h * 0.5))
        right = min(src_w, int(cx + new_w * 0.5))
        bottom = min(src_h, int(cy + new_h * 0.5))

        if right <= left or bottom <= top:
            return cv2.resize(image, (80, 80))

        crop = image[top:bottom, left:right]
        return cv2.resize(crop, (80, 80), interpolation=cv2.INTER_LINEAR)

    def predict_live_score(self, image: np.ndarray, bbox: np.ndarray, *, required: bool = False) -> Optional[float]:
        """Return live-human probability in [0, 1], or None if optional model is not downloaded yet."""
        if not self._ensure_loaded():
            if required:
                raise AntiSpoofUnavailableError(
                    "Anti-spoofing model is missing on the server. Run scripts/download_antispoof_model.py."
                )
            return None

        patch = self._crop_face(image, bbox)
        tensor = patch.astype(np.float32)
        if self.normalize_255:
            tensor = tensor / 255.0
        tensor = np.transpose(tensor, (2, 0, 1))
        tensor = np.expand_dims(tensor, axis=0)

        outputs = self._session.run(None, {self._input_name: tensor})
        logits = np.asarray(outputs[0], dtype=np.float32)
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp = np.exp(shifted)
        probs = exp / np.sum(exp, axis=1, keepdims=True)

        # Class 1 = real/live face; Class 0 & 2 = print/replay spoof attacks
        return round(float(probs[0, 1]), 4)


_anti_spoof_model: Optional[MiniFASNetAntiSpoof] = None


def get_anti_spoof() -> MiniFASNetAntiSpoof:
    global _anti_spoof_model
    if _anti_spoof_model is None:
        _anti_spoof_model = MiniFASNetAntiSpoof()
    return _anti_spoof_model
