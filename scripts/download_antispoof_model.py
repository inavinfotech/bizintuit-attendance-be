"""
Download the 2.7_80x80_MiniFASNetV2.onnx face anti-spoofing weights into
attendance/backend/models/2.7_80x80_MiniFASNetV2.onnx.

Usage:
    cd attendance/backend
    .venv/bin/python scripts/download_antispoof_model.py
"""

from pathlib import Path
import urllib.request

TARGET = Path(__file__).resolve().parents[1] / "models" / "2.7_80x80_MiniFASNetV2.onnx"

CANDIDATE_URLS = [
    "https://huggingface.co/garciafido/minifasnet-v2-anti-spoofing-onnx/resolve/main/2.7_80x80_MiniFASNetV2.onnx",
    "https://github.com/yakhyo/face-anti-spoofing/releases/download/weights/MiniFASNetV2.onnx",
]


def main():
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    if TARGET.is_file() and TARGET.stat().st_size > 100_000:
        print(f"Model already present at {TARGET} ({TARGET.stat().st_size} bytes)")
        return

    for url in CANDIDATE_URLS:
        print(f"Downloading MiniFASNetV2 ONNX from {url} ...")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "BizIntuit-Attendance/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            if len(data) < 100_000:
                raise RuntimeError(f"Downloaded file unexpectedly small ({len(data)} bytes)")
            TARGET.write_bytes(data)
            print(f"Saved MiniFASNetV2 ONNX to {TARGET} ({len(data)} bytes)")
            return
        except Exception as exc:
            print(f"Failed from {url}: {exc}")

    raise SystemExit("Could not download MiniFASNetV2 ONNX from any mirror.")


if __name__ == "__main__":
    main()
