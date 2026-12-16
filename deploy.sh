#!/bin/bash

# Exit immediately if any command exits with a non-zero status
set -e

echo "=== Starting BizIntuit Attendance Backend Deployment ==="

# Navigate to the backend directory (where this script is located)
cd "$(dirname "$0")"

# 1. Pull latest changes from dev branch
echo "Pulling latest changes from origin dev..."
git pull origin dev

# 2. Check and install python dependencies
PYTHON_BIN=""
if [ -x ".venv/bin/python" ]; then
    PYTHON_BIN=".venv/bin/python"
elif [ -x "venv/bin/python" ]; then
    PYTHON_BIN="venv/bin/python"
elif [ -x "../venv/bin/python" ]; then
    PYTHON_BIN="../venv/bin/python"
fi

if [ -f "requirements.txt" ]; then
    if [ -n "$PYTHON_BIN" ]; then
        echo "Checking and installing python packages..."
        "$PYTHON_BIN" -m pip install -r requirements.txt
    else
        echo "Warning: virtual environment not found, skipping package installation."
    fi
fi

# 3. Ensure anti-spoof ONNX model is present if downloader script exists
if [ ! -f "models/2.7_80x80_MiniFASNetV2.onnx" ] && [ -f "scripts/download_antispoof_model.py" ] && [ -n "$PYTHON_BIN" ]; then
    echo "Downloading anti-spoof ONNX model..."
    "$PYTHON_BIN" scripts/download_antispoof_model.py
fi

# 4. Restart (or start) the backend systemd service
echo "Restarting the backend service (bizintuit-attendance-be)..."
sudo systemctl restart bizintuit-attendance-be

echo "=== BizIntuit Attendance Backend Deployment Completed Successfully ==="
