#!/bin/bash
# Fix NVENC support by rebuilding PyAV against system FFmpeg

set -e

echo "========================================================================"
echo "Rebuilding PyAV with NVENC support"
echo "========================================================================"

# Activate virtual environment
source venv/bin/activate

# Set environment to use system FFmpeg from /opt/8i
export PKG_CONFIG_PATH="/opt/8i/lib/pkgconfig:$PKG_CONFIG_PATH"
export LD_LIBRARY_PATH="/opt/8i/lib:$LD_LIBRARY_PATH"
export PATH="/opt/8i/bin:$PATH"

echo ""
echo "[1] Verifying system FFmpeg has NVENC..."
ffmpeg -encoders 2>&1 | grep nvenc || { echo "Error: System FFmpeg doesn't have NVENC!"; exit 1; }
echo "✓ System FFmpeg has NVENC support"

echo ""
echo "[2] Uninstalling existing PyAV wheel..."
pip uninstall -y av

echo ""
echo "[3] Installing build dependencies..."
pip install Cython pkgconfig

echo ""
echo "[4] Building PyAV from source (this may take a few minutes)..."
echo "    Using FFmpeg from: /opt/8i"
pip install av --no-binary av

echo ""
echo "[5] Testing NVENC..."
python test_nvenc.py

echo ""
echo "========================================================================"
echo "✅ NVENC support enabled successfully!"
echo "========================================================================"
