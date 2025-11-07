#!/usr/bin/env python3
"""
Test script to diagnose NVENC availability issues
"""

import sys
import av
import numpy as np
from fractions import Fraction

print("=" * 70)
print("NVENC Diagnostic Test")
print("=" * 70)

# Test 1: Check PyAV codec availability
print("\n[1] Checking PyAV available codecs...")
codecs = av.codec.codecs_available
nvenc_codecs = [c for c in codecs if 'nvenc' in c.lower()]
print(f"Available NVENC codecs in PyAV: {nvenc_codecs}")

if not nvenc_codecs:
    print("❌ No NVENC codecs found in PyAV!")
    print("PyAV may not be compiled with NVENC support")
else:
    print(f"✓ Found {len(nvenc_codecs)} NVENC codecs")

# Test 2: Try to create NVENC encoder
print("\n[2] Testing h264_nvenc encoder creation...")
try:
    test_file = "/tmp/test_nvenc.mp4"
    container = av.open(test_file, 'w')

    print("  Creating h264_nvenc stream...")
    stream = container.add_stream('h264_nvenc', rate=Fraction(30, 1))
    stream.width = 1920
    stream.height = 1080
    stream.pix_fmt = 'yuv420p'

    print("  Setting NVENC options...")
    stream.options = {
        'preset': 'p4',
        'cq': '23',
    }

    print("  ✓ Stream created successfully")

    # Test 3: Try to encode a frame
    print("\n[3] Testing frame encoding...")
    frame_data = np.zeros((1080, 1920, 3), dtype=np.uint8)
    frame = av.VideoFrame.from_ndarray(frame_data, format='rgb24')
    frame = frame.reformat(format='yuv420p')

    print("  Encoding test frame...")
    packet_count = 0
    for packet in stream.encode(frame):
        packet_count += 1
        container.mux(packet)

    print(f"  ✓ Encoded {packet_count} packet(s)")

    # Flush encoder
    print("  Flushing encoder...")
    for packet in stream.encode():
        packet_count += 1
        container.mux(packet)

    container.close()
    print(f"  ✓ Successfully created {test_file}")
    print("\n✅ NVENC is working correctly!")

    # Cleanup
    import os
    os.remove(test_file)
    print(f"  Cleaned up test file")

except Exception as e:
    print(f"\n❌ NVENC encoding failed!")
    print(f"Error type: {type(e).__name__}")
    print(f"Error message: {e}")

    # Additional diagnostics
    print("\n[Additional Diagnostics]")

    # Check if it's a codec not found error
    if "Codec" in str(e) or "codec" in str(e):
        print("  → This appears to be a codec availability issue")
        print("  → PyAV may not be compiled with NVENC support")
        print("  → Try: pip install av --no-binary av")

    # Check if it's a driver/hardware error
    if "Cannot load" in str(e) or "driver" in str(e).lower():
        print("  → This appears to be a driver/library issue")
        print("  → Check: nvidia-smi works")
        print("  → Check: FFmpeg NVENC libraries are installed")

    # Check if it's an initialization error
    if "initialize" in str(e).lower() or "init" in str(e).lower():
        print("  → This appears to be an encoder initialization issue")
        print("  → NVENC may not have access to the GPU")
        print("  → Try: checking GPU permissions or CUDA driver")

    sys.exit(1)

print("\n" + "=" * 70)
