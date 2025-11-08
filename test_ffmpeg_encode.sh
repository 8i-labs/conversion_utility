#!/bin/bash
# Test encoding the single frame with ffmpeg to see what happens

echo "Testing HEVC encoding with same settings as converter..."

LD_LIBRARY_PATH=/usr/lib64:/usr/lib:/opt/8i/lib \
/opt/8i/bin/ffmpeg -y \
  -f rawvideo \
  -vcodec rawvideo \
  -s 4112x3008 \
  -pix_fmt rgb24 \
  -r 30 \
  -i test_frame.rgb \
  -c:v hevc_nvenc \
  -preset hq \
  -rc vbr \
  -cq 19 \
  -profile:v main \
  -g 30 \
  -b:v 0 \
  test_single_hevc.mp4

echo ""
echo "Testing with explicit YUV420P output..."

LD_LIBRARY_PATH=/usr/lib64:/usr/lib:/opt/8i/lib \
/opt/8i/bin/ffmpeg -y \
  -f rawvideo \
  -vcodec rawvideo \
  -s 4112x3008 \
  -pix_fmt rgb24 \
  -r 30 \
  -i test_frame.rgb \
  -c:v hevc_nvenc \
  -preset hq \
  -rc vbr \
  -cq 19 \
  -profile:v main \
  -pix_fmt yuv420p \
  -g 30 \
  -b:v 0 \
  test_single_hevc_yuv420p.mp4

ls -lh test_single*.mp4
