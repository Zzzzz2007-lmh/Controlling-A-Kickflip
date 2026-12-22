#!/usr/bin/env bash
# Turn frames saved by scripts/record_camera.py (JPEGs named by simulation time) into an MP4.
#   tools/make_video.sh [frame_dir] [out.mp4] [fps]
# The camera renders 300 frames per simulated second, so 30 fps = 10x slow motion.
# For the side-by-side demo (renders + IMU + weights) use tools/compose_demo.py instead.
set -e
DIR=${1:-/tmp/skateboard_frames}
OUT=${2:-kickflip.mp4}
FPS=${3:-30}
ffmpeg -y -loglevel error -framerate "$FPS" -pattern_type glob -i "$DIR/*.jpg" -c:v libx264 -preset veryfast \
  -crf 20 -pix_fmt yuv420p "$OUT"
echo "wrote $OUT ($(ls "$DIR"/*.jpg | wc -l) frames at $FPS fps)"
