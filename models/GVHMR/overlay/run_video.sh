#!/bin/bash
# GVHMR on the SAM2 tracks (gvhmr env) + rendering in the same format as the WHAM / SAM 3D Body / CoMotion runs (wham env).
# Usage: ./run_video.sh --videos ../../Sam3DBody/teszt_video_5mp.mp4 ../../Sam3DBody/teszt_video_mozgo.mp4 [--max_frames N] [--output_folder DIR]
set -e
cd "$(dirname "$0")"
OUT=./output/videos; VIDEOS=(); EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    --videos) shift; while [ $# -gt 0 ] && [[ "$1" != --* ]]; do VIDEOS+=("$(realpath "$1")"); shift; done ;;
    --output_folder) OUT="$2"; shift 2 ;;
    *) EXTRA+=("$1"); shift ;;
  esac
done
$HOME/miniconda3/envs/gvhmr/bin/python run_video.py --videos "${VIDEOS[@]}" --output_folder "$OUT" "${EXTRA[@]}"
WENV=$HOME/miniconda3/envs/wham
LD_LIBRARY_PATH=$WENV/lib:$LD_LIBRARY_PATH $WENV/bin/python render_video.py --videos "${VIDEOS[@]}" --output_folder "$OUT"
