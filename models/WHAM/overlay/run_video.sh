#!/bin/bash
# Usage: ./run_video.sh --videos ../../Sam3DBody/teszt_video_5mp.mp4 ../../Sam3DBody/teszt_video_mozgo.mp4 [--max_frames N]
ENV=$HOME/miniconda3/envs/wham
cd "$(dirname "$0")"
export LD_LIBRARY_PATH=$ENV/lib:$LD_LIBRARY_PATH
exec $ENV/bin/python run_video.py "$@"
