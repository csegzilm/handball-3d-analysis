#!/bin/bash
# SAM2 tracking (sam_3d_body env: torch 2.6 + SAM2 + ViTDet-H), output read by ./run_video.sh --tracker sam2
# Usage: ./sam2_track.sh --videos ../../Sam3DBody/teszt_video_5mp.mp4 ../../Sam3DBody/teszt_video_mozgo.mp4 [--det_every 10]
ENV=$HOME/miniconda3/envs/sam_3d_body
cd "$(dirname "$0")"
export LD_LIBRARY_PATH=$ENV/lib:$LD_LIBRARY_PATH
exec $ENV/bin/python sam2_track.py "$@"
