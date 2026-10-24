#!/bin/bash
# Safety net, detached from the Claude Code session (nohup setsid): kills nothing, only waits for the running jobs
# and then redoes whatever is still missing (e.g. because the SSH / VS Code session ended).
W=/home/csegzilm/miniconda3/envs/wham
V5=/home/csegzilm/Sam3DBody/teszt_video_5mp.mp4; VM=/home/csegzilm/Sam3DBody/teszt_video_mozgo.mp4
log() { echo "[$(date '+%F %T')] $*"; }
wait_pid() { while kill -0 "$1" 2>/dev/null; do sleep 30; done; }

log "waiting for render chain (PID 762953) and evaluation script (PID 815724)"
wait_pid 762953; wait_pid 815724

# GVHMR / NLF videos (inference results already exist; only rendering is redone)
for M in "/home/csegzilm/GVHMR/GVHMR" "/home/csegzilm/NLF/nlf"; do
  for V in $V5 $VM; do
    n=$(basename $V .mp4)
    if [ ! -f "$M/output/videos/${n}_results.pkl" ]; then
      log "render $M $n"
      (cd $M && LD_LIBRARY_PATH=$W/lib $W/bin/python render_video.py --videos $V --output_folder ./output/videos 2>&1 | grep -vE "warn|Warn|it/s\]|s/it\]")
    fi
  done
done

# evaluation: variants or report missing -> redo
cd /home/csegzilm/ModelEval
missing=0
for d in sam_3d_body wham gvhmr nlf comotion prompthmr "wham_saját_tracker" "sam_3d_body_saját_detektor"; do
  for n in teszt_video_5mp teszt_video_mozgo; do [ -f "common/$d/$n.npz" ] || missing=1; done
done
if [ $missing = 1 ] || [ ! -f report/report.md ]; then
  log "make_common for missing models + evaluate"
  LD_LIBRARY_PATH=$W/lib $W/bin/python make_common.py --models "WHAM (saját tracker)" "SAM 3D Body (saját detektor)" GVHMR NLF 2>&1 | grep -vE "warn|Warn|it/s\]|s/it\]|apex"
  /home/csegzilm/miniconda3/envs/sam_3d_body/bin/python evaluate.py 2>&1 | grep -vE "warn|Warn"
fi
log "ALL DONE"
