#!/bin/bash
# Finishes the evaluation independently of the Claude Code session (started with nohup setsid).
# 1) wait for the running make_common (PID given as $1), 2) GVHMR + NLF to common format, 3) evaluate.
cd /home/csegzilm/ModelEval
W=/home/csegzilm/miniconda3/envs/wham
echo "[$(date +%T)] waiting for make_common PID $1"
while kill -0 "$1" 2>/dev/null; do sleep 20; done
echo "[$(date +%T)] make_common GVHMR NLF"
LD_LIBRARY_PATH=$W/lib $W/bin/python make_common.py --models GVHMR NLF 2>&1 | grep -vE "warn|Warn|it/s\]|s/it\]|apex"
echo "[$(date +%T)] evaluate"
/home/csegzilm/miniconda3/envs/sam_3d_body/bin/python evaluate.py 2>&1 | grep -vE "warn|Warn"
echo "[$(date +%T)] DONE"
