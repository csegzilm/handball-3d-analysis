#!/bin/bash
# After the baseline timing runs: timing report, common format for the new native variants, ablations C, F, B.
# Usage: ~/ModelEval/ablation/run_all.sh   (log: ~/ModelEval/ablation/run_all.log)
set -e
ME=$HOME/ModelEval
PY=$HOME/miniconda3/envs/sam_3d_body/bin/python
WENV=$HOME/miniconda3/envs/wham
echo "== $(date) timing summary"
python3 $ME/bench/summarize.py --tag baseline > /dev/null
echo "== $(date) common format for the new native variants (wham env, GPU)"
cd $ME && LD_LIBRARY_PATH=$WENV/lib $WENV/bin/python make_common.py --models "GVHMR (saját tracker)" "NLF (saját detektor)"
cd $ME/ablation
echo "== $(date) ablation C"; $PY ablation_C.py > /dev/null
echo "== $(date) ablation F"; $PY ablation_F.py > /dev/null
echo "== $(date) ablation B"; $PY ablation_B.py > /dev/null
echo "== $(date) done: $ME/report/ablation_{C,F,B}.md, $ME/bench/report/bench_baseline.md"
