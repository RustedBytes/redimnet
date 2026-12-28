#!/usr/bin/env bash
# Random-weight checkpoints for the options no released model uses, and their references.
# usage: PYTHON=python scripts/make_random_references.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
mkdir -p weights/random
S='[[[1,1],2,2,[[3,3]],4],[[2,1],2,0.5,[[3,3]],4],[[1,2],1,1,[[3,3]],null],[[3,1],1,1.5,[[3,3]],2]]'
declare -A CFGS=(
  [dual]='{"dual_agg": true, "agg_gnorm": true, "return_2d_output": true, "out_channels": 16, "stages_setup": '"$S"'}'
  [gnorm_int]='{"agg_gnorm": 6, "return_2d_output": true, "stages_setup": '"$S"'}'
  [att_1d_head]='{"block_1d_type": "att", "return_2d_output": false, "out_channels": 96, "emb_bn": true, "stages_setup": '"$S"'}'
  [conv_fc]='{"block_1d_type": "conv", "return_2d_output": false, "global_context_att": false, "stages_setup": '"$S"'}'
  [fc_offsets]='{"block_1d_type": "fc", "pad_right_samples": 800, "before_pool_offset": 3, "stages_setup": '"$S"', "spec_params": {"do_preemph": false, "norm_signal": false}}'
  [defaults]='{"C": 8, "return_2d_output": true, "out_channels": 32}'
)
for n in "${!CFGS[@]}"; do
  "$PY" scripts/make_random_checkpoint.py "weights/random/$n.pt" "${CFGS[$n]}"
  "$PY" scripts/make_reference.py "weights/random/$n.pt" "crates/redimnet/tests/data/random-$n" --seconds 2.3
done
