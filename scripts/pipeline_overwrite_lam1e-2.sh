#!/usr/bin/env bash
# claude_made 2026-10-08: CartPole/LunarLander Q2 with the standard overwrite compile, lambda=1e-2
# (user decision: no warm-start). Reruns the remaining compile-dependent cells:
#   1. Pooled QHD (oracle_qhd_hetero), seeds 42-46, main budget        -> main_v3_overwrite_lam1e-2
#   2. anchor ablation (rollout/uniform/mix), seeds 42-46              -> anchor_ablation_overwrite_lam1e-2
#   3. budget_v3b hetero FedQHD, N in {1,2,5,10}, 10E budget            -> budget_v3b_overwrite_lam1e-2
# FedQHD hetero itself is already in main_v3_overwrite_lam1e-2; FedQHD-GD ignores the compile mode,
# so its lambda=1e-2 runs (main_v3_lam1e-2) stand. Same frozen code and flags as main_v3.
set -uo pipefail
W=$(cd "$(dirname "$0")/.." && pwd)
R=$W/results/revision
C=$R/code_frozen_v4
P=$R/tuned_params_overwrite_lam1e-2
COMMON="--seeds 42-46 --indep_no_reset --bootstrap_on_truncation --anchor_m 10000 --dqn_preset zoo --tuned_qhd
        --params_root $P --code_root $C --out $R --envs CartPole LunarLander"
export PYTHONPATH=$C
cd "$C"
drv() { python scripts/run_revision_experiments.py $COMMON "$@"; }
log() { echo "[$(date '+%F %T')] $*"; }

for pass in 1 2; do   # pass 2 retries anything that failed (e.g. GPU memory)
  J=$([ $pass = 1 ] && echo 8 || echo 4)
  log "pass $pass: Pooled QHD + anchor ablation"
  drv --suite main --tag main_v3_overwrite_lam1e-2 --episodes_map $R/episodes_map.json \
      --methods oracle_qhd_hetero --jobs $J --max_heavy $J > $R/driver_ow_pooled.p$pass.log 2>&1 &
  drv --suite anchor_ablation --tag anchor_ablation_overwrite_lam1e-2 --episodes_map $R/episodes_map.json \
      --jobs $J --max_heavy $J > $R/driver_ow_anchor.p$pass.log 2>&1 &
  wait
  log "pass $pass: budget_v3b"
  drv --suite budget --tag budget_v3b_overwrite_lam1e-2 --n_grid 1 2 5 10 --total_episodes 6000 \
      --envs CartPole --methods fedqhd_hetero --jobs $J --max_heavy $J > $R/driver_ow_budget_cp.p$pass.log 2>&1 &
  drv --suite budget --tag budget_v3b_overwrite_lam1e-2 --n_grid 1 2 5 10 --total_episodes 15000 \
      --envs LunarLander --methods fedqhd_hetero --jobs $J --max_heavy $J > $R/driver_ow_budget_ll.p$pass.log 2>&1 &
  wait
  tail -qn 1 $R/driver_ow_*.p$pass.log
done
log "pipeline done"
