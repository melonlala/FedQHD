#!/usr/bin/env bash
# claude_made 2026-10-08: re-tune Pooled QHD (oracle_qhd_hetero) for the overwrite compile, lambda=1e-2,
# on CartPole and LunarLander (user request "重调 Pooled QHD"). Same protocol as the original tune_oracle:
# grid lr {0.05,0.1,0.2,0.5} x eps-decay {0.95,0.99,0.995}, tuning seeds 0-2, 600 episodes,
# score = mean last-100 training return (select_v3.py). Other parameters as FedQHD (tuned_params_overwrite_lam1e-2).
# Then the selected config runs on evaluation seeds 42-46 at the main budget.
set -uo pipefail
W=$(cd "$(dirname "$0")/.." && pwd)
R=$W/results/revision
C=$R/code_frozen_v4
P=$R/tuned_params_overwrite_lam1e-2
P2=$R/tuned_params_overwrite_lam1e-2_pooled_retuned
COMMON="--indep_no_reset --bootstrap_on_truncation --anchor_m 10000 --dqn_preset zoo --tuned_qhd
        --code_root $C --out $R --envs CartPole LunarLander --methods oracle_qhd_hetero"
export PYTHONPATH=$C
cd "$C"
log() { echo "[$(date '+%F %T')] $*"; }

for J in 14 4; do   # second pass retries failures (e.g. GPU memory)
  log "tuning pass (jobs $J)"
  python scripts/run_revision_experiments.py --suite tune_oracle --tag tune_oracle_overwrite_lam1e-2 \
    --seeds 0-2 --no_diagnostics --params_root $P $COMMON --jobs $J --max_heavy $J 2>&1 | tail -n 1
done

log "selection"
python - "$R/tune_oracle_overwrite_lam1e-2" "$P" "$P2" <<'PY' || exit 1
import glob, json, shutil, sys
from pathlib import Path
import numpy as np
tune, src, dst = map(Path, sys.argv[1:])
if dst.exists():
    shutil.rmtree(dst)
shutil.copytree(src, dst)
report = {}
for env in ['CartPole', 'LunarLander']:
    scores = {}
    for v in sorted(tune.glob('oracle_qhd_hetero_lr*_dec*')):
        f = sorted(v.glob(f'seed*/{env}/q2_heterogeneous/Oracle_QHD_(Heterogeneous).json'))
        if len(f) == 3:
            scores[v.name] = float(np.mean([np.mean(json.load(open(x))['reward_history'][-100:]) for x in f]))
    assert len(scores) == 12, (env, len(scores))
    best = max(scores, key=scores.get)
    lr, dec = float(best.split('_lr')[1].split('_dec')[0]), float(best.split('_dec')[1])
    p = dst / env / 'q2_heterogeneous' / 'params_oracle_qhd_hetero.json'
    d = json.load(open(p))
    d.update(qhd_lr=lr, qhd_exploration_decay=dec, tuned={
        'protocol': 'tuning seeds 0-2, 600 eps, lr x eps-decay grid, score = mean last-100 training return',
        'compile': 'overwrite, ridge_lambda 0.01', 'source': str(tune)})
    json.dump(d, open(p, 'w'), indent=2)
    report[env] = {'selected': best, 'scores': dict(sorted(scores.items(), key=lambda t: -t[1]))}
    print(env, 'selected', best, round(scores[best], 1))
json.dump(report, open(tune / 'selection.json', 'w'), indent=1)
PY

for J in 10 4; do
  log "evaluation pass (jobs $J)"
  python scripts/run_revision_experiments.py --suite main --tag main_v3_overwrite_lam1e-2_pooled_retuned \
    --seeds 42-46 --episodes_map $R/episodes_map.json --params_root $P2 $COMMON --jobs $J --max_heavy $J 2>&1 | tail -n 1
done
log "pipeline done"
