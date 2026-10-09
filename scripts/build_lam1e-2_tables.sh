#!/usr/bin/env bash
# claude_made 2026-10-08: paper tables with the CartPole/LunarLander Q2 cells that depend on the
# ridge (FedQHD hetero, FedQHD-GD, Pooled QHD hetero) taken from the warm-start lambda=1e-2 rerun.
# Also adds two cells finished on aicr (results/revision/aicr_sync):
#   FedHQL-DQN LunarLander Q1, and Pooled DQN (oracle_dqn_hetero) LunarLander Q2 (reported as its
#   peak 100-episode moving average, rule in peak_rows.json; replaces the legacy override cell).
# Every other cell comes from 848afe main_v3 unchanged (symlinks). Seeds 42-46.
set -euo pipefail
W=$(cd "$(dirname "$0")/.." && pwd)
SRC=/home/yuchen/projects/FedQHD/.claude/worktrees/fedqhd-federated-qlearning-848afe/results/revision
NEW=$W/results/revision/main_v3_lam1e-2/default
AICR=$W/results/revision/aicr_sync
OUT=$W/results/revision/v3_5seed_lam1e-2
SEEDS="42 43 44 45 46"

# merged tree: 848afe main_v3 (symlinks) + aicr cells [+ lambda=1e-2 cells if $2 = lam]
build_tree() {
  local M=$1 mode=$2
  rm -rf "$M"; mkdir -p "$M"
  cp "$SRC/peak_rows.json" "$M/"
  # the legacy LunarLander Q2 Pooled DQN override is replaced by the aicr rerun
  python - "$SRC/legacy_overrides.json" "$M/legacy_overrides.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
d['main_v3'] = [e for e in d.get('main_v3', []) if not (e['env'] == 'LunarLander' and e['q'] == 'q2'
                and e['method_name'] == 'Oracle DQN (Heterogeneous)')]
json.dump(d, open(sys.argv[2], 'w'), indent=1)
PY
  cp -rs "$SRC/main_v3" "$M/main_v3"          # suite name must stay "main_v3"
  for s in $SEEDS; do
    local d1=$M/main_v3/default/seed$s/LunarLander/q1_homogeneous
    local d2=$M/main_v3/default/seed$s/LunarLander/q2_heterogeneous
    mkdir -p "$d1" "$d2"
    for f in "FedHQL_(DQN_clients)_(Homogeneous).json" params_fedhql_dqn.json; do
      rm -f "$d1/$f"; cp "$AICR/main_v3_default/seed$s/LunarLander/q1_homogeneous/$f" "$d1/$f"
    done
    for f in "Oracle_DQN_(Heterogeneous).json" params_oracle_dqn_hetero.json; do
      rm -f "$d2/$f"; cp "$AICR/main_v3_lldqnh/default/seed$s/LunarLander/q2_heterogeneous/$f" "$d2/$f"
    done
    [ "$mode" = lam ] || continue
    for env in CartPole LunarLander; do
      local d=$M/main_v3/default/seed$s/$env/q2_heterogeneous
      for f in "FedQHD_(Heterogeneous).json" "FedQHD-GD_(Heterogeneous).json" "Oracle_QHD_(Heterogeneous).json" \
               params_fedqhd_hetero.json params_fedqhd_gd_hetero.json params_oracle_qhd_hetero.json; do
        rm -f "$d/$f"; cp "$NEW/seed$s/$env/q2_heterogeneous/$f" "$d/$f"
      done
    done
  done
}

build_tree "$W/results/revision/merged_lam1e-2" lam
python "$W/scripts/make_v3_outputs.py" --suite_dir "$W/results/revision/merged_lam1e-2/main_v3" \
  --seeds 42,43,44,45,46 --out "$OUT"

# Wall-clock: lambda does not change the cost of a compile, and the lambda rerun ran under a
# different server load, so the time table uses the main_v3 (lambda=1) timings of those cells.
build_tree "$W/results/revision/merged_timing" timing
TMP=$W/results/revision/v3_5seed_timing
python "$W/scripts/make_v3_outputs.py" --suite_dir "$W/results/revision/merged_timing/main_v3" \
  --seeds 42,43,44,45,46 --out "$TMP" > /dev/null
cp "$TMP/table_time.tex" "$OUT/table_time.tex"
python - "$TMP/tables.md" "$OUT/tables.md" <<'PY'
import sys, re
old, new = (open(p).read() for p in sys.argv[1:])
sec = lambda t: re.search(r'## Wall-clock.*?(?=\n## )', t, re.S).group(0)
open(sys.argv[2], 'w').write(new.replace(sec(new), sec(old)))
PY

# hosts: q1h map + the aicr Pooled DQN LunarLander Q2 cell (all 5 seeds on aicr)
python - "$SRC/v3_5seed_q1h/hosts.json" "$OUT/hosts.json" <<'PY'
import json, sys
h = json.load(open(sys.argv[1]))
h['cells'] = [c for c in h['cells'] if not (c['method'] == 'oracle_dqn_hetero' and c['env'] == 'LunarLander')]
h['cells'].append({'method': 'oracle_dqn_hetero', 'variant': 'default', 'env': 'LunarLander', 'question': 'q2',
                   'seeds_aicr': [42, 43, 44, 45, 46], 'seeds_local': [],
                   'source': 'aicr ~/projects/FedQHD/results/revision/main_v3_lldqnh (code_frozen_v5, jobs 1238805-07)'})
h['note'] += (' Updated 2026-10-08 (claude_made, warm-start session): CP/LL Q2 FedQHD, FedQHD-GD and Pooled QHD'
              ' cells are the lambda=1e-2 reruns (local), their time cells keep the lambda=1 main_v3 timings;'
              ' LunarLander Q2 Pooled DQN is the aicr rerun.')
json.dump(h, open(sys.argv[2], 'w'), indent=1)
PY
echo "tables in $OUT"
