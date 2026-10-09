#!/usr/bin/env bash
# claude_made 2026-10-08: paper tables for CartPole/LunarLander Q2 with the standard overwrite compile,
# lambda=1e-2 (user decision, no warm-start). Cells replaced in 848afe main_v3 (symlinks otherwise):
#   FedQHD hetero                        <- main_v3_overwrite_lam1e-2
#   FedQHD-GD (ignores compile mode)     <- main_v3_lam1e-2 (lambda=1e-2)
#   Pooled QHD hetero                    <- main_v3_overwrite_lam1e-2 if all 5 seeds exist, else
#                                           main_v3_lam1e-2 (interim; printed as a warning)
#   FedHQL-DQN LL Q1, Pooled DQN LL Q2   <- aicr_sync (Pooled DQN LL Q2 reported as its peak, peak_rows.json)
# Time table: lambda/compile mode do not change the cost of a compile and the reruns ran under a different
# server load, so wall-clock cells of the replaced QHD cells keep the main_v3 timings.
set -euo pipefail
W=$(cd "$(dirname "$0")/.." && pwd)
SRC=/home/yuchen/projects/FedQHD/.claude/worktrees/fedqhd-federated-qlearning-848afe/results/revision
R=$W/results/revision
OW=$R/main_v3_overwrite_lam1e-2/default
WS=$R/main_v3_lam1e-2/default
AICR=$R/aicr_sync
OUT=${1:-$R/v3_5seed_overwrite_lam1e-2}
# POOLED_SRC: Pooled QHD source (default: overwrite rerun, interim fallback below)
# LEGACY_DQN=1: keep the legacy (\ddagger) Pooled DQN LunarLander Q2 cell instead of the aicr peak cell
LEGACY_DQN=${LEGACY_DQN:-0}
# QHD_ENVS: environments whose compile-dependent Q2 cells are replaced (others keep 848afe main_v3, warm-start lambda=1)
QHD_ENVS=${QHD_ENVS:-CartPole LunarLander}
SEEDS="42 43 44 45 46"

POOLED=${POOLED_SRC:-$OW}
for s in $SEEDS; do for env in $QHD_ENVS; do
  [ -f "$POOLED/seed$s/$env/q2_heterogeneous/Oracle_QHD_(Heterogeneous).json" ] || POOLED=$WS
done; done
[ "$POOLED" != "$WS" ] || echo "WARNING: Pooled QHD CP/LL Q2 from the interim warm-start lambda=1e-2 runs"

put() {  # put <tree> <src-root> <env> <q-dir> <files...>
  local M=$1 S=$2 env=$3 q=$4; shift 4
  for s in $SEEDS; do
    local d=$M/main_v3/default/seed$s/$env/$q; mkdir -p "$d"
    for f in "$@"; do rm -f "$d/$f"; cp "$S/seed$s/$env/$q/$f" "$d/$f"; done
  done
}

build_tree() {  # build_tree <dir> <qhd|timing>
  local M=$1 mode=$2
  rm -rf "$M"; mkdir -p "$M"
  # peak rows: 848afe rules + FedHQL-DQN LunarLander Homo (hand-filled as a peak in paper/v3_final)
  python - "$SRC/peak_rows.json" "$M/peak_rows.json" "$LEGACY_DQN" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
d['main_v3'] = [e for e in d['main_v3'] if (e['q'], e['method_name']) not in
                {('q2', 'Oracle DQN (Heterogeneous)'), ('q1', 'FedHQL (DQN clients) (Homogeneous)')}]
if sys.argv[3] != '1': d['main_v3'].append({   # user decision 2026-10-08: "Pooled DQN 报峰值§"
    'q': 'q2', 'method_name': 'Oracle DQN (Heterogeneous)', 'envs': ['LunarLander'], 'window': 100,
    'mark': '\\S', 'applies_to': ['final', 'eval'],
    'note': 'peak 100-episode moving average of the training return (pooled DQN-hetero collapses later in training under the untuned zoo parameters, as in the homogeneous setting)',
    'reason': 'user decision 2026-10-08: LunarLander Hetero Pooled DQN rerun on aicr (1500 eps, 5 seeds) collapses on every seed; report its peak like the Homo row'})
d['main_v3'].append({
    'q': 'q1', 'method_name': 'FedHQL (DQN clients) (Homogeneous)', 'envs': ['LunarLander'], 'window': 100,
    'mark': '\\S', 'applies_to': ['final', 'eval'],
    'note': 'peak 100-episode moving average of the training return (FedHQL-DQN collapses later in training on LunarLander)',
    'reason': 'matches the hand-filled paper/v3_final cell 159.1 +- 25.2 (paper-reviews session, 2026-10-08)'})
json.dump(d, open(sys.argv[2], 'w'), indent=1)
PY
  python - "$SRC/legacy_overrides.json" "$M/legacy_overrides.json" "$LEGACY_DQN" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
if sys.argv[3] != '1': d['main_v3'] = [e for e in d.get('main_v3', []) if not (e['env'] == 'LunarLander' and e['q'] == 'q2'
                and e['method_name'] == 'Oracle DQN (Heterogeneous)')]
json.dump(d, open(sys.argv[2], 'w'), indent=1)
PY
  cp -rs "$SRC/main_v3" "$M/main_v3"
  put "$M" "$AICR/main_v3_default" LunarLander q1_homogeneous "FedHQL_(DQN_clients)_(Homogeneous).json" params_fedhql_dqn.json
  [ "$LEGACY_DQN" = 1 ] || put "$M" "$AICR/main_v3_lldqnh/default" LunarLander q2_heterogeneous "Oracle_DQN_(Heterogeneous).json" params_oracle_dqn_hetero.json
  [ "$mode" = qhd ] || return 0
  for env in $QHD_ENVS; do
    put "$M" "$OW" $env q2_heterogeneous "FedQHD_(Heterogeneous).json" params_fedqhd_hetero.json
    put "$M" "$WS" $env q2_heterogeneous "FedQHD-GD_(Heterogeneous).json" params_fedqhd_gd_hetero.json
    put "$M" "$POOLED" $env q2_heterogeneous "Oracle_QHD_(Heterogeneous).json" params_oracle_qhd_hetero.json
  done
}

build_tree "$R/merged_overwrite" qhd
python "$W/scripts/make_v3_outputs.py" --suite_dir "$R/merged_overwrite/main_v3" --seeds 42,43,44,45,46 --out "$OUT"

build_tree "$R/merged_overwrite_timing" timing
TMP=$R/v3_5seed_overwrite_timing
python "$W/scripts/make_v3_outputs.py" --suite_dir "$R/merged_overwrite_timing/main_v3" --seeds 42,43,44,45,46 --out "$TMP" > /dev/null
cp "$TMP/table_time.tex" "$OUT/table_time.tex"
python - "$TMP/tables.md" "$OUT/tables.md" <<'PY'
import sys, re
old, new = (open(p).read() for p in sys.argv[1:])
sec = lambda t: re.search(r'## Wall-clock.*?(?=\n## )', t, re.S).group(0)
open(sys.argv[2], 'w').write(new.replace(sec(new), sec(old)))
PY

python - "$SRC/v3_5seed_q1h/hosts.json" "$OUT/hosts.json" "$LEGACY_DQN" <<'PY'
import json, sys
h = json.load(open(sys.argv[1]))
if sys.argv[3] == '1':
    json.dump(h, open(sys.argv[2], 'w'), indent=1); sys.exit()
h['cells'] = [c for c in h['cells'] if not (c['method'] == 'oracle_dqn_hetero' and c['env'] == 'LunarLander')]
h['cells'].append({'method': 'oracle_dqn_hetero', 'variant': 'default', 'env': 'LunarLander', 'question': 'q2',
                   'seeds_aicr': [42, 43, 44, 45, 46], 'seeds_local': [],
                   'source': 'aicr ~/projects/FedQHD/results/revision/main_v3_lldqnh (code_frozen_v5, jobs 1238805-07)'})
h['note'] += (' Updated 2026-10-08 (claude_made, warm-start session): CP/LL Q2 FedQHD and Pooled QHD use the'
              ' overwrite compile with lambda=1e-2 and FedQHD-GD lambda=1e-2 (local reruns); their time cells keep'
              ' the main_v3 timings. LunarLander Q2 Pooled DQN is the aicr rerun (all seeds on aicr).')
json.dump(h, open(sys.argv[2], 'w'), indent=1)
PY
echo "tables in $OUT"
