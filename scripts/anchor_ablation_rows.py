#!/usr/bin/env python3
"""claude_made 2026-10-08: CartPole/LunarLander cells of tab:anchor_ablation from an anchor_ablation
suite (FedQHD hetero; rollout = anchors_nominal, uniform, mix). Greedy return mean ± std (ddof=1)
and the median episode at which the 100-episode moving training return first reaches the solved
threshold (same convention as make_v3_outputs.py; '--' if no seed reaches it).

usage: anchor_ablation_rows.py <suite_dir> [<main_suite_default_dir>]
If a main suite dir is given, the Rollout row is read from it (FedQHD hetero of the main table)."""
import json, sys
import numpy as np

THR = {'CartPole': 475.0, 'LunarLander': 200.0}
SEEDS = range(42, 47)
F = 'q2_heterogeneous/FedQHD_(Heterogeneous).json'


def recs(root, env):
    return [json.load(open(f'{root}/seed{s}/{env}/{F}')) for s in SEEDS]


def cell(rs, env):
    ev = [r['evaluation']['eval_return'] for r in rs]
    hits = []
    for r in rs:
        ma = np.convolve(np.asarray(r['reward_history'], float), np.ones(100) / 100, 'valid')
        k = np.nonzero(ma >= THR[env])[0]
        if k.size:
            hits.append(int(k[0] + 100))
    ep = f'{np.median(hits):.0f}' if hits else '--'
    return float(np.mean(ev)), float(np.std(ev, ddof=1)), ep


suite = sys.argv[1]
main = sys.argv[2] if len(sys.argv) > 2 else None
rows = [('Rollout (main)', main or f'{suite}/anchors_nominal'),
        ('Uniform', f'{suite}/anchors_uniform'), ('Mix (50/50)', f'{suite}/anchors_mix')]
res = {lab: {env: cell(recs(root, env), env) for env in THR} for lab, root in rows}
best = {env: max(res[l][env][0] for l, _ in rows) for env in THR}
print('| Anchors | CartPole greedy | Ep. | LunarLander greedy | Ep. |\n|---|---|---|---|---|')
for lab, _ in rows:
    print(f'| {lab} | ' + ' | '.join(f'{res[lab][e][0]:.1f} ± {res[lab][e][1]:.1f} | {res[lab][e][2]}'
                                     for e in THR) + ' |')
print('\nLaTeX cells (CartPole & Ep. & LunarLander & Ep.):')
for lab, _ in rows:
    cells = []
    for e in THR:
        m, s, ep = res[lab][e]
        v = f'{m:.1f}{{\\scriptstyle\\pm{s:.1f}}}'
        cells += [f'$\\mathbf{{{v}}}$' if round(m, 1) == round(best[e], 1) else f'${v}$', ep]
    print(f'{lab}: ' + ' & '.join(cells))
