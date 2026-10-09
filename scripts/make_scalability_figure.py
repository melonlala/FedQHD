#!/usr/bin/env python3
"""Scalability under a fixed total budget (budget_v3 suite) -> scalability_bar_combined.pdf/png.

Metric: --metric greedy (default; greedy eval return, eps=0, 10 episodes per client) or train
(mean training return over the last 10% of episodes); mean +- std over seeds. --env_suite ENV=DIR
takes that environment from another suite (e.g. CartPole/LunarLander from budget_v3b at 10E). One panel per environment, grouped bars over N, dashed solved threshold.
Lines with markers (returns can be negative, so no bars); an open marker means not all seeds are in yet.
"""

import argparse
import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ENVS = ['CartPole', 'Acrobot', 'LunarLander', 'MountainCar']
THRESHOLD = {'CartPole': 475.0, 'Acrobot': -100.0, 'LunarLander': 200.0, 'MountainCar': -110.0}
# (result method_name, label, colour): reference categorical palette, same entity colours as the
# learning-curve figures (FedQHD slot 1, Indep. QHD slot 2)
METHODS = [('FedQHD (Homogeneous)', 'FedQHD (homo)', '#2a78d6'),
           ('Independent QHD', 'Indep. QHD', '#eb6834'),
           ('FedQHD (Heterogeneous)', 'FedQHD (hetero)', '#1baf7a')]


def load(suite_dir: Path, seeds, metric='greedy', envs=None):
    acc = defaultdict(list)
    for f in glob.glob(str(suite_dir / 'N*' / 'seed*' / '*' / 'q*' / '*.json')):
        p = Path(f)
        if p.name.startswith('params_') or p.name == 'summary.json':
            continue
        seed = int(p.parents[2].name[4:])
        if seed not in seeds:
            continue
        n = int(p.parents[3].name[1:])
        env = p.parents[1].name
        if envs is not None and env not in envs:
            continue
        rec = json.load(open(f))
        if metric == 'greedy':
            if not rec.get('evaluation'):
                continue
            v = float(rec['evaluation']['eval_return'])
        else:
            r = np.asarray(rec['reward_history'], float)
            v = float(r[-max(1, int(round(0.1 * len(r)))):].mean())
        acc[(env, rec['method_name'], n)].append(v)
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--suite_dir', type=Path, default=ROOT / 'results/revision/budget_v3')
    ap.add_argument('--seeds', default='42,43,44,45,46')
    ap.add_argument('--n_grid', default='1,2,5,10')
    ap.add_argument('--metric', choices=['greedy', 'train'], default='greedy')
    ap.add_argument('--env_suite', nargs='*', default=[], help='ENV=DIR overrides of --suite_dir')
    ap.add_argument('--out', type=Path, default=ROOT / 'results/revision/figures/scalability_bar_combined')
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(',')]
    ns = [int(n) for n in a.n_grid.split(',')]
    over = dict(kv.split('=', 1) for kv in a.env_suite)
    acc = load(a.suite_dir, set(seeds), a.metric, set(ENVS) - set(over))
    for env, d in over.items():
        acc.update(load(Path(d), set(seeds), a.metric, {env}))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 8, 'axes.edgecolor': '#8a8984', 'axes.linewidth': 0.6,
                         'xtick.color': '#52514e', 'ytick.color': '#52514e',
                         'axes.labelcolor': '#0b0b0b', 'text.color': '#0b0b0b'})
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 1.9))
    incomplete = []
    for ax, env in zip(axes, ENVS):
        x = np.arange(len(ns))
        for j, (name, lab, col) in enumerate(METHODS):
            xs, ms, sds, full = [], [], [], []
            for i, n in enumerate(ns):
                v = acc.get((env, name, n), [])
                if not v:
                    continue
                xs.append(x[i] + (j - 1) * 0.08)       # small dodge so error bars do not overlap
                ms.append(float(np.mean(v)))
                sds.append(float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)
                full.append(len(v) == len(seeds))
                if len(v) != len(seeds):
                    incomplete.append(f'{env} {lab} N={n}: {len(v)}/{len(seeds)}')
            if not xs:
                continue
            ax.errorbar(xs, ms, yerr=sds, color=col, lw=1.4, marker='o', ms=4, capsize=2,
                        elinewidth=0.8, label=lab)
            for xx, mm, ok in zip(xs, ms, full):        # open marker = not all seeds yet
                if not ok:
                    ax.plot(xx, mm, marker='o', ms=4, mfc='white', mec=col)
        ax.axhline(THRESHOLD[env], color='#52514e', ls='--', lw=0.8)
        ax.set_xticks(x, [str(n) for n in ns])
        ax.set_xlabel('Number of clients $N$')
        ax.set_title(env, fontsize=9)
        ax.grid(True, axis='y', color='#e6e5e0', lw=0.5)
        ax.set_axisbelow(True)
        for side in ['top', 'right']:
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel('Greedy return' if a.metric == 'greedy' else 'Return (last 10%)')
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.12), fontsize=8)
    fig.tight_layout()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(f'{a.out}.{ext}', dpi=200, bbox_inches='tight')
    print(f'written {a.out}.pdf/png; incomplete cells: {len(incomplete)}')
    for c in incomplete:
        print('  ', c)


if __name__ == '__main__':
    main()
